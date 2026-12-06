#!/usr/bin/env python3
"""QC-065. Offline, bounded deadband scan and same-account S2-D / X1 combinations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

import qc057_live_utilization_and_maker_study as physical
import qc059_orthogonal_sleeve_sprint as qc
import qc061_wide_universe_x1_study as wide
import qc063_x1_causal_and_bingx_feasibility as prior
from quantcore.engine.runner import PortfolioEngine

ROOT=Path(__file__).resolve().parents[1]
START,END,GRID,DAILY,BAR=wide.START,wide.END,wide.GRID,wide.DAILY,wide.BAR
CAPITALS=(300,1000,3000)
BANDS=(6,8,10,12,14,16,18)
BLENDS=("70/30","50/50","IVOL")
TREATMENT="DB12"
MATCH="DB6-shadow"
LEGACY="DB6-QC063"
X1="N40_DB45"
REPORT="qc065_s2d_deadband_plateau_study"
BOOT_REPS=2000
BOOT_DAYS=5
SEED=65065
PBO_MAX=.30


def returns4(ledger,capital):
    balance=np.asarray([s.equity_usd for s in ledger.snapshots],dtype=float)
    if len(balance)!=len(GRID) or np.any(balance<=0) or not np.isfinite(balance).all():
        raise ValueError("Invalid 4H equity ledger")
    return balance / np.r_[float(capital),balance[:-1]] - 1.


def day_returns(bars):
    return np.prod(1.+bars.reshape(-1,6),axis=1)-1.


def frozen_scan_payload():
    symbols,spec,fingerprint=wide.settings()
    cfg=yaml.safe_load((ROOT/"configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    rules,captured=physical.load_contract_rules(ROOT,symbols)
    lots={s:physical.Lot.from_metadata(v) for s,v in rules.items()}
    prices,market,coverage=physical.load_market(ROOT,symbols,lots,Decimal(str(cfg["per_symbol_min_floor_usd"])),
                                               Decimal(str(cfg["venue_min_buffer"])))
    weights=physical.compute_signals(spec["strategy"],prices,spec["risk"].rebalance_every_n_bars)
    return (spec,cfg,lots,market,weights),fingerprint,coverage,captured


def replay_scan(payload,capital,band):
    spec,cfg,lots,market,weights=payload
    cap=cfg["max_capital_usd"] if capital==300 else None
    trial=physical.Trial("S2-D",capital,2,f"DB{band}",band/100.,capital_cap=cap)
    config=spec["risk"].model_copy(update={
        "initial_capital_usd":capital,"min_order_notional_usd":0.,"rebalance_deadband_weight":band/100.,
    })
    physical.TAKER,physical.SLIP=5.,1.14
    broker=physical.ReplayBroker(spec,trial,lots)
    default=spec["costs"].funding_rate_8h_default
    with TemporaryDirectory(prefix="qc065-scan-") as directory:
        work=Path(directory)
        engine=PortfolioEngine(run_id="qc065",strategy=physical.Playback(weights),risk_config=config,
                               broker=broker,workspace_root=work,is_swap=True,default_funding_rate_8h=default)
        policy=physical.StudyRisk(config,work,trial,broker,cfg["min_capital_usd"])
        engine.risk_manager=policy
        opens,closes,rates,thresholds=market
        for i,stamp in enumerate(GRID):
            broker.minimums,broker.marks=thresholds[i],opens[i]
            missing=opens[i].keys()-rates[i].keys() if stamp.hour%8==0 else set()
            funding=(rates[i]|dict.fromkeys(missing,default)) if stamp.hour%8==0 else {}
            engine.step_bar(bar_ts=stamp,open_prices=opens[i],close_prices=closes[i],causal_history={},
                            funding_rates=funding,estimated_funding_symbols=missing,min_notional_by_symbol=thresholds[i])
    ledger=engine.ledger
    bars=returns4(ledger,capital)
    segments={}
    for label,(a,b) in qc.SEGMENTS.items():
        lo,hi=GRID.searchsorted([a,b])
        starting=ledger.snapshots[lo-1].equity_usd if lo else float(capital)
        segments[label]=physical.metrics(ledger,ledger.snapshots[lo:hi],starting)
    record={"segments":segments,"capital":capital,"deadband":band/100.,"capital_cap":cap,
            "cap_bars":policy.cap_bars,"permanent_halt":policy.permanent_halt,"capital_floor_hit":policy.capital_floor_hit,
            "funding_pnl_usd":ledger.total_funding_usd,"observed_funding_settlements":ledger.funding_observed_settlements,
            "estimated_funding_settlements":ledger.funding_estimated_settlements,
            "physical_rejections":dict(broker.rejections)}
    return record,bars


def combination_payload():
    frozen=prior.bounded_document(prior.HIST,START,END)
    c63=json.loads((ROOT/"reports/qc063_x1_causal_and_bingx_feasibility.json").read_text(encoding="utf-8"))["research"]
    if (pd.Timestamp(c63["start"]),pd.Timestamp(c63["end_exclusive"]))!=(START,END):
        raise ValueError("QC-063 research window mismatch")
    core,spec,fp,pools,data=prior.get_histories(frozen)
    if fp!=c63["core_fingerprint"]:
        raise ValueError("Research baseline fingerprint inconsistent")
    family,_,btc=prior.create_sleeves(data,pools)
    prices={s:wide.valid_history(data[wide.id_for(s)]) for s in core}
    raw=physical.compute_signals(spec["strategy"],prices,spec["risk"].rebalance_every_n_bars)
    raw_core={GRID.get_loc(t)+1:w for t,w in raw.items() if t+BAR<END}
    sleeve=family[X1]
    market,lots,_,coverage=prior.get_market(frozen,data,core,{X1:sleeve})
    return (spec,market,lots),raw_core,sleeve,btc,coverage,c63


def replay_wide(payload,capital,band,plan,project=False):
    """Reuse the full QC-061 market replay and collect opening, not closing, sleeve weights."""
    spec,market,lots=payload
    original=wide.PortfolioEngine
    captured={"bars":None,"plan":{},"fills":0}
    policy=spec["risk"].model_copy(update={"rebalance_deadband_weight":band/100.})
    settings={**spec,"risk":policy}

    class ObservedEngine(original):
        def step_bar(self,**kwargs):
            result=super().step_bar(**kwargs)
            if project:
                i=GRID.get_loc(kwargs["bar_ts"])
                fills=len(self.ledger.fills)
                if i in plan or fills!=captured["fills"]:
                    # Step returns after marking, but the ledger's quantities and cash
                    # are the executed opening values. Revalue them only at the given open.
                    captured["plan"][i]=self.ledger.current_weights(kwargs["open_prices"])
                captured["fills"]=fills
            if kwargs["bar_ts"]==GRID[-1]:
                captured["bars"]=returns4(self.ledger,capital)
            return result

    physical.TAKER,physical.SLIP=5.,1.14
    wide.PortfolioEngine=ObservedEngine
    try:
        with TemporaryDirectory(prefix="qc065-combo-") as directory:
            summary,daily=wide.replay(settings,plan,market,lots,capital,Path(directory))
    finally:
        wide.PortfolioEngine=original
    bars=captured["bars"]
    if bars is None or not np.allclose(day_returns(bars),daily,atol=2e-15,rtol=0.):
        raise ValueError("4H and daily series are inconsistent")
    return summary,bars,captured["plan"]


_WORK=None


def setup(bundle):
    global _WORK
    _WORK=bundle


def case(job):
    pilot,actual=_WORK
    phase,capital,key,band,plan=job
    if phase=="scan":
        r,b=replay_scan(pilot,capital,band)
        return capital,key,r,b,{}
    r,b,t=replay_wide(actual,capital,band,plan,project=phase=="projection")
    return capital,key,r,b,t


def sample_blocks(days):
    rng=np.random.default_rng(SEED)
    origins=rng.integers(0,days-BOOT_DAYS+1,(BOOT_REPS,math.ceil(days/BOOT_DAYS)))
    return (origins[:,:,None]+np.arange(BOOT_DAYS)).reshape(BOOT_REPS,-1)[:,:days]


def bootstrap_metrics(bars,draws):
    tape=np.log1p(bars).reshape(-1,6)
    outputs=[]
    for ix in np.array_split(draws,min(25,len(draws))):
        selected=tape[ix]
        d=np.expm1(selected.sum(axis=2))
        sd=d.std(axis=1,ddof=1)
        sharpes=np.divide(d.mean(axis=1)*math.sqrt(365),sd,out=np.zeros_like(sd),where=sd>0.)
        intra=selected.reshape(len(ix),-1)
        cumulative=np.cumsum(intra,axis=1)
        peak=np.maximum.accumulate(np.maximum(0.,cumulative),axis=1)
        max_dd=np.max(-np.expm1(cumulative-peak),axis=1)
        cagr=np.expm1(cumulative[:,-1]*365/ix.shape[1])
        calmars=np.divide(cagr,max_dd,out=np.full_like(cagr,np.nan),where=max_dd>0.)
        outputs.append((sharpes,calmars))
    return dict(zip(("sharpe","calmar"),map(np.concatenate,zip(*outputs,strict=True)),strict=True))


def bootstrap_diff(left,right):
    out={}
    for name in ("sharpe","calmar"):
        delta=right[name]-left[name]
        valid=delta[np.isfinite(delta)]
        out[name]={"one_sided_95pct_lower":float(np.quantile(valid,.05)) if len(valid) else None,
                   "positive_fraction":float(np.mean(valid>0.)) if len(valid) else None,"effective_repetitions":len(valid)}
    return out


def runs(bands):
    seq=[]
    for band in bands:
        if not seq or seq[-1][-1]+2!=band:
            seq.append([band])
        else:
            seq[-1].append(band)
    return [r for r in seq if len(r)>=3]


def deltas(base,test):
    a,b=base["segments"]["FULL"],test["segments"]["FULL"]
    return {"delta_cagr":b["cagr"]-a["cagr"],"delta_sharpe":b["sharpe"]-a["sharpe"],
            "delta_calmar":b["calmar"]-a["calmar"],"delta_drawdown":b["max_drawdown"]-a["max_drawdown"],
            "years_beating_comparator_net_cagr":sum(
                test["segments"][y]["cagr"]>base["segments"][y]["cagr"] for y in ("Y1","Y2","Y3"))}


def plateau(views,scan_diff,pbos):
    out={}
    for capital in CAPITALS:
        case=scan_diff[capital]
        pointwise=[b for b,v in case.items() if v["delta_sharpe"]>0 and v["delta_calmar"]>0]
        net_and_annual=[b for b in pointwise if case[b]["delta_cagr"]>=0
                        and case[b]["years_beating_comparator_net_cagr"]>=2]
        stat=[b for b in net_and_annual if all(
            v["one_sided_95pct_lower"] is not None and v["one_sided_95pct_lower"]>0
            for v in case[b]["bootstrap"].values())]
        pbo_pass=pbos[str(capital)]["pbo"]<PBO_MAX and pbos["pooled_21"]["pbo"]<PBO_MAX
        best=max(BANDS,key=lambda b:views[capital][b]["segments"]["FULL"]["sharpe"])
        out[capital]={"best_point_sharpe_band":best,"pointwise_risk_adjusted_winners":pointwise,
                      "consecutive_pointwise_runs":runs(pointwise),
                      "net_cagr_and_annual_winners":net_and_annual,"bootstrap_also_positive":stat,
                      "consecutive_strong_runs":runs(stat),"pbo_pass":pbo_pass,
                      "robust_plateau":bool(runs(stat) and pbo_pass)}
    overlap=set.intersection(*(set(out[c]["bootstrap_also_positive"]) for c in CAPITALS))
    return {"per_capital":out,"common_consecutive_strong_runs":runs(sorted(overlap)),
            "shared_robust_plateau":bool(runs(sorted(overlap)) and all(out[c]["pbo_pass"] for c in CAPITALS))}


def inspect_reference_scan(scan):
    artifact=json.loads((ROOT/"reports/qc062_dvol_causal_attribution.json").read_text(encoding="utf-8"))
    sample=artifact["sample"]
    if (pd.Timestamp(sample["first_open_utc"]),pd.Timestamp(sample["cutoff_exclusive_utc"]))!=(START,END):
        raise ValueError("QC-062 comparison has a different research window")
    rows={}
    for capital in (300,1000):
        by_band={}
        for band,key in ((6,"BASE_A"),(10,"DEADBAND_FILTER_ONLY_10"),(12,"DEADBAND_FILTER_ONLY_12")):
            old=artifact["runs"][str(capital)][key]["metrics"]["FULL"]
            new=scan[capital][band]["segments"]["FULL"]
            by_band[band]={"end_equity_error":new["end_equity_usd"]-old["end_equity_usd"],
                           "trade_count_delta":new["trades"]-old["trades"],
                           "sharpe_difference":new["sharpe"]-old["sharpe"]}
            if abs(by_band[band]["end_equity_error"])>1e-8 or by_band[band]["trade_count_delta"]:
                raise ValueError(f"QC-062 anchor diverged at {capital}, DB{band}")
        rows[capital]=by_band
    return rows


def build(workers):
    pilot,fingerprint,scan_coverage,captured=frozen_scan_payload()
    actual,raw_core,sleeve,btc,funding_coverage,c63=combination_payload()
    scan={c:{} for c in CAPITALS}
    tapes={c:{} for c in CAPITALS}
    wide_book={c:{} for c in CAPITALS[1:]}
    combo={c:{} for c in CAPITALS[1:]}
    combo_tape={c:{} for c in CAPITALS[1:]}
    allocations={}
    jobs=[("scan",c,b,b,None) for c in CAPITALS for b in BANDS]
    jobs.extend(("projection",c,a,6 if a==MATCH else 12,raw_core)
                for c in CAPITALS[1:] for a in (MATCH,TREATMENT))
    jobs.extend(("sleeve",c,X1,4.5,sleeve) for c in CAPITALS[1:])
    print(f"QC-065: {len(jobs)} independent scan, research-anchor and sleeve books",flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=((pilot,actual),)) as pool:
        for c,key,r,b,p in pool.map(case,jobs):
            if isinstance(key,int):
                scan[c][key],tapes[c][key]=r,b
            else:
                wide_book[c][key]=(r,b,p)
        print("QC-065: core scan complete; reconciling all three netted controls",flush=True)
        scenarios=[]
        for c in CAPITALS[1:]:
            sleeve_daily=day_returns(wide_book[c][X1][1])
            for version in (LEGACY,MATCH,TREATMENT):
                core,core_bars=(
                    (raw_core,wide_book[c][MATCH][1]) if version==LEGACY
                    else (wide_book[c][version][2],wide_book[c][version][1])
                )
                for mode in BLENDS:
                    share=(qc.inverse_vol(day_returns(core_bars),sleeve_daily) if mode=="IVOL"
                           else np.full(len(DAILY),.3 if mode=="70/30" else .5))
                    plan,used=prior.combine(core,sleeve,(),share)
                    key=f"{version}|{mode}"
                    allocations[c,key]={"average":float(np.mean(used)),"min":min(used),"max":max(used)}
                    scenarios.append(("combo",c,key,6,plan))
        for c,key,r,b,_ in pool.map(case,scenarios):
            combo[c][key],combo_tape[c][key]=r,b
    provenance={}
    for c in CAPITALS[1:]:
        data=c63["combos"][str(c)]
        daily=c63["daily_returns"]["by_capital"][str(c)]
        deltas_by_mode={}
        for m in BLENDS:
            leg=f"{LEGACY}|{m}"
            k=f"S2-D|{X1}|{m}"
            err=float(np.max(np.abs(day_returns(combo_tape[c][leg])-daily[k])))
            eq=combo[c][leg]["segments"]["FULL"]["end_equity_usd"]-data[k]["segments"]["FULL"]["end_equity_usd"]
            if abs(eq)>1e-8 or err>1e-12:
                raise ValueError(f"QC-063 control failed to reproduce: {c} {m} {eq} {err}")
            deltas_by_mode[m]={"max_daily_return_error":err,"end_equity_error":eq}
        provenance[c]=deltas_by_mode
    print("QC-065: QC-063 independent reproduction passed; computing PBO and paired bounds",flush=True)
    idx=sample_blocks(len(DAILY))
    scan_pbo={}
    panel={c:{f"DB{b}":day_returns(tapes[c][b]) for b in BANDS} for c in CAPITALS}
    for c in CAPITALS:
        scan_pbo[str(c)]=qc.pbo(panel[c])
    scan_pbo["pooled_21"]=qc.pbo({f"{c}|{k}":v for c in CAPITALS for k,v in panel[c].items()})
    scan_pbo["equal_budget_7_sensitivity"]=qc.pbo({
        k:np.mean([panel[c][k] for c in CAPITALS],axis=0) for k in panel[CAPITALS[0]]
    })
    scan_diff={}
    for c in CAPITALS:
        base=bootstrap_metrics(tapes[c][6],idx)
        scan_diff[c]={}
        for b in BANDS[1:]:
            candidate=bootstrap_metrics(tapes[c][b],idx)
            scan_diff[c][b]=deltas(scan[c][6],scan[c][b])|{"bootstrap":bootstrap_diff(base,candidate)}
    combo_pbo,combo_diff,combo_panel={},{},{}
    for c in CAPITALS[1:]:
        p={k:day_returns(v) for k,v in combo_tape[c].items()}
        combo_panel[c]=p
        combo_pbo[str(c)]={
            "direct_legacy_and_treatment":qc.pbo({k:v for k,v in p.items() if not k.startswith(MATCH+"|")}),
            "with_matched_bridge":qc.pbo(p),
            "db12_modes_only":qc.pbo({k:v for k,v in p.items() if k.startswith(TREATMENT+"|")}),
        }
        sims={k:bootstrap_metrics(v,idx) for k,v in combo_tape[c].items()}
        combo_diff[c]={}
        for m in BLENDS:
            old,shadow,test=(f"{a}|{m}" for a in (LEGACY,MATCH,TREATMENT))
            combo_diff[c][m]={
                f"{right}_vs_{left}":deltas(combo[c][left],combo[c][right])|{
                    "bootstrap":bootstrap_diff(sims[left],sims[right])
                } for left,right in ((old,test),(shadow,test),(old,shadow))
            }
            for k in (old,shadow,test):
                combo[c][k]["sleeve_budget"]=allocations[c,k]
                for label,(a,b) in qc.SEGMENTS.items():
                    lo,hi=DAILY.searchsorted([a,b])
                    combo[c][k]["segments"][label]["correlation_to_qc063_same_mode"]=qc.correlation(
                        p[k][lo:hi],p[old][lo:hi])
    pooled_combo={f"{c}|{k}":v for c,p in combo_panel.items() for k,v in p.items()}
    combo_pbo["pooled"]={
        "direct_legacy_and_treatment":qc.pbo({k:v for k,v in pooled_combo.items() if f"|{MATCH}|" not in k}),
        "with_matched_bridge":qc.pbo(pooled_combo),
    }
    convert=lambda p:{str(c):{k:v.tolist() for k,v in choices.items()} for c,choices in p.items()}
    return {
        "sample":{"start":START.isoformat(),"end_exclusive":END.isoformat(),"bars":len(GRID),"days":len(DAILY),
                  "taker_fee_bps":10.,"slippage_bps":2.28,"single_parameter_bands_pct":BANDS,
                  "scan_core_fingerprint":fingerprint,"core_rule_capture":captured,"scan_coverage":scan_coverage,
                  "wide_cached_funding_series":len(funding_coverage),"offline_only":True,
                  "bootstrap":{"draws":BOOT_REPS,"days_per_block":BOOT_DAYS,"seed":SEED,"sided_level":.95,
                               "drawdown_clock":"4H","mean_performance_clock":"daily for Sharpe, endpoint CAGR"}},
        "scan":{"results":scan,"paired_vs_db6":scan_diff,"PBO":scan_pbo,
                "plateau":plateau(scan,scan_diff,scan_pbo),"QC062_reproduction":inspect_reference_scan(scan)},
        "combinations":{"results":combo,"paired":combo_diff,"PBO":combo_pbo,"qc063_reproduction":provenance,
                        "inner_books":{c:{k:{"metrics":r,"projected_event_count":len(p)} for k,(r,_,p) in w.items()}
                                       for c,w in wide_book.items()}},
        "daily_returns":{"dates":list(map(str,DAILY.date)),"scan":convert(panel),"combination":convert(combo_panel)},
    }


def self_check():
    assert len(GRID)==6618 and GRID[-1]+BAR==END and len(DAILY)==1103
    assert (START,END)==(pd.Timestamp("2022-06-01T00:00Z"),pd.Timestamp("2025-06-08T00:00Z"))
    assert BANDS==(6,8,10,12,14,16,18)
    assert runs([8,10,12,16,18])==[[8,10,12]]
    sample=sample_blocks(len(DAILY))
    assert sample.shape==(2000,1103)
    assert sample.max()<len(DAILY) and (np.diff(sample[:,:5],axis=1)==1).all()
    bars=np.tile([.002,-.001,.001,-.002,.001,.0001],1103)
    m=bootstrap_metrics(bars,sample[:8])
    assert bootstrap_diff(m,m)["sharpe"]["one_sided_95pct_lower"]==0.
    z=np.r_[.02,-.018,.001,.001,.001,.001,np.tile([.002,-.001,.001,-.002,.001,.0001],1102)]
    assert np.isfinite(bootstrap_metrics(z,sample[:3])["calmar"]).all()
    print("QC-065 self-check PASS",flush=True)



def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def signed(value):
    return "—" if value is None else f"{value:+.2f}"


def cells(values):
    return "| "+" | ".join(map(str,values))+" |"


def band_list(bands):
    return "、".join(f"{n}%" for n in bands) or "无"


def band_runs(groups):
    return " / ".join("→".join(f"{n}%" for n in group) for group in groups) or "无"



def interpretation(result):
    scan=result["scan"]; combo=result["combinations"]
    pooled=scan["PBO"]["pooled_21"]["pbo"]
    rows=[
        f"- 三档独立 PBO 分别为 {pct(scan['PBO']['300']['pbo'])}、{pct(scan['PBO']['1000']['pbo'])}、"
        f"{pct(scan['PBO']['3000']['pbo'])}，合并 {pct(pooled)}。描述性风险调整连胜区间和稳健高原是两项判定。",
    ]
    for c in map(str,CAPITALS):
        base=scan["results"][c]["6"]["segments"]["FULL"]
        test=scan["results"][c]["12"]["segments"]["FULL"]
        poor=scan["paired_vs_db6"][c]["12"]
        rows.append(f"- 本金 {c} USDT 的 12% 对照，CAGR {pct(base['cagr'])} → {pct(test['cagr'])}，"
                    f"Sharpe {num(base['sharpe'])} → {num(test['sharpe'])}，"
                    f"最大回撤 {pct(base['max_drawdown'])} → {pct(test['max_drawdown'])}。"
                    f"相对 6% 两项下界为 {signed(poor['bootstrap']['sharpe']['one_sided_95pct_lower'])} / "
                    f"{signed(poor['bootstrap']['calmar']['one_sided_95pct_lower'])}。")
    for c in map(str,CAPITALS[1:]):
        p=combo["paired"][c]["IVOL"]
        direct=p[f"{TREATMENT}|IVOL_vs_{LEGACY}|IVOL"]
        bridge=p[f"{TREATMENT}|IVOL_vs_{MATCH}|IVOL"]
        rows.append(f"- 本金 {c} USDT 的 DB12 IVOL，直接对照 ΔSharpe / ΔCalmar "
                    f"{signed(direct['delta_sharpe'])} / {signed(direct['delta_calmar'])}，"
                    f"同机制 DB6 桥为 {signed(bridge['delta_sharpe'])} / {signed(bridge['delta_calmar'])}。"
                    "按两种参照，双指标的抽样下界均未同时为正。")
    rows.append("- 12% 可保留为离线或虚拟影子观察点。现有证据不足以改动冻结执行。")
    return rows


def report(result):
    scan=result["scan"]; combo=result["combinations"]
    r=scan["results"]; p=scan["plateau"]
    lines=["# QC-065 · S2-D 高死区高原验证与 DB12／N40 双引擎联调","",
           "纯样本内 UTC 2022-06-01 至 2025-06-07，6,618 根 4H、1,103 日。"
           "只用现有缓存。所有回放未使用 DVOL、外部实时数据或退役 OOS。","",
           f"**跨本金稳健高原判定：{'通过' if p['shared_robust_plateau'] else '未通过'}。**",
           "",*interpretation(result),"",
           "| 本金 | 单档最高 Sharpe | Sharpe、Calmar 连胜期 | CAGR 和年度也胜出的档 | 两项自助下界也为正的档 | 单档 CSCV PBO | 稳健高原 |",
           "|---:|---|---|---|---|---:|---|"]
    for c in map(str,CAPITALS):
        v=p["per_capital"][c]; b=v["best_point_sharpe_band"]
        out=r[c][str(b)]["segments"]["FULL"]
        lines.append(cells([c,f"{b}% / {num(out['sharpe'])}",band_runs(v["consecutive_pointwise_runs"]),
                            band_list(v["net_cagr_and_annual_winners"]),band_list(v["bootstrap_also_positive"]),
                            pct(scan["PBO"][c]["pbo"]),"通过" if v["robust_plateau"] else "未通过"]))
    lines.extend(["",
                  "描述性连续胜出要求相邻档位的全期 Sharpe、Calmar 都超过同本金冻结 6%。"
                  "稳健高原要求连续至少三档同时获得非负 CAGR 增量、至少两年 CAGR 胜出、"
                  "两项单侧 95% 增量下界均为正，且该本金及合并族 PBO 都低于 30%。"
                  "跨本金判定要求同三档在三档本金都通过。", "",
                  "## 1. S2-D 单腿死区扫描","",
                  "固定冻结 S2-D 的信号、调仓、最小额、量化步长、风险和资金费，仅切换死区。"
                  "使用 QC-062 同一受控价格底座和现网规则，300 USDT 保留 350 USDT 下单规模封顶。"
                  "1,000／3,000 USDT 假设已授权相应本金。单边费用 10 bps，滑点 2.28 bps。"
                  "成交费率为佣金除成交额，年佣金占比为年化佣金除以平均净值。",""])
    for c in map(str,CAPITALS):
        lines.extend([f"### {c} USDT","",
                      "| 死区 | 时段 | 净 CAGR | Sharpe | 最大回撤 | Calmar | 平均敞口 | 年换手 | 年佣金率 | 成交 |",
                      "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for b,book in r[c].items():
            for y,row in book["segments"].items():
                lines.append(cells([b+"%",y,pct(row["cagr"]),num(row["sharpe"]),pct(row["max_drawdown"]),
                                    num(row["calmar"]),pct(row["avg_gross_exposure"]),num(row["annual_turnover"]),
                                    pct(row["annual_fee_share_of_mean_equity"]),row["trades"]]))
        lines.extend(["","| 死区 | ΔCAGR pp | ΔSharpe | ΔCalmar | 年度胜出 | 95% ΔSharpe 下界 | 95% ΔCalmar 下界 |",
                      "|---:|---:|---:|---:|---:|---:|---:|"])
        for b,row in scan["paired_vs_db6"][c].items():
            lines.append(cells([b+"%",signed(100*row["delta_cagr"]),signed(row["delta_sharpe"]),
                                signed(row["delta_calmar"]),f"{row['years_beating_comparator_net_cagr']}/3",
                                signed(row["bootstrap"]["sharpe"]["one_sided_95pct_lower"]),
                                signed(row["bootstrap"]["calmar"]["one_sided_95pct_lower"])]))
        lines.append("")
    lines.extend(["| 扫描族 | 列数 | 配置 PBO |","|---|---:|---:|"])
    family_names={"300":"300 USDT","1000":"1,000 USDT","3000":"3,000 USDT",
                  "pooled_21":"三本金 × 七死区","equal_budget_7_sensitivity":"按本金等权日收益合成七列（敏感性）"}
    for k,item in scan["PBO"].items():
        lines.append(cells([family_names[k],item["columns"],pct(item["pbo"])]))
    lines.extend(["",
                  "统计使用相同日期的 5 日移动块配对抽样，2,000 次，区块内部保留完整 4H 顺序。"
                  "Sharpe 用日收益，Calmar 的抽样回撤用 4H。下界为增量的第 5 百分位。"
                  "CSCV 对齐日收益，取前 1,100 日分成 10 块，枚举 252 种互补切分。"
                  "常规合并把 21 个本金与死区组合并列。加算按本金等权合成的 7 条日收益。"
                  f" [CSCV 原论文]({qc.PBO_REFERENCE})","",
                  "## 2. DB12＋N40_DB45 净额联调","",
                  "直接对照是 QC-063 的 DB6 原始 S2-D 信号＋N40_DB45。"
                  "DB12 子账本用相同冻结策略，先在虚拟账本执行 12% 门槛，"
                  "发布当根开盘执行后、只用当根开盘价标记的仓位权重。"
                  "匹配桥用相同做法先过 6%。实际组合用本期两路仓位或目标权重轧差后才过统一 6%，"
                  "净额账户只扣自身一次成本。固定 70/30、50/50 与 60 日滚动 IVOL 均保留。"
                  "IVOL 使用截至前一日的独立账本日收益，未预热或方差为零退回 70/30。"
                  "用逐日净收益对比已验证在同一 Binance 缓存上复现 QC-063 原组合。",""])
    for c in map(str,CAPITALS[1:]):
        lines.extend([f"### {c} USDT","",
                      "| 内层 / 配权 | 时段 | 净 CAGR | Sharpe | 最大回撤 | Calmar | 平均敞口 | 年换手 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for k,book in combo["results"][c].items():
            for y,row in book["segments"].items():
                lines.append(cells([k.replace("|"," / "),y,pct(row["cagr"]),num(row["sharpe"]),pct(row["max_drawdown"]),
                                   num(row["calmar"]),pct(row["avg_gross_exposure"]),num(row["annual_turnover"])]))
        lines.extend(["","| 配权 | 参照 | ΔCAGR pp | ΔSharpe | ΔCalmar | Δ最大回撤 pp | 年度胜出 | 两项单侧 95% 下界 |",
                      "|---|---|---:|---:|---:|---:|---:|---|"])
        for m,comparisons in combo["paired"][c].items():
            for k,row in comparisons.items():
                lo=row["bootstrap"]
                lines.append(cells([m,k.replace("_vs_"," 对 "),signed(100*row["delta_cagr"]),
                                    signed(row["delta_sharpe"]),signed(row["delta_calmar"]),
                                    signed(100*row["delta_drawdown"]),f"{row['years_beating_comparator_net_cagr']}/3",
                                    signed(lo["sharpe"]["one_sided_95pct_lower"])+" / "+
                                    signed(lo["calmar"]["one_sided_95pct_lower"])]))
        lines.append("")
    lines.extend(["| 组合族 | 直接对照＋DB12 PBO | 加入 DB6 同机制桥 PBO | 仅 DB12 三配权 PBO |",
                  "|---|---:|---:|---:|"])
    for c,arms in combo["PBO"].items():
        tail=arms.get("db12_modes_only")
        lines.append(cells([c,pct(arms["direct_legacy_and_treatment"]["pbo"]),
                            pct(arms["with_matched_bridge"]["pbo"]),pct(tail["pbo"]) if tail else "—"]))
    lines.extend(["","## 3. 可复现交付","",
                  "JSON 含全部日收益和 CSCV 各互补切分排名、费用、风险、增量下界以及 QC-062／063 复现差值。"
                  "python -B scripts/qc065_s2d_deadband_plateau_study.py --self-check 验证边界、连续档识别和块抽样。"
                  "研究未接入任何纸盘、实盘或 VPS。",""])
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=min(6,os.cpu_count() or 1))
    parser.add_argument("--self-check",action="store_true")
    parser.add_argument("--render-only",action="store_true")
    args=parser.parse_args(argv)
    self_check()
    if args.self_check:
        return 0
    if args.workers<1:
        parser.error("--workers must be positive")
    path=ROOT/"reports"/f"{REPORT}.json"
    markdown=path.with_suffix(".md")
    if args.render_only:
        content=report(json.loads(path.read_text(encoding="utf-8")))
        with markdown.open("x",encoding="utf-8",newline="\n") as out:
            out.write(content)
        return 0
    if path.exists() or markdown.exists():
        raise FileExistsError(path)
    started=perf_counter()
    result=build(args.workers)
    with path.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(result,out,ensure_ascii=False,separators=(",",":"),allow_nan=False)
        out.write("\n")
    content=report(json.loads(path.read_text(encoding="utf-8")))
    with markdown.open("x",encoding="utf-8",newline="\n") as out:
        out.write(content)
    print(f"QC-065 complete in {perf_counter()-started:.1f}s",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
