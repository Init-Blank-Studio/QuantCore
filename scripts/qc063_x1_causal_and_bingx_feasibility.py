#!/usr/bin/env python3
"""QC-063. Offline research and a separate, current GET-only public audit."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
import numpy as np
import pandas as pd

import qc057_live_utilization_and_maker_study as physical
import qc059_orthogonal_sleeve_sprint as qc
import qc060_dvol_forward_vol_study as dvol
import qc061_wide_universe_x1_study as wide

ROOT=Path(__file__).resolve().parents[1]
START,END,GRID,DAILY,BAR=wide.START,wide.END,wide.GRID,wide.DAILY,wide.BAR
CAPITALS=(1000,3000)
REPORT="qc063_x1_causal_and_bingx_feasibility"
BASE40="N40_ORIG_DB6"
BASE12="N12_ORIG_DB6"
MATCH="N12_MATCH_EXP"
DEPLOY=("N40_DB15","N40_DB3","N40_DB45",BASE40,"N40_ALL_DB3","N40_TOPK_4","N40_TOPK_6")
DBC={BASE40:.06,BASE12:.06,"N40_DB15":.015,"N40_DB3":.03,"N40_DB45":.045,
     "N40_ALL_DB3":.03,"N40_ALL_DB0":0.,"N40_TOPK_4":.06,"N40_TOPK_6":.06,MATCH:.06}
MODES=("70/30","50/50","IVOL")
CORE_MODES=("S2-D","D1a")
MATCH_SCALES=(.4,.5,.6,.7,.8,.9,1.)
DOC="https://github.com/BingX-API/api-ai-skills/blob/main/skills/swap-market/api-reference.md"
HIST=ROOT/"reports/qc061_wide_universe_x1_study.json"
BTC="BTCUSDT"
BINGX="https://open-api.bingx.com"
BINANCE="https://fapi.binance.com"
# Binance bundled-token variants. Check identical ticker first, and compare the underlying
# only for these explicit mappings when BingX lists a differently denominated contract.
ALIASES={"1000PEPE":"PEPE","1000BONK":"BONK","1000SHIB":"SHIB","1000FLOKI":"FLOKI",
         "1000LUNC":"LUNC","1000XEC":"XEC","1000SATS":"SATS","1000BTTC":"BTTC",
         "1000CAT":"CAT","1000CHEEMS":"CHEEMS",
         "TRUMP":"TRUMPSOL","FIGHT":"FIGHTID","NEIRO":"NEIROCTO"}


def bounded_document(path, start, end):
    obj=json.loads(path.read_text(encoding="utf-8"))
    if (pd.Timestamp(obj["method"]["start"]),pd.Timestamp(obj["method"]["end_exclusive"]))!=(start,end):
        raise ValueError("QC-061 evidence has different bounds")
    return obj


def get_histories(prior):
    core,spec,fp=wide.settings()
    if fp!=prior["method"]["frozen_fingerprint"]:
        raise ValueError("Frozen S2-D fingerprint mismatch")
    raw_members={int(k):v["members_at_rebalance"] for k,v in prior["universe"].items() if k in ("12","40")}
    pools={}
    assets={wide.id_for(s) for s in core}
    for size, sample in raw_members.items():
        pools[size]={}
        for ts,members in sample.items():
            stamp=pd.Timestamp(ts)
            if not START<stamp<END or len(set(members))!=len(members) or len(members) not in (0,size):
                raise ValueError("Unexpected archived QC-061 pool event")
            i=GRID.get_loc(stamp)
            if i%18!=1:
                raise ValueError("QC-061 pool cadence drift")
            pools[size][i]=tuple(members)
            assets.update(members)
    # QC-061 cache is read-only. Work from exactly the prior point-in-time pool members.
    data={s:wide.read_cache(wide.CACHE/"four"/f"{s}.parquet",wide.COLUMNS) for s in sorted(assets)}
    if any(v is None or v.empty for v in data.values()):
        raise FileNotFoundError("Required bounded QC-061 4H market data is unavailable")
    return core,spec,fp,pools,data


def create_sleeves(prices,pools):
    closes=pd.DataFrame({s:wide.valid_history(frame).set_index("timestamp")["close"]
                         for s,frame in prices.items()}).reindex(GRID)
    df=np.log(closes)
    ret=df.diff()
    vol=ret.rolling(120).std()
    btc=ret[BTC]
    beta=ret.rolling(360).cov(btc).div(btc.rolling(360).var(),axis=0)
    resid_vol=np.sqrt((ret.rolling(120).var()
                        +beta.pow(2).mul(btc.rolling(120).var(),axis=0)
                        -2*beta*ret.rolling(120).cov(btc)).clip(lower=0))
    score=(df.diff(84)-beta.mul(df[BTC].diff(84),axis=0))/(resid_vol*math.sqrt(84))
    family={}
    diagnostics={}
    for label,width,legs in ((BASE40,40,8),("N40_ALL_DB3",40,20),("N40_TOPK_4",40,4),
                             ("N40_TOPK_6",40,6),(BASE12,12,3)):
        plan={}
        active=0
        target_net,target_beta,large,basket=0.,0.,[],[]
        for i,names in pools[width].items():
            v=vol.iloc[i-1].reindex(names)
            scores=score.iloc[i-1].reindex(names)
            b=beta.iloc[i-1].reindex(names)
            if label=="N40_ALL_DB3":
                eligible=int((np.isfinite(scores)&np.isfinite(v)&(v>1e-12)).sum())
                # A 30-day-listed constituent may not yet have 60 days for beta. Keep the
                # eligible side pairs instead of dropping the entire broad basket.
                size=min(legs,eligible//2)
            else:
                size=legs
            left,right=qc.rank_arms(scores,v,size) if size>=2 else ([],[])
            row=qc.pair_weights(left,right,v,betas=b)
            ordered={wide.norm(s):w for s,w in row.items() if abs(w)>1e-12}
            plan[i]=ordered
            if row:
                active+=1
                basket.append(len(ordered))
                target_net=max(target_net,abs(math.fsum(row.values())))
                target_beta=max(target_beta,abs(math.fsum(w*b[s] for s,w in row.items())))
                large.append(sum(abs(w)>=DBC[label] for w in row.values()))
        diagnostics[label]={"active_targets":active,"total_targets":len(plan),"max_abs_net_target":target_net,
                            "max_abs_btc_beta_target":target_beta, "mean_nonzero_target_legs_when_active":float(np.mean(basket)) if basket else None,
                            "mean_target_legs_at_or_above_original_gate":float(np.mean(large)) if large else None}
        family[label]=plan
    for new,source in (("N40_DB15",BASE40),("N40_DB3",BASE40),("N40_DB45",BASE40),
                       ("N40_ALL_DB0","N40_ALL_DB3")):
        family[new]=family[source]
        diagnostics[new]=dict(diagnostics[source])
        targets=[sum(abs(w)>=DBC[new] for w in row.values()) for row in family[new].values() if row]
        diagnostics[new]["mean_target_legs_at_or_above_original_gate"]=float(np.mean(targets)) if targets else None
    btc_return=closes[BTC].resample("D").last().pct_change(fill_method=None).to_numpy()
    return family,diagnostics,btc_return


def core_signals(spec,core,prices):
    # Reuse the frozen QC-060 forecast composition, on the same research prices as the X1 book.
    observed,provenance=dvol.load_dvol(dvol.CACHE)
    d,stamps,*_=dvol.features(observed,{s:wide.valid_history(prices[wide.id_for(s)]) for s in core})
    shadow=dvol.OverlaySchedule(deepcopy(spec["strategy"]),d,{})
    datasets={s:wide.valid_history(prices[wide.id_for(s)]) for s in core}
    physical.compute_signals(shadow,datasets,6)
    plans={k:{GRID.get_loc(t)+1:row for t,row in shadow.schedules[v].items() if t+BAR<END}
           for k,v in (("S2-D","A"),("D1a","D1a"))}
    if not (stamps.dropna()<stamps.dropna().index).all():
        raise ValueError("D1a observed a DVOL close at or after execution")
    return plans,provenance


def get_market(prior,prices,core,plans):
    names=set(core)|{s for plan in plans.values() for row in plan.values() for s in row}
    manifest=prior["data_audit"]["lot_rules"]
    metadata=json.loads((wide.CACHE/"market_rules.json").read_text(encoding="utf-8"))
    lots={}
    source={}
    for s in sorted(names):
        symbol=wide.id_for(s)
        if s in manifest:
            item=manifest[s]
            source[s]=item["source"]
        elif symbol in metadata:
            item=metadata[symbol]
            source[s]="QC-061 archived BingX metadata"
        else:
            first=float(wide.valid_history(prices[symbol]).open.iloc[0])
            step=str(Decimal(1).scaleb(math.floor(math.log10(.10/first))))
            item={"step_size":step,"min_amt":step,"min_cost_usd":"0"}
            source[s]="historical precision proxy"
        lots[s]=physical.Lot.from_metadata(item)
    streams={}
    for name in sorted(names):
        s=wide.id_for(name)
        pieces=[wide.read_cache(wide.CACHE/k/f"{s}.parquet",wide.FUNDING) for k in ("funding","funding_tail")]
        pieces=[v for v in pieces if v is not None and not v.empty]
        if pieces:
            streams[s]=wide.validate(pd.concat(pieces,ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp"),
                                     wide.FUNDING)
    market,coverage=wide.market_arrays(prices,streams,lots)
    return market,lots,source,coverage


def replay(spec,plan,market,lots,capital,db,path):
    configured={**spec,"risk":spec["risk"].model_copy(update={"rebalance_deadband_weight":db})}
    account=qc.account_metrics
    captured=[]
    concentration={}
    # QC-061 owns the executable gap, cash, risk and funding path. Capture marks at the
    # accounting callback in this single-threaded worker; restore it even after failure.
    def measure(ledger,rates,starting):
        captured.extend(s.gross_exposure for s in ledger.snapshots[5::6])
        for year,(a,b) in qc.SEGMENTS.items():
            lo,hi=GRID.searchsorted([a,b])
            positions=[list(s.weights.values()) for s in ledger.snapshots[lo:hi]]
            material=[sum(abs(w)>=.01 for w in row) for row in positions]
            effective=[(math.fsum(map(abs,row))**2/math.fsum(w*w for w in row)) if row else 0. for row in positions]
            concentration[year]={"avg_legs_at_or_above_1pct_equity":float(np.mean(material)),
                                 "avg_effective_legs":float(np.mean(effective))}
        return account(ledger,rates,starting)
    qc.account_metrics=measure
    try:
        record,returns=wide.replay(configured,plan,market,lots,capital,path)
    finally:
        qc.account_metrics=account
    if len(captured)!=len(DAILY):
        raise ValueError("Gross exposure panel alignment mismatch")
    for year,row in concentration.items():
        record["segments"][year].update(row)
    return record,returns,np.asarray(captured)


def scaled(plan,scale):
    return {i:{s:w*scale for s,w in row.items()} for i,row in plan.items()}


def match_by_observed_exposure(plan,target_gross,grid_gross):
    target=pd.Series(target_gross).rolling(60,min_periods=30).mean().shift(1).to_numpy()
    grid=np.column_stack([pd.Series(grid_gross[s]).rolling(60,min_periods=30).mean().shift(1) for s in MATCH_SCALES])
    selected,scale={},.7
    trace=[]
    for i,row in sorted(plan.items()):
        day=i//6
        if GRID[i].day==1 or (not trace or GRID[i].month!=GRID[trace[-1][0]].month):
            if np.isfinite(target[day]) and np.isfinite(grid[day]).all():
                scale=MATCH_SCALES[int(np.argmin(np.abs(grid[day]-target[day])))]
        trace.append((i,scale))
        selected[i]={s:w*scale for s,w in row.items()}
    return selected,trace


def combine(core,sleeve,names,allocation):
    core_targets,extra={},{}
    out,assigned={},[]
    share=float(allocation[0])
    for i in sorted(core.keys()|sleeve.keys()):
        if i in core:
            core_targets=core[i]
            share=float(allocation[i//6])
            assigned.append(share)
        if i in sleeve:
            extra=sleeve[i]
        row={s:(1.-share)*core_targets.get(s,0.)+share*extra.get(s,0.) for s in core_targets.keys()|extra.keys()}
        out[i]={s:w for s,w in row.items() if abs(w)>1e-12}
    return out,assigned


_MEMORY=None


def setup(bundle):
    global _MEMORY
    _MEMORY=bundle


def case(trial):
    spec,market,lots=_MEMORY
    capital,key,db,plan,*sensitivity=trial
    original=wide.MISSING_FUNDING
    if sensitivity:
        wide.MISSING_FUNDING=sensitivity[0]
    try:
        with TemporaryDirectory(prefix="qc063-book-") as work:
            return capital,key,replay(spec,plan,market,lots,capital,db,Path(work))
    finally:
        wide.MISSING_FUNDING=original


def intact(summary,returns,benchmarks,btc):
    qc.cross_stats(summary,returns,benchmarks,btc)
    return summary


def reference_pbo(panel):
    raw=qc.pbo(panel)
    seen=set()
    unique={}
    for k,v in panel.items():
        fingerprint=np.ascontiguousarray(v,dtype=np.float64).tobytes()
        if fingerprint not in seen:
            unique[k]=v
            seen.add(fingerprint)
    distinct=qc.pbo(unique) if len(unique)>1 else None
    return {"all_trials":raw,"deduplicated_exact_tapes":distinct,"distinct":len(unique)}


def cold_gate(plan,market,lots,capital,threshold):
    blocked=Counter()
    for i,row in plan.items():
        opens,_,_,mins,_=market[i]
        for s,w in row.items():
            if abs(w)<=1e-12:
                continue
            if s not in opens:
                blocked["no_open"]+=1
                continue
            px=opens[s]
            raw=abs(w)*capital
            minimum=mins[s]
            if abs(w)<threshold:
                feasible=raw>=minimum and lots[s].passes(lots[s].quantity(raw/px),px,minimum)
                blocked["deadband_only" if feasible else "deadband_and_physical"]+=1
            elif raw<minimum:
                blocked["minimum_before_rounding"]+=1
            elif not lots[s].passes(lots[s].quantity(raw/px),px,minimum):
                blocked["lot_rounding"]+=1
            else:
                blocked["passes"]+=1
    return dict(blocked)


def choose(standalone):
    ranking=[]
    for arm in DEPLOY:
        books=[standalone[c][arm]["segments"] for c in CAPITALS]
        scores=[b["FULL"]["sharpe"] for b in books]
        corrs=[b["FULL"]["correlation_to_s2d"] for b in books]
        ready=(all(s is not None and s>=.7 for s in scores)
               and all(r is not None and r<.25 for r in corrs)
               and all(sum(b[y]["net_return"]>0 for y in ("Y1","Y2","Y3"))>=2 for b in books))
        annual=[b[y]["sharpe"] for b in books for y in ("Y1","Y2","Y3")]
        score=float(np.median([s if s is not None else -99. for s in annual]))
        turnover=max(b["FULL"]["annual_turnover"] for b in books)
        ranking.append((arm,ready,score,turnover))
    ranking.sort(key=lambda t:(not t[1],-t[2],t[3],t[0]))
    return ranking[0][0],[dict(arm=k,eligible=f,median_six_annual_sharpes=s,worst_annual_turnover=x)
                          for k,f,s,x in ranking]


def audit_match(broker_rules,book,cap,legs,weight=1.,db=.06):
    target=.30/legs*weight
    if target+1e-12<db:
        return {"passes":0,"blocked_by_deadband":len(book),"blocked_by_minimum":0,"usable_quotes":len(book),
                "per_leg_target_usdt":cap*target,"all_audited_min_required_capital_usdt":None}
    passed,failed,required=[],[],[]
    for name,row in book.items():
        rules=broker_rules[name]
        step,qty,usd=rules
        px=Decimal(str(row["mid"]))
        min_policy=max(Decimal("7"),Decimal("1.10")*max(qty*px,usd))
        grid=(max(qty,min_policy/px)/step).to_integral_value(rounding=ROUND_CEILING)*step
        needed=grid*px
        if (grid*px)<min_policy or grid<qty:
            raise ValueError("Rounded minimum is below the gate")
        if Decimal(str(cap*target))>=needed:
            passed.append(name)
        else:
            failed.append(name)
        required.append(float(needed)/target)
    return {"passes":len(passed),"blocked_by_deadband":0,"blocked_by_minimum":len(failed),
            "usable_quotes":len(book),"fail_names":failed,"pass_names":passed,"per_leg_target_usdt":cap*target,
            "all_audited_min_required_capital_usdt":max(required,default=None)}


def public_json(client,host,path,params=None):
    if (host,path) not in {(BINGX,"/openApi/swap/v2/quote/contracts"),
                          (BINGX,"/openApi/swap/v2/quote/bookTicker"),
                          (BINGX,"/openApi/swap/v2/quote/ticker"),
                          (BINANCE,"/fapi/v1/exchangeInfo"),(BINANCE,"/fapi/v1/ticker/24hr")}:
        raise ValueError("Only allowlisted current public feeds are authorized")
    response=client.get(host+path,params=params)
    response.raise_for_status()
    x=response.json()
    if host==BINGX:
        if not isinstance(x,dict) or x.get("code")!=0:
            raise ValueError("BingX public feed failed")
        return x["data"]
    return x


def tradeable(r):
    return (r.get("currency")=="USDT" and r.get("status")==1
            and all(str(r.get(k)).lower()=="true" for k in ("apiStateOpen","apiStateClose"))
            and not r.get("offTime"))


def route(asset,contracts):
    exact=asset+"-USDT"
    if exact in contracts:
        return exact,"exact"
    base=ALIASES.get(asset)
    if base and base+"-USDT" in contracts:
        return base+"-USDT","mapped"
    return None,"unavailable"


def current_audit(is_names):
    edges={}
    issues={}
    with httpx.Client(timeout=8,trust_env=False,follow_redirects=False,
                      limits=httpx.Limits(max_connections=8)) as client:
        with ThreadPoolExecutor(max_workers=4) as executor:
            jobs={ 
                "bingx_contracts":executor.submit(public_json,client,BINGX,"/openApi/swap/v2/quote/contracts"),
                "bingx_ticker":executor.submit(public_json,client,BINGX,"/openApi/swap/v2/quote/ticker"),
                "binance_contracts":executor.submit(public_json,client,BINANCE,"/fapi/v1/exchangeInfo"),
                "binance_ticker":executor.submit(public_json,client,BINANCE,"/fapi/v1/ticker/24hr"),
            }
            for k,job in jobs.items():
                try:
                    edges[k]=job.result()
                except (httpx.HTTPError,ValueError,TypeError,KeyError) as exc:
                    issues[k]=type(exc).__name__
        raw=edges.get("bingx_contracts",[])
        contracts={r["symbol"]:r for r in raw if tradeable(r)}
        listing=edges.get("binance_contracts",{}).get("symbols",[])
        active={r["symbol"]:r["baseAsset"] for r in listing if r.get("quoteAsset")=="USDT"
                and r.get("contractType")=="PERPETUAL" and r.get("status")=="TRADING" and r.get("underlyingType")=="COIN"}
        tick=edges.get("binance_ticker",[])
        volumes={}
        for row in tick:
            symbol=row["symbol"]
            if symbol in active:
                qty=float(row["quoteVolume"])
                if math.isfinite(qty) and qty>0:
                    volumes[active[symbol]]=max(volumes.get(active[symbol],0.),qty)
        top=sorted(volumes,key=lambda s:(-volumes[s],s))[:40]
        scopes={"binance_current_24h":top,"binance_last_is_30d":is_names}
        lookup={asset:route(asset,contracts) for asset in set(top)|set(is_names)}
        names=sorted({symbol for symbol,_ in lookup.values() if symbol})
        book,rules,missing={}, {}, {}
        quote_batch={r["symbol"]:r for r in edges.get("bingx_ticker",[])}

        def quote(symbol):
            direct=True
            try:
                raw_quote=public_json(client,BINGX,"/openApi/swap/v2/quote/bookTicker",{"symbol":symbol})
                r=raw_quote["book_ticker"]
                bid,ask=float(r["bid_price"]),float(r["ask_price"])
                size_bid,size_ask=float(r["bid_qty"]),float(r["ask_qty"])
                t=int(r["time"])
            except (httpx.HTTPError,ValueError,TypeError,KeyError):
                direct=False
                r=quote_batch[symbol]
                bid,ask=float(r["bidPrice"]),float(r["askPrice"])
                size_bid,size_ask=float(r["bidQty"]),float(r["askQty"])
                t=int(r["closeTime"])
            now=datetime.now(timezone.utc).timestamp()
            if not (-30<=now-t/1000<=120 and 0<bid<=ask and min(size_bid,size_ask)>0
                    and all(map(math.isfinite,(bid,ask,size_bid,size_ask)))):
                raise ValueError("Invalid or stale public L1")
            mid=(bid+ask)/2
            rule=contracts[symbol]
            step=Decimal(str(rule["stepSize"])) if rule.get("stepSize") else Decimal(1).scaleb(-int(rule["quantityPrecision"]))
            qty,usd=Decimal(str(rule["tradeMinQuantity"])),Decimal(str(rule["tradeMinUSDT"]))
            if not all(v.is_finite() for v in (step,qty,usd)) or step<=0 or qty<=0 or usd<0:
                raise ValueError("Invalid lot rule")
            return {"mid":mid,"bid":bid,"ask":ask,"spread_bps":(ask-bid)/mid*1e4,"time_ms":t,
                    "bid_size_usdt":size_bid*bid,"ask_size_usdt":size_ask*ask,
                    "min_qty_times_mid_usdt":float(qty)*mid,"trade_min_usdt":float(usd),
                    "quantity_step":float(step),"quote_source":"bookTicker" if direct else "batch ticker"},(step,qty,usd)

        with ThreadPoolExecutor(max_workers=6) as pool:
            result={s:pool.submit(quote,s) for s in names}
            for s,job in result.items():
                try:
                    book[s],rules[s]=job.result()
                except (httpx.HTTPError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
                    missing[s]=type(exc).__name__
    scopes_out={}
    for label,assets in scopes.items():
        rows=[]
        for asset in assets:
            symbol,status=lookup[asset]
            row={"asset":asset,"bingx":symbol,"mapping":status,"quote":book.get(symbol)}
            if label=="binance_current_24h":
                row["binance_quote_volume_24h"]=volumes[asset]
            rows.append(row)
        topbook={r["bingx"]:r["quote"] for r in rows if r["quote"]}
        def distribution(field):
            return dict(zip(("median","p75","p90"),map(float,np.quantile(
                [r[field] for r in topbook.values()],[.5,.75,.9])))) if topbook else None
        scopes_out[label]={"reference_size":len(rows),"covered":sum(r["bingx"] is not None for r in rows),
                           "l1_count":len(topbook),"rows":rows,"unavailable":[r["asset"] for r in rows if not r["bingx"]],
                           "spread_bps":distribution("spread_bps"),
                           "min_qty_times_mid_usdt":distribution("min_qty_times_mid_usdt"),
                           "trials":{str(c):{f"top{k}":audit_match(rules,topbook,c,k) for k in (4,6)}
                                     for c in (300,1000,3000)}}
    return {"captured_utc":datetime.now(timezone.utc).isoformat(),"current_30d_status":"UNAVAILABLE_NO_PUBLIC_AGGREGATE",
            "bingx_all_contract_rows":len(raw),"bingx_api_tradeable_usdt":len(contracts),
            "reference_current_binance_usdt_perpetuals":len(volumes),
            "strict_public_only":True,"source":DOC,"issues":issues,"failed_l1":missing,"scopes":scopes_out}


def historically(workers):
    prior=bounded_document(HIST,START,END)
    core,spec,fp,pools,prices=get_histories(prior)
    plans,diag,btc=create_sleeves(prices,pools)
    anchors,dvol_provenance=core_signals(spec,core,prices)
    market,lots,rule_source,fund_coverage=get_market(prior,prices,core,plans)
    payload=(spec,market,lots)
    make_anchor=[(c,k,.06,p) for c in CAPITALS for k,p in anchors.items()]
    make_sleeves=[(c,k,DBC[k],p) for c in CAPITALS for k,p in plans.items()]
    make_scales=[(c,f"match_{s:g}",.06,scaled(plans[BASE12],s))
                 for c in CAPITALS for s in MATCH_SCALES if s!=1.]
    result={c:{} for c in CAPITALS}
    matches={}
    configs={}
    print(f"QC-063: {len(prices)} bounded price histories, {len(lots)} targeted tokens, "
          f"{len(fund_coverage)} cached funding series",flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(payload,)) as pool:
        sensitivities=[(c,key,DBC[key],plans[key],0.) for c in CAPITALS
                       for key in ("N40_DB15","N40_DB3","N40_TOPK_4","N40_ALL_DB0")]
        for c,key,row in pool.map(case,make_anchor+make_sleeves+make_scales):
            result[c][key]=row
        print("QC-063: frozen anchors, deadband/Top-K and exposure calibrators complete",flush=True)
        for c in CAPITALS:
            by={s:result[c][f"match_{s:g}"][2] if s<1. else result[c][BASE12][2] for s in MATCH_SCALES}
            plan,trace=match_by_observed_exposure(plans[BASE12],result[c][BASE40][2],by)
            matches[c]=trace
            configs[c]=plan
            for key in list(result[c]):
                if key.startswith("match_"):
                    del result[c][key]
        for c,key,row in pool.map(case,[(c,MATCH,.06,configs[c]) for c in CAPITALS]):
            result[c][key]=row

        standalone={}
        anchors_out={}
        for c in CAPITALS:
            baseline=result[c]["S2-D"][1]
            standalone[c]={key:intact(result[c][key][0],result[c][key][1],baseline,btc) for key in DBC}
            anchors_out[c]={key:intact(result[c][key][0],result[c][key][1],baseline,btc) for key in CORE_MODES}
        chosen,ranking=choose(standalone)
        print(f"QC-063: selected on stated IS rule: {chosen}; running all combination selection paths",flush=True)
        scenarios=[]
        # Both requested fixed blends use a shared frozen net-book deadband. Candidates with
        # identical scheduled targets reuse the same replay for those modes.
        canon={key:(BASE40 if key in ("N40_DB15","N40_DB3","N40_DB45") else key) for key in DEPLOY}
        order_names=sorted(lots)
        combo_alias={}
        allocation={}
        seen=set()
        for c in CAPITALS:
            for a in CORE_MODES:
                baseline=result[c][a][1]
                for sleeve in DEPLOY:
                    for m in MODES:
                        k=f"{a}|{sleeve}|{m}"
                        path_key=k if m=="IVOL" else f"{a}|{canon[sleeve]}|{m}"
                        combo_alias[c,k]=path_key
                        if (c,path_key) in seen:
                            continue
                        seen.add((c,path_key))
                        share=(qc.inverse_vol(baseline,result[c][sleeve][1]) if m=="IVOL"
                               else np.full(len(DAILY),.3 if m=="70/30" else .5))
                        merged,assigned=combine(anchors[a],plans[sleeve],order_names,share)
                        scenarios.append((c,path_key,.06,merged))
                        allocation[c,path_key]=float(np.mean(assigned))
        raw={(c,key):view for c,key,view in pool.map(case,scenarios)}
        stress={(c,k):row for c,k,row in pool.map(case,sensitivities)}
    print(f"QC-063: {len(raw)} distinct physical combination books complete",flush=True)

    groups,panel,boot_out,pbo_out={},{},{},{}
    rng=np.random.default_rng(63063)
    n=len(DAILY)
    offsets=rng.integers(0,n,size=(1200,math.ceil(n/20),1))
    draws=((offsets+np.arange(20))%n).reshape(1200,-1)[:,:n]
    for c in CAPITALS:
        b=result[c]["S2-D"][1]
        tape={key:result[c][key][1] for key in (*CORE_MODES,*DBC)}
        group={}
        boot={}
        boot_cache={}
        for (cap,key),canonical in combo_alias.items():
            if cap!=c:
                continue
            summary,pnl,_=raw[c,canonical]
            group[key]=intact(summary,pnl,b,btc)
            group[key]["average_sleeve_share"]=allocation[c,canonical]
            tape[key]=pnl
            if canonical not in boot_cache:
                boot_cache[canonical]=wide.pnl_bootstrap(b,pnl,draws)
            g={"bounds":boot_cache[canonical]}
            paired=summary["segments"]
            baseline=anchors_out[c]["S2-D"]["segments"]
            g.update({"years_beating_s2d":sum(paired[y]["net_return"]>baseline[y]["net_return"]
                                             for y in ("Y1","Y2","Y3")),
                      "delta_sharpe":paired["FULL"]["sharpe"]-baseline["FULL"]["sharpe"],
                      "delta_calmar":paired["FULL"]["calmar"]-baseline["FULL"]["calmar"],
                      "delta_drawdown":paired["FULL"]["max_drawdown"]-baseline["FULL"]["max_drawdown"]})
            boot[key]=g
        pbo_out[c]={
            "standalone_residual":reference_pbo({name:tape[name] for name in DBC}),
            "standalone_wide_deployable":reference_pbo({name:tape[name] for name in DEPLOY}),
            "combination_all_searched":reference_pbo({k:tape[k] for k in group}),
            "combination_selected_only_descriptive":reference_pbo({k:tape[k] for k in group if f"|{chosen}|" in k}),
        }
        groups[c],panel[c],boot_out[c]=group,{k:v.tolist() for k,v in tape.items()},boot
    final_pool=next(v for v in reversed(list(pools[40].values())) if v)
    last_stamp=GRID[next(i for i,v in reversed(list(pools[40].items())) if v)].isoformat()
    raw_gates={str(c):{k:cold_gate(p,market,lots,c,DBC[k]) for k,p in plans.items()} for c in CAPITALS}
    original_check={}
    for c in CAPITALS:
        expected=prior["results"][str(c)]["N40-residual-14D-72H"]["solo"]["segments"]["FULL"]
        observed=standalone[c][BASE40]["segments"]["FULL"]
        orig_baseline=prior["baseline"][str(c)]["segments"]["FULL"]["end_equity_usd"]
        ours_baseline=anchors_out[c]["S2-D"]["segments"]["FULL"]["end_equity_usd"]
        original_check[c]={"n40_equity_error":observed["end_equity_usd"]-expected["end_equity_usd"],
                           "n40_trade_delta":observed["trades"]-expected["trades"],
                           "s2d_equity_error":ours_baseline-orig_baseline}
        if abs(ours_baseline-orig_baseline)>1e-8 or abs(original_check[c]["n40_equity_error"])>1e-8:
            raise ValueError(f"QC-061 physical parity drift at {c}: {original_check[c]}")
    return {"research":{
        "start":START.isoformat(),"end_exclusive":END.isoformat(),"bars":len(GRID),"days":len(DAILY),
        "2x_taker_bps":10.,"2x_slippage_bps":2.28,"core_fingerprint":fp,"dvol_provenance":dvol_provenance,
        "parity_qc061":original_check,"funding_coverage":fund_coverage,
        "missing_funding_zero_cost_sensitivity":{str(c):{k:row[0]["segments"]["FULL"]
            for (cap,k),row in stress.items() if cap==c} for c in CAPITALS},"historical_lot_rule_sources":rule_source,
        "match_scalars":{c:[[GRID[i].isoformat(),s] for i,s in data] for c,data in matches.items()},
        "standalone":standalone,"anchors":anchors_out,"combos":groups,"results_vs_s2d":boot_out,
        "PBO":pbo_out,"signal_diagnostics":diag,"cold_gate_counts":raw_gates,
        "selected_sleeve":chosen,"selection_ranking":ranking,"distinct_combo_replays":len(raw),
        "daily_returns":{"dates":list(map(str,DAILY.date)),"by_capital":panel},
        "last_full_sample_pool_30d":{"execution_utc":last_stamp,"assets":[s.removesuffix("USDT") for s in final_pool]}}}

def self_check():
    assert len(GRID)==6618 and GRID[-1]+BAR==END and len(DAILY)==1103
    assert END==pd.Timestamp("2025-06-08T00:00:00Z")
    m={1:{"A":.2,"B":-.1},19:{"A":.15}}
    s={1:{"A":-.1,"C":.15},19:{"B":.1}}
    t,weights=combine(m,s,["A","B","C"],np.full(len(DAILY),.5))
    assert t[1]=={"A":.05,"B":-.05,"C":.075} and all(w==.5 for w in weights)
    fixed=match_by_observed_exposure({1:{"A":.1},601:{"A":.1}},
        np.full(1103,.24),{x:np.full(1103,x*.4) for x in MATCH_SCALES})[0]
    assert math.isclose(fixed[1]["A"],.07)
    lot={"X":(Decimal("1"),Decimal("1"),Decimal("2"))}
    assert audit_match(lot,{"X":{"mid":10}},300,4)["passes"]==1
    assert audit_match(lot,{"X":{"mid":20}},3000,6)["blocked_by_deadband"]==1
    assert audit_match(lot,{"X":{"mid":50}},300,4)["passes"]==0
    assert route("1000PEPE",{"PEPE-USDT":1})==("PEPE-USDT","mapped")
    print("QC-063 self-check PASS",flush=True)



def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def num(x,prec=2):
    return "—" if x is None else f"{x:.{prec}f}"


def opt(x):
    return "—" if x is None else f"{x:+.2f}"


def cells(values):
    return "| "+" | ".join(map(str,values))+" |"


def best_combo(r,c,s):
    return max(((k,v["segments"]["FULL"]) for k,v in r["combos"][c].items() if f"|{s}|" in k),
               key=lambda v:v[1]["sharpe"])



def synthesis(r):
    lines=[]
    for c in map(str,CAPITALS):
        b=r["standalone"][c]
        stat=lambda k:b[k]["segments"]["FULL"]
        base,mid,matched=(stat(k) for k in (BASE40,"N40_DB45",MATCH))
        all_zero=stat("N40_ALL_DB0")
        strongest=max((stat("N40_TOPK_4")["sharpe"],stat("N40_TOPK_6")["sharpe"]))
        lines.append(f"- 本金 {c} USDT。同信号从 6% 到 4.5% 时，腿数 "
                     f"{num(base['avg_legs'])} → {num(mid['avg_legs'])}，Sharpe "
                     f"{num(base['sharpe'])} → {num(mid['sharpe'])}。"
                     f"强制极端 Top-4／Top-6 中较高 Sharpe 为 {num(strongest)}。"
                     f"全分配解除死区后为 {num(all_zero['avg_legs'])} 腿、Sharpe {num(all_zero['sharpe'])}。"
                     f"12 币匹配版敞口 {pct(matched['avg_gross_exposure'])}、Sharpe {num(matched['sharpe'])}。")
    return lines


def fundraising_table(r):
    output=["","只有档案中缺失的 8H 结算从不利 2 bps 改为 0 bps，实测结算和其他条件保持同一口径。"
            "这是成本敏感性，不纳入策略选型。","",
            "| 本金 | 变体 | 主回放缺失／全部持仓结算 | 主 Sharpe | 缺档零成本 Sharpe |",
            "|---:|---|---:|---:|---:|"]
    for c,rows in r["missing_funding_zero_cost_sensitivity"].items():
        for k,trial in rows.items():
            strict=r["standalone"][c][k]
            n=strict["estimated_funding_settlements"]
            total=n+strict["observed_funding_settlements"]
            output.append(cells([c,k,f"{n:,} / {total:,}",num(strict["segments"]["FULL"]["sharpe"]),num(trial["sharpe"])]))
    return output


def live_summary(audit):
    trades=audit["scopes"]["binance_current_24h"]["trials"]
    threshold=trades["1000"]["top4"]["all_audited_min_required_capital_usdt"]
    cap=next((c for c in (300,1000,3000)
              if trades[str(c)]["top4"]["passes"]>=8 and
              trades[str(c)]["top4"]["blocked_by_minimum"]==0 and
              trades[str(c)]["top4"]["usable_quotes"]>=8),None)
    return cap,threshold


def report(d):
    r,audit=d["research"],d["public_market_audit"]
    chosen=r["selected_sleeve"]
    lines=["# QC-063 · 40 币中性解剖、D1a 联调与 BingX 落地","",
           f"回放限于 UTC 2022-06-01 至 2025-06-07，{r['bars']:,} 根 4H、{r['days']:,} 日。"
           "公共行情审计单独执行，只读当前合约元数据和快照。未读取退役旧 OOS。",""]
    for c in map(str,CAPITALS):
        k,v=best_combo(r,c,chosen)
        p=r["PBO"][c]["standalone_residual"]["all_trials"]["pbo"]
        lines.append(f"- 本金 {c} USDT。{k.replace('|',' / ')} 的 Sharpe 为 {num(v['sharpe'])}、"
                     f"Calmar {num(v['calmar'])}。纯残差独立族 PBO {pct(p)}。")
    lines.extend(["","## 1. 固定残差信号后，死区与 Top-K 各改变什么","",*synthesis(r),"",
                  "固定 14 天波动率标准化 BTC 残差、每 72 小时调仓、60% 毛目标敞口，"
                  "单边 10 bps 佣金、2.28 bps 滑点、真实 8H 资金费及物理数量门槛。"
                  "新触达腿缺失资金费按不利 2 bps 代理。死区扫描保持同一份 N40 八多八空目标。"
                  "Top-K 保持动态池和 6% 死区，只留极端两侧的 4 或 6 个，使用逆波动率分配并配平 BTC beta。"
                  "全分配尽量纳入已完成 60 天 beta 预热的币，按两侧人数配对。满 40 个时等权每腿只有 1.5%。"
                  "同时加做保留物理门槛的 ALL_DB0，以观察真正持有更多腿的效果。"
                  "N12 敞口匹配在每月首次调仓按此前 60 日实际敞口选最近的缩放系数，保留 6% 死区。",""])
    for c in map(str,CAPITALS):
        a,b=(r["standalone"][c][key]["segments"]["FULL"] for key in (BASE40,MATCH))
        lines.extend([f"### {c} USDT","",
                      f"12 币匹配版相对原版 40 币实际总敞口差 {opt(100*(b['avg_gross_exposure']-a['avg_gross_exposure']))} pp。","",
                      "| 方案 | 腿数 | 平均敞口 | 平均绝对净敞口 | 年换手 | 年佣金率 | CAGR | Sharpe | 最大回撤 | Calmar | ρ | Y1／Y2／Y3 CAGR |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for k in DBC:
            book=r["standalone"][c][k]
            a=book["segments"]["FULL"]
            lines.append(cells([k,num(a["avg_legs"]),pct(a["avg_gross_exposure"]),pct(a["mean_abs_net_exposure"]),
                   num(a["annual_turnover"]),pct(a["annual_fee_share_of_mean_equity"]),pct(a["cagr"]),
                   num(a["sharpe"]),pct(a["max_drawdown"]),num(a["calmar"]),num(a["correlation_to_s2d"]),
                   " / ".join(pct(book["segments"][y]["cagr"]) for y in ("Y1","Y2","Y3"))]))
        lines.append("")
    lines.extend(fundraising_table(r))
    lines.extend(["","JSON 另保留每档冷启动中仅死区、同时量价不足、仅最低额、截整和可通过的腿数，"
                  "以及所有年段的完整风险和成本指标。","",
                  "## 2. S2-D／D1a 双引擎净额联调","",
                  "D1a 复用了 QC-060 冻结公式，将原组合协方差波动与 BTC／ETH DVOL 取等权均值，"
                  "使用严格早于下单开盘已闭合的小时数据。用与 X1 相同的价格底座。"
                  "两只引擎目标轧差后才过同一物理 6% 死区和最小额。"
                  "逆波动率使用前一日及以前 60 日日收益，未预热或方差为零退回 70/30。"
                  "50/50 是固定目标权重。","",
                  f"观察组合候选为 **{chosen}**。先看两档独立 Sharpe ≥ 0.7、相关 < 0.25、"
                  "至少两年正收益，再按六个年段 Sharpe 中位数排序，同分低换手优先。",""])
    for c in map(str,CAPITALS):
        lines.extend([f"### {c} USDT","",
                      "| 引擎 / 配权 | 时段 | CAGR | Sharpe | 最大回撤 | Calmar | ρ 对 S2-D | ΔSharpe 下界 / ΔCalmar 下界 |",
                      "|---|---|---:|---:|---:|---:|---:|---|"])
        rows={**r["anchors"][c],**{k:v for k,v in r["combos"][c].items() if f"|{chosen}|" in k}}
        for k,book in rows.items():
            for y,a in book["segments"].items():
                ci=r["results_vs_s2d"][c].get(k)
                lo=(" / ".join(opt(ci["bounds"][m]["one_sided_95pct_lower"]) for m in ("sharpe","calmar"))
                    if ci and y=="FULL" else "—")
                lines.append(cells([k.replace("|"," / "),y,pct(a["cagr"]),num(a["sharpe"]),pct(a["max_drawdown"]),
                                    num(a["calmar"]),num(a["correlation_to_s2d"]),lo]))
        lines.append("")
    lines.extend(["相对冻结 S2-D 的单侧 95% 增量下界来自 1,200 次循环 20 日日收益区块抽样。"
                  "下界 Calmar 用日线回撤，主表的回撤用 4H。","",
                  "| 本金 | 族 | 原列数 / 去重列数 | 原列 PBO | 去重后 PBO |","|---:|---|---|---:|---:|"])
    labels={"standalone_residual":"全部纯残差独立","standalone_wide_deployable":"宽池可研究参数独立",
            "combination_all_searched":"全部联调搜索","combination_selected_only_descriptive":"选中副引擎（描述性）"}
    for c in map(str,CAPITALS):
        for k,item in r["PBO"][c].items():
            primary=item["all_trials"]
            unique=item["deduplicated_exact_tapes"]
            lines.append(cells([c,labels[k],f"{primary['columns']} / {item['distinct']}",pct(primary["pbo"]),
                                pct(unique["pbo"]) if unique else "—"]))
    lines.extend(["","CSCV 使用前 1,100 个共同交易日，10 个连续块和 252 次互补切分。"
                  "固定配权且共用 6% 的相同原始信号会产生完全相同的账本，另报精确去重结果。"
                  f" [CSCV 原论文]({qc.PBO_REFERENCE})","",
                  "## 3. BingX 当前公开合约和 L1","",
                  f"快照 UTC **{audit['captured_utc']}**。BingX 返回 {audit['bingx_all_contract_rows']} 条合约定义，"
                  f"其中 {audit['bingx_api_tradeable_usdt']} 条符合 USDT 及公开开平仓 API 状态条件。"
                  f"逐合约采样时点存于 JSON。 [BingX 接口文档]({DOC})",
                  "币级覆盖包含已核实的异名映射。 [Official Trump](https://bingx.com/en/learn/article/what-is-the-official-trump-coin-etf-when-could-it-launch) [Fight.iD](https://bingx.com/en/learn/article/what-is-fight-id-fight-ufc-backed-web3-identity-how-does-it-work) [First Neiro on Ethereum](https://bingx.com/en/support/articles/37833488573593)","",
                  "未取得可匿名访问的当前合约级 30 天成交额聚合榜。本次同时给出 Binance 当前 24 小时币榜，"
                  f"以及样本末最后一次 30 天 Top-40（{r['last_full_sample_pool_30d']['execution_utc']}）对当前 BingX 的覆盖。"
                  "两种口径分别标示，未请求退役窗口的历史 K 线或资金费来构造当前榜。","",
                  "| 参考 | 覆盖 | 有效 L1 | 缺失 | 价差 bps 中位 / P75 / P90 | minQty × 中价 USDT 中位 / P75 / P90 |",
                  "|---|---:|---:|---|---|---|"])
    noms={"binance_current_24h":"当前 Binance 24H","binance_last_is_30d":"样本末 30D Top-40"}
    def quant(row):
        return " / ".join(num(row[k],3) for k in ("median","p75","p90")) if row else "—"
    for label,scope in audit["scopes"].items():
        lines.append(cells([noms[label],f"{scope['covered']}/{scope['reference_size']}",scope["l1_count"],
                            "、".join(scope["unavailable"]) or "—",quant(scope["spread_bps"]),
                            quant(scope["min_qty_times_mid_usdt"])]))
    lines.extend(["","| 参考 | 本金 | 四对等权可通过 / 有报价 | 六对等权可通过 / 有报价 |","|---|---:|---:|---:|"])
    for label,scope in audit["scopes"].items():
        for c,groups in scope["trials"].items():
            t4,t6=groups["top4"],groups["top6"]
            lines.append(cells([noms[label],c,f"{t4['passes']} / {t4['usable_quotes']}",
                                f"{t6['passes']} / {t6['usable_quotes']}"]))
    feasible,visible_floor=live_summary(audit)
    if feasible is not None:
        lines.extend(["",f"按当前参考的全部有报价币计算，四对模板覆盖这些标的所需总本金约 **{num(visible_floor)} USDT**，"
                      f"给定三档中首个整档是 **{feasible:,} USDT**。"])
    else:
        lines.extend(["","当前报价覆盖及最低额条件不足以认证三档本金中任何一档可覆盖全部已审计标的。"])
    lines.extend(["",
                  "四对及六对等权模板每腿分别为 7.5% 和 5% 净值。六对等权在 6% 死区下从空仓无法建仓，"
                  "增加本金也不改变这个权重约束。实际逆波动率、BTC beta 平衡及与主引擎轧差会改变各腿。"
                  "通过仅指按步长、最小额和名义额验算，未提交订单，也未验证账户权限与实盘成交。"
                  "缺失合约须在实际生成两侧配对前剔除并重新配平。","",
                  "## 4. 影子纸盘建议","",
                  f"影子观察可按 1,000 USDT 虚拟本金独立跑 {chosen}、冻结主基线和 D1a，"
                  "保留当前合约过滤、实成交腿数、净敞口、被拦原因、价差及预估成本。"
                  "同账户组合应用 6% 净额死区，执行前要按实际目标逐腿核验。"
                  "四对独立模板的最低本金不适用于 70/30、50/50 或 IVOL。未接入 VPS，也没有生产更改。","",
                  "复跑：python -B scripts/qc063_x1_causal_and_bingx_feasibility.py --self-check。"
                  "JSON 保存 1,103 日收益、完整 CSCV 排名及全部公开检查。",""])
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=min(6,os.cpu_count() or 1))
    parser.add_argument("--self-check",action="store_true")
    parser.add_argument("--render-only",action="store_true")
    parser.add_argument("--refine-current-run",action="store_true")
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
    started=perf_counter()
    if args.refine_current_run:
        prior=json.loads(path.read_text(encoding="utf-8"))
        if prior["research"].get("start")!=START.isoformat() or markdown.exists():
            raise ValueError("Refinement must belong to this QC-063 research run")
    elif path.exists() or markdown.exists():
        raise FileExistsError(path)
    data=historically(args.workers)
    data["public_market_audit"]=current_audit(data["research"]["last_full_sample_pool_30d"]["assets"])
    encoded=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    with path.open("w" if args.refine_current_run else "x",encoding="utf-8",newline="\n") as out:
        out.write(encoded)
        out.write("\n")
    rendered=report(json.loads(encoded))
    with markdown.open("x",encoding="utf-8",newline="\n") as out:
        out.write(rendered)
    print(f"QC-063 completed in {perf_counter()-started:.1f}s",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
