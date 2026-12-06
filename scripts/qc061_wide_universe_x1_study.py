#!/usr/bin/env python3
"""QC-061 bounded historical Binance USD-M universe, 72H cross-sectional replay."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from decimal import Decimal
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd
import yaml

import qc057_live_utilization_and_maker_study as physical
import qc059_orthogonal_sleeve_sprint as qc
from quantcore.analytics.metrics import configuration_hash
from quantcore.engine.runner import PortfolioEngine
from quantcore.ops.live_canary import CANARY_TARGETS
from quantcore.research.tier_comparison import S2D_TIER, build_paper_tier_specs, tier_configuration
from quantcore.core.types import OrderSide

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"data/research_cache/qc061"
ARCHIVE_INVENTORY = ROOT/"data/alt_signals/newlist_full/archive_inventory.json"
START, END, GRID, BAR = qc.START, qc.END, qc.GRID, qc.BAR
DAILY = qc.DAILY
SEAM = pd.Timestamp("2025-06-01T00:00:00Z")
DAY = pd.Timedelta(days=1)
CADENCE = 18
LOOKBACK = 30*6
BETA = 60*6
START_EPOCH = START.value // 10**6
END_EPOCH = END.value // 10**6
FUNDING_LOCK = Lock()
FUNDING_REQUESTS_LEFT = 440
CAPITALS = (1000, 3000)
GROSS = .60
BROAD_FLOOR = 60
MAX_DEAD_BARS = 6
SETTLEMENT_HAIRCUT = .05
MISSING_FUNDING = .0002
COLUMNS = ["timestamp","open","high","low","close","volume","quote_volume","end"]
FUNDING = ["timestamp","funding_rate"]
REFERENCE = "https://github.com/binance/binance-public-data/blob/master/README.md"
REPORT = "qc061_wide_universe_x1_study"
WIDTH = {12:3,24:5,40:8}
# Examples named in the brief, historical ticker aliases, and pre-existing Tier-2 contracts.
NAMED = set(("FTM EOS ATOM FIL SAND MANA APT ARB OP NEAR ETC BCH ALGO ICP AAVE MKR INJ "
             "1000PEPE WIF TON GALA JASMY LDO PEOPLE RUNE UNI ANC FTT LUNA LUNA2 TLM "
             "STMX WAVES XEM DGB COMP DASH ZEC AGIX OCEAN KLAY RNDR MATIC BOND TUSD").split())
NAMED = {s + "USDT" for s in NAMED}
SAFE_SYMBOL = re.compile(r"^[A-Z0-9]+USDT$")

API = "https://fapi.binance.com"
PUBLIC = "https://data.binance.vision"


def norm(symbol):
    return symbol.removesuffix("USDT") + "/USDT:USDT"


def id_for(symbol):
    return symbol.split("/")[0] + "USDT"


def epochs(a, b):
    if not START <= a < b <= END:
        raise ValueError("QC-061 refuses a request outside the permitted sample")
    return int(a.value//10**6), int(b.value//10**6-1)


def inventory():
    raw = json.loads(ARCHIVE_INVENTORY.read_text(encoding="utf-8"))
    data = {s: pd.Timestamp(t) for s,t in raw["first_months"].items()
            if SAFE_SYMBOL.fullmatch(s) and pd.Timestamp(t)<SEAM}
    if len(data)<300:
        raise ValueError("Historical archive roster unexpectedly incomplete")
    return data | recover_early_archive_names(data)


def guarded_cache(path):
    if path.resolve()!=path:
        raise ValueError("Unexpected symlink in research cache")
    if not path.is_relative_to(CACHE):
        raise ValueError("QC-061 cache path escape")


def empty(columns):
    return pd.DataFrame(columns=columns).assign(timestamp=pd.DatetimeIndex([],tz="UTC"))


def read_cache(path, columns):
    guarded_cache(path)
    if not path.exists():
        return None
    data = pd.read_parquet(path, columns=columns, filters=[("timestamp",">=",START),("timestamp","<",END)])
    validate(data, columns)
    return data


def write_cache(path, data):
    guarded_cache(path)
    if not path.parent.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as file:
        data.to_parquet(file,index=False)


def validate(frame, columns):
    t = pd.to_datetime(frame["timestamp"],utc=True)
    if (t.duplicated().any() or t.isna().any() or not (t.ge(START)&t.lt(END)).all()
            or not t.is_monotonic_increasing):
        raise ValueError("QC-061 cache timestamps escaped or repeated")
    numeric = [col for col in columns if col not in ("timestamp","end")]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("QC-061 nonfinite cache")
    if "end" in frame and not (pd.to_datetime(frame["end"],utc=True)<END).all():
        raise ValueError("QC-061 partial/future close")
    return frame


def candle_frame(rows, start, end, frame):
    if not rows:
        return empty(COLUMNS)
    table = pd.DataFrame(rows).iloc[:,[0,1,2,3,4,5,7,6]]
    table.columns = COLUMNS
    for key in ["timestamp","end"]:
        table[key] = pd.to_datetime(pd.to_numeric(table[key],errors="raise").astype("int64"),unit="ms",utc=True)
    for key in COLUMNS[1:-1]:
        table[key] = pd.to_numeric(table[key],errors="raise")
    if not (table.timestamp.ge(start) & table.timestamp.lt(end) & table.end.lt(end)).all():
        raise ValueError("Kline endpoint returned data outside the requested period")
    valid_time = (table.timestamp.eq(table.timestamp.dt.floor(frame))
                  & ((table.end-table.timestamp) <= pd.Timedelta(frame)))
    good = ((table[["open","high","low","close"]]>0).all(axis=1)
            & table.high.ge(table[["open","low","close"]].max(axis=1))
            & table.low.le(table[["open","high","close"]].min(axis=1))
            & table.volume.ge(0) & table.quote_volume.ge(0) & valid_time)
    if not good.all():
        raise ValueError("Invalid returned candle")
    # Binance may publish zero-trade placeholders after the actual contract stops trading.
    return validate(table.sort_values("timestamp"),COLUMNS)


def get_json(client, url, params):
    r = client.get(url, params=params)
    if r.status_code == 400:
        payload = r.json()
        if payload.get("code") in (-1121, -4047):
            return []
    r.raise_for_status()
    rows = r.json()
    if not isinstance(rows,list):
        raise ValueError("Expected public Binance rows")
    return rows


def candles_api(client, s, interval, a, b):
    first,last = epochs(a,b)
    interval_delta = DAY if interval=="1d" else BAR
    size = int((b-a)/interval_delta)
    return candle_frame(get_json(client,API+"/fapi/v1/klines",{
        "symbol":s,"interval":interval,"startTime":first,"endTime":last,"limit":size,
    }), a,b,"1D" if interval=="1d" else "4h")


def archive_candles(client,s,interval,month):
    end = month + pd.offsets.MonthBegin()
    epochs(month,end)  # Prevent downloading the June 2025 monthly file.
    stem = f"{s}-{interval}-{month:%Y-%m}"
    url = f"{PUBLIC}/data/futures/um/monthly/klines/{s}/{interval}/{stem}.zip"
    r = client.get(url)
    if r.status_code==404:
        return empty(COLUMNS)
    r.raise_for_status()
    with ZipFile(BytesIO(r.content)) as z:
        with z.open(stem+".csv") as f:
            raw = pd.read_csv(f,header=None,dtype=str)
    if len(raw) and not str(raw.iloc[0,0]).isdigit():
        raw=raw.iloc[1:]
    return candle_frame(raw.values.tolist(),month,end,"1D" if interval=="1d" else "4h")


def archive_history(client,s,interval,first):
    parts = [archive_candles(client,s,interval,month) for month in pd.date_range(max(first,START),SEAM,freq="MS")
             if month<SEAM]
    return [f for f in parts if len(f)]



def archive_day(client,s,interval,day):
    end=day+DAY
    epochs(day,end)
    name=f"{s}-{interval}-{day:%Y-%m-%d}"
    r=client.get(f"{PUBLIC}/data/futures/um/daily/klines/{s}/{interval}/{name}.zip")
    if r.status_code==404:
        return empty(COLUMNS)
    r.raise_for_status()
    with ZipFile(BytesIO(r.content)) as archive:
        with archive.open(name+".csv") as file:
            table=pd.read_csv(file,header=None,dtype=str)
    if len(table) and not str(table.iloc[0,0]).isdigit():
        table=table.iloc[1:]
    return candle_frame(table.values.tolist(),day,end,"1D" if interval=="1d" else "4h")


def from_archive(client,s,interval,first):
    month_data=archive_history(client,s,interval,first)
    last_week=[archive_day(client,s,interval,t) for t in pd.date_range(SEAM,END-DAY,freq="D")]
    parts=month_data+[p for p in last_week if len(p)]
    return validate(pd.concat(parts,ignore_index=True).sort_values("timestamp"),COLUMNS) if parts else empty(COLUMNS)


def fetch_daily(client,s,first):
    path = CACHE/"daily"/f"{s}.parquet"
    data = read_cache(path,COLUMNS)
    if data is not None:
        return data
    data = from_archive(client,s,"1d",first)
    write_cache(path,data)
    return data


def local_four(s):
    symbol = norm(s)
    root = ROOT/"data/derivatives"
    files = []
    for start in pd.date_range(START,SEAM,freq="MS"):
        if start==SEAM:
            break
        end = start+pd.offsets.MonthBegin()
        path = physical.cache_path(root,"perp",symbol,start)
        if not path.is_file() or path.resolve()!=path:
            continue
        try:
            frame = pd.read_parquet(path,columns=COLUMNS[:-1],filters=[("timestamp",">=",start),("timestamp","<",end)])
        except (OSError,ValueError):
            continue
        if not frame.empty:
            frame["end"] = frame.timestamp + BAR - pd.Timedelta(milliseconds=1)
            files.append(frame)
    # The QC-040 launch-window cache has true quote volume for retired as well as active names.
    launch = ROOT/f"data/alt_signals/newlist_full/markets/{s}/price.parquet"
    if launch.is_file() and launch.resolve()==launch:
        try:
            f = pd.read_parquet(launch,columns=COLUMNS[:-1],filters=[("timestamp",">=",START),("timestamp","<",END)])
        except (OSError,ValueError):
            f = empty(COLUMNS)
        if not f.empty:
            f["end"] = f.timestamp+BAR-pd.Timedelta(milliseconds=1)
            files.append(f)
    if not files:
        return empty(COLUMNS)
    out = pd.concat(files,ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    return validate(out,COLUMNS)


def fetch_four(client,s,first,daily):
    path = CACHE/"four"/f"{s}.parquet"
    data = read_cache(path,COLUMNS)
    if data is not None:
        return data
    local = local_four(s)
    observed = local.groupby(local.timestamp.dt.floor("D"))["quote_volume"].sum()
    traded = daily[daily.quote_volume>0].set_index("timestamp")["quote_volume"]
    measured=observed.reindex(traded.index).fillna(0.)
    incomplete=traded.index[~np.isclose(measured.to_numpy(),traded.to_numpy(),rtol=1e-6,atol=.01)]
    months=sorted({t.replace(day=1) for t in incomplete if t<SEAM})
    pieces=[local] if len(local) else []
    additions=[archive_candles(client,s,"4h",month) for month in months]
    additions.extend(archive_day(client,s,"4h",day) for day in incomplete if day>=SEAM)
    pieces.extend(f for f in additions if len(f))
    data=(pd.concat(pieces,ignore_index=True).drop_duplicates("timestamp",keep="last").sort_values("timestamp")
          if pieces else empty(COLUMNS))
    # A missing archive is not a real zero or a successful full history.
    verify=data.groupby(data.timestamp.dt.floor("D"))["quote_volume"].sum().reindex(traded.index).fillna(0.)
    missing=traded.index[~np.isclose(verify.to_numpy(),traded.to_numpy(),rtol=.00005,atol=.10)]
    if len(missing):
        # Separate active dates with unverified working prices from archive coverage errors.
        # Repair from the exact daily timeframe if monthly delivery lagged.
        repair=[archive_day(client,s,"4h",day) for day in missing]
        if any(len(x) for x in repair):
            data=pd.concat([data,*[x for x in repair if len(x)]],ignore_index=True).drop_duplicates(
                "timestamp",keep="last").sort_values("timestamp")
    return_cache=validate(data,COLUMNS)
    write_cache(path,return_cache)
    return return_cache


def funding_api(client,s,a,b):
    global FUNDING_REQUESTS_LEFT
    first,last = epochs(a,b)
    out=[]
    while first<=last:
        with FUNDING_LOCK:
            if FUNDING_REQUESTS_LEFT<=0:
                raise ValueError("Funding REST budget exhausted; use historical archives")
            FUNDING_REQUESTS_LEFT-=1
        try:
            rows = get_json(client,API+"/fapi/v1/fundingRate",{
                "symbol":s,"startTime":first,"endTime":last,"limit":1000,
            })
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (418,429):
                with FUNDING_LOCK:
                    FUNDING_REQUESTS_LEFT=0
            raise
        if any(row["symbol"]!=s or not first<=int(row["fundingTime"])<=last for row in rows):
            raise ValueError("Funding API returned an out-of-window observation")
        out.extend((int(row["fundingTime"]),float(row["fundingRate"])) for row in rows)
        if len(rows)<1000:
            break
        new = max(int(row["fundingTime"]) for row in rows)+1
        if new<=first:
            raise ValueError("Funding cursor did not advance")
        first = new
    return out


def fetch_funding(client,s,first,last_trade):
    path = CACHE/"funding"/f"{s}.parquet"
    data = read_cache(path,FUNDING)
    if data is not None:
        return data
    beginning = max(first,START)
    ending = min(last_trade+BAR,END)
    if ending<=beginning:
        return empty(FUNDING)
    edges = [*pd.date_range(beginning,ending,freq=DAY*260),ending]
    edges = list(dict.fromkeys(edges))
    result = []
    for a,b in zip(edges,edges[1:]):
        result.extend(funding_api(client,s,a,b))
    frame = pd.DataFrame(result,columns=FUNDING)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"],unit="ms",utc=True)
    data = validate(frame.drop_duplicates("timestamp").sort_values("timestamp"),FUNDING)
    write_cache(path,data)
    return data


def fetch_parallel(client, names, function, workers, tag):
    results, failed = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sends = {pool.submit(function,client,s):s for s in names}
        for future in as_completed(sends):
            s = sends[future]
            try:
                results[s] = future.result()
            except (httpx.HTTPError,OSError,ValueError,TypeError,KeyError) as exc:
                status = exc.response.status_code if isinstance(exc,httpx.HTTPStatusError) else None
                failed[s] = f"{type(exc).__name__}:{status}"
            completed = len(results)+len(failed)
            if completed%40==0 or completed==len(names):
                print(f"{tag}: {completed}/{len(names)}, failed={len(failed)}",flush=True)
    return results,failed



def recover_early_archive_names(known):
    path=CACHE/"pre2021_roster.json"
    guarded_cache(path)
    if path.is_file():
        payload=json.loads(path.read_text(encoding="utf-8"))
        return {s:pd.Timestamp(t) for s,t in payload.items()}
    # QC-040's launch research intentionally discarded archives already open in 2019/2020.
    # Inspect only object names, without opening any candles from those years.
    from quantcore.data.alt_signals_feed import market_names
    from quantcore.data.derivatives_feed import PublicClient
    from quantcore.research.wave4_newlist_full import archive_months

    def oldest(client,s):
        for year in ("2019","2020"):
            months=archive_months(client,s,year)
            if months:
                return months[0]
        return None

    with httpx.Client(timeout=14,trust_env=False,limits=httpx.Limits(max_connections=30)) as client:
        public=PublicClient(client,pace=.004)
        names=[s for s in market_names(public) if s not in known]
        found,failed=fetch_parallel(public,names,oldest,30,"pre-2021 archive index")
        if failed:
            rest,failed=fetch_parallel(public,sorted(failed),oldest,8,"pre-2021 index retry")
            found.update(rest)
        if failed:
            raise ValueError(f"{len(failed)} archive metadata lookups failed")
    early={s:t for s,t in found.items() if t is not None}
    if not {"BTCUSDT","ETHUSDT"}.issubset(early):
        raise ValueError("Core history absent from the archive index")
    with path.open("x",encoding="utf-8") as file:
        json.dump({s:t.isoformat() for s,t in sorted(early.items())},file)
    print(f"QC-061 added {len(early)} pre-2021 archival contracts",flush=True)
    return early


def fetch_daily_stage(workers):
    first = inventory()
    with httpx.Client(timeout=12,trust_env=False,limits=httpx.Limits(max_connections=workers)) as client:
        return fetch_parallel(client,sorted(first),lambda c,s:fetch_daily(c,s,first[s]),workers,"daily roster")


def daily_pool(daily):
    values = pd.DataFrame({
        s:d.set_index("timestamp")["quote_volume"].where(d.set_index("timestamp")["quote_volume"]>0)
        for s,d in daily.items() if not d.empty
    }).reindex(DAILY)
    close_known = values.rolling(30,min_periods=30).sum().shift(1)
    lows = values.rolling(29,min_periods=29).sum().shift(1)
    # Bounds are for coverage audit only, never for a signal. A [04:00,04:00) rolling 30d window
    # consists of the 29 complete days plus pieces of the adjacent two days.
    highs = lows + values.shift(30).fillna(0.) + values.fillna(0.)
    roster=set()
    for t in GRID[::CADENCE]:
        v = close_known.loc[t.normalize()].dropna()
        roster.update(v.nlargest(BROAD_FLOOR).index)
    return roster,lows,highs


def settings():
    universe = yaml.safe_load((ROOT/"configs/universe.yaml").read_text(encoding="utf-8"))
    symbols = universe["top12_swap"]
    config = yaml.safe_load((ROOT/"configs/live_canary_s2d.yaml").read_text(encoding="utf-8"))
    spec = next(row for row in build_paper_tier_specs(universe["top4_spot"],universe["top12_spot"],symbols)
                if row["id"]==S2D_TIER)
    fp = configuration_hash(tier_configuration(spec))
    if fp!=config["strategy_fingerprint"] or fp!=CANARY_TARGETS[S2D_TIER][0]:
        raise ValueError("Frozen S2-D configuration mismatch")
    if spec["risk"].rebalance_deadband_weight!=.06 or spec["risk"].rebalance_every_n_bars!=6:
        raise ValueError("Unexpected core execution parameters")
    return symbols,spec,fp


def prior_volume(frames):
    return pd.DataFrame({s:frame.set_index("timestamp")["quote_volume"].where(lambda x:x>0)
                         for s,frame in frames.items() if not frame.empty}).reindex(GRID).rolling(LOOKBACK).sum()


def market_stage(workers):
    first=inventory()
    daily,daily_errors=fetch_daily_stage(workers)
    if daily_errors:
        print(f"daily: retrying {len(daily_errors)} unresolved historical contracts",flush=True)
        with httpx.Client(timeout=16,trust_env=False) as client:
            recovered,daily_errors=fetch_parallel(client,sorted(daily_errors),
                                                  lambda c,s:fetch_daily(c,s,first[s]),4,"daily retry")
        daily.update(recovered)
    roster,lows,highs=daily_pool(daily)
    core,spec,fp=settings()
    roster.update({id_for(s) for s in core})
    roster.update(NAMED & daily.keys())
    # Carry forward archive-visible symbols with terminal dates only as research diagnostics.
    names = {s for s in roster if s in daily and daily[s].quote_volume.gt(0).any()}
    with httpx.Client(timeout=12,trust_env=False,limits=httpx.Limits(max_connections=workers)) as client:
        prices,errors=fetch_parallel(client,sorted(names),lambda c,s:fetch_four(c,s,first[s],daily[s]),workers,"4H prices")
        if errors:
            recovered,errors=fetch_parallel(client,sorted(errors),
                                             lambda c,s:fetch_four(c,s,first[s],daily[s]),4,"4H retry")
            prices.update(recovered)
        audit_additions=set()
        for _ in range(3):
            vols=prior_volume(prices)
            omitted=sorted(set(highs.columns)-prices.keys()-errors.keys())
            add=set()
            for t in GRID[::CADENCE]:
                v=vols.loc[t].dropna()
                if len(v)<40:
                    continue
                kth=v.nlargest(40).iloc[-1]
                hi=highs.loc[t.normalize(),omitted]
                add.update(hi[hi>=kth].index)
            if not add:
                break
            audit_additions.update(add)
            part,e=fetch_parallel(client,sorted(add),lambda c,s:fetch_four(c,s,first[s],daily[s]),workers,"bounds repair")
            prices.update(part)
            errors.update(e)
    print(f"QC-061 acquired {len(prices)} 4H histories, daily missing={len(daily_errors)}, 4H missing={len(errors)}",flush=True)
    return core,spec,fp,first,daily,prices,highs,{"daily_errors":daily_errors,"price_errors":errors,
                                               "volume_audit_additions":sorted(audit_additions),
                                               "daily_roster_count":len(daily), "roster_size":len(first),
                                               "pre2021_listings":sum(t.year<2021 for t in first.values()),
                                               "initial_prices_requested":len(names)}


@dataclass(frozen=True)
class Variant:
    width: int
    horizon: int
    style: str

    @property
    def key(self):
        return f"N{self.width}-{self.style}-{self.horizon}D-72H"


def variants():
    return [Variant(width,horizon,style) for width in WIDTH for horizon in (14,28) for style in ("rank","residual")]


def valid_history(f):
    return f[f.quote_volume>0].reset_index(drop=True)


def signal_maps(prices, highs, loaded):
    vols = prior_volume(prices)
    columns = sorted(prices)
    close = pd.DataFrame({s:valid_history(prices[s]).set_index("timestamp")["close"] for s in columns}).reindex(GRID)
    ret = np.log(close).diff()
    vol = ret.rolling(120).std()
    btc = ret["BTCUSDT"]
    beta = ret.rolling(BETA).cov(btc).div(btc.rolling(BETA).var(),axis=0)
    resvol = np.sqrt((ret.rolling(120).var()
                      + beta.pow(2).mul(btc.rolling(120).var(),axis=0)
                      - 2*beta*ret.rolling(120).cov(btc)).clip(lower=0))
    score = {}
    for h in (14,28):
        past = np.log(close).diff(h*6)
        score["rank",h] = past/(vol*math.sqrt(h*6))
        score["residual",h] = (past-beta.mul(np.log(close["BTCUSDT"]).diff(h*6),axis=0))/(resvol*math.sqrt(h*6))
    pools = {n:{} for n in WIDTH}
    uncertified = {n:[] for n in WIDTH}
    remaining = sorted(set(highs.columns)-loaded)
    per_asset = {n:Counter() for n in WIDTH}
    declared_union = {n:set() for n in WIDTH}
    freshness = {n:Counter() for n in WIDTH}
    plans, stats = {}, {}
    points = range(0,len(GRID)-1,CADENCE)
    for i in points:
        ranked = sorted(vols.iloc[i].dropna().items(),key=lambda x:(-x[1],x[0]))
        stamp = GRID[i]
        for n in WIDTH:
            subset = [s for s,_ in ranked[:n]]
            # No partial-N baskets during warm-up or market coverage holes.
            pools[n][i] = subset if len(subset)==n else []
            if len(subset)==n:
                bound=highs.loc[stamp.normalize(),remaining]
                possible=sorted(bound[bound>=ranked[n-1][1]].index)
                if possible:
                    uncertified[n].append({"signal_closed":(stamp+BAR).isoformat(),"contenders":possible})
            per_asset[n].update(pools[n][i])
            declared_union[n].update(pools[n][i])
            freshness[n][len(subset)] += 1
    for v in variants():
        targets = {}
        audit = {"active":0,"missing_full_pool":0,"short_sides_or_missing_beta":0,
                 "no_neutral_pair":0,"max_abs_target_net":0.,"max_abs_beta_neutral_target":0.}
        for i in points:
            names = pools[v.width][i]
            weights = {}
            if not names:
                audit["missing_full_pool"] += 1
            else:
                row=score[v.style,v.horizon].iloc[i].reindex(names)
                rowvol=vol.iloc[i].reindex(names)
                longs,shorts=qc.rank_arms(row,rowvol,WIDTH[v.width])
                if not longs:
                    audit["short_sides_or_missing_beta"] += 1
                else:
                    b=beta.iloc[i] if v.style=="residual" else None
                    weights=qc.pair_weights(longs,shorts,rowvol,betas=b)
                    if not weights:
                        audit["no_neutral_pair"] += 1
            if weights:
                audit["active"] += 1
                audit["max_abs_target_net"]=max(audit["max_abs_target_net"],abs(math.fsum(weights.values())))
                if v.style=="residual":
                    audit["max_abs_beta_neutral_target"]=max(audit["max_abs_beta_neutral_target"],
                                                               abs(math.fsum(beta.iloc[i][s]*w for s,w in weights.items())))
            targets[i+1]={norm(s):w for s,w in weights.items() if abs(w)>1e-12}
        plans[v.key]=targets
        stats[v.key]=audit
    summary = {str(n):{"membership_count":len(declared_union[n]),"selection_counts":dict(per_asset[n]),
                       "full_pool_rebalances":sum(bool(v) for v in pools[n].values()),
                       "available_top_n_histogram":dict(freshness[n]),
                       "bound_not_certified":uncertified[n],
                       "members_at_rebalance":{(GRID[i]+BAR).isoformat():r for i,r in pools[n].items()}}
               for n in WIDTH}
    return plans,stats,summary,close["BTCUSDT"].resample("D").last().pct_change(fill_method=None).to_numpy()


def public_bingx_rules(client):
    target=CACHE/"market_rules.json"
    guarded_cache(target)
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8"))
    reply=client.get("https://open-api.bingx.com/openApi/swap/v2/quote/contracts")
    reply.raise_for_status()
    payload=reply.json()
    if payload.get("code")!=0 or not isinstance(payload.get("data"),list):
        raise ValueError("Malformed BingX contract metadata")
    out={}
    for row in payload["data"]:
        symbol=row.get("symbol","")
        if not symbol.endswith("-USDT"):
            continue
        try:
            step = Decimal(str(row["stepSize"])) if row.get("stepSize") else Decimal(1).scaleb(-int(row["quantityPrecision"]))
            qty,usd = Decimal(str(row["tradeMinQuantity"])),Decimal(str(row["tradeMinUSDT"]))
        except (ValueError,TypeError,KeyError,ArithmeticError):
            continue
        if all(x.is_finite() for x in (step,qty,usd)) and step>0 and qty>0 and usd>=0:
            out[symbol.replace("-","")]={"step_size":str(step),"min_amt":str(qty),"min_cost_usd":str(usd)}
    if len(out)<40:
        raise ValueError("Too few BingX minimums")
    with target.open("x",encoding="utf-8") as file:
        json.dump(out,file)
    return out


def lot_rules(client,core,tradable,prices):
    old,captured=physical.load_contract_rules(ROOT,core)
    rules={s:physical.Lot.from_metadata(v) for s,v in old.items()}
    policy={s:{"source":"QC-031 BingX archived",**v} for s,v in old.items()}
    try:
        extra=public_bingx_rules(client)
    except (httpx.HTTPError,OSError,ValueError):
        extra={}
    for key in sorted(tradable-rules.keys()):
        s=id_for(key)
        if s in extra:
            rule=extra[s]
            source="BingX public contract metadata"
        else:
            # Historical/differently bundled token with no matching BingX record. Preserve the $7 floor,
            # and proxy the quantity grid with at most $0.10 per step at its first observed price.
            first=float(valid_history(prices[s]).open.iloc[0])
            step=Decimal(1).scaleb(math.floor(math.log10(.10/first)))
            rule={"step_size":str(step),"min_amt":str(step),"min_cost_usd":"0"}
            source="historical precision proxy"
        rules[key]=physical.Lot.from_metadata(rule)
        policy[key]={"source":source,**rule}
    return rules,policy,captured


def extra_funding_archives(client,s,first,last_trade):
    all_rows=[]
    stop=min(last_trade+BAR,SEAM)
    for month in pd.date_range(max(START,first),stop,freq="MS"):
        end=month+pd.offsets.MonthBegin()
        if end>SEAM:
            break
        epochs(month,end)
        name=f"{s}-fundingRate-{month:%Y-%m}"
        r=client.get(f"{PUBLIC}/data/futures/um/monthly/fundingRate/{s}/{name}.zip")
        if r.status_code==404:
            continue
        r.raise_for_status()
        with ZipFile(BytesIO(r.content)) as archive:
            with archive.open(name+".csv") as file:
                rows=pd.read_csv(file,index_col=False)
        t=pd.to_datetime(rows["calc_time"].astype("int64"),unit="ms",utc=True)
        if not (t.ge(month)&t.lt(end)).all():
            raise ValueError("Funding archive month overflow")
        all_rows.extend(zip(t,rows["last_funding_rate"].astype(float)))
    return list(all_rows)


def historical_funding(client,s,first,last_trade):
    try:
        frame=fetch_funding(client,s,first,last_trade)
    except (httpx.HTTPError,OSError,ValueError):
        tuples=extra_funding_archives(client,s,first,last_trade)
        # A rate-limit fallback may still retrieve the authorized seven days by REST.
        try:
            if last_trade>=SEAM:
                end=min(last_trade+BAR,END)
                tuples.extend((pd.Timestamp(t,unit="ms",tz="UTC"),v) for t,v in funding_api(client,s,SEAM,end))
        except (httpx.HTTPError,OSError,ValueError):
            pass
        frame=pd.DataFrame(tuples,columns=FUNDING)
        frame["timestamp"]=pd.to_datetime(frame["timestamp"],utc=True)
        frame=validate(frame.drop_duplicates("timestamp").sort_values("timestamp"),FUNDING)
        path=CACHE/"funding"/f"{s}.parquet"
        if len(frame) and not path.exists():
            write_cache(path,frame)
    return frame


def market_arrays(prices, funding, rules):
    active={s:valid_history(prices[id_for(s)]).set_index("timestamp").reindex(GRID) for s in rules}
    columns={name:pd.DataFrame({s:frame[name] for s,frame in active.items()}) for name in ("open","close")}
    past=columns["close"].ffill().shift()
    lookup={}
    coverage={}
    for s,frame in funding.items():
        epochs8=frame.timestamp.dt.round("8h")
        valid=epochs8.ge(START)&epochs8.lt(END)&((frame.timestamp-epochs8).abs()<=pd.Timedelta(seconds=2))
        rows=pd.DataFrame({"timestamp":epochs8[valid],"funding_rate":frame.loc[valid,"funding_rate"]})
        if rows.timestamp.duplicated().any():
            raise ValueError(f"{s} duplicate 8H settlement")
        for t,fee in rows.itertuples(index=False,name=None):
            lookup.setdefault(t,{})[norm(s)]=float(fee)
        coverage[s]={"observed_8h_events":len(rows),"off_grid_events":len(frame)-len(rows)}
    min_floor, buffer=Decimal("7"),Decimal("1.10")
    by_bar=[]
    for i,t in enumerate(GRID):
        opening=columns["open"].iloc[i].dropna().to_dict()
        closing=columns["close"].iloc[i].dropna().to_dict()
        stale=past.iloc[i].dropna().to_dict()
        minima={s:rules[s].minimum(p,min_floor,buffer) for s,p in opening.items()}
        by_bar.append((opening,closing,stale,minima,lookup.get(t,{})))
    return by_bar,coverage


def replay(spec, plan, market, lots, capital, work):
    trial=physical.Trial("S2-D",capital,2,"QC061",.06)
    physical.SLIP=1.14  # 2.28 bps after the multiplier
    config=spec["risk"].model_copy(update={"initial_capital_usd":capital,"min_order_notional_usd":0.})
    broker=physical.ReplayBroker(spec,trial,lots)
    risk=qc.CausalRisk(config,work,trial,broker,150.)
    engine=PortfolioEngine(run_id="qc061",risk_config=config,strategy=qc.PrebuiltTargets(),broker=broker,
                           workspace_root=work,is_swap=True)
    engine.risk_manager=risk
    cumulative=np.empty(len(GRID),float)
    gaps=Counter()
    missing_events=Counter()
    exited=Counter()
    for i,t in enumerate(GRID):
        available,closes,stale,minima,rates=market[i]
        stale_held=set(engine.ledger.positions)-available.keys()
        broker.minimums,broker.marks=minima,available
        for s in list(gaps):
            if s not in stale_held:
                del gaps[s]
        due=[]
        for s in stale_held:
            gaps[s]+=1
            if gaps[s]>MAX_DEAD_BARS and engine.ledger.position_qty(s):
                due.append(s)
        estimated={}
        if t.hour%8==0:
            for s,pos in engine.ledger.positions.items():
                if s not in rates:
                    estimated[s]=math.copysign(MISSING_FUNDING,pos.qty)
                    missing_events[s]+=1
            # Fund held sizes before settlement. The engine cannot fund stale marks in its
            # blocked order path, so apply this subset explicitly once.
            for s in stale_held:
                engine.ledger.apply_funding({s:stale[s]},{s:rates.get(s,estimated.get(s))},
                                            estimated_symbols={s} if s in estimated else set())
        for s in due:
            qty=engine.ledger.position_qty(s)
            # Six unavailable bars have elapsed. Apply the penalized last mark now rather
            # than retrospectively trade at the last available candle.
            side=OrderSide.SELL if qty>0 else OrderSide.BUY
            mark=stale[s]
            price=mark*(1-SETTLEMENT_HAIRCUT if qty>0 else 1+SETTLEMENT_HAIRCUT)
            cid=f"missing-{i}-{s}"
            engine.ledger.apply_fill(client_order_id=cid,venue_order_id=cid,timestamp=t.to_pydatetime(),
                                     symbol=s,side=side,qty=abs(qty),decision_price=mark,
                                     fill_price=price,fee_usd=abs(qty)*price*.001,reason="gap_close_proxy")
            exited[s]+=1
        unavailable=stale_held&engine.ledger.positions.keys()
        stale_marks={s:stale[s] for s in unavailable}
        executable_funding={s:r for s,r in (rates|estimated).items() if s not in stale_held}
        risk.scheduled=i in plan
        if risk.scheduled:
            engine.pending_targets=plan[i]
        engine.step_bar(bar_ts=t,open_prices=available|stale_marks,close_prices=closes|stale_marks,
                        causal_history={},funding_rates=executable_funding,
                        estimated_funding_symbols=set(estimated)-stale_held,
                        unavailable_opens=unavailable,min_notional_by_symbol=minima)
        cumulative[i]=engine.ledger.total_funding_usd
    data,daily=qc.account_metrics(engine.ledger,cumulative,capital)
    if not np.isfinite(daily).all():
        raise ValueError("Invalid QC-061 daily returns")
    if len(engine.ledger.fills)!=broker.normal_fills+broker.urgent_fills+sum(exited.values()):
        raise ValueError("Fill count mismatch")
    if sum(missing_events.values())!=engine.ledger.funding_estimated_settlements:
        raise ValueError("Funding fallback count mismatch")
    return {"segments":data,"gap_exits":dict(exited),"missing_held_funding":dict(missing_events),
            "observed_funding_settlements":engine.ledger.funding_observed_settlements,
            "estimated_funding_settlements":engine.ledger.funding_estimated_settlements,
            "physical_rejections":dict(broker.rejections),"permanent_halt":risk.permanent_halt},daily


_WIDE=None


def init_worker(payload):
    global _WIDE
    _WIDE=payload


def run_trial(v):
    spec,plans,core,quotes,lots,baseline,btc,all_names=_WIDE
    result,daily={},{}
    with TemporaryDirectory(prefix="qc061-book-") as workdir:
        path=Path(workdir)
        for capital in CAPITALS:
            base=baseline[capital][1]
            solo,pnl=replay(spec,plans[v.key],quotes,lots,capital,path)
            qc.cross_stats(solo,pnl,base,btc)
            r,d={"solo":solo},{"solo":pnl}
            share=qc.inverse_vol(base,pnl)
            for tag in qc.MODES:
                plan,weights=qc.compose(core,plans[v.key],all_names,share if tag=="IVOL" else None)
                plan={i:{s:w for s,w in row.items() if abs(w)>1e-12} for i,row in plan.items()}
                record,ret=replay(spec,plan,quotes,lots,capital,path)
                qc.cross_stats(record,ret,base,btc)
                record["sleeve_share"]={"mean":float(np.mean(weights)),"min":min(weights),"max":max(weights)}
                r[tag],d[tag]=record,ret
            result[capital],daily[capital]=r,d
    return v.key,result,daily


def pnl_bootstrap(anchor, candidate, samples):
    def risk_metrics(matrix):
        avg = matrix.mean(axis=1)
        std = matrix.std(axis=1,ddof=1)
        sharpes=np.divide(avg,std,out=np.zeros_like(avg),where=std>1e-12)*math.sqrt(365)
        log_nav=np.log1p(matrix).cumsum(axis=1)
        peak=np.maximum.accumulate(np.maximum(0.,log_nav),axis=1)
        dd=np.max(-np.expm1(log_nav-peak),axis=1)
        cagr=np.expm1(log_nav[:,-1]*365/matrix.shape[1])
        calmars=np.divide(cagr,dd,out=np.zeros_like(cagr),where=dd>1e-12)
        return sharpes,calmars
    zero=risk_metrics(anchor[samples])
    compare=risk_metrics(candidate[samples])
    out={}
    for k,b,v in zip(("sharpe","calmar"),zero,compare,strict=True):
        delta=v-b
        out[k]={"one_sided_95pct_lower":float(np.quantile(delta,.05)),
                "bootstrap_positive_fraction":float(np.mean(delta>0.))}
    return out


def funding_windows(core,plans,prices):
    # A non-core leg below 6% can never open from flat under either blend, since
    # a blend's sleeve multiplier is in [0,1]. Keep all later active signal dates.
    first_openable,last_mentioned={},{}
    for plan in plans.values():
        for i,event in plan.items():
            for s,w in event.items():
                last_mentioned[s]=max(i,last_mentioned.get(s,i))
                if abs(w)>=.06:
                    first_openable[s]=min(i,first_openable.get(s,i))
    spans={}
    for s,i in first_openable.items():
        first=GRID[i].normalize().replace(day=1)
        last=min(GRID[last_mentioned[s]]+30*DAY,GRID[-1])
        spans[id_for(s)]=(first,min(last,valid_history(prices[id_for(s)]).timestamp.iloc[-1]))
    for s in core:
        name=id_for(s)
        p=valid_history(prices[name])
        spans[name]=(p.timestamp.iloc[0].normalize().replace(day=1),p.timestamp.iloc[-1])
    return spans



def funding_through_exits(client,s,start,initial_end,last_trade):
    observed=historical_funding(client,s,start,initial_end)
    ending=min(last_trade+BAR,END)
    # Use the dated request boundary rather than a last observed event to identify the tail.
    # A missing 8H slot remains uncovered even if another event follows it.
    beginning=min(initial_end+BAR,ending)
    if beginning>=ending:
        return observed
    path=CACHE/"funding_tail"/f"{s}.parquet"
    add=read_cache(path,FUNDING)
    if add is None:
        try:
            raw=funding_api(client,s,beginning,ending)
            add=pd.DataFrame(raw,columns=FUNDING)
            add["timestamp"]=pd.to_datetime(add.timestamp,unit="ms",utc=True)
        except (httpx.HTTPError,OSError,ValueError):
            month=beginning.normalize().replace(day=1)
            raw=extra_funding_archives(client,s,month,last_trade)
            add=pd.DataFrame(raw,columns=FUNDING)
            add["timestamp"]=pd.to_datetime(add.timestamp,utc=True)
            add=add[(add.timestamp>=beginning)&(add.timestamp<ending)]
            if ending>SEAM:
                try:
                    week=funding_api(client,s,max(beginning,SEAM),ending)
                except (httpx.HTTPError,OSError,ValueError):
                    week=[]
                if week:
                    tail=pd.DataFrame(week,columns=FUNDING)
                    tail["timestamp"]=pd.to_datetime(tail.timestamp,unit="ms",utc=True)
                    add=pd.concat([add,tail],ignore_index=True)
        add=validate(add.drop_duplicates("timestamp").sort_values("timestamp"),FUNDING)
        write_cache(path,add)
    frames=[f for f in (observed,add) if len(f)]
    return (validate(pd.concat(frames,ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp"),FUNDING)
            if frames else empty(FUNDING))


def collect_funding(spans,prices,workers):
    with httpx.Client(timeout=12,trust_env=False,limits=httpx.Limits(max_connections=workers)) as client:
        market,errors=fetch_parallel(client,sorted(spans),
                                      lambda c,s:funding_through_exits(c,s,*spans[s],valid_history(prices[s]).timestamp.iloc[-1]),
                                      workers,"8H funding")
    return market,errors


def build(workers,processes):
    core,spec,fp,first,daily,prices,highs,meta=market_stage(workers)
    prices={s:p for s,p in prices.items() if not valid_history(p).empty}
    plans,diag,pools,btc=signal_maps(prices,highs,prices.keys())
    all_names=set(core)|{s for plan in plans.values() for event in plan.values() for s in event}
    print(f"QC-061 pool width union {len(prices)}, executable signal universe {len(all_names)}",flush=True)
    with httpx.Client(timeout=10,trust_env=False) as client:
        lots,rule_sources,captured=lot_rules(client,core,all_names,prices)
    spans=funding_windows(core,plans,prices)
    funding,funding_errors=collect_funding(spans,prices,workers)
    quotes,funding_coverage=market_arrays(prices,funding,lots)
    anchor_prices={s:valid_history(prices[id_for(s)]) for s in core}
    # The original S2-D considers synchronized frame timestamps. Preserve observed listing/gap bounds.
    anchor_raw=physical.compute_signals(spec["strategy"],anchor_prices,6)
    anchor={GRID.get_loc(t)+1:v for t,v in anchor_raw.items() if t+BAR<END}
    baseline={}
    with TemporaryDirectory(prefix="qc061-baseline-") as temp:
        for c in CAPITALS:
            baseline[c]=replay(spec,anchor,quotes,lots,c,Path(temp))
            qc.cross_stats(*baseline[c],baseline[c][1],btc)
    args=(spec,plans,anchor,quotes,lots,baseline,btc,sorted(all_names))
    print(f"QC-061 running {len(variants())*6+2} physical books",flush=True)
    if processes==1:
        init_worker(args)
        result=list(map(run_trial,variants()))
    else:
        with ProcessPoolExecutor(max_workers=processes,initializer=init_worker,initargs=(args,)) as pool:
            result=list(pool.map(run_trial,variants()))
    results,panel,pbos,decision={}, {}, {}, {}
    rng=np.random.default_rng(61061)
    n=len(DAILY)
    offsets=rng.integers(0,n,size=(1200,math.ceil(n/20),1))
    sample_index=((offsets+np.arange(20))%n).reshape(1200,-1)[:,:n]
    for capital in CAPITALS:
        results[capital]={k:v[capital] for k,v,_ in result}
        panel[capital]={k:x[capital] for k,_,x in result}
        entries={}
        for family in ("wide8","all12","N12","N24","N40"):
            selected={k:v for k,v in panel[capital].items()
                      if family=="all12" or (family=="wide8" and not k.startswith("N12")) or k.startswith(family)}
            entries[family]={"solo":qc.pbo({k:r["solo"] for k,r in selected.items()})}
            entries[family]["both_modes"]=qc.pbo({f"{k}|{m}":r[m] for k,r in selected.items() for m in qc.MODES})
            for mode in qc.MODES:
                entries[family][mode]=qc.pbo({k:r[mode] for k,r in selected.items()})
        pbos[capital]=entries
        base=baseline[capital][0]["segments"]
        for key,row in results[capital].items():
            check=decision.setdefault(key,{})
            solo=row["solo"]["segments"]
            full=solo["FULL"]
            years=sum(solo[y]["net_return"]>0 for y in ("Y1","Y2","Y3"))
            gate1=full["sharpe"] is not None and full["sharpe"]>=.7 and years>=2
            corr=full["correlation_to_s2d"]
            gate2=corr is not None and corr<.25
            fam=entries["wide8" if not key.startswith("N12") else "N12"]
            gate4=max(fam["solo"]["pbo"],fam["both_modes"]["pbo"])<.30
            modes={}
            for mode in qc.MODES:
                comp=row[mode]["segments"]
                points=comp["FULL"]
                wins=sum(comp[y]["net_return"]>base[y]["net_return"] for y in ("Y1","Y2","Y3"))
                d_sh=points["sharpe"]-base["FULL"]["sharpe"] if points["sharpe"] is not None else None
                d_ca=points["calmar"]-base["FULL"]["calmar"] if points["calmar"] is not None else None
                boot=pnl_bootstrap(baseline[capital][1],panel[capital][key][mode],sample_index)
                gate3=(wins>=2 and d_sh is not None and d_ca is not None and d_sh>0 and d_ca>0
                       and min(v["one_sided_95pct_lower"] for v in boot.values())>0)
                gates={"solo":gate1,"correlation":gate2,"combo_and_significance":gate3,"pbo":gate4}
                modes[mode]={"verdict":"PROMOTE_TO_SHADOW" if all(gates.values()) and not key.startswith("N12") else "REJECT",
                             "gates":gates,"wins":wins,"positive_solo_years":years,"delta_sharpe":d_sh,
                             "delta_calmar":d_ca,"delta_drawdown":points["max_drawdown"]-base["FULL"]["max_drawdown"],
                             "bootstrap":boot}
            check[str(capital)]=modes
    for key,row in decision.items():
        modes=[m for m in qc.MODES if all(row[str(c)][m]["verdict"]=="PROMOTE_TO_SHADOW" for c in CAPITALS)]
        row["overall"]="PROMOTE_TO_SHADOW" if modes else "REJECT"
        row["both_capitals_passing_modes"]=modes
    terminal={}
    metadata={}
    prior_names=sorted(set(prices))
    for s in prior_names:
        z=valid_history(prices[s])
        first_quote,last_quote=z.timestamp.iloc[0],z.timestamp.iloc[-1]
        vday=daily[s].loc[daily[s].quote_volume.gt(0)].set_index("timestamp")["quote_volume"]
        intraday=z.groupby(z.timestamp.dt.floor("D"))["quote_volume"].sum().reindex(vday.index).fillna(0.)
        volume_day_disagreement=int((~np.isclose(intraday.to_numpy(),vday.to_numpy(),rtol=.00005,atol=.10)).sum())
        metadata[s]={"positive_4h_bars":len(z),"daily_quote_volume_disagreements":volume_day_disagreement,
                     "first_known_bar":first_quote.isoformat(),
                     "last_positive_bar":last_quote.isoformat(),"quote_volume_source":"Binance quote asset volume"}
        if last_quote<END-DAY*7:
            terminal[s]=last_quote.isoformat()
    for n,item in pools.items():
        item["terminal_names_in_pool"]={s:terminal[s] for s in item["selection_counts"] if s in terminal}
    return {"method":{"start":START.isoformat(),"end_exclusive":END.isoformat(),"bars":len(GRID),
                      "last_open":GRID[-1].isoformat(),"taker_bps":10,"slippage_bps":2.28,"deadband":.06,
                      "max_signal_gross":GROSS,"funding_missing_8h_adverse_bps":2,"price_gap_timeout_bars":MAX_DEAD_BARS,
                      "price_gap_adverse_mark_pct":SETTLEMENT_HAIRCUT,"frozen_fingerprint":fp,
                      "bootstrap_draws":len(sample_index),"bootstrap_length_days":20,
                      "market_rule_capture_core":captured},
            "data_audit":meta|{"prices":metadata,"funding":funding_coverage,"funding_errors":funding_errors,
                              "funding_spans":{s:[a.isoformat(),valid_history(prices[s]).timestamp.iloc[-1].isoformat()]
                                               for s,(a,b) in spans.items()},
                              "historical_end_before_last_week":terminal,"lot_rules":rule_sources},
            "universe":pools,"variants":{v.key:asdict(v)|diag[v.key] for v in variants()},
            "baseline":{str(c):baseline[c][0] for c in CAPITALS},"results":results,"qualification":decision,"pbo":pbos,
            "daily_returns":{"dates":list(map(str,DAILY.date)),"by_capital":{
                str(c):{"S2-D":baseline[c][1].tolist()}|{f"{k}|{m}":a.tolist() for k,v in panel[c].items()
                                                       for m,a in v.items()} for c in CAPITALS}}}


def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def num(x, n=2):
    return "—" if x is None else f"{x:.{n}f}"


def delta(x,n=2):
    return "—" if x is None else f"{x:+.{n}f}"


def best(result,capital,width,mode):
    rows=result["results"][capital]
    samples=[(k,v[mode]["segments"]["FULL"]) for k,v in rows.items() if k.startswith(f"N{width}-")]
    return max(samples,key=lambda item:item[1]["sharpe"] if item[1]["sharpe"] is not None else -math.inf)


def matched_width(result, capital, width):
    records=result["results"][capital]
    changes=[]
    for key,row in records.items():
        if not key.startswith(f"N{width}-"):
            continue
        control="N12-"+key.split("-",1)[1]
        left=records[control]["solo"]["segments"]["FULL"]
        right=row["solo"]["segments"]["FULL"]
        if left["sharpe"] is not None and right["sharpe"] is not None:
            changes.append((right["sharpe"]-left["sharpe"],
                            right["avg_legs"]-left["avg_legs"],
                            right["avg_gross_exposure"]-left["avg_gross_exposure"]))
    if not changes:
        return [None,None,None]
    return np.median(changes,axis=0).tolist()


def report(result):
    meta=result["data_audit"]
    universe=result["universe"]
    verdict=result["qualification"]
    promote=[s for s,g in verdict.items() if g["overall"]=="PROMOTE_TO_SHADOW"]
    terminal=meta["historical_end_before_last_week"]
    n=len(meta["prices"])
    lines=["# QC-061 · 12／24／40 币动态宽池 X1","",
           f"**8 个宽池变体中 {len(promote)} 个晋级。**"
           +(f"符合跨本金统一晋级的是 {'、'.join(promote)}。" if promote else " 两档本金继续以冻结 S2-D 为参考。"),
           "", "## 1. 结果速览","",
           "| 本金 | 池宽 | 独立 Sharpe 最高 | 净 CAGR / Sharpe / ρ | 最高 Sharpe 的 70/30 | Sharpe / Calmar | 最高 Sharpe 的风险平价 | Sharpe / Calmar |",
           "|---:|---:|---|---|---|---|---|---|"]
    for c in map(str,CAPITALS):
        for width in WIDTH:
            s,a=best(result,c,width,"solo")
            q,b=best(result,c,width,"70/30")
            z,d=best(result,c,width,"IVOL")
            lines.append("| "+" | ".join([c,str(width),s,f"{pct(a['cagr'])} / {num(a['sharpe'])} / {num(a['correlation_to_s2d'])}",
                                           q,f"{num(b['sharpe'])} / {num(b['calmar'])}",
                                           z,f"{num(d['sharpe'])} / {num(d['calmar'])}"])+" |")
    lines.extend(["","| 本金 | S2-D 净 CAGR | Sharpe | Calmar | 最大回撤 | Y1／Y2／Y3 CAGR |",
                  "|---:|---:|---:|---:|---:|---|"])
    for c,b in result["baseline"].items():
        m=b["segments"]["FULL"]
        lines.append("| "+" | ".join([c,pct(m["cagr"]),num(m["sharpe"]),num(m["calmar"]),pct(m["max_drawdown"]),
                                       " / ".join(pct(b["segments"][y]["cagr"]) for y in ("Y1","Y2","Y3"))])+" |")
    lines.extend(["","同一信号设定下，相对动态 12 币的中位变化", "",
                  "| 本金 | 池宽 | Δ 独立 Sharpe | Δ 实际平均腿数 | Δ 实际平均敞口 pp |",
                  "|---:|---:|---:|---:|---:|"])
    for capital in map(str,CAPITALS):
        for width in (24,40):
            sh,legs,gross=matched_width(result,capital,width)
            lines.append(f"| {capital} | {width} | {delta(sh)} | {delta(legs)} | "
                         f"{delta(gross*100 if gross is not None else None)} |")
    lines.extend(["","固定目标总敞口与 6% 死区下，增加候选币不保证增加实成交腿数，"
                  "同币相关与排序后持仓门槛也使样本内 Sharpe 无需遵循 √N。"])
    lines.extend(["","## 2. 动态池与幸存者偏差边界","",
                  f"- 候选入口使用 QC-040 的 Binance USD-M 历史档案目录。名单按历史档案的可见日期与 USDT 永续标识确定，"
                  f"补回该新上市研究排除的 {meta['pre2021_listings']} 个 2019／2020 合约，"
                  f"没有用今天的交易所上架状态删币。收到 {meta['daily_roster_count']} 份有界日线响应，"
                  f"最终有 {n} 个含正成交额的 4H 合约，其中 {len(terminal)} 个在样本结束前至少七天已无正成交。"
                  "退潮、停牌、退市或换代码均可能产生末次成交，本研究以历史成交结束记录为准。",
                  f"- 每个调仓只用当时已完成的 4H 行，要求此前 180 根连续有真实正成交额，"
                  "同时实现已可交易至少 30 天。按 Binance quote asset volume 的 30 天求和排序，等额并列以币名排序。"
                  "当天未完成的日线只可用于离线粗筛覆盖的上界验证，不进入池排名、信号、价格和资金费流。"
                  f" [Binance 数据定义]({REFERENCE})",
                  f"- 已完成日线的滚动成交额 Top-{BROAD_FLOOR} 并集只用于确定下载范围，另加入研发单点名的历史合约和核心 12 币。"
                  f"用遗漏币 29 个整日成交额加两侧日成交额形成 4H 窗口保守上界，"
                  f"比对相应宽度的最后入池值。补拉可能改变 Top-40 的 {len(meta['volume_audit_additions'])} 币。",
                  f"- 档案目录存在数据商范围边界。日档请求未解决 {len(meta['daily_errors'])} 个合约，"
                  f"4H 请求未解决 {len(meta['price_errors'])} 个。日与 4H 成交额的对账差异共 "
                  f"{sum(row['daily_quote_volume_disagreements'] for row in meta['prices'].values())} 个币日。"
                  "遗漏上界未核证的调仓和档案覆盖边界逐条保存，结论限于已验证的 Binance USD-M 历史档案。",
                  "",
                  "| 池宽 | 完整池调仓次数 | 入池币并集 | 样本期末前停止成交的入池币 | 存在未下载上界竞争者的选池数 |",
                  "|---:|---:|---:|---|---:|"])
    for width,pool in universe.items():
        disappeared=", ".join(pool["terminal_names_in_pool"]) or "—"
        lines.append(f"| {width} | {pool['full_pool_rebalances']} | {pool['membership_count']} | {disappeared} | "
                     f"{len(pool['bound_not_certified'])} |")
    lines.extend(["","## 3. PBO 与硬晋级","",
                  "研发单的 8 个主变体对应 24／40 币各四种 14D／28D × 普通排名／BTC 残差组合。"
                  "动态 12 币四变体单独作为对照，额外计算全部 12 个变体共同搜索的敏感性。"
                  "10 块各 110 日、252 个 5 对 5 划分（样本末三日仅排除于 CSCV），"
                  "训练块选 Sharpe 最高，用互补块排名、对数几率和并列平均分配计算 PBO。"
                  "晋级要求宽池族独立搜索与合并两种配权搜索 PBO 均低于 30%。"
                  f" [CSCV 原论文]({qc.PBO_REFERENCE})",
                  "",
                  "| 本金 | PBO 样本族 | 独立 | 70/30 | 风险平价 | 两种配权合并搜索 |",
                  "|---:|---|---:|---:|---:|---:|"])
    for capital,groups in result["pbo"].items():
        for group,arms in groups.items():
            lines.append("| "+" | ".join([capital,group,*[pct(arms[m]["pbo"]) for m in ("solo","70/30","IVOL","both_modes")]])+" |")
    lines.extend(["",
                  "独立门槛为 Sharpe ≥ 0.7、至少两年净收益为正，Pearson ρ < 0.25。组合至少赢两年，"
                  "Sharpe 与 Calmar 的点估计均改善，且两者的配对 bootstrap 单侧 95% 增量下界均为正。"
                  "使用 1,200 次循环 20 日日收益区块抽样，bootstrap 的 Calmar 按日线回撤，"
                  "主表使用 4H 最大回撤。区间按单个比较计算，变体搜索另用 PBO 控制。"
                  "同一种配权须在两个本金档均合格才能统一晋级。", "",
                  "## 4. 物理可交易性与两种配权","",
                  "- X1 对多空各配同等美元份额并按倒数波动率分配，独立信号总敞口 60%。"
                  "普通排名用 14／28 天收益按 20 天波动率标准化。残差组以过去 60 天 BTC beta 去方向，"
                  "再在两组的重叠 beta 区间内调整组合使目标 BTC beta 为零。无可行重叠时停空。",
                  "- 调仓每 72 小时。使用下一根开盘执行，单边 10 bps 佣金、2.28 bps 滑点、"
                  "6% 单币死区和动态 $7 最低额。S2-D 仍按每日节拍调仓，"
                  "两档本金按已提升资金授权建模，$1,000／$3,000 均无原 $350 规模封顶。"
                  "目标净额精度达到浮点零，实成交受到死区、最小额与数量截整影响。"
                  "40 币每边八腿，等权目标仅 3.75%/腿，增资不能改变 6% 权重阈值。",
                  "- 70/30 是固定目标权重。50/50 风险平价是两路各承担一半波动风险预算，"
                  "用截至上一日的 60 个独立日收益估计权重（零波动或未预热退回 70/30）。"
                  "两个版本都净额轧差后才过同一套风险与执行，不把两个账户的净值事后相加。",
                  "- 8H 资金费使用 Binance 历史结算，秒内抖动映射到格点，非 8H 事件不参与。"
                  "缺失的持仓结算按对当时方向不利的 2 bps 收取，逐币、逐账本计数。"
                  "活跃行情缺失时停单并用最后可见价格临时估值，连续缺失六根才按最后标价劣化 5% 代理退出。"
                  "该退出是预先规定的缺失数据处理，真实退市结算价格未得到验证。",
                  "- 核心 12 币沿用归档 BingX 步长。其他能与 BingX 合约名匹配的币使用公开合约规则，"
                  "找不到规则的历史币用明示的步长代理，不因今天没有 BingX 规则而剔除。"
                  "最终 JSON 给出全部规则来源。Binance 历史价格适用于研究对照，不能确认 BingX 的实际滑点或历史可交易性。",
                  "", "## 5. 独立年度账本与组合门槛",""])
    for capital,rows in result["results"].items():
        lines.extend([f"### {capital} USDT · 独立","",
                      "| 变体 | 时段 | CAGR | Sharpe | Calmar | 回撤 | 年换手 | 平均敞口 | 平均绝对净敞口 | 资金费 USDT | ρ | BTC β |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key,row in rows.items():
            for year,v in row["solo"]["segments"].items():
                cells=[key,year,pct(v["cagr"]),num(v["sharpe"]),num(v["calmar"]),pct(v["max_drawdown"]),
                       num(v["annual_turnover"]),pct(v["avg_gross_exposure"]),pct(v["mean_abs_net_exposure"]),
                       num(v["funding_pnl_usd"]),num(v["correlation_to_s2d"]),num(v["beta_btc_daily"])]
                lines.append("| "+" | ".join(cells)+" |")
        lines.extend(["",f"### {capital} USDT · 组合","",
                      "| 变体 | 配权 | CAGR | Sharpe | ΔSharpe | Calmar | ΔCalmar | 回撤 | 胜出年 | 单侧下界 ΔSharpe / ΔCalmar | 未通过的门槛 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"])
        for key,row in rows.items():
            for mode in qc.MODES:
                v=row[mode]["segments"]["FULL"]
                g=verdict[key][capital][mode]
                fail="、".join(k for k,ok in g["gates"].items() if not ok) or "全部通过"
                bound=[g["bootstrap"][s]["one_sided_95pct_lower"] for s in ("sharpe","calmar")]
                cells=[key,mode,pct(v["cagr"]),num(v["sharpe"]),delta(g["delta_sharpe"]),num(v["calmar"]),
                       delta(g["delta_calmar"]),pct(v["max_drawdown"]),f"{g['wins']}/3"," / ".join(map(delta,bound)),
                       fail if not key.startswith("N12") else "12 币对照 · "+fail]
                lines.append("| "+" | ".join(cells)+" |")
        lines.append("")
    lines.extend(["## 6. 复跑与限制","",
                  "脚本复用 QC-057 的物理委托和 QC-059 的剥离 beta、风险平价与 CSCV。"
                  "归档补充只创建于 data/research_cache/qc061，报告包含逐调仓成分、近似终止处置、全部日收益和完整 CSCV 排名。"
                  "python -B scripts/qc061_wide_universe_x1_study.py --self-check 验证截止边界和配权。"
                  "全量复跑默认为独占新建报告，可用 --output-directory 指向一个空目录。", ""])
    return "\n".join(lines)


def self_check():
    assert len(variants())==12 and sum(v.width>12 for v in variants())==8
    assert len(GRID)==6618 and GRID[-1]<END and GRID[-1]+BAR==END and len(DAILY)==1103
    assert epochs(pd.Timestamp("2025-06-07T00:00Z"),END)[1]==END_EPOCH-1
    try:
        epochs(START,END+BAR)
    except ValueError:
        pass
    else:
        raise AssertionError("post-cutoff URL should be rejected")
    p0=np.ones(len(DAILY))*.001+np.sin(np.arange(len(DAILY)))*.002
    w=qc.inverse_vol(p0,p0*2.)
    assert np.allclose(w[:60],.30) and np.allclose(w[60:],1/3)
    ix=np.stack([np.arange(len(DAILY))]*2)
    flat=pnl_bootstrap(p0,p0,ix)
    assert all(v["one_sided_95pct_lower"]==0 for v in flat.values())
    print("QC-061 self-check PASS",flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--processes",type=int,default=min(6,os.cpu_count() or 1))
    parser.add_argument("--stage",choices=("daily","prices","run"),default="run")
    parser.add_argument("--output-directory",type=Path,default=ROOT/"reports")
    parser.add_argument("--self-check",action="store_true")
    parser.add_argument("--render-only",action="store_true")
    parser.add_argument("--refine-current-run",action="store_true")
    args=parser.parse_args(argv)
    self_check()
    if args.self_check:
        return 0
    if args.workers<1 or args.processes<1:
        parser.error("positive worker counts required")
    if args.stage=="daily":
        daily,errors=fetch_daily_stage(args.workers)
        print(f"QC-061 historical daily: {len(daily)} resolved and {len(errors)} unresolved",flush=True)
        return bool(errors)
    if args.stage=="prices":
        market_stage(args.workers)
        return 0
    path=args.output_directory/f"{REPORT}.json"
    markdown=path.with_suffix(".md")
    if args.render_only:
        content=report(json.loads(path.read_text(encoding="utf-8")))
        with markdown.open("x",encoding="utf-8",newline="\n") as f:
            f.write(content)
        return 0
    if args.refine_current_run:
        if args.output_directory.resolve()!=(ROOT/"reports") or not path.is_file() or not markdown.is_file():
            parser.error("--refine-current-run requires the freshly produced QC-061 reports")
        previous=json.loads(path.read_text(encoding="utf-8"))
        if previous["method"]["start"]!=START.isoformat() or len(previous["variants"])!=12:
            raise ValueError("Existing report is outside this QC-061 run")
    elif path.exists() or markdown.exists():
        raise FileExistsError(path)
    started=perf_counter()
    results=build(args.workers,args.processes)
    js=json.dumps(results,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    md=report(json.loads(js))
    for file,content in ((path,js+"\n"),(markdown,md)):
        with file.open("w" if args.refine_current_run else "x",encoding="utf-8",newline="\n") as f:
            f.write(content)
    print(f"QC-061: completed 74 books in {perf_counter()-started:.1f}s",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
