"""Read-only QuantCore ledger sampling and prospective 4H decay statistics."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

BAR = timedelta(hours=4)
YEAR = 2190
PAPER = {
    "3A": "tier3a_balanced_ls_swap", "Top4": "tier1_conservative_top4_spot",
    "1A": "tsmom_multispeed", "S2-D": "tsmom_cov_vol_target",
    "BLEND-85-15": "tsmom_cov_oi_blend", "P3-RMT": "tsmom_cov_rmt",
}
CANARY = {
    "1A": "quantcore_live.db", "S2-D": "quantcore_live_s2d.db",
    "BLEND-85-15": "quantcore_live_blend8515.db",
}


def stamp(value):
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(dt, datetime) or dt.tzinfo is None:
        raise ValueError("Expected timezone-aware UTC observation")
    return dt.astimezone(timezone.utc)


def number(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a market number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("Nonfinite observation")
    return numeric


def _identity(path):
    if path.is_symlink():
        raise ValueError("SQLite source or sidecar cannot be a symbolic link")
    try:
        meta = path.stat()
    except FileNotFoundError:
        return None
    if not path.is_file():
        raise ValueError("SQLite input must be a regular file")
    return meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns


@contextmanager
def readonly_ledger(path):
    """Copy the stable DB and any WAL so the source never acquires SQLite sidecars."""
    path = Path(path)
    resolved = path.resolve()
    for candidate in (path, resolved):
        names = [name.casefold() for name in candidate.parts]
        if (any(p == ".env" or p.startswith(".env.") for p in names)
                or ("notes" in names and "claude" in names)):
            raise ValueError("Unexpected private SQLite path")
    if path.is_symlink() or resolved.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError("Expected local SQLite ledger")
    paths = (resolved, Path(str(resolved) + "-wal"), Path(str(resolved) + "-journal"))
    with TemporaryDirectory(prefix="qc055-sqlite-") as work:
        copy = Path(work) / "ledger.db"
        copied_wal = Path(str(copy) + "-wal")
        for _ in range(3):
            before = tuple(map(_identity, paths))
            if before[0] is None:
                raise FileNotFoundError("Ledger is unavailable")
            if before[2] is not None:
                continue
            try:
                shutil.copyfile(paths[0], copy)
                if before[1] is not None:
                    shutil.copyfile(paths[1], copied_wal)
                else:
                    copied_wal.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            if before == tuple(map(_identity, paths)):
                break
        else:
            raise OSError("Ledger changed during the read-only snapshot")
        with closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            yield conn


def snapshot_schema(conn):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in ("snapshots", "equity_snapshots"):
        if table in tables:
            cols = {r[1] for r in conn.execute(
                "PRAGMA table_info(snapshots)" if table == "snapshots" else "PRAGMA table_info(equity_snapshots)"
            )}
            if {"run_id", "timestamp", "equity_usd"}.issubset(cols):
                return table, cols
    raise ValueError("No compatible ledger snapshot table")


def snapshots(conn, run_id, *, positions=False):
    table, cols = snapshot_schema(conn)
    extra = ", cash_usd, positions_json" if positions else ""
    if positions and not {"cash_usd", "positions_json"}.issubset(cols):
        raise ValueError("Ledger has no position data")
    # Table/column names come from a fixed allowlist; run IDs are bound parameters.
    query = f"SELECT timestamp, equity_usd{extra} FROM {table} WHERE run_id = ?"
    rows = sorted(conn.execute(query, (run_id,)), key=lambda r: stamp(r["timestamp"]))
    result = {}
    for row in rows:
        at = stamp(row["timestamp"])
        if table == "snapshots":
            at += BAR  # Native QuantCore snapshots are indexed by bar open.
        if at in result:
            raise ValueError("Duplicate ledger snapshot")
        result[at] = row
    return result


@dataclass(frozen=True)
class Reference:
    sharpe_ann: float = 1.20
    vol_ann: float = .22

    def __post_init__(self):
        if number(self.sharpe_ann) <= 0 or number(self.vol_ann) <= 0:
            raise ValueError("Frozen reference Sharpe and volatility must be positive")


def assess_equity(observations, reference=Reference()):
    points = [(stamp(t), number(v)) for t, v in observations]
    if any(right[0] - left[0] != BAR for left, right in zip(points, points[1:])):
        raise ValueError("Equity history must contain consecutive closed 4H observations")
    if any(v <= 0 for _, v in points):
        raise ValueError("Nonpositive equity requires manual ledger review")
    mu = reference.sharpe_ann * reference.vol_ann / YEAR
    sd = reference.vol_ann / math.sqrt(YEAR)
    shift = mu / sd
    upper, lower = math.log(.90 / .05), math.log(.10 / .95)
    cusum = llr = 0.0
    decision = "INCONCLUSIVE"
    decision_bar = None
    returns = []
    peak = points[0][1] if points else 0
    underwater = longest = 0
    dd = 0.0
    for i, (at, equity) in enumerate(points):
        if equity >= peak:
            peak = equity
            underwater = 0
        else:
            underwater += 1
        longest = max(longest, underwater)
        dd = 1 - equity / peak
        if not i:
            continue
        ret = equity / points[i-1][1] - 1
        returns.append(ret)
        z = (ret - mu) / sd
        cusum = max(0., cusum - z - .5)
        if decision == "INCONCLUSIVE":
            llr += -shift * z - shift**2 / 2
            if i + 1 >= 30:
                if llr >= upper:
                    decision, decision_bar = "REJECT_DECAY", at.isoformat()
                elif llr <= lower:
                    decision, decision_bar = "ACCEPT_HEALTHY", at.isoformat()
    recent = returns[-180:]
    rolling_sharpe = None
    if len(recent) == 180:
        mean = math.fsum(recent) / 180
        vol = math.sqrt(math.fsum((r - mean)**2 for r in recent) / 179)
        if vol > 0:
            rolling_sharpe = mean / vol * math.sqrt(YEAR)
    trailing = points[-1][1] / points[max(0, len(points)-181)][1] - 1 if points else None
    percentile = None
    if returns:
        n = len(returns)
        log_growth = math.log(points[-1][1] / points[0][1])
        center = (mu - sd**2 / 2) * n
        percentile = .5 * math.erfc(-(log_growth - center) / (sd * math.sqrt(n * 2)))
    reasons = []
    if len(points) < 30:
        status = "WARMUP"
        reasons.append("完整 4H 快照不足 30 根")
    else:
        if cusum >= 6:
            reasons.append("下行 CUSUM 达红灯")
        elif cusum >= 4:
            reasons.append("下行 CUSUM 达黄灯")
        if decision == "REJECT_DECAY":
            reasons.append("SPRT 拒绝健康参考收益")
        status = ("RED" if cusum >= 6 or decision == "REJECT_DECAY"
                  else "YELLOW" if cusum >= 4 else "GREEN")
        if not reasons:
            reasons.append("序贯统计未触及退化阈值")
    return {"status": status, "reasons": reasons, "bars": len(points), "cusum": cusum,
            "sprt_llr": llr, "sprt_decision": decision, "sprt_decision_close_utc": decision_bar,
            "sprt_bounds": [lower, upper], "rolling_return_30d": trailing,
            "rolling_sharpe_30d": rolling_sharpe, "drawdown": dd if points else None,
            "underwater_days": underwater / 6, "longest_underwater_days": longest / 6,
            "equity_percentile": percentile, "last_close_utc": points[-1][0].isoformat() if points else None}


def execution_shortfall(conn, run_id, latest):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if latest is None or not {"fills", "orders"}.issubset(tables):
        return None
    start = latest - timedelta(days=60)
    values = ([], [])
    for at, bps in conn.execute(
        """SELECT f.timestamp, f.implementation_shortfall_bps FROM fills f
        JOIN orders o USING(client_order_id) WHERE o.run_id=?
        AND julianday(f.timestamp) BETWEEN julianday(?) AND julianday(?)""",
        (run_id, start.isoformat(), latest.isoformat()),
    ):
        when = stamp(at)
        if start <= when <= latest:
            values[int(when >= latest - timedelta(days=30))].append(number(bps))
    previous, recent = (math.fsum(v) / len(v) if v else None for v in values)
    return {"prior_n": len(values[0]), "recent_n": len(values[1]), "prior_bps": previous, "recent_bps": recent,
            "delta_bps": recent - previous if None not in (recent, previous) else None}


def ledger_report(conn, run_id, reference=Reference()):
    series = snapshots(conn, run_id)
    row = assess_equity([(t, r["equity_usd"]) for t, r in series.items()], reference)
    row["execution_shortfall"] = execution_shortfall(conn, run_id, max(series, default=None))
    return row
