"""Three-tier Purged OOS & 1x/2x cost comparison on real BingX 4H Spot & Swap data."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyarrow.parquet as pq
import yaml

from quantcore.analytics.metrics import (
    append_trial_registry,
    compute_metrics,
    deflated_sharpe_ratio,
    oos_trial_details,
)
from quantcore.core.types import RiskConfig, VenueCostConfig
from quantcore.data.bingx_feed import BingXFeed
from quantcore.data.store import ParquetStore
from quantcore.engine.runner import EngineResult, PortfolioEngine
from quantcore.execution.simulated import SimulatedBroker
from quantcore.strategies.base import BaseStrategy
from quantcore.strategies.cross_momentum import CrossSectionalMomentumStrategy
from quantcore.strategies.mean_reversion import PortfolioAllocator, RegimeMeanReversionStrategy
from quantcore.strategies.trend_vol_target import TrendVolTargetStrategy
from quantcore.strategies.tsmom_cov_oi_blend import BLEND_TIER, FROZEN_RESEARCH_SHA256, CovOIBlendStrategy
from quantcore.strategies.tsmom_cov_rmt import RMT_TIER, TsmomCovRmtStrategy
from quantcore.strategies.tsmom_cov_vol_target import CovVolTargetTSMOMStrategy
from quantcore.strategies.tsmom_multispeed import MultiSpeedTSMOMStrategy


class BuyAndHoldStrategy(BaseStrategy):
    """Benchmark 100% long BTC buy-and-hold."""

    def __init__(self, symbol: str) -> None:
        self.name = f"bh_{symbol}"
        self.symbol = symbol

    def compute_targets(self, history: dict[str, pd.DataFrame], bar_ts: pd.Timestamp) -> dict[str, float]:
        return {self.symbol: 1.0} if self.symbol in history else {}

S2D_TIER = CovVolTargetTSMOMStrategy.name


def _strategy_parameters(value: Any) -> Any:
    if isinstance(value, CovOIBlendStrategy):
        return {
            "class": type(value).__qualname__,
            "parameters": {
                "core": _strategy_parameters(value.core), "fast_share": value.fast_share,
                "slow_rebalance_bars": value.slow_rebalance_bars,
                "frozen_research_sha256": FROZEN_RESEARCH_SHA256,
            },
        }
    if isinstance(value, BaseStrategy):
        parameters = vars(value).copy()
        if isinstance(value, (CovVolTargetTSMOMStrategy, TsmomCovRmtStrategy)):
            parameters.update({name: getattr(value, name) for name in (
                "target_portfolio_ann_vol", "covariance_bars",
                "max_scale", "max_weight", "max_gross", "backtest_history_bars",
            )})
        if isinstance(value, CovVolTargetTSMOMStrategy):
            parameters["shrinkage"] = value.shrinkage
        return {
            "class": type(value).__qualname__,
            "parameters": {key: _strategy_parameters(item) for key, item in parameters.items()},
        }
    if isinstance(value, (list, tuple)):
        return [_strategy_parameters(item) for item in value]
    return value


def tier_configuration(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "tier_id": spec["id"], "strategy": _strategy_parameters(spec["strategy"]),
        "symbols": list(spec["symbols"]), "risk": spec["risk"].model_dump(mode="json"),
        "costs": spec["costs"].model_dump(mode="json"), "is_swap": spec["is_swap"],
    }


def build_tier_specs(top4_spot: list[str], top12_spot: list[str], top12_swap: list[str]) -> list[dict[str, Any]]:
    """Pre-registered tier specifications (no post-hoc parameter fitting)."""
    return [
        {
            "id": "benchmark_btc_bh",
            "label": "Benchmark: BTC Spot Buy & Hold",
            "symbols": [top4_spot[0]],
            "is_swap": False,
            "strategy": BuyAndHoldStrategy(top4_spot[0]),
            "risk": RiskConfig(
                initial_capital_usd=1000.0,
                max_single_asset_weight=1.0,
                max_gross_exposure=1.0,
                max_net_exposure=1.0,
                allow_short=False,
                min_order_notional_usd=10.0,
                rebalance_deadband_weight=0.05,
                max_daily_loss_pct=0.99,
                max_trailing_drawdown_pct=0.99,
                max_hard_drawdown_pct=0.99,
            ),
            "costs": VenueCostConfig(maker_fee=0.0010, taker_fee=0.0010, slippage_bps=2.0),
        },
        {
            "id": "tier1_conservative_top4_spot",
            "label": "Tier 1: Conservative Top-4 Spot",
            "symbols": top4_spot,
            "is_swap": False,
            "strategy": PortfolioAllocator(
                [
                    (
                        TrendVolTargetStrategy(
                            lookbacks=(18, 54, 108, 216),
                            vol_lookback=42,
                            target_ann_vol=0.45,
                            allow_short=False,
                            max_weight_per_asset=0.45,
                        ),
                        0.65,
                    ),
                    (
                        CrossSectionalMomentumStrategy(
                            fast_lookback=36,
                            slow_lookback=120,
                            top_k=2,
                            allow_short=False,
                            target_gross=1.0,
                        ),
                        0.35,
                    ),
                ],
                name="tier1_top4_spot",
            ),
            "risk": RiskConfig(
                initial_capital_usd=1000.0,
                max_single_asset_weight=0.45,
                max_gross_exposure=1.0,
                max_net_exposure=1.0,
                allow_short=False,
                min_order_notional_usd=20.0,
                rebalance_deadband_weight=0.06,
                rebalance_every_n_bars=6,
                max_daily_loss_pct=0.06,
                max_trailing_drawdown_pct=0.22,
                cooldown_bars_after_halt=18,
            ),
            "costs": VenueCostConfig(maker_fee=0.0010, taker_fee=0.0010, slippage_bps=5.0),
        },
        {
            "id": "tier2_elastic_top12_spot",
            "label": "Tier 2: High-Elasticity Top-12 Spot",
            "symbols": top12_spot,
            "is_swap": False,
            "strategy": PortfolioAllocator(
                [
                    (
                        CrossSectionalMomentumStrategy(
                            fast_lookback=36,
                            slow_lookback=120,
                            top_k=3,
                            allow_short=False,
                            target_gross=1.0,
                        ),
                        0.50,
                    ),
                    (
                        TrendVolTargetStrategy(
                            lookbacks=(12, 36, 72, 168),
                            vol_lookback=42,
                            target_ann_vol=0.65,
                            allow_short=False,
                            max_weight_per_asset=0.50,
                        ),
                        0.35,
                    ),
                    (
                        RegimeMeanReversionStrategy(
                            regime_ema_bars=180,
                            z_lookback=24,
                            entry_z=1.75,
                            allow_short=False,
                            max_weight_per_asset=0.25,
                        ),
                        0.15,
                    ),
                ],
                name="tier2_top12_spot",
            ),
            "risk": RiskConfig(
                initial_capital_usd=1000.0,
                max_single_asset_weight=0.50,
                max_gross_exposure=1.0,
                max_net_exposure=1.0,
                allow_short=False,
                min_order_notional_usd=20.0,
                rebalance_deadband_weight=0.06,
                rebalance_every_n_bars=6,
                max_daily_loss_pct=0.08,
                max_trailing_drawdown_pct=0.30,
                cooldown_bars_after_halt=18,
            ),
            "costs": VenueCostConfig(maker_fee=0.0010, taker_fee=0.0010, slippage_bps=5.0),
        },
        {
            "id": "tier3a_balanced_ls_swap",
            "label": "Tier 3A: Balanced 1.2x Long/Short Swap (Top-12)",
            "symbols": top12_swap,
            "is_swap": True,
            "strategy": PortfolioAllocator(
                [
                    (
                        TrendVolTargetStrategy(
                            lookbacks=(18, 54, 108, 216),
                            vol_lookback=42,
                            target_ann_vol=0.55,
                            allow_short=True,
                            max_weight_per_asset=0.40,
                        ),
                        0.45,
                    ),
                    (
                        CrossSectionalMomentumStrategy(
                            fast_lookback=36,
                            slow_lookback=120,
                            top_k=3,
                            bottom_k=2,
                            allow_short=True,
                            target_gross=1.20,
                        ),
                        0.40,
                    ),
                    (
                        RegimeMeanReversionStrategy(
                            regime_ema_bars=180,
                            z_lookback=24,
                            entry_z=1.80,
                            allow_short=True,
                            max_weight_per_asset=0.20,
                        ),
                        0.15,
                    ),
                ],
                name="tier3a_balanced_ls_swap",
            ),
            "risk": RiskConfig(
                initial_capital_usd=1000.0,
                max_single_asset_weight=0.40,
                max_gross_exposure=1.20,
                max_net_exposure=1.00,
                allow_short=True,
                min_order_notional_usd=20.0,
                rebalance_deadband_weight=0.06,
                rebalance_every_n_bars=6,
                max_daily_loss_pct=0.07,
                max_trailing_drawdown_pct=0.25,
                cooldown_bars_after_halt=18,
            ),
            "costs": VenueCostConfig(
                maker_fee=0.0002,
                taker_fee=0.0005,
                slippage_bps=2.5,
                funding_rate_8h_default=0.00008,
            ),
        },
        {
            "id": "tier3b_elastic_ls_swap",
            "label": "Tier 3B: High-Elasticity 1.8x Long/Short Swap (Top-12)",
            "symbols": top12_swap,
            "is_swap": True,
            "strategy": PortfolioAllocator(
                [
                    (
                        TrendVolTargetStrategy(
                            lookbacks=(12, 36, 72, 168),
                            vol_lookback=42,
                            target_ann_vol=0.80,
                            allow_short=True,
                            max_weight_per_asset=0.50,
                        ),
                        0.45,
                    ),
                    (
                        CrossSectionalMomentumStrategy(
                            fast_lookback=36,
                            slow_lookback=120,
                            top_k=3,
                            bottom_k=2,
                            allow_short=True,
                            target_gross=1.80,
                        ),
                        0.40,
                    ),
                    (
                        RegimeMeanReversionStrategy(
                            regime_ema_bars=180,
                            z_lookback=24,
                            entry_z=1.80,
                            allow_short=True,
                            max_weight_per_asset=0.25,
                        ),
                        0.15,
                    ),
                ],
                name="tier3b_elastic_ls_swap",
            ),
            "risk": RiskConfig(
                initial_capital_usd=1000.0,
                max_single_asset_weight=0.50,
                max_gross_exposure=1.80,
                max_net_exposure=1.30,
                allow_short=True,
                min_order_notional_usd=20.0,
                rebalance_deadband_weight=0.06,
                rebalance_every_n_bars=6,
                max_daily_loss_pct=0.09,
                max_trailing_drawdown_pct=0.35,
                cooldown_bars_after_halt=18,
            ),
            "costs": VenueCostConfig(
                maker_fee=0.0002,
                taker_fee=0.0005,
                slippage_bps=2.5,
                funding_rate_8h_default=0.00008,
            ),
        },
    ]


def build_paper_tier_specs(
    top4_spot: list[str], top12_spot: list[str], top12_swap: list[str],
) -> list[dict[str, Any]]:
    specs = build_tier_specs(top4_spot, top12_spot, top12_swap)
    baseline = next(spec for spec in specs if spec["id"] == "tier3a_balanced_ls_swap")
    return [*specs, {
        "id": "tsmom_multispeed",
        "label": "Candidate 1A: Multi-Speed TSMOM Top-12 Swap",
        "symbols": top12_swap,
        "is_swap": True,
        "strategy": MultiSpeedTSMOMStrategy(),
        "risk": baseline["risk"],
        "costs": baseline["costs"],
    }, {
        "id": S2D_TIER,
        "label": "Candidate S2-D: Covariance-Scaled Multi-Speed TSMOM Top-12 Swap",
        "symbols": top12_swap,
        "is_swap": True,
        "strategy": CovVolTargetTSMOMStrategy(),
        "risk": baseline["risk"],
        "costs": baseline["costs"],
    }, {
        "id": BLEND_TIER,
        "label": "BLEND-85-15: S2-D + S3-B2 OI",
        "symbols": top12_swap,
        "is_swap": True,
        "strategy": CovOIBlendStrategy(),
        "risk": baseline["risk"],
        "costs": baseline["costs"],
    }, {
        "id": RMT_TIER,
        "label": "Shadow P3: Marchenko-Pastur covariance-denoised S2-D Top-12 Swap",
        "symbols": top12_swap,
        "is_swap": True,
        "strategy": TsmomCovRmtStrategy(),
        "risk": baseline["risk"],
        "costs": baseline["costs"],
    }]


def generate_html_tearsheet(
    curves: dict[str, pd.DataFrame],
    oos_split_utc: str,
    output_path: Path,
) -> None:
    """Create interactive Plotly equity curve + underwater drawdown HTML tearsheet."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=("Equity Curve ($1,000 Initial Capital, 1x Real BingX Costs)", "Underwater Drawdown (%)"),
    )
    for label, df in curves.items():
        if df.empty:
            continue
        ts = pd.to_datetime(df["timestamp"], utc=True)
        eq = df["equity_usd"]
        dd = -(df["drawdown_pct"] * 100.0)
        fig.add_trace(go.Scatter(x=ts, y=eq, name=label, mode="lines"), row=1, col=1)
        fig.add_trace(
            go.Scatter(x=ts, y=dd, name=f"{label} DD", mode="lines", showlegend=False),
            row=2,
            col=1,
        )

    fig.add_vline(x=oos_split_utc, line_dash="dash", line_color="orange")
    fig.update_layout(
        template="plotly_dark",
        title="QuantCore BingX 4H Multi-Tier Comparison (Dashed Line = Purged OOS Start)",
        height=760,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Equity (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def write_reproducibility_manifest(
    report_path: Path,
    trial_counts: dict[str, int],
    config_hashes: list[str],
    funding_paths: dict[str, Path],
) -> dict[str, Any]:
    """Write a deterministic manifest from explicit local inputs."""
    funding = {}
    for symbol, path in sorted(funding_paths.items()):
        try:
            source = path.open("rb")
        except FileNotFoundError:
            funding[symbol] = {"rows": 0, "sha256": None}
            continue
        with source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            source.seek(0)
            rows = pq.read_metadata(source).num_rows
        funding[symbol] = {"rows": rows, "sha256": digest}

    manifest = {
        "trials_raw": trial_counts["trials_raw"],
        "trials_dedup": trial_counts["trials_dedup"],
        "config_hashes": sorted(set(config_hashes)),
        "funding": funding,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=report_path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(manifest, indent=2) + "\n")
    try:
        temporary.replace(report_path)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def run_tier_comparison(
    universe_path: Path = Path("configs/universe.yaml"),
    start_download: str = "2023-01-01",
    eval_start: str = "2023-07-01",
    is_end: str = "2025-05-31",
    oos_start: str = "2025-06-08",  # 7-day purged embargo gap
    report_dir: Path = Path("reports"),
    sync: bool = True,
    oos_end: str = "2026-11-28",
    funding_sync: dict[str, Any] | None = None,
    registry_path: Path = Path("experiments/trials.jsonl"),
) -> dict[str, Any]:
    """Download real BingX 4H Spot & Swap data and run 3-tier IS/OOS + 1x/2x cost comparison."""
    cfg = yaml.safe_load(universe_path.read_text(encoding="utf-8"))
    top12_swap: list[str] = cfg["top12_swap"]
    top4_swap: list[str] = top12_swap[:4]

    store = ParquetStore(Path("data"))
    feed = BingXFeed(store=store)

    # Note: BingX Spot 4H API retains ~1 year (2025-12..present), whereas BingX Swap 4H API
    # retains ~3.9 years (2023-01..present, 0 gaps). We use the full 3.9-year BingX 4H price
    # series for strict apples-to-apples IS/OOS comparison, while applying exact Spot rules
    # (10bps fee + 5bps slip, long-only, 0 funding) to Tier 1/2 and Swap rules (5bps fee +
    # 2.5bps slip, long/short, 8h funding) to Tier 3A/3B.
    data_map: dict[str, pd.DataFrame] = {}
    funding_map: dict[str, pd.DataFrame] = {}
    data_meta: dict[str, Any] = {}
    sync_diagnostics = dict(funding_sync or {})
    oos_last_open = pd.to_datetime(oos_end, utc=True).normalize() + pd.Timedelta(hours=20)
    oos_first_open = pd.to_datetime(oos_start, utc=True)
    expected_bars = pd.date_range(oos_first_open, oos_last_open, freq="4h")
    expected_funding = expected_bars[expected_bars.hour % 8 == 0]

    for sym in top12_swap:
        try:
            if sync or not store.ohlcv_path("bingx", sym, "4h").exists():
                rep = feed.sync_ohlcv(sym, "4h", start_utc=start_download)
                data_map[sym] = store.load_ohlcv("bingx", sym, "4h")
                data_meta[sym] = {
                    "rows": rep.rows,
                    "start": rep.start_utc[:10],
                    "end": rep.end_utc[:10],
                    "gaps": rep.gap_count,
                }
            else:
                df = store.load_ohlcv("bingx", sym, "4h")
                data_map[sym] = df
                data_meta[sym] = {
                    "rows": len(df),
                    "start": str(df["timestamp"].iloc[0])[:10],
                    "end": str(df["timestamp"].iloc[-1])[:10],
                    "gaps": 0,
                }
            # Sync or load REAL BingX historical 8h funding rates
            if sync:
                sync_diagnostics[sym] = feed.sync_funding_history(sym, start_utc="2025-06-01")
            fdf = store.load_funding("bingx", sym)
            if fdf is not None and not fdf.empty:
                funding_map[sym] = fdf
                data_meta[sym]["funding_rows"] = int(len(fdf))
                data_meta[sym]["funding_start"] = str(fdf["timestamp"].iloc[0])[:10]
                data_meta[sym]["funding_mean_8h_bps"] = round(float(fdf["funding_rate"].mean() * 10_000.0), 3)
            else:
                data_meta[sym]["funding_rows"] = 0
        except Exception as exc:
            data_meta[sym] = {"error": str(exc)}

    for sym in top12_swap:
        frame = data_map.get(sym)
        available = pd.DatetimeIndex(frame["timestamp"]) if frame is not None else pd.DatetimeIndex([])
        missing = expected_bars.difference(available)
        if len(missing):
            raise RuntimeError(f"{sym} is missing {len(missing)} frozen OOS bars; first is {missing[0]}")
        fdf = funding_map.get(sym)
        actual = pd.DatetimeIndex(fdf["timestamp"]) if fdf is not None else pd.DatetimeIndex([])
        covered = len(expected_funding.intersection(actual))
        data_meta[sym].update(
            oos_funding_observed=covered,
            oos_funding_expected=len(expected_funding),
            oos_funding_coverage_pct=round(covered / len(expected_funding) * 100, 2),
            funding_sync=sync_diagnostics.get(sym),
        )

    top4_avail = [s for s in top4_swap if s in data_map]
    top12_avail = [s for s in top12_swap if s in data_map]

    specs = build_tier_specs(top4_avail, top12_avail, top12_avail)
    rows_out: list[dict[str, Any]] = []
    full_curves: dict[str, pd.DataFrame] = {}
    oos_daily_returns_by_id: dict[str, list[float]] = {}

    for spec in specs:
        sub_data = {s: data_map[s] for s in spec["symbols"] if s in data_map}
        tier_entry: dict[str, Any] = {
            "id": spec["id"],
            "label": spec["label"],
            "n_symbols": len(sub_data),
            "is_swap": spec["is_swap"],
        }

        for cost_mult in (1.0, 2.0):
            costs = spec["costs"].model_copy(update={"cost_multiplier": cost_mult})
            for split_name, s_utc, e_utc in (
                ("full", eval_start, None),
                ("is", eval_start, is_end),
                ("oos", oos_start, oos_last_open.isoformat()),
            ):
                broker = SimulatedBroker(costs)
                engine = PortfolioEngine(
                    run_id=f"{spec['id']}_{split_name}_{int(cost_mult)}x",
                    strategy=spec["strategy"],
                    risk_config=spec["risk"],
                    broker=broker,
                    is_swap=spec["is_swap"],
                    default_funding_rate_8h=costs.funding_rate_8h_default,
                )
                res: EngineResult = engine.run_backtest(
                    sub_data,
                    start_utc=s_utc,
                    end_utc=e_utc,
                    funding_data=funding_map if spec["is_swap"] else None,
                )
                m = compute_metrics(res)
                key = f"{split_name}_{int(cost_mult)}x"
                tier_entry[key] = {k: v for k, v in m.items() if not k.startswith("_")}
                if spec["is_swap"]:
                    tier_entry[key]["funding_fallback"] = engine.funding_fallback

                if split_name == "full" and cost_mult == 1.0:
                    full_curves[spec["label"]] = res.snapshots
                if split_name == "oos":
                    if cost_mult == 1.0:
                        oos_daily_returns_by_id[spec["id"]] = m.get("_daily_returns", [])
                    append_trial_registry(
                        m,
                        metadata={
                            "study": "tier_comparison_v1", "split": "oos",
                            "start_utc": oos_first_open.isoformat(),
                            "end_utc": oos_last_open.isoformat(),
                            "cost_mult": cost_mult, **tier_configuration(spec),
                        },
                        registry_path=registry_path,
                    )
        rows_out.append(tier_entry)

    counts, all_oos_sharpes, config_hashes = oos_trial_details(oos_start, oos_end, registry_path)
    n_trials = counts["dsr_n_trials"]
    for entry in rows_out:
        drets = oos_daily_returns_by_id.get(entry["id"], [])
        dsr = deflated_sharpe_ratio(np.array(drets, dtype=float), all_oos_sharpes, n_trials=n_trials)
        entry["oos_1x"]["dsr_prob"] = round(dsr, 4) if dsr is not None else None

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": "4h",
        "splits": {
            "full_start": eval_start,
            "is_window": f"{eval_start}..{is_end}",
            "purged_embargo": f"{is_end}..{oos_start} (7d)",
            "oos_window": f"{oos_start}..{oos_end}",
        },
        "data_coverage": data_meta,
        "oos_trials": counts,
        "tiers": rows_out,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "tier_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    generate_html_tearsheet(full_curves, oos_start, report_dir / "tier_comparison.html")

    md_lines = [
        "# QuantCore 三档组合 Purged OOS 与 1x/2x 成本对比报告（BingX 真实 4H 行情）",
        "",
        f"- 生成时间 (UTC): `{report['generated_utc']}`",
        f"- 初始模拟本金: `$1,000` | 最小下单额: `$20`（对齐 BingX `ETH/USDT:USDT` 实测 `$16.47` 门槛）",
        f"- 区间切分: 全段 `{eval_start}..最新` | 样本内 IS `{eval_start}..{is_end}` | 7天净化隔离带 | **已冻结 OOS `{oos_start}..{oos_end}`**",
        f"- 成本口径: 现货 `10bps fee + 5bps slip`；永续合约 `5bps fee + 2.5bps slip` + **BingX 实盘历史 8h 资金费率**（缺口时段回退 `0.8bps/8h`）",
        f"- 治理与偏差声明: ① `top12` 币种池按 2026 年市值/流动性选定，2023–2026 回测含**幸存者/后视偏差**（Top-4 `BTC/ETH/SOL/BNB` 偏差较小）；② `2025-06-08..2026-11-28` 已标记为**已开封半盲集**（见 `configs/research_freeze.yaml`），禁止继续拿该段调参；③ DSR 采用同一冻结窗口的累计去重记录。",
        "",
        f"- `trials_raw` {counts['trials_raw']} · `trials_dedup` {counts['trials_dedup']} · `dsr_n_trials` {n_trials}",
        "",
        "## 1. 冻结样本外（Purged OOS, 1x 成本 vs 2x 压测）",
        "",
        "| 档位 | OOS 1x 终值 | OOS 1x 年化% | OOS 1x Sharpe | OOS 1x 最大回撤% | OOS 2x 年化% | OOS 2x Sharpe | 年换手(倍) | 费用+资金费($) | DSR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in rows_out:
        o1 = t["oos_1x"]
        o2 = t["oos_2x"]
        dsr_s = f"{o1['dsr_prob']:.2f}" if o1.get("dsr_prob") is not None else "—"
        net_cost = o1.get("total_fees_usd", 0.0) - o1.get("total_funding_usd", 0.0)
        md_lines.append(
            f"| {t['label']} | ${o1['final_equity_usd']:.2f} | {o1['cagr_pct']:+.1f}% | {o1['sharpe']:+.2f} | "
            f"{o1['max_drawdown_pct']:.1f}% | {o2['cagr_pct']:+.1f}% | {o2['sharpe']:+.2f} | "
            f"{o1['ann_turnover_x']:.1f}x | ${net_cost:.2f} | {dsr_s} |"
        )

    md_lines += [
        "",
        "## 2. 全段表现（2023-07 至今，1x 真实成本 vs 2x 成本压测）",
        "",
        "| 档位 | 全段 1x 终值 | 全段 1x 年化% | 全段 1x Sharpe | 全段 1x 最大回撤% | 全段 2x 年化% | 成交笔数 | 平均敞口 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in rows_out:
        f1 = t["full_1x"]
        f2 = t["full_2x"]
        md_lines.append(
            f"| {t['label']} | ${f1['final_equity_usd']:.2f} | {f1['cagr_pct']:+.1f}% | {f1['sharpe']:+.2f} | "
            f"{f1['max_drawdown_pct']:.1f}% | {f2['cagr_pct']:+.1f}% | {f1['fills_count']} | {f1['avg_gross_exposure']:.2f}x |"
        )

    primary = next(t for t in rows_out if t["id"] == "tier3a_balanced_ls_swap")
    fallback = primary["oos_1x"]["funding_fallback"]
    md_lines.extend([
        "",
        "## 3. 冻结 OOS 资金费率覆盖与 Tier 3A 1x 回退",
        "",
        "覆盖率以引擎使用的 UTC 00:00、08:00、16:00 网格为分母。金额只统计实际持仓使用默认费率的现金流。",
        "",
        "| 币种 | 实际网格 / 应有 | 覆盖率 | 公共同步停止原因 | 回退期数 | 回退净现金流 USD | 回退绝对金额 USD |",
        "|---|---:|---:|---|---:|---:|---:|",
    ])
    for symbol, item in data_meta.items():
        stats = fallback.get(symbol, {})
        stop = (item["funding_sync"] or {}).get("stop_reason", "未执行")
        md_lines.append(
            f"| {symbol} | {item['oos_funding_observed']}/{item['oos_funding_expected']} | "
            f"{item['oos_funding_coverage_pct']:.2f}% | {stop} | {stats.get('periods', 0)} | "
            f"{stats.get('cashflow_usd', 0):+.4f} | {stats.get('absolute_usd', 0):.4f} |"
        )

    md_lines += [
        "",
        "交互式净值与回撤图表已生成：`reports/tier_comparison.html`。",
    ]
    (report_dir / "tier_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    write_reproducibility_manifest(
        report_dir / "reproducibility_manifest.json", counts, config_hashes,
        {symbol: store.funding_path("bingx", symbol) for symbol in top12_swap},
    )
    return report


if __name__ == "__main__":
    rep = run_tier_comparison()
    print(Path("reports/tier_comparison.md").read_text(encoding="utf-8"))
