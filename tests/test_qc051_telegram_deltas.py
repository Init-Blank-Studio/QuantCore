from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from quantcore.core.types import OrderIntent, OrderSide, OrderStatus, PortfolioSnapshot
from quantcore.execution.base import ReconciliationReport
from quantcore.ops.alerts import format_live_canary_alert, format_paper_alert
from quantcore.ops.live_canary import _summary
from quantcore.ops.live_runner import _snapshot_deltas
from quantcore.ops.state_db import StateDB


STAMP = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
BAR = timedelta(hours=4)
S2D = "tsmom_cov_vol_target"
P3 = "tsmom_cov_rmt"
BLEND = "tsmom_cov_oi_blend"
ONE_A = "tsmom_multispeed"
MAIN = "tier3a_balanced_ls_swap"
SPOT = "tier1_conservative_top4_spot"


def snapshot(db, run_id, stamp, equity, drawdown):
    db.record_snapshot(run_id, PortfolioSnapshot(
        timestamp=stamp, equity_usd=equity, cash_usd=equity, gross_exposure=0, net_exposure=0,
        drawdown_pct=drawdown, halted=False, positions={}, weights={},
    ))


def paper_sample(db):
    accounts = {
        SPOT: (995.69, 994.59, .0055, .0055),
        MAIN: (993.17, 995.55, .009, .008),
        ONE_A: (985.85, 986.94, .018, .0179),
        BLEND: (995.64, 997.43, .005, .0043),
        P3: (996.44, 997.64, .004, .0038),
        S2D: (996.37, 999.09, .0077, .005),
    }
    tiers = {}
    for tier, (prior, current, prior_dd, current_dd) in accounts.items():
        snapshot(db, tier, STAMP - BAR, prior, prior_dd)
        snapshot(db, tier, STAMP, current, current_dd)
        tiers[tier] = {
            "bars_processed": 1, "equity_usd": current, "total_return_pct": (current / 1000 - 1) * 100,
            "drawdown_pct": current_dd, **_snapshot_deltas(db, tier, STAMP, current, current_dd),
        }
    tiers[S2D]["positions"] = [
        {"symbol": f"{symbol}/USDT:USDT", "qty": -1} for symbol in ("TRX", "ETH", "AVAX", "BTC")
    ]
    tiers[S2D]["gross_exposure"] = .42
    return {"notification_utc": "2026-12-02T16:05:00+00:00", "tiers": tiers}


def canary_sample(db, *, dry_run=True, first=False, with_fills=True, reconciliation_ok=True):
    run_id = "canary_dry" if dry_run else "canary_real"
    if not first:
        snapshot(db, run_id, STAMP - BAR, 249.53, .0037)
    snapshot(db, run_id, STAMP, 249.90, .0022)
    ledger = SimpleNamespace(
        equity=Mock(return_value=249.90), initial_cash_usd=250., peak_equity_usd=249.90 / .9978,
        positions={"TRX/USDT:USDT": SimpleNamespace(qty=-2), "AVAX/USDT:USDT": SimpleNamespace(qty=-1)},
    )
    risk = SimpleNamespace(halted=False, permanent_halt=False, halt_reason=None, kill_switch_active=lambda: False)
    engine = SimpleNamespace(ledger=ledger, risk_manager=risk, state_db=db)
    fill = Mock()
    fill.model_dump.return_value = {"symbol": "AVAX/USDT:USDT", "side": "sell", "qty": 1, "fill_price": 6.5084}
    diff = 0. if reconciliation_ok else 3.
    mismatches = {} if reconciliation_ok else {"TRX/USDT:USDT": (-2., -1.)}
    report = ReconciliationReport(reconciliation_ok, 249.90, 249.90 + diff, diff, mismatches, 2.)
    return _summary(
        SimpleNamespace(tier_id=S2D), SimpleNamespace(dry_run=dry_run, run_id=run_id),
        engine, {"TRX/USDT:USDT": 4., "AVAX/USDT:USDT": 6.5084}, STAMP, 1, [fill] if with_fills else [], report,
        report_time=datetime(2026, 12, 2, 16, 7, tzinfo=timezone.utc),
    )


def test_six_paper_cards_exact_style_c(tmp_path):
    with closing(StateDB(tmp_path / "paper.db")) as db:
        sample = paper_sample(db)
    assert format_paper_alert(sample) == """📊 4H 战报 · 12-02 17:05（德国）

🟢 👑 S2-D（主力）
   净值：$999.09（累计 -0.09%）
   较上轮：+$2.72（+0.27%）
   回撤：0.50%（-0.27pp）
   持仓：空 TRX · ETH · AVAX · BTC（42%）

── 其余 5 路速览（净值｜较4H前｜回撤）
🟢 P3     $997.64 ｜ +0.12% ｜ DD 0.38%
🟢 BLEND  $997.43 ｜ +0.18% ｜ DD 0.43%
🟢 1A     $986.94 ｜ +0.11% ｜ DD 1.79%
🟢 主策略  $995.55 ｜ +0.24% ｜ DD 0.80%
🔴 纯现货  $994.59 ｜ -0.11% ｜ DD 0.55%

⚡ 新成交：无 ｜ 🛡️ 风控：正常"""


def test_paper_first_flat_skipped_and_blend_fallback(tmp_path):
    with closing(StateDB(tmp_path / "paper.db")) as db:
        sample = paper_sample(db)
    sample["tiers"][P3].update(delta_equity_usd=None, delta_return_pct=None)
    sample["tiers"][BLEND]["oi_fallback_active"] = True
    sample["tiers"][ONE_A].update(delta_equity_usd=.0001, delta_return_pct=.00001)
    sample["tiers"][SPOT].update(
        bars_processed=0, blocked_at_utc=STAMP.isoformat(), missing_symbols=["BTC/USDT"], halted=True,
    )
    sample["tiers"][MAIN].update(permanent_halt=True, funding_refresh_failures={"BTC/USDT:USDT": "TimeoutError"})
    sample["tiers"]["custom"] = {}
    sample["kill_switch_active"] = True
    card = format_paper_alert(sample)
    assert "⚪ P3     $997.64 ｜ 首根 ｜ DD 0.38%" in card
    assert "🟢 BLEND  $997.43 ｜ +0.18% ｜ DD 0.43% ⚠️OI降级" in card
    assert "⚪ 1A     $986.94 ｜ +0.00%" in card
    assert "⚪ 纯现货  $994.59 ｜ 未更新" in card
    assert "⚪ custom  等待首根 4H" in card
    assert card.index("⚪ custom") > card.index("⚪ 纯现货")
    assert "⚡ 新成交：无\n🛡️ 风控：" in card
    for warning in (
        "🛑 KILL_SWITCH 已启用", "主策略：🛑 硬回撤永久停机", "⚠️ 缺少 K 线：BTC",
        "纯现货：⚠️ 熔断冷却中", "⚠️ 资金费刷新失败，使用估算：BTC",
    ):
        assert warning in card


@pytest.mark.parametrize(("change", "equity_change", "percent_change", "light", "display"), [
    (.00499, .005, .0005, "⚪", "持平"),
    (-.00499, -.001, -.0005001, "🔴", "持平"),
    (.005, .00501, .0001, "🟢", "+0.01pp"),
    (-.005, -.00501, -.0001, "🔴", "-0.01pp"),
    (.1, 0., 0., "⚪", "+0.10pp"),
    (-.27, .05, .005, "🟢", "-0.27pp"),
])
def test_single_paper_uses_style_c_and_respects_boundaries(change, equity_change, percent_change, light, display):
    card = format_paper_alert({
        "notification_utc": "2026-07-02T16:05:00+00:00", "tier_id": S2D,
        "equity_usd": 999., "total_return_pct": -.1, "drawdown_pct": .005,
        "delta_equity_usd": equity_change, "delta_return_pct": percent_change, "delta_drawdown_pp": change,
        "positions": [{"qty": 2, "symbol": "BTC/USDT"}], "gross_exposure": .35,
        "new_fills": [{"symbol": "BTC/USDT", "side": "buy", "qty": 2, "fill_price": 100.}],
    })
    assert card.startswith(f"📊 4H 战报 · 07-02 18:05（德国）\n\n{light} 👑 S2-D（主力）")
    assert "速览" not in card
    assert f"回撤：0.50%（{display}）" in card
    assert "持仓：多 BTC（35%）" in card
    assert "⚡ 新成交：\n  • S2-D：开多 BTC @100.00\n🛡️ 风控：正常" in card


def test_snapshot_comparison_is_run_scoped_strictly_prior_and_uses_drawdown_fraction(tmp_path):
    with closing(StateDB(tmp_path / "paper.db")) as db:
        snapshot(db, "paper_first", STAMP, 1000., 0.)
        assert _snapshot_deltas(db, "paper_first", STAMP, 1000., 0.)["prev_equity_usd"] is None
        snapshot(db, "other_run", STAMP - BAR, 777., .50)
        snapshot(db, "paper_a", STAMP - 3 * BAR, 1001., .01)
        snapshot(db, "paper_a", STAMP - 2 * BAR, 990., .0077)
        snapshot(db, "paper_a", STAMP - 2 * BAR, 995., .006)
        snapshot(db, "paper_a", STAMP, 997.72, .005)
        snapshot(db, "paper_a", STAMP, 997.72, .005)
        snapshot(db, "paper_a", STAMP + BAR, 1111., .10)
        values = _snapshot_deltas(db, "paper_a", STAMP, 997.72, .005)
        assert _snapshot_deltas(db, "paper_a", STAMP - BAR, 1000., .02)["prev_equity_usd"] is None
    assert values == pytest.approx({
        "prev_equity_usd": 995., "prev_drawdown_pct": .006, "delta_equity_usd": 2.72,
        "delta_return_pct": 2.72 / 995. * 100., "delta_drawdown_pp": -.1,
        "previous_snapshot_interval_hours": 8.,
    })
    card = format_paper_alert({"tier_id": S2D, "equity_usd": 997.72, "total_return_pct": -.228,
                               "drawdown_pct": .005, **values})
    assert "较上轮：+$2.72（+0.27%） · 8H" in card


def test_canary_exact_style_c(tmp_path):
    with closing(StateDB(tmp_path / "canary.db")) as db:
        sample = canary_sample(db)
    assert format_live_canary_alert(sample) == """🧪 Canary 演练 · S2-D · 12-02 17:07
🟢 净值：$249.90（累计 -0.04%）
   较上轮：+$0.37（+0.15%）
   回撤：0.22%（-0.15pp）
   持仓：空 TRX · 空 AVAX
⚡ 新成交：开空 AVAX @6.5084
🔎 对账：正常（差额 $0.00）"""


def test_canary_live_first_bar_and_alerts(tmp_path):
    with closing(StateDB(tmp_path / "canary.db")) as db:
        for i, (run_id, stamp) in enumerate((
            ("canary_real", STAMP), ("canary_dry", STAMP), ("canary_real", STAMP - BAR),
        )):
            intent = OrderIntent(
                client_order_id=f"qc_test_{i}", timestamp=stamp, symbol="BTC/USDT:USDT",
                side=OrderSide.SELL, qty=1., decision_price=100., reason="fixture",
            )
            db.record_order_intent(run_id, intent, OrderStatus.REJECTED)
        sample = canary_sample(db, dry_run=False, first=True, with_fills=False, reconciliation_ok=False)
    sample.update(
        positions=[], capital_cap_active=True, sizing_equity_cap_usd=350., capital_floor_triggered=True,
        kill_switch_active=True, permanent_halt=True, flatten_complete=False,
    )
    assert sample["skipped_orders"] == ["BTC/USDT:USDT"]
    card = format_live_canary_alert(sample, include_report_clock=True)
    assert card.startswith("📈📈📈 Canary 实盘 · S2-D · 12-02 17:07\n🕒 2026-12-02 17:07（德国） / 16:07 UTC")
    for line in (
        "⚪ 净值", "较上轮：首根", "回撤：0.22%（首根）", "持仓：空仓", "⚡ 新成交：无",
        "🔎 对账：失败（差额 $3.00 / 容差 $2.00）", "⚠️ 仓位不一致：TRX",
        "⚠️ 订单拒绝或取消：1 笔（BTC）", "🛑 资金下限触发", "⚠️ 资金上限启用",
        "🛑 KILL_SWITCH 已启用", "🛑 已永久停机", "⚠️ 仍有剩余仓位",
    ):
        assert line in card


@pytest.mark.parametrize("dry,expected", [(False, "实盘"), (True, "演练")])
def test_canary_failure_uses_visible_first_line(dry, expected):
    report = format_live_canary_alert({
        "dry_run": dry, "tier_id": "tsmom_cov_vol_target", "error_type": "CanaryMarketDataError",
        "timestamp_utc": "2026-12-04T20:01:00+00:00",
    })
    assert report.splitlines()[0] == f"❌ Canary {expected}失败 · S2-D · 12-04 21:01"
    assert "缺失或无效" in report
