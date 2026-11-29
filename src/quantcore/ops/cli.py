"""QuantCore command-line interface (`qc`)."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from quantcore.data.bingx_probe import probe_bingx
from quantcore.execution.bingx_time import bingx_error_summary
from quantcore.ops.alerts import format_live_canary_alert, format_paper_alert, send_telegram_message
from quantcore.ops.live_canary import CANARY_CONFIG, emergency_flatten_canary, run_live_canary_step
from quantcore.ops.live_runner import check_bingx_account_readonly, run_paper_update
from quantcore.ops.state_db import StateDB
from quantcore.research.polymarket_study import run_polymarket_falsification
from quantcore.research.strategy_bakeoff import run_strategy_bakeoff
from quantcore.research.strategy2_bakeoff import run_strategy2_bakeoff
from quantcore.research.live_readiness_1a import run_live_readiness_1a
from quantcore.research.small_capital_1a import run_small_capital_1a
from quantcore.research.tier_comparison import run_tier_comparison
from quantcore.research.validate_1a import run_validate_1a

app = typer.Typer(help="QuantCore: Unified Backtest, Paper & BingX Live Quant System")
console = Console()


@app.command("probe-bingx")
def cmd_probe_bingx() -> None:
    """Audit BingX spot & swap market specs, fees, funding rates, and live L2 spreads."""
    res = probe_bingx()
    console.print("[bold green]BingX Venue Audit complete:[/bold green] reports/bingx_venue_audit.json")
    console.print(f"Active markets: {res['market_counts']}")


@app.command("polymarket-study")
def cmd_polymarket_study(max_markets: int = 40, min_volume: float = 250_000.0) -> None:
    """Run unbiased bidirectional Price Discovery & Event Study: Polymarket vs BingX."""
    res = run_polymarket_falsification(max_markets=max_markets, min_volume_usd=min_volume)
    console.print(f"[bold yellow]Verdict:[/bold yellow] {res['verdict']}")
    console.print(res["verdict_detail"])


@app.command("compare-tiers")
def cmd_compare_tiers() -> None:
    """Download real BingX 4H Spot/Swap history and run 3-tier Purged OOS comparison."""
    run_tier_comparison()
    console.print("[bold green]Comparison written:[/bold green] reports/tier_comparison.md & reports/tier_comparison.html")


@app.command("strategy-bakeoff")
def cmd_strategy_bakeoff(
    workspace_root: Path = Path("."),
    download_binance_proxy: bool = typer.Option(
        False, help="Refresh the isolated public Binance proxy before running the comparison.",
    ),
) -> None:
    """Run QC-009 against the local in-sample cache and write Markdown and JSON."""
    if download_binance_proxy:
        import yaml
        from quantcore.data.binance_funding_proxy import download_binance_funding_proxy

        universe = yaml.safe_load((workspace_root / "configs/universe.yaml").read_text(encoding="utf-8"))
        download_binance_funding_proxy(universe["top12_swap"], data_root=workspace_root / "data")
    run_strategy_bakeoff(workspace_root)
    console.print("[bold green]QC-009 reports written[/bold green]")
    console.print(str(workspace_root / "reports/strategy_bakeoff.md"))
    console.print(str(workspace_root / "reports/strategy_bakeoff.json"))


@app.command("strategy2-bakeoff")
def cmd_strategy2_bakeoff(workspace_root: Path = Path(".")) -> None:
    """Run the fixed QC-015 comparison using only bounded local Parquet caches."""
    report = run_strategy2_bakeoff(workspace_root)
    console.print_json(data=report["scorecard"])
    for extension in ("md", "json"):
        console.print(str(workspace_root / f"reports/strategy2_bakeoff.{extension}"))


@app.command("validate-1a")
def cmd_validate_1a(download_secondary: bool = False) -> None:
    """Run QC-011 once using local caches unless secondary downloads are requested."""
    report = run_validate_1a(download_secondary=download_secondary)
    console.print_json(data=report["scorecard"])


@app.command("live-readiness-1a")
def cmd_live_readiness_1a(download_history: bool = False, probe_bingx_live: bool = False) -> None:
    """Run the frozen QC-012 audit, using local caches unless explicitly requested."""
    report = run_live_readiness_1a(download_history=download_history, probe_bingx_live=probe_bingx_live)
    console.print_json(data=report["scorecard"])


@app.command("small-capital-1a")
def cmd_small_capital_1a() -> None:
    """Run the offline QC-013 small-capital execution comparison."""
    report = run_small_capital_1a()
    console.print_json(data=report["recommendation"])


@app.command("auth-check")
def cmd_auth_check() -> None:
    """Read-only check of BingX API keys, spot/swap balances, and open positions (0 orders)."""
    res = check_bingx_account_readonly()
    console.print_json(data=res)
    for warning in res["warnings"]:
        console.print(warning, style="bold red", markup=False)


@app.command("test-telegram")
def cmd_test_telegram() -> None:
    """Send a connectivity test without account information."""
    result = send_telegram_message("✅ QuantCore 告警通道已就绪")
    console.print_json(data=result)
    if not result["sent"]:
        raise typer.Exit(code=1)


@app.command("paper-step")
def cmd_paper_step(tier: str = "tier3a_balanced_ls_swap", notify: bool = False) -> None:
    """Advance one registered paper tier or all tiers using closed UTC bars."""
    try:
        res = run_paper_update(tier_id=tier)
    except Exception as exc:
        if notify:
            console.print_json(data=send_telegram_message(format_paper_alert({"error_type": type(exc).__name__})))
        raise
    console.print_json(data=res)
    updates = res["tiers"].values() if tier == "all" else (res,)
    blocked = any(update["blocked_at_utc"] for update in updates)
    waiting = tier != "all" and res.get("waiting_for_first_complete_bar", False)
    if notify and (blocked or waiting or any(update["bars_processed"] or update["halt_triggered"] for update in updates)):
        console.print_json(data=send_telegram_message(format_paper_alert(res)))
    if blocked:
        raise typer.Exit(code=2)


def _canary_console_text(chinese: str, fallback: str) -> str:
    try:
        chinese.encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    except UnicodeEncodeError:
        return fallback
    return chinese


def _canary_request(action, live, confirm_live, notify=False, **params):
    if live and not confirm_live:
        console.print(_canary_console_text(
            "拒绝实盘：需要同时传入 --live 和 --i-confirm-live-orders",
            "Live orders refused. Pass both --live and --i-confirm-live-orders.",
        ), style="bold red")
        raise typer.Exit(code=2)
    try:
        result = action(live=live, confirm_live=confirm_live, **params)
    except Exception as exc:
        error = bingx_error_summary(exc)
        console.print_json(data=error)
        if notify:
            send_telegram_message(format_live_canary_alert({"dry_run": not live, **error}))
        raise typer.Exit(code=1) from None
    console.print_json(data=result)
    if notify and any(result.get(key) for key in (
        "bars_processed", "recovered_interrupted_batch", "capital_floor_triggered", "emergency",
    )):
        console.print_json(data=send_telegram_message(format_live_canary_alert(result)))
    if result.get("flatten_complete") is False:
        raise typer.Exit(code=2)


@app.command("live-step")
def cmd_live_step(
    live: bool = False,
    confirm_live: bool = typer.Option(False, "--i-confirm-live-orders"),
    preflight_only: bool = typer.Option(
        False, help=_canary_console_text(
            "不下单，实盘模式下会核验并设置单向持仓、全仓与 2x 杠杆。",
            "Places no orders. In live mode, verifies and sets one-way positions, cross margin, and 2x leverage.",
        ),
    ),
    notify: bool = False,
    config: Path = typer.Option(CANARY_CONFIG, "--config", help="Path to a registered Canary configuration."),
) -> None:
    """Advance the latest closed Canary 4H bar with explicit live-order confirmation."""
    _canary_request(
        run_live_canary_step, live, confirm_live, notify, preflight_only=preflight_only, config_path=config,
    )


@app.command("emergency-flatten")
def cmd_emergency_flatten(
    live: bool = False,
    confirm_live: bool = typer.Option(False, "--i-confirm-live-orders"),
    notify: bool = False,
    config: Path = typer.Option(CANARY_CONFIG, "--config", help="Path to a registered Canary configuration."),
) -> None:
    """Flatten the Canary using reduce-only orders in explicitly armed live mode."""
    _canary_request(emergency_flatten_canary, live, confirm_live, notify, config_path=config)


@app.command("clear-hard-halt")
def cmd_clear_hard_halt(
    run_id: str = typer.Option(..., help="Run ID stored in engine_state (e.g. paper_tier3a_balanced_ls_swap)"),
    db: Path = typer.Option(Path("data/quantcore_live.db"), help="SQLite state DB path"),
    confirm: bool = typer.Option(False, "--i-accept-hard-halt-reset", help="Explicit confirmation flag"),
) -> None:
    """Manually clear a non-resettable permanent drawdown halt after operator review."""
    if not confirm:
        console.print("[bold red]Refused:[/bold red] pass --i-accept-hard-halt-reset to confirm manual override.")
        raise typer.Exit(code=2)
    sdb = StateDB(db)
    try:
        saved = sdb.load_engine_state(run_id)
        if saved is None:
            console.print(f"[red]No persisted state found for run_id={run_id} in {db}[/red]")
            raise typer.Exit(code=1)
        risk = saved["risk"]
        if not risk.get("permanent_halt"):
            console.print(f"[yellow]run_id={run_id} is not in permanent_halt state.[/yellow]")
            return
        if not typer.confirm(f"Confirm clearing permanent_halt for {run_id} (reason: {risk.get('halt_reason')})?"):
            console.print("Cancelled.")
            raise typer.Exit(code=0)
        from datetime import datetime, timezone

        cash = float(saved["ledger"].get("cash_usd", 0.0))
        risk["permanent_halt"] = False
        risk["halted"] = False
        risk["halt_reason"] = None
        risk["cooldown_remaining"] = 0
        risk["risk_peak_equity"] = cash
        risk["risk_day_start_equity"] = cash
        sdb.save_engine_state(
            run_id=run_id,
            updated_utc=datetime.now(timezone.utc),
            ledger_state=saved["ledger"],
            risk_state=risk,
            pending_targets=saved["pending_targets"],
        )
        console.print(f"[bold green]Cleared permanent_halt for {run_id}.[/bold green]")
    finally:
        sdb.close()


@app.command("export-tax")
def cmd_export_tax(
    db: Path = Path("data/quantcore_live.db"),
    out: Path = Path("reports/german_tax_fills.csv"),
) -> None:
    """Export crash-safe SQLite fill ledger to clean UTC CSV for German tax reporting."""
    sdb = StateDB(db)
    try:
        n = sdb.export_german_tax_csv(out)
    finally:
        sdb.close()
    console.print(f"Exported {n} fills to {out}")


@app.command("status")
def cmd_status() -> None:
    """Show local reports and kill-switch status."""
    ks = Path("KILL_SWITCH").exists()
    table = Table(title="QuantCore Status")
    table.add_column("Check")
    table.add_column("Value")
    table.add_row("KILL_SWITCH active", "[red]YES (HALTED)[/red]" if ks else "[green]NO[/green]")
    table.add_row("BingX Audit", "present" if Path("reports/bingx_venue_audit.json").exists() else "missing")
    table.add_row(
        "Polymarket Study",
        "present" if Path("reports/polymarket_falsification.md").exists() else "missing",
    )
    table.add_row(
        "Tier Comparison",
        "present" if Path("reports/tier_comparison.md").exists() else "missing",
    )
    console.print(table)


if __name__ == "__main__":
    app()
