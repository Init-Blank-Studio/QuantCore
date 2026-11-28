"""QuantCore command-line interface (`qc`)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from quantcore.data.bingx_probe import probe_bingx
from quantcore.ops.live_runner import check_bingx_account_readonly, run_paper_update
from quantcore.ops.state_db import StateDB
from quantcore.research.polymarket_study import run_polymarket_falsification
from quantcore.research.tier_comparison import run_tier_comparison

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


@app.command("auth-check")
def cmd_auth_check() -> None:
    """Read-only check of BingX API keys, spot/swap balances, and open positions (0 orders)."""
    res = check_bingx_account_readonly()
    console.print_json(data=res)


@app.command("paper-step")
def cmd_paper_step(tier: str = "tier3a_balanced_ls_swap") -> None:
    """Sync latest closed BingX 4H bar and advance persistent SQLite paper account."""
    res = run_paper_update(tier_id=tier)
    console.print_json(data=res)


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
