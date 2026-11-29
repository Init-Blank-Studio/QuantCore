# QuantCore (`d:\QuantCore`)

Unified Backtest, Paper & Live Quantitative Trading System built from scratch in **Python 3.12 + `uv`** for **BingX** (Spot & USDT Perpetual Swaps) with independent hard risk guards, SQLite WAL crash-safe execution, German tax CSV export, and read-only **Polymarket** alternative-data research tools.

## Quick Commands

```powershell
cd d:\QuantCore

# 1. Audit BingX spot/swap fees, min_notional, funding rates, and L2 spreads
uv run qc probe-bingx

# 2. Run unbiased Polymarket vs BingX Price Discovery & Event Study falsification
uv run qc polymarket-study

# 3. Sync real BingX 4H data and run 3-tier Purged OOS + 1x/2x cost comparison
uv run qc compare-tiers

# 4. Run full automated verification suite (zero-lookahead, parity, crash idempotency)
uv run pytest -v

# 5. Export SQLite fills to German tax audit CSV
uv run qc export-tax

# 6. Check kill-switch and report status
uv run qc status
```

## Safety Interlocks & Risk Semantics
- Live execution is **disabled by default** (`dry_run=True`); real orders require `live=True` + `confirm_live=True` + `.env` credentials + clean exchange balance/position reconciliation.
- **Two-Layer Drawdown Protection**:
  - **Soft Circuit Breaker (`max_trailing_drawdown_pct`, e.g. 25%)**: Flattens all positions and halts for `cooldown_bars_after_halt`, then re-arms by resetting *risk-internal* peak/daily baselines (`PortfolioLedger` reporting fields are never mutated).
  - **Hard Lifetime Ceiling (`max_hard_drawdown_pct`, default 40%)**: Measured strictly against honest cumulative `ledger.peak_equity_usd`. Never auto-resets after cooldown; triggers `permanent_halt` requiring explicit manual operator override (`clear_permanent_halt`).
- **Crash-Safe Persistence**: Full ledger, risk state (`halted`, `permanent_halt`, `cooldown_remaining`, `risk_peak_equity`, `bar_counter`), and `pending_targets` persist atomically in SQLite WAL (`engine_state`) and restore automatically on boot.
- Create a file named `KILL_SWITCH` in `d:\QuantCore` at any time to immediately flatten positions and block all new orders.
- Never commit `.env`; always disable withdrawal permissions and enable IP whitelisting on BingX API keys.

## Research Governance
- See `configs/research_freeze.yaml`: `2025-06-08..2026-11-28` is frozen as an opened semi-blind window; `top12` backtests carry 2026 survivorship bias; live forward Paper trading starting `2026-11-29` serves as the true blind test.

### 4H forward paper

The primary and control portfolios are pinned in configs/paper_preregistration.yaml.
From the repository root, run uv run qc paper-step --tier all to process closed
bars in UTC order and update reports/forward_paper_report.md. Each tier keeps
its own watermarks and fills in the same SQLite database. A missing candle
stops that tier at the first gap.

On Windows, scripts\run_paper_update.cmd serializes scheduled invocations and
appends to logs\paper-update.log. scripts\register_4h_task.ps1 prints the task
definition by default. The -Apply switch registers it for the current user
while logged on, every four hours at minute 05 UTC. A login trigger catches up
missed bars after a reboot.

qc auth-check is a separate, operator-run, read-only account check.
The communication bridge currently uses manual delivery and read-only audit
records. The automatic Claude pump is disabled operationally.
