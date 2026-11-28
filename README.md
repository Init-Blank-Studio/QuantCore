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

## Safety Interlocks
- Live execution is **disabled by default** (`dry_run=True`); real orders require `live=True` + `confirm_live=True` + `.env` credentials + clean exchange balance/position reconciliation.
- Create a file named `KILL_SWITCH` in `d:\QuantCore` at any time to immediately flatten positions and block all new orders.
- Never commit `.env`; always disable withdrawal permissions and enable IP whitelisting on BingX API keys.
