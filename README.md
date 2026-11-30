# QuantCore

Unified Backtest, Forward Paper & Canary Live Quantitative Trading System built from scratch in **Python 3.12 + `uv`** for **BingX** (Spot & USDT Perpetual Swaps), featuring zero-lookahead 4H bar-open execution, independent two-layer drawdown protection, SQLite WAL crash-safe persistence, Telegram alerts, German tax CSV export, and production Linux `systemd` deployment.

> **Disclaimer**: Personal research and self-hosted quantitative trading engineering project. Not financial advice.

---

## Documentation & Audit Index

| Document | Purpose |
|---|---|
| [docs/ROADMAP.md](docs/ROADMAP.md) | Project milestones, live launch checklist, and post-launch roadmap |
| [deploy/VPS_DEPLOY_GUIDE_ZH.md](deploy/VPS_DEPLOY_GUIDE_ZH.md) | 24/7 German Hetzner Ubuntu VPS setup, `systemd` timers, and Windows-to-VPS state migration |
| [docs/CANARY_GO_LIVE_RUNBOOK.md](docs/CANARY_GO_LIVE_RUNBOOK.md) | Canary live launch safety checklist, preflight verification, and emergency flatten procedures |
| [bridge/INDEX.md](bridge/INDEX.md) | Chronological multi-agent architecture, implementation, and independent review trail (`QC-001`..`QC-025a`) |
| [configs/research_freeze.yaml](configs/research_freeze.yaml) | Frozen research split boundary and OOS disclosure |

---

## Active Strategy & Paper/Canary Stack

Four 4H forward-paper tiers run continuously in parallel under pre-registered config fingerprints (UTC `:05`), with Canary live execution explicitly isolated to VPS (`:07`, `--no-live` by default):

1. **`tsmom_multispeed` (1A — Default Canary Config)**: Multi-speed time-series momentum (`24/72/168/360` 4H bars) across Top-12 BingX USDT perpetuals (`configs/paper_preregistration_tsmom.yaml`, `configs/live_canary_tsmom.yaml`).
2. **`tsmom_cov_vol_target` (S2-D — Flagship Candidate, Explicit Opt-In)**: 1A signal with 90-bar shrinkage covariance portfolio vol-targeting (`configs/paper_preregistration_s2d.yaml`, `configs/live_canary_s2d.yaml`).
3. **`tier3a_balanced_ls_swap` (Baseline)**: Legacy 1.2x long/short perpetual benchmark (`configs/paper_preregistration.yaml`).
4. **`tier1_conservative_top4_spot` (Control)**: Top-4 spot-only control (`configs/paper_preregistration.yaml`).

---

## Quick Commands

```powershell
# 1. Run full automated verification suite (zero-lookahead, parity, risk fuses, deploy kit)
uv run pytest -q

# 2. Process closed 4H UTC bars across all 4 forward-paper tiers
uv run qc paper-step --tier all --no-notify

# 3. Run zero-order Canary preflight check (dry-run by default; default config is 1A)
uv run qc live-step --config configs/live_canary_tsmom.yaml --no-live --preflight-only

# 4. Pre-push zero-secret security audit (index, worktree & full git blob history)
uv run --frozen --no-env-file python deploy/pre_push_security_audit.py

# 5. Export SQLite ledgers, experiment registries & one-shot locks outside the repo (with SHA-256 manifest)
uv run --frozen --no-env-file python deploy/export_state.py --out "$env:USERPROFILE\QuantCore-backups" --include-market-cache

# 6. Export SQLite fills to German tax audit CSV / check system status
uv run qc export-tax
uv run qc status
```

---

## Safety Interlocks & Operational Rules

- **VPS-Only Live Execution**: Live orders run exclusively on the dedicated Linux VPS via `systemd` (`deploy/systemd/quantcore-canary.{service,timer}`), with API keys bound to the VPS static IPv4, trade-only permissions, and withdrawals disabled. Windows is restricted to research, paper fallback, dry-run preflight, and emergency flatten using ephemeral session-only environment variables.
- **Dual-Lock Live Confirmation**: Live execution is disabled by default (`--no-live` / `dry_run=True`). Real orders require explicit `--live --i-confirm-live-orders` plus clean exchange reconciliation (`reconcile_tolerance_usd: 2.0`, `reconcile_tolerance_pct: 0.015`).
- **Two-Layer Drawdown & Capital Fuses**:
  - **Soft Circuit Breaker (`25%` trailing DD)**: Flattens positions and enters cooldown before re-arming risk-internal baselines.
  - **Hard Lifetime Ceiling (`40%` DD)** & **Capital Floor (`$150`)**: Triggers `permanent_halt` and automatic `reduceOnly` position flatten (recommended starting Canary deposit `>= $250` so the `$150` floor aligns cleanly with `40%` hard DD without short-circuiting the `25%` soft cooldown).
- **Kill Switch & Emergency Flatten**: Create `KILL_SWITCH` in the project root to halt new orders, or run `qc emergency-flatten` to submit `reduceOnly` closes.
- **Repository Hygiene**: `.env`, `data/`, `logs/`, `reports/`, `experiments/`, and `notes/claude/` are excluded via `.gitignore` and enforced by `deploy/pre_push_security_audit.py`.

---

## Research Governance & Anti-Overfitting Trail

- Frozen OOS window `2025-06-08..2026-11-28` (`configs/research_freeze.yaml`) has been opened once for `1A` (`QC-011`) and once for `S2-D` (`QC-019`), both logged in `experiments/research_log.jsonl`; all in-sample search trials are tracked in `experiments/trials.jsonl` for Deflated Sharpe Ratio accounting.
- True blind forward validation runs live on BingX 4H closes (`quantcore-paper.timer`, started `2026-11-29`).
- Repository layout: `src/quantcore/` (core engine, strategies, risk, execution, ops, research) · `tests/` (unit & integration suite) · `configs/` (frozen & pre-registered YAML configs) · `deploy/` (security audit, state export & `systemd` units) · `docs/` (runbooks & roadmap) · `bridge/` (audit & decision correspondence).
