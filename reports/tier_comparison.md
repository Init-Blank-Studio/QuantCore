# QuantCore 三档组合 Purged OOS 与 1x/2x 成本对比报告（BingX 真实 4H 行情）

- 生成时间 (UTC): `2026-11-29T00:26:49.307711+00:00`
- 初始模拟本金: `$1,000` | 最小下单额: `$20`（对齐 BingX `ETH/USDT:USDT` 实测 `$16.47` 门槛）
- 区间切分: 全段 `2023-07-01..最新` | 样本内 IS `2023-07-01..2025-05-31` | 7天净化隔离带 | **已冻结 OOS `2025-06-08..2026-11-28`**
- 成本口径: 现货 `10bps fee + 5bps slip`；永续合约 `5bps fee + 2.5bps slip` + **BingX 实盘历史 8h 资金费率**（缺口时段回退 `0.8bps/8h`）
- 治理与偏差声明: ① `top12` 币种池按 2026 年市值/流动性选定，2023–2026 回测含**幸存者/后视偏差**（Top-4 `BTC/ETH/SOL/BNB` 偏差较小）；② `2025-06-08..2026-11-28` 已标记为**已开封半盲集**（见 `configs/research_freeze.yaml`），禁止继续拿该段调参；③ DSR 采用同一冻结窗口的累计去重记录。

- `trials_raw` 43 · `trials_dedup` 20 · `dsr_n_trials` 20

## 1. 冻结样本外（Purged OOS, 1x 成本 vs 2x 压测）

| 档位 | OOS 1x 终值 | OOS 1x 年化% | OOS 1x Sharpe | OOS 1x 最大回撤% | OOS 2x 年化% | OOS 2x Sharpe | 年换手(倍) | 费用+资金费($) | DSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: BTC Spot Buy & Hold | $561.68 | -32.3% | -0.73 | 54.8% | -32.4% | -0.73 | 0.8x | $1.00 | 0.01 |
| Tier 1: Conservative Top-4 Spot | $1121.94 | +8.1% | +0.43 | 32.5% | -0.1% | +0.13 | 52.3x | $84.54 | 0.20 |
| Tier 2: High-Elasticity Top-12 Spot | $885.50 | -7.9% | -0.19 | 35.0% | -16.4% | -0.57 | 76.1x | $109.03 | 0.06 |
| Tier 3A: Balanced 1.2x Long/Short Swap (Top-12) | $1242.00 | +15.8% | +0.83 | 15.0% | +8.7% | +0.52 | 84.5x | $61.36 | 0.37 |
| Tier 3B: High-Elasticity 1.8x Long/Short Swap (Top-12) | $1197.70 | +13.0% | +0.58 | 24.0% | +2.0% | +0.22 | 135.2x | $93.10 | 0.26 |

## 2. 全段表现（2023-07 至今，1x 真实成本 vs 2x 成本压测）

| 档位 | 全段 1x 终值 | 全段 1x 年化% | 全段 1x Sharpe | 全段 1x 最大回撤% | 全段 2x 年化% | 成交笔数 | 平均敞口 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: BTC Spot Buy & Hold | $1951.54 | +21.6% | +0.65 | 54.8% | +21.6% | 1 | 1.00x |
| Tier 1: Conservative Top-4 Spot | $2135.88 | +24.9% | +0.90 | 32.5% | +15.6% | 1346 | 0.48x |
| Tier 2: High-Elasticity Top-12 Spot | $1412.10 | +10.6% | +0.53 | 41.1% | +4.7% | 1044 | 0.26x |
| Tier 3A: Balanced 1.2x Long/Short Swap (Top-12) | $1726.00 | +17.3% | +0.82 | 22.4% | +8.9% | 3006 | 0.57x |
| Tier 3B: High-Elasticity 1.8x Long/Short Swap (Top-12) | $1075.46 | +2.1% | +0.21 | 40.1% | -2.7% | 2764 | 0.59x |

## 3. 冻结 OOS 资金费率覆盖与 Tier 3A 1x 回退

覆盖率以引擎使用的 UTC 00:00、08:00、16:00 网格为分母。金额只统计实际持仓使用默认费率的现金流。

| 币种 | 实际网格 / 应有 | 覆盖率 | 公共同步停止原因 | 回退期数 | 回退净现金流 USD | 回退绝对金额 USD |
|---|---:|---:|---|---:|---:|---:|
| BTC/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| ETH/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| SOL/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| BNB/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| XRP/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| DOGE/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| ADA/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| AVAX/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| LINK/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| SUI/USDT:USDT | 1503/1617 | 92.95% | reached_start | 68 | +0.1540 | 0.2601 |
| LTC/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |
| TRX/USDT:USDT | 1617/1617 | 100.00% | reached_start | 0 | +0.0000 | 0.0000 |

交互式净值与回撤图表已生成：`reports/tier_comparison.html`。
