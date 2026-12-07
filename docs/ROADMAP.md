# QuantCore 路线图与待办清单（Roadmap & TODO）

最后更新：2026-11-30（德国时间）

---

## 阶段一：上线准备与盲测磨合（2026-11-29 → 2026-12-02）

- [x] 完成核心研究、1A / S2-D 6.3 年历史与物理风控体检（223 测试通过）
- [x] 开启 4 路 4H 盲测模拟盘定时推送（Windows 本地 `:05` 静默运行 + Telegram 战报）
- [x] 通过零密钥防泄密审计并推送至 GitHub 私有库（`Init-Blank-Studio/QuantCore`）
- [x] **开通德国 Hetzner VPS（CX23 · Falkenstein · Ubuntu 26.04）并完成无损迁移**
  - 已绑定 GitHub 只读 Deploy Key、安装 `uv` 与 4 套 systemd unit
  - 已用 `deploy/export_state.py` 导出 129 个文件并经 SHA-256 校验无损恢复至 VPS，4 路水位 100% 连续
  - 已暂停 Windows 本地计划任务，VPS Telegram 通道验收通过，`quantcore-paper.timer` (`:05`) 与 `quantcore-canary.timer` (`:07`, `--no-live`) 已上线 24/7 运行
  - [x] VPS 主机加固已于 2026-12-06 完成并实测通过。UFW 仅放行入站 TCP 22，SSH 仅允许公钥登录并禁用密码，Fail2ban 已启用。
  - [ ] 待 Akira 在 Hetzner 后台确认账号 2FA。
  - [ ] 待 Akira 在 Hetzner 后台确认云端防火墙仅放行入站 TCP 22。
- [ ] 完成 3 天盲测验收，拍板首批实盘上 **1A** 还是 **S2-D**

---

## 阶段二：Canary 实盘启动与积累真实战绩（2026-12-02 → 30–90 天）

- [ ] BingX 申请**仅合约交易、禁止提现、绑定 VPS 固定公网 IPv4** 的独立 API Key
- [ ] VPS 上跑通 0 下单 `--preflight-only` 预检 + Telegram 告警验收
- [ ] 入金 **\$250–\$300**（确保 `\$150` 资金下限与 40% 硬回撤一致，保留 25% 软回撤冷却空间）
- [ ] 切换 VPS `quantcore-canary.timer` 为实盘模式，确认 Windows 端未运行任何 Canary 任务（严格单机单账户）
- [ ] **持续留存素材**：保留完整不可篡改的实盘对账记录、预登记指纹与开发复盘笔记，攒满 **30–90 天真实可验证实盘曲线**（后续商业化的核心信任背书）

---

## 阶段三：“卖铲子”商业化探索（实盘稳定运行 30–90 天后启动）

> **德国/欧盟合规前置必查（动工前先核对）**：
> 1. 核对个人德国居留卡/签证背面 `Zusatzblatt` 是否允许自雇经营（`Selbstständige Tätigkeit`）；若需商业收款，按德国规定处理 `Gewerbeanmeldung` 与税务申报。
> 2. 严守 **BaFin / 欧盟 MiCA** 边界：绝不代客理财、不收他人 API 托管交易、不承诺收益、不做个性化投资建议；仅提供自托管开源/研究软件工具与教学模板（明确标注 *Educational / Research Software, Not Financial Advice*）。
> 3. 不上 eBay 等高退款争议二手平台。

### 三条候选变现路线（按优先级评估）

- [ ] **路线 A：面向开发者/量化玩家的工程模板（Lemon Squeezy / Polar.sh / Gumroad）**
  - 产品形态：打包去敏感化的《Python 永续合约防过拟合回测 + 盲测模拟 + 实盘安全熔断 + VPS 部署框架》（一次性买断 `\$49–\$199`）
  - 优先使用 Lemon Squeezy / Polar.sh（自带 Merchant of Record 代处理欧盟 VAT）
- [ ] **路线 B：BingX 官方合约带单员（Copy Trading）**
  - 核查德国/欧盟地区 KYC 与 MiCA 规则是否允许开启带单
  - 策略代码 100% 私有留在自己 VPS，靠 30–90 天实盘业绩赚取跟单利润分成（零代码泄露、零退款售后）
- [ ] **路线 C：Build in Public 内容引流 + Open-Core 漏斗**
  - 在 X / YouTube / 小红书 / GitHub 分享“从零带 AI 打造 223 测试防过拟合量化系统 + €3.79 德国 VPS 跑实盘”的真实历程与踩坑录
  - 基础框架开源引流 → 进阶部署包 / 研报模板变现
