# Akira 的 Canary 上线与 5 秒急救

在 `D:\QuantCore` 打开 PowerShell。**1A 和 S2-D 二选一，同一个 BingX 账户只跑一路。**

**1. 建专用 API Key。** 在 BingX 只开合约交易，**严禁勾提现**，建议绑定自己的固定公网 IP。用下面的命令把凭据存到 Windows 用户环境，同时让当前窗口生效。输入会隐藏。

```powershell
Set-Location 'D:\QuantCore'
function Set-CanarySecret($Name) {
    $Secret = [Net.NetworkCredential]::new('', (Read-Host $Name -AsSecureString)).Password
    if ([string]::IsNullOrWhiteSpace($Secret)) { throw "$Name cannot be empty" }
    [Environment]::SetEnvironmentVariable($Name, $Secret, 'User')
    Set-Item "Env:$Name" $Secret
}
Set-CanarySecret BINGX_API_KEY
Set-CanarySecret BINGX_API_SECRET
Set-CanarySecret TELEGRAM_BOT_TOKEN
Set-CanarySecret TELEGRAM_CHAT_ID
```

**2. 选配置，先预检。预检 0 下单，但会核验并设置合约单向持仓、全仓、2x 杠杆。**

```powershell
$Cfg = 'configs/live_canary_tsmom.yaml'  # 1A。如选 S2-D，换成 configs/live_canary_s2d.yaml
uv run --frozen --no-env-file qc live-step --config $Cfg --live --i-confirm-live-orders --preflight-only
```

**3. 在同一窗口试告警，再单次试跑。** Telegram 测试必须送达。下一条会允许真实订单，跑完到 BingX 核对订单和持仓。

```powershell
uv run --frozen --no-env-file qc test-telegram
uv run --frozen --no-env-file qc live-step --config $Cfg --live --i-confirm-live-orders --notify
```

**4. 先预览，再启用。** 任务名为 `QuantCore Live Canary 4H`，UTC 00/04/08/12/16/20 点的 :07 运行，比纸盘晚两分钟。任务需要该 Windows 用户保持登录。若任务拿不到刚保存的变量，重新登录 Windows。

```powershell
.\scripts\register_live_canary_task.ps1 -DryRun -Config $Cfg
# 只执行与你第 2 步一致的一行
.\scripts\register_live_canary_task.ps1 -Apply -EnableLiveOrders -Config 'configs/live_canary_tsmom.yaml'
.\scripts\register_live_canary_task.ps1 -Apply -EnableLiveOrders -Config 'configs/live_canary_s2d.yaml'
```

**5. 5 秒急救。** 先建总停机文件，后续风控步会停止开新仓并尝试减仓。急需现在全平时，立即执行第二条，并在 BingX 核实已经空仓。若工具报错、锁忙或断网，直接在 BingX 检查挂单和持仓。确认仓位前，保持停机文件。

```powershell
New-Item -ItemType File -Path .\KILL_SWITCH -Force | Out-Null
uv run --frozen --no-env-file qc emergency-flatten --config $Cfg --live --i-confirm-live-orders --notify
```

**停机后看三处**：BingX 的订单与余额、`logs/live-canary.log` 的退出码、Canary 战报（`reports/live_canary_report.md` 或 `reports/live_canary_s2d_report.md`）。断网中断批次恢复后核对成交，系统按 18 根 4H 风控步冷却（约三天）。低于 $150 走减仓全平并永久停机。高于 $350 冷启动拒绝，运行中限制新增敞口。确认持仓、挂单和停机原因后再恢复。
