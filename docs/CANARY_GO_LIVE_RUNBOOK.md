# Akira 的 Canary 演练与 5 秒急救

**常规实盘只在 VPS 上运行。** Windows 用于纸盘、Canary 演练、零下单预检和紧急全平。同一个 BingX 账户同一时间只让一台机器跑一路 Canary。默认选 1A，S2-D 由 Akira 显式选择。

## Windows 上先清除旧凭据

曾按旧手册保存过凭据时，清掉 Windows 用户环境与当前窗口中的副本。关闭并重新打开先前已继承密钥的窗口和应用。

```powershell
Set-Location 'D:\QuantCore'
[Environment]::SetEnvironmentVariable('BINGX_API_KEY', $null, 'User')
[Environment]::SetEnvironmentVariable('BINGX_API_SECRET', $null, 'User')
Remove-Item Env:BINGX_API_KEY, Env:BINGX_API_SECRET -ErrorAction SilentlyContinue
$Cfg = 'configs/live_canary_tsmom.yaml'
```

## 演练与零下单预检

```powershell
.\scripts\register_live_canary_task.ps1 -DryRun -Config $Cfg
# 仅在需要 Windows 演练任务时执行
.\scripts\register_live_canary_task.ps1 -Apply -Config $Cfg
```

Windows 任务只会演练。若需测试 Telegram，把 `TELEGRAM_BOT_TOKEN` 和 `TELEGRAM_CHAT_ID` 设在当前窗口的 `Env:`，然后运行 `uv run --frozen --no-env-file qc test-telegram`。凭据不写入用户环境。

**实盘预检 0 下单，但会核验并设置合约单向持仓、全仓、2x 杠杆。** 仅在当前窗口输入获授权的临时凭据，命令完成后自动清理。正常情况下请在 VPS 做预检。绑定 VPS IPv4 的密钥无法从 Windows 使用。

```powershell
function Invoke-CanaryWithTemporaryKey([string[]]$Arguments) {
    try {
        Set-Item Env:BINGX_API_KEY ([Net.NetworkCredential]::new('', (Read-Host 'BingX API Key' -AsSecureString)).Password)
        Set-Item Env:BINGX_API_SECRET ([Net.NetworkCredential]::new('', (Read-Host 'BingX API Secret' -AsSecureString)).Password)
        uv run --frozen --no-env-file qc @Arguments
    } finally {
        Remove-Item Env:BINGX_API_KEY, Env:BINGX_API_SECRET -ErrorAction SilentlyContinue
    }
}
Invoke-CanaryWithTemporaryKey -Arguments @('live-step','--config',$Cfg,'--live','--i-confirm-live-orders','--preflight-only')
```

## 切到 VPS 与紧急全平

切换前先在 Windows 的任务计划程序里**停用并删除** `QuantCore Live Canary 4H`，并确认没有执行中的实例。按 [VPS 部署手册](../deploy/VPS_DEPLOY_GUIDE_ZH.md) 接管纸盘和 Canary。

急停时优先通过 VPS 或 BingX 网页操作。在 Windows 建停机文件只影响 Windows 上的进程。若必须在 Windows 发出紧急平仓，先停 VPS Canary 定时任务并确认没有在途执行，再使用获授权且允许该来源 IP 的应急凭据，并选与原仓位一致的配置。

```powershell
New-Item -ItemType File -Path .\KILL_SWITCH -Force | Out-Null
Invoke-CanaryWithTemporaryKey -Arguments @('emergency-flatten','--config',$Cfg,'--live','--i-confirm-live-orders')
```

停机文件由下一次风控步处理。急需马上平仓时执行全平命令或直接在 BingX 操作，核实挂单和仓位。断网恢复后核对成交，批次冷却为 18 根 4H。低于 $150 的资金保险丝会尝试全平并永久停机。
