# QuantCore 在 Hetzner 德国 VPS 的五步部署

审计和状态导出都使用下文的项目 Python 3.12+ 命令，请勿用系统 Python 运行这两个脚本。

1. **先体检，再推 Private 库。** GitHub 新建空的 Private 仓库。在本机仓库运行 `uv run --frozen --no-env-file python deploy/pre_push_security_audit.py`。看到 PASS 后，在拟推送的文件进入 Git 索引时再跑一次；遇到 FAIL，按规则和位置处理后再推。审核通过并提交后，空库可用 `git remote add origin git@github.com:OWNER/REPO.git` 和 `git push -u origin HEAD`；已有远端时先核对地址。VPS 用单独的 GitHub 只读 Deploy Key，账户密钥留在服务器。 [GitHub Deploy Key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys#deploy-keys)

2. **开德国 Ubuntu 24.04 小机。** 在 Hetzner Cloud 选择德国机房和 Ubuntu 24.04，用你手机或电脑的 SSH 公钥开机。用 SSH 登录有 sudo 权限的账户。 [Hetzner Cloud](https://docs.hetzner.com/cloud/servers/getting-started/creating-a-server/)

3. **装 uv，拉代码。** 在 VPS 用 `ssh-keygen -t ed25519` 生成仓库密钥，选用默认路径；把生成的 `.pub` 公钥加为 GitHub 只读 Deploy Key，并核对首次连接的 GitHub SSH 指纹。将下面的 OWNER/REPO 换成你的库名。若从 Windows 接管已有状态，先走下方的迁移步骤。uv 安装路径固定在 `/usr/local/bin`。 [uv 安装参数](https://docs.astral.sh/uv/reference/installer/#unmanaged-installations)

   ```bash
   sudo apt-get update && sudo apt-get install -y git curl ca-certificates util-linux
   curl -fsSL https://astral.sh/uv/install.sh | sudo env UV_UNMANAGED_INSTALL=/usr/local/bin sh
   getent passwd quantcore >/dev/null || sudo useradd -r -U -m -d /var/lib/quantcore -s /usr/sbin/nologin quantcore
   sudo install -d -o "$(id -u)" -g "$(id -g)" /opt/quantcore
   git clone git@github.com:OWNER/REPO.git /opt/quantcore
   sudo chown -R root:root /opt/quantcore
   sudo install -d -m 0700 -o quantcore -g quantcore /var/lib/quantcore /opt/quantcore/{data,reports}
   cd /opt/quantcore
   sudo -u quantcore env HOME=/var/lib/quantcore UV_CACHE_DIR=/var/lib/quantcore/uv/cache UV_PROJECT_ENVIRONMENT=/var/lib/quantcore/venv /usr/local/bin/uv sync --frozen --no-dev
   ```

4. **分开放密钥。** 参照 `deploy/env.example`。Paper 只填 Telegram 两项，Canary 演练也只填 Telegram。获批后才在 VPS 的 Canary 文件中加入 BingX 凭据。用专用 Key，只开合约交易，禁止提现，并绑定 VPS 的固定公网 IPv4。同一 BingX 账户同一时间只让一台机器跑一路 Canary。建议入金至少 $250。净值峰值若仍等于起始资金，$200 的 25% 软回撤线恰在 $150。净值一旦跌破 $150，资金保险丝会走全平、永久停机，软回撤冷却的空间很小。$250 时 $150 对应 40% 硬回撤；峰值上升后两条回撤线随之变化。

   ```bash
   sudo install -d -m 0700 /etc/quantcore
   sudo sh -c 'umask 077; touch /etc/quantcore/paper.env /etc/quantcore/canary.env'
   sudo chown root:root /etc/quantcore/{paper,canary}.env
   sudo chmod 600 /etc/quantcore/{paper,canary}.env
   sudoedit /etc/quantcore/paper.env /etc/quantcore/canary.env
   ```

5. **先验收，再开定时；手机 SSH 可停。** 装好 unit 后先检查 `dry_run` 和 `new_fills=[]`，再验证手机收到 Telegram 测试消息。两项通过后开启两个 timer。Paper 每 4 小时 UTC :05，Canary :07；两者共享写锁，遇到重叠会排队。Paper 重启后可补一次，Canary 跳过错过的时段。从 Windows 接管时，先完成下方水位核对，再启用 timer。常规实盘只在 VPS 运行，批准后按 Canary unit 注释用 `sudo systemctl edit quantcore-canary.service` 显式开启，默认 1A。如 Akira 选定 S2-D，把各条命令的 `--config` 换成 `configs/live_canary_s2d.yaml`。实盘预检加 `--live --i-confirm-live-orders` 取代 `--no-live`，保持 `--preflight-only`。预检零下单，会核验并设置单向持仓、全仓、2x 杠杆。

   ```bash
   sudo install -m 0644 deploy/systemd/quantcore-{paper,canary}.{service,timer} /etc/systemd/system/
   sudo systemctl daemon-reload
   qcrun() {
     local profile=$1; shift
     sudo systemd-run --wait --pipe --collect -p User=quantcore -p WorkingDirectory=/opt/quantcore \
       -p "EnvironmentFile=/etc/quantcore/$profile.env" -E HOME=/var/lib/quantcore -E UV_NO_DEV=1 \
       -E UV_CACHE_DIR=/var/lib/quantcore/uv/cache -E UV_PROJECT_ENVIRONMENT=/var/lib/quantcore/venv \
       -- /usr/local/bin/uv run --frozen qc "$@"
   }
   qcrun canary live-step --config configs/live_canary_tsmom.yaml --no-live --preflight-only
   qcrun paper test-telegram
   qcrun canary test-telegram
   sudo systemctl enable --now quantcore-paper.timer quantcore-canary.timer
   systemctl list-timers 'quantcore-*'
   ```

   日志看 `sudo journalctl -u quantcore-canary.service -n 50`。**急停**先执行 `sudo touch /opt/quantcore/KILL_SWITCH && sudo systemctl stop quantcore-canary.timer`。哨兵由程序下一次运行时处理。已有实盘仓位且要马上平仓，用 `systemctl is-active quantcore-canary.service` 确认在途 Canary 服务退出后，重新定义上面的 `qcrun` 并执行 `qcrun canary emergency-flatten --config configs/live_canary_tsmom.yaml --live --i-confirm-live-orders --notify`，检查 `flatten_complete=true`。这个命令会提交实盘减仓单。

   资金下限触发并全平后，Canary 每 4H 仍可能重复推送资金下限告警。核实挂单、持仓和停机状态后，用 `sudo systemctl stop quantcore-canary.timer` 停掉定时器。

## 重建 VPS 时恢复已批准的 S2-D 实盘覆盖

基础 service 和 timer 保持演练默认。以下两份无密钥 drop-in 备案已批准的 S2-D、双实盘确认和 UTC :01 日程。仅在恢复该实盘实例时安装，先确认旧 VPS 已停、实盘凭据已在新 VPS 独立配置，并通过 S2-D 实盘预检。安装 drop-in 前应暂停新 VPS 的 Canary timer。

```bash
sudo install -d /etc/systemd/system/quantcore-canary.service.d /etc/systemd/system/quantcore-canary.timer.d
sudo install -m 0644 deploy/systemd/quantcore-canary.service.live-override.example /etc/systemd/system/quantcore-canary.service.d/override.conf
sudo install -m 0644 deploy/systemd/quantcore-canary.timer.live-override.example /etc/systemd/system/quantcore-canary.timer.d/override.conf
sudo systemctl daemon-reload
systemctl cat quantcore-canary.service quantcore-canary.timer
systemctl show quantcore-canary.service -p ExecStart
systemctl show quantcore-canary.timer -p TimersCalendar -p AccuracyUSec -p RandomizedDelayUSec
```

核对其他 drop-in、运行策略和 UTC :01 调度后，再启用 `quantcore-canary.timer`。密钥继续通过 VPS 权限受限的环境文件提供。

## 从 Windows 迁移到 VPS

1. 在 Windows 停用纸盘与 Canary 定时任务，删除 Windows Canary 任务并确认没有在途任务。在 VPS 保持 timer 停用。同一个 BingX 账户只由选定的 VPS 实盘实例接管。
2. 从 Windows 仓库根目录运行 `uv run --frozen --no-env-file python deploy/export_state.py --out "$env:USERPROFILE\QuantCore-backups"`，如需带上行情缓存再加 `--include-market-cache`。保管好带 UTC 时间戳的 ZIP 和同目录 `manifest.json`。ZIP 内也有一份清单，包含各账本的最新快照。若导出提示 `KILL_SWITCH` 正启用，在 VPS 按原停机意图单独重建停机文件。
3. 用 `scp <归档文件> <VPS登录名>@<VPS主机名>:~/` 传 ZIP。在 VPS 先解压到空的临时目录，按清单核对文件大小及 SHA-256，再把其中的 `data/`、`reports/`、`experiments/` 合入 `/opt/quantcore/` 的对应位置。已有目标账本时先备份。用 `sudo chown -R quantcore:quantcore /opt/quantcore/{data,reports,experiments}` 修正实际存在的运行目录归属。
4. 用清单对照四路水位。最好在下一根 4H 收盘前，用上面定义的 `qcrun paper paper-step --tier all --no-notify` 手动试一次，确认四路最后处理时间与 Windows 一致，尚未开盘的账户仍等待。若已有新收盘，先确认恢复时的原水位一致，再确认手动运行从该水位连续推进。
5. 确认账本与纸盘报告正确后，再启用 VPS 的 paper 和 Canary timer。Canary 初始是演练，实盘仍需显式批准和双确认。
