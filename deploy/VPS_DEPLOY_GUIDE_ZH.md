# QuantCore 在 Hetzner 德国 VPS 的五步部署

1. **先体检，再推 Private 库。** GitHub 新建空的 Private 仓库。在本机仓库运行 `python deploy/pre_push_security_audit.py`。看到 PASS 后，在拟推送的文件进入 Git 索引时再跑一次；遇到 FAIL，按规则和位置处理后再推。审核通过并提交后，空库可用 `git remote add origin git@github.com:OWNER/REPO.git` 和 `git push -u origin HEAD`；已有远端时先核对地址。VPS 用单独的 GitHub 只读 Deploy Key，账户密钥留在服务器。 [GitHub Deploy Key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys#deploy-keys)

2. **开德国 Ubuntu 24.04 小机。** 在 Hetzner Cloud 选择德国机房和 Ubuntu 24.04，用你手机或电脑的 SSH 公钥开机。用 SSH 登录有 sudo 权限的账户。 [Hetzner Cloud](https://docs.hetzner.com/cloud/servers/getting-started/creating-a-server/)

3. **装 uv，拉代码。** 在 VPS 用 `ssh-keygen -t ed25519` 生成仓库密钥，选用默认路径；把生成的 `.pub` 公钥加为 GitHub 只读 Deploy Key，并核对首次连接的 GitHub SSH 指纹。将下面的 OWNER/REPO 换成你的库名。若从 Windows 接管已有状态，先停旧端，使用一致的 SQLite 备份迁移所需状态到 `/opt/quantcore/data`，同一 Canary 只保留一个写入端。uv 安装路径固定在 `/usr/local/bin`。 [uv 安装参数](https://docs.astral.sh/uv/reference/installer/#unmanaged-installations)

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

4. **分开放密钥。** 参照 `deploy/env.example`。Paper 只填 Telegram 两项，Canary 演练也只填 Telegram。等批准实盘再把禁提现、限制服务器 IP 的 BingX 交易凭据填进 Canary 文件。

   ```bash
   sudo install -d -m 0700 /etc/quantcore
   sudo sh -c 'umask 077; touch /etc/quantcore/paper.env /etc/quantcore/canary.env'
   sudo chown root:root /etc/quantcore/{paper,canary}.env
   sudo chmod 600 /etc/quantcore/{paper,canary}.env
   sudoedit /etc/quantcore/paper.env /etc/quantcore/canary.env
   ```

5. **先验收，再开定时；手机 SSH 可停。** 装好 unit 后先检查 `dry_run` 和 `new_fills=[]`，再验证手机收到 Telegram 测试消息。两项通过后开启两个 timer。Paper 每 4 小时 UTC :05，Canary :07；两者共享写锁，遇到重叠会排队。Paper 重启后可补一次，Canary 跳过错过的时段。批准实盘后，按 Canary unit 注释用 `sudo systemctl edit quantcore-canary.service` 写入覆盖项。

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
   qcrun canary live-step --config configs/live_canary_s2d.yaml --no-live --preflight-only
   qcrun paper test-telegram
   qcrun canary test-telegram
   sudo systemctl enable --now quantcore-paper.timer quantcore-canary.timer
   systemctl list-timers 'quantcore-*'
   ```

   日志看 `sudo journalctl -u quantcore-canary.service -n 50`。**急停**先执行 `sudo touch /opt/quantcore/KILL_SWITCH && sudo systemctl stop quantcore-canary.timer`。哨兵由程序下一次运行时处理。已有实盘仓位且要马上平仓，用 `systemctl is-active quantcore-canary.service` 确认在途 Canary 服务退出后，重新定义上面的 `qcrun` 并执行 `qcrun canary emergency-flatten --config configs/live_canary_s2d.yaml --live --i-confirm-live-orders --notify`，检查 `flatten_complete=true`。这个命令会提交实盘减仓单。
