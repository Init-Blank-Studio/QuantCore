"""Run one serialized Canary step for the Windows task scheduler."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
from typing import BinaryIO

if os.name == "nt":
    import msvcrt
else:
    import fcntl


DEFAULT_CONFIG = "configs/live_canary_tsmom.yaml"
CONFIGS = (DEFAULT_CONFIG, "configs/live_canary_s2d.yaml")
TELEGRAM_KEYS = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")


def _write_event(log: BinaryIO, message: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.write(f"[{timestamp}] {message}\n".encode("utf-8"))


def _lock_file(lock: BinaryIO) -> None:
    lock.seek(0)
    if os.name == "nt":
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _uv_executable() -> str:
    if override := os.environ.get("QUANTCORE_UV_EXE"):
        return override
    if os.name == "nt":
        local = Path.home() / ".local/bin/uv.exe"
        if local.is_file():
            return str(local)
    return "uv"


def main(
    *, live: bool = False, confirm_live: bool = False, config: str = DEFAULT_CONFIG, notify: bool = False,
) -> int:
    logs = Path("logs")
    logs.mkdir(exist_ok=True)
    with (logs / "live-canary.log").open("ab", buffering=0) as log:
        if live and not confirm_live:
            _write_event(log, "Refused: live orders require both confirmation flags; exit code 2")
            return 2
        if config not in CONFIGS:
            _write_event(log, "Refused: unsupported Canary configuration; exit code 2")
            return 2

        with (logs / "live-canary.lock").open("a+b") as lock:
            try:
                _lock_file(lock)
            except OSError:
                _write_event(log, "Skipped: lock busy (another Canary job is running); exit code 0")
                return 0

            env = {**os.environ, "PYTHONUTF8": "1", "UV_NO_ENV_FILE": "1"}
            env.pop("UV_ENV_FILE", None)
            # The CLI otherwise falls back to a dotenv file for Telegram.
            if notify and not all(env.get(key, "").strip() for key in TELEGRAM_KEYS):
                _write_event(log, "Notification skipped: Telegram process settings are incomplete")
                notify = False
            args = ["run", "--frozen", "qc", "live-step", "--config", config]
            if live:
                args.extend(("--live", "--i-confirm-live-orders"))
            args.append("--notify" if notify else "--no-notify")
            mode = "live" if live else "dry-run"
            _write_event(log, f"Starting Canary mode={mode}, config={config}, notify={notify}")
            try:
                # Child output or exception text can contain headers, tokens or environment values.
                process = subprocess.run(
                    [_uv_executable(), *args], env=env, check=False,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError:
                _write_event(log, "Unable to start uv; exit code 1")
                return 1
            _write_event(log, f"Finished with exit code {process.returncode}")
            return process.returncode


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--i-confirm-live-orders", action="store_true", dest="confirm_live")
    parser.add_argument("--config", choices=CONFIGS, default=DEFAULT_CONFIG)
    parser.add_argument("--notify", action=argparse.BooleanOptionalAction, default=False)
    return main(**vars(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(_cli())
