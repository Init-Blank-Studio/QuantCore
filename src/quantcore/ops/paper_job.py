"""Windows scheduler entry point for one serialized QuantCore paper update."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import msvcrt
import os
from pathlib import Path
import subprocess


def main(notify: bool = False) -> int:
    logs = Path("logs")
    logs.mkdir(exist_ok=True)
    with (logs / "paper-update.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return 0

        with (logs / "paper-update.log").open("ab", buffering=0) as log:
            def write_event(message: str) -> None:
                timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                log.write(f"[{timestamp}] {message}\n".encode("utf-8"))

            args = ["run", "--frozen", "qc", "paper-step", "--tier", "all", "--notify" if notify else "--no-notify"]
            write_event(f"Starting uv {' '.join(args)}")
            try:
                uv = os.environ.get("QUANTCORE_UV_EXE", "uv")
                with subprocess.Popen(
                    [uv, *args],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                    env={**os.environ, "PYTHONUTF8": "1"},
                ) as process:
                    for line in process.stdout:
                        write_event(line.rstrip("\r\n"))
                    return_code = process.wait()
            except OSError as exc:
                write_event(f"Unable to start uv: {type(exc).__name__}")
                return 1
            write_event(f"Finished with code {return_code}")
            return return_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notify", action="store_true")
    raise SystemExit(main(notify=parser.parse_args().notify))
