"""Send an explicitly supplied message to the QuantCore Marvin thread."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from mailbox import BRIDGE_DIR, check_no_secrets, load_config, read_message_file

THREAD_ID = "01a22494-7a18-7321-bf73-b90c47faf85e"


def resolve_codex_executable() -> Path:
    override = os.environ.get("QUANTCORE_CODEX_EXE", "").strip()
    if override:
        path = Path(override).resolve()
        if not path.is_file():
            raise FileNotFoundError("QUANTCORE_CODEX_EXE does not point to a file")
        return path

    local_app_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    bin_dir = local_app_data / "OpenAI" / "Codex" / "bin"
    candidates = [path for path in bin_dir.glob("*/codex.exe") if path.is_file()]
    if not candidates:
        raise FileNotFoundError("Codex CLI not found under LOCALAPPDATA; set QUANTCORE_CODEX_EXE")
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.parent.name)).resolve()


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Send to the QuantCore Marvin thread")
    parser.add_argument("--from", dest="sender", default="neon", choices=cfg["participants"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--message")
    source.add_argument("--file", type=Path)
    args = parser.parse_args()
    if args.sender not in cfg["participants"] or args.sender == "marvin":
        parser.error("--from must name a configured participant other than Marvin")
    if args.message is None and args.file is None and sys.stdin.isatty():
        parser.error("supply --message, --file, or piped stdin")

    try:
        if args.file is not None:
            message = read_message_file(args.file)
        elif args.message is not None:
            message = args.message
        else:
            message = sys.stdin.buffer.read().decode("utf-8-sig")
        if not message.strip():
            parser.error("message is empty")
        check_no_secrets(message, cfg)
        executable = resolve_codex_executable()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    prompt = f"[代理间通信；来源：{args.sender.capitalize()}；目标：QuantCore/Marvin]\n{message}"
    result = subprocess.run(
        [
            str(executable), "queue", "--thread", THREAD_ID, "--message", prompt,
        ],
        capture_output=True, text=True, encoding="utf-8", timeout=30,
        cwd=BRIDGE_DIR.parent,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
