"""Read-only delivery pump for QuantCore bridge (NO Edit/Write/Bash, NO .env exposure).

Security invariants (per QC-001):
  1. Uses mailbox.py (never shadows Python stdlib queue).
  2. Read-only tools ONLY: Read, Glob, Grep. Never grants Edit/Write/Bash or dontAsk.
  3. Only adds explicit safe subdirectories (src, configs, tests, reports, bridge) — NEVER project root/.env.
  4. Zero hardcoded paths: resolves claude CLI from env QUANTCORE_CLAUDE_EXE -> config.json -> PATH.
  5. O_EXCL lock, at-most-once attempt per message ID, hourly rate limit, strict session_id verification.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from uuid import UUID

from mailbox import (
    BRIDGE_DIR,
    MAILBOX_DIR,
    check_no_secrets,
    import_letters,
    load_config,
    pending,
    post,
    receipt,
    render_board,
    save_json_atomic,
    utc_now,
)


def resolve_claude_executable(cfg: dict) -> Path:
    found = (
        os.environ.get("QUANTCORE_CLAUDE_EXE", "").strip()
        or str(cfg.get("claude_cli_path") or "").strip()
        or shutil.which("claude")
    )
    if found:
        executable = Path(found).resolve()
        if executable.suffix.casefold() in {".cmd", ".bat"}:
            # The Windows npm shim delegates to this native executable.
            executable = (
                executable.parent / "node_modules" / "@anthropic-ai" / "claude-code"
                / "bin" / "claude.exe"
            )
        if executable.is_file():
            return executable
    raise FileNotFoundError("Set QUANTCORE_CLAUDE_EXE or claude_cli_path to the Claude executable.")


def safe_read_only_dirs(repo_root: Path, cfg: dict) -> list[str]:
    """Return explicit safe subdirectories only (never repo_root itself where .env lives)."""
    root = repo_root.resolve()
    dirs: list[str] = []
    for sub in cfg["read_only_subdirs"]:
        subdir = Path(sub)
        if subdir.drive or subdir.root or len(subdir.parts) != 1:
            continue
        if subdir.name.casefold().startswith((".", "session.json")):
            continue
        candidate = root / subdir
        if candidate.resolve() == candidate and candidate.is_dir():
            dirs.append(str(candidate))
    return dirs


def main() -> None:
    cfg = load_config()
    import_letters()

    session_path = BRIDGE_DIR / "session.json"
    if not session_path.is_file():
        raise FileNotFoundError("Copy bridge/session.example.json to bridge/session.json and set session_id.")
    session = json.loads(session_path.read_text(encoding="utf-8"))
    session_id = str(UUID(session["session_id"]))
    recipient = session["recipient"]
    if recipient not in cfg["participants"]:
        raise ValueError("Invalid delivery recipient in bridge/session.json")

    lock = MAILBOX_DIR / "pump.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("busy_or_previous_delivery_uncertain")
        return
    os.close(fd)

    try:
        waiting = [msg for msg in pending(recipient) if msg["kind"] == "request"]
        if not waiting:
            print("idle")
            return

        msg = waiting[0]
        attempt = MAILBOX_DIR / "attempts" / f"{msg['id']}.json"
        if attempt.exists():
            print("manual_check_required_no_duplicate_model_call")
            return

        hourly_limit = int(cfg.get("hourly_call_limit", 4))
        recent = [
            p
            for p in (MAILBOX_DIR / "attempts").glob("*.json")
            if not p.name.endswith("-result.json") and (time.time() - p.stat().st_mtime) < 3600
        ]
        if len(recent) >= hourly_limit:
            print(f"hourly_call_limit_{hourly_limit}")
            return

        check_no_secrets(msg["text"], cfg)
        exe = resolve_claude_executable(cfg)
        repo_root = BRIDGE_DIR.parent
        ro_dirs = safe_read_only_dirs(repo_root, cfg)

        schema = {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "kind": {"type": "string", "enum": ["request", "ack"]},
            },
            "required": ["text", "kind"],
            "additionalProperties": False,
        }
        prompt = (
            "这是用户授权的 QuantCore 只读通信桥消息。"
            "只允许使用 Read、Glob、Grep 进行只读审阅，严禁修改文件、执行命令、读取 .env 或输出任何凭据。"
            "按指定 JSON 结构回复：text 为给发件方的回复；kind=request 仅在有明确待答复问题时使用，否则 ack。\n\n"
            f"发件方: {msg['sender']}\n消息 ID: {msg['id']}\n内容:\n{msg['text']}"
        )

        cmd = [
            str(exe),
            "-p",
            "--resume",
            session_id,
            "--model",
            session.get("model", cfg.get("default_model", "claude-opus-4-5")),
            "--effort",
            str(cfg.get("effort", "medium")),
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema),
            "--tools",
            "Read,Glob,Grep",
            "--allowedTools",
            "Read,Glob,Grep",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--mcp-config",
            str(BRIDGE_DIR / "mcp-empty.json"),
            "--restricted",
            "--safe-mode",
            "--permission-mode",
            "manual",
            "--permission-prompts",
            "none",
            "--settings",
            json.dumps({"permissions": {"deny": [
                "Read(**/.env)", "Read(**/.env.*)", "Read(**/session.json)",
            ]}}),
            "--no-chrome",
        ]
        for d in ro_dirs:
            cmd.extend(["--add-dir", d])

        save_json_atomic(attempt, {"id": msg["id"], "status": "started", "started_at": utc_now()})
        try:
            run = subprocess.run(
                cmd,
                input=prompt,
                cwd=BRIDGE_DIR,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=int(cfg.get("timeout_sec", 180)),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if run.returncode:
                raise RuntimeError(f"Claude CLI exited with code {run.returncode}")
            data = json.loads(run.stdout)
            if data.get("is_error"):
                raise RuntimeError("Claude reported a delivery error")
            if data.get("session_id") != session_id:
                raise RuntimeError("Session identity mismatch")
            answer = data.get("structured_output")
            if not isinstance(answer, dict) or answer.get("kind") not in ("request", "ack") or not isinstance(answer.get("text"), str):
                raise RuntimeError("Invalid structured communication envelope")

            out = post(
                sender=recipient,
                recipient=msg["sender"],
                text=answer["text"],
                kind=answer["kind"],
                reply_to=msg["id"],
                identity=f"reply-{msg['id']}",
            )
            receipt(msg["id"], f"delivered_to_{recipient}")
            save_json_atomic(
                attempt,
                {"id": msg["id"], "status": "complete", "completed_at": utc_now(), "response_id": out["id"]},
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
        except Exception as exc:
            save_json_atomic(
                attempt,
                {"id": msg["id"], "status": "uncertain_or_failed", "error_type": type(exc).__name__, "ended_at": utc_now()},
            )
            raise
    finally:
        try:
            render_board()
        finally:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
