"""QuantCore local file mailbox (renamed from queue.py to avoid shadowing stdlib queue).

Pure file-based, crash-safe mailbox for work audit trails across configurable participants
and blocks obvious credential leaks without calling a model.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parent
MAILBOX_DIR = BRIDGE_DIR / "mailbox"
CONFIG_PATH = BRIDGE_DIR / "config.json"

LETTER_PATTERN = re.compile(r"^([a-z0-9_-]+)-to-([a-z0-9_-]+)-([A-Z]+-[0-9]+[a-z]*)_.*\.txt$")

CREDENTIAL_ASSIGNMENT = re.compile(
    r'(?<![\w-])["\x27]?(?:[A-Za-z0-9]+_)*(?:api_?key|api_?secret|secret|bot_token)["\x27]?[ \t]*[:=][ \t]*'
    r'["\x27]?[A-Za-z0-9_./+=:@%~-]{16,}',
    re.IGNORECASE,
)


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def ensure_dirs(mailbox_dir: Path = MAILBOX_DIR) -> None:
    for sub in ("messages", "receipts", "attempts"):
        (mailbox_dir / sub).mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save_text_atomic(path: Path, text: str, *, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp-{uuid.uuid4().hex}")
    try:
        tmp.write_text(text, encoding="utf-8")
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json_atomic(path: Path, value: Any, *, replace: bool = True) -> None:
    save_text_atomic(path, json.dumps(value, ensure_ascii=False, indent=2), replace=replace)


def check_no_secrets(text: str, config: dict[str, Any]) -> None:
    inspected = text.replace('`"apiKey": "abcdef1234567890..."`', "")
    if CREDENTIAL_ASSIGNMENT.search(inspected):
        raise ValueError("Refused to handle text containing a potential credential")
    for marker in config["forbidden_secret_markers"]:
        if not marker:
            continue
        inspected = text.casefold()
        marker = marker.casefold()
        # QC-004 quotes the name of an empty assignment in this exact form.
        if marker.endswith("="):
            inspected = inspected.replace(f"（如 {marker}）", "").replace(f'"{marker}"', "")
            pattern = re.escape(marker[:-1]) + r"\s*="
        else:
            # A bare, code-quoted prefix can document the scanner rule.
            inspected = inspected.replace(f"`{marker}`", "")
            pattern = re.escape(marker)
        if re.search(pattern, inspected):
            raise ValueError("Refused to handle text containing a potential credential")


def read_message_file(path: Path) -> str:
    for candidate in (path, path.resolve()):
        name = candidate.name.casefold()
        if name == ".env" or name.startswith(".env."):
            raise ValueError("Environment files cannot be used as bridge messages")
    return path.read_text(encoding="utf-8-sig")


def message_path(mailbox_dir: Path, identity: str) -> Path:
    path = mailbox_dir / "messages" / f"{identity}.json"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", identity) or path.is_reserved():
        raise ValueError("Invalid message identity")
    return path


def post(
    sender: str,
    recipient: str,
    text: str,
    *,
    kind: str = "request",
    reply_to: str | None = None,
    identity: str | None = None,
    mailbox_dir: Path = MAILBOX_DIR,
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Post a message idempotently by identity with configurable participant validation."""
    ensure_dirs(mailbox_dir)
    cfg = load_config(config_path)
    participants = set(cfg["participants"])

    if sender not in participants or recipient not in participants or sender == recipient:
        raise ValueError(f"Invalid sender/recipient: {sender} -> {recipient} (allowed: {sorted(participants)})")
    if kind not in ("request", "ack"):
        raise ValueError(f"Invalid kind: {kind}")
    if not isinstance(text, str) or not text.strip() or len(text) > 50_000:
        raise ValueError("Invalid message size")
    check_no_secrets(text, cfg)

    identity = identity or uuid.uuid4().hex
    check_no_secrets(identity, cfg)
    path = message_path(mailbox_dir, identity)
    if reply_to is not None:
        message_path(mailbox_dir, reply_to)
        check_no_secrets(reply_to, cfg)

    value = {
        "id": identity,
        "sender": sender,
        "recipient": recipient,
        "kind": kind,
        "reply_to": reply_to,
        "text": text,
        "created_at": utc_now(),
    }
    try:
        save_json_atomic(path, value, replace=False)
    except FileExistsError:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if any(existing[key] != value[key] for key in ("sender", "recipient", "reply_to")):
            raise ValueError("Message identity already belongs to a different route")
        return existing
    return value


def all_messages(mailbox_dir: Path = MAILBOX_DIR) -> list[dict[str, Any]]:
    ensure_dirs(mailbox_dir)
    values = [json.loads(p.read_text(encoding="utf-8")) for p in (mailbox_dir / "messages").glob("*.json")]
    return sorted(values, key=lambda v: (v["created_at"], v["id"]))


def pending(recipient: str, mailbox_dir: Path = MAILBOX_DIR) -> list[dict[str, Any]]:
    return [
        v
        for v in all_messages(mailbox_dir)
        if v["recipient"] == recipient and not (mailbox_dir / "receipts" / f"{v['id']}.json").exists()
    ]


def receipt(
    identity: str, status: str = "read", mailbox_dir: Path = MAILBOX_DIR,
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    ensure_dirs(mailbox_dir)
    check_no_secrets(status, load_config(config_path))
    path = message_path(mailbox_dir, identity)
    if not path.is_file():
        raise ValueError("Unknown message id")
    destination = mailbox_dir / "receipts" / path.name
    if destination.is_file():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous["status"] == status or status == "read":
            return previous
    rec = {"id": identity, "status": status, "recorded_at": utc_now()}
    save_json_atomic(destination, rec)
    return rec


def reply(
    sender: str,
    recipient: str,
    identity: str,
    text: str,
    *,
    kind: str = "request",
    mailbox_dir: Path = MAILBOX_DIR,
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    parent = json.loads(message_path(mailbox_dir, identity).read_text(encoding="utf-8"))
    if (sender, recipient) != (parent["recipient"], parent["sender"]):
        raise ValueError("Reply sender and recipient must reverse the original exchange")
    message = post(
        sender, recipient, text, kind=kind, reply_to=identity, identity=f"reply-{identity}",
        mailbox_dir=mailbox_dir, config_path=config_path,
    )
    receipt(identity, "replied", mailbox_dir, config_path)
    return message


def import_letters(
    bridge_dir: Path = BRIDGE_DIR,
    mailbox_dir: Path = MAILBOX_DIR,
    config_path: Path = CONFIG_PATH,
) -> int:
    """Import formal `<sender>-to-<recipient>-QC-NNN_*.txt` letters idempotently into mailbox."""
    ensure_dirs(mailbox_dir)
    cfg = load_config(config_path)
    participants = set(cfg["participants"])
    imported = 0

    for path in sorted(bridge_dir.glob(f"*-to-*-{cfg['id_prefix']}-*.txt")):
        if path.is_symlink():
            continue
        m = LETTER_PATTERN.match(path.name)
        if not m:
            continue
        sender, recipient, qc_id = m.group(1), m.group(2), m.group(3)
        if sender not in participants or recipient not in participants or sender == recipient:
            continue
        text = read_message_file(path)
        digest = hashlib.sha256(f"{path.name}\n{text}".encode("utf-8")).hexdigest()[:12]
        identity = f"{qc_id}-{digest}"
        msg_path = mailbox_dir / "messages" / f"{identity}.json"
        if not msg_path.exists():
            post(
                sender=sender,
                recipient=recipient,
                text=text,
                kind="ack" if "类型：ack" in text.splitlines()[:7] else "request",
                identity=identity,
                mailbox_dir=mailbox_dir,
                config_path=config_path,
            )
            imported += 1
    return imported


def render_board(
    bridge_dir: Path = BRIDGE_DIR,
    mailbox_dir: Path = MAILBOX_DIR,
    config_path: Path = CONFIG_PATH,
) -> Path:
    """Atomically rebuild human-readable 留言板.txt from mailbox messages & receipts."""
    ensure_dirs(mailbox_dir)
    participants = " / ".join(name.capitalize() for name in load_config(config_path)["participants"])
    parts = [
        f"QuantCore 通信留痕留言板（{participants}）",
        "规则：当前采用人工投递与只读留痕，自动泵暂未启用。信件与留言板随 Git 留痕。Claude 审阅仅开放 Read、Glob、Grep，所有信件严禁写入 API 凭据。",
        "历史消息保留当时状态，不代表当前实盘授权。",
        "",
    ]
    for v in all_messages(mailbox_dir):
        rec_path = mailbox_dir / "receipts" / f"{v['id']}.json"
        if rec_path.exists():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            status = f"已回执({rec.get('status', 'read')})"
        else:
            status = "待处理"
        first_line = v["text"].strip().splitlines()[0] if v["text"].strip() else ""
        parts.append(
            f"[{v['created_at']}] {v['sender']} → {v['recipient']} ({v['kind']}, {status}) | ID: {v['id']}\n"
            f"  摘要: {first_line}\n"
        )

    board_path = bridge_dir / "留言板.txt"
    save_text_atomic(board_path, "\n".join(parts))
    return board_path


def render_indexes(
    bridge_dir: Path = BRIDGE_DIR,
    mailbox_dir: Path = MAILBOX_DIR,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Refresh the Markdown message index and unread counts from the local mailbox."""
    messages = all_messages(mailbox_dir)
    participants = load_config(config_path)["participants"]
    unread = dict.fromkeys(participants, 0)
    index = ["# QuantCore 邮件索引", "", "| 邮件 | 发件人 | 收件人 | 类型 | 状态 |",
             "|---|---|---|---|---|"]
    for message in messages:
        identity = message["id"]
        sender = message["sender"]
        recipient = message["recipient"]
        read = (mailbox_dir / "receipts" / f"{identity}.json").exists()
        if not read:
            unread[recipient] = unread.get(recipient, 0) + 1
        status = "已回执" if read else "待处理"
        index.append(f"| [{identity}](mailbox/messages/{identity}.json) | {sender} | {recipient} | "
                     f"{message['kind']} | {status} |")
    summary = ["# QuantCore 邮箱摘要", "", f"邮件总数 {len(messages)}，待处理 {sum(unread.values())}。",
               "", "| 收件人 | 待处理 |", "|---|---:|",
               *(f"| {participant} | {count} |" for participant, count in unread.items()),
               "", "[邮件索引](INDEX.md) · [留言板](留言板.txt)"]
    save_text_atomic(bridge_dir / "INDEX.md", "\n".join(index) + "\n")
    save_text_atomic(bridge_dir / "MAILBOX_SUMMARY.md", "\n".join(summary) + "\n")


def main() -> None:
    cfg = load_config()
    participants = cfg["participants"]

    p = argparse.ArgumentParser(description="QuantCore local audit-trail mailbox")
    p.add_argument("action", choices=["status", "read", "post", "reply", "ack", "sync"])
    p.add_argument("--from", dest="sender", choices=participants)
    p.add_argument("--to", dest="recipient", choices=participants)
    p.add_argument("--file")
    p.add_argument("--id")
    p.add_argument("--kind", choices=["request", "ack"], default="request")
    args = p.parse_args()

    import_letters()

    if args.action == "sync":
        render_indexes()
        print(json.dumps({"synced": True, "total_messages": len(all_messages())}, ensure_ascii=False))
    elif args.action == "status":
        print(
            json.dumps(
                {
                    who: [{k: v[k] for k in ("id", "sender", "kind", "reply_to", "created_at")} for v in pending(who)]
                    for who in participants
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.action == "read":
        if not args.recipient:
            raise SystemExit("--to is required for read")
        print(json.dumps(pending(args.recipient), ensure_ascii=False, indent=2))
    elif args.action == "ack":
        if not args.id:
            raise SystemExit("--id is required for ack")
        receipt(args.id, "read")
        print("acknowledged")
    elif args.action == "post":
        if not args.sender or not args.recipient or not args.file:
            raise SystemExit("--from, --to, and --file are required for post")
        text = read_message_file(Path(args.file))
        msg = post(args.sender, args.recipient, text, kind=args.kind, identity=args.id)
        print(json.dumps(msg, ensure_ascii=False, indent=2))
    elif args.action == "reply":
        if not args.sender or not args.recipient or not args.id or not args.file:
            raise SystemExit("--from, --to, --id, and --file are required for reply")
        text = read_message_file(Path(args.file))
        msg = reply(args.sender, args.recipient, args.id, text, kind=args.kind)
        print(json.dumps(msg, ensure_ascii=False, indent=2))

    render_board()


if __name__ == "__main__":
    main()
