import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


BRIDGE = Path(__file__).resolve().parents[1] / "bridge"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, BRIDGE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mailbox(monkeypatch):
    module = load_module("quantcore_bridge_mailbox", "mailbox.py")
    monkeypatch.setitem(sys.modules, "mailbox", module)
    return module


def test_bridge_first_on_sys_path_does_not_shadow_queue():
    subprocess.run(
        [
            sys.executable, "-c",
            "import sys, sysconfig; from pathlib import Path; "
            "sys.path.insert(0, sys.argv[1]); import queue; "
            "assert Path(queue.__file__).resolve() == "
            "Path(sysconfig.get_path('stdlib'), 'queue.py').resolve()",
            str(BRIDGE),
        ],
        check=True,
    )


def test_post_reply_ack_and_idempotency_for_configured_participants(mailbox, tmp_path):
    assert mailbox.load_config()["participants"] == ["neon", "claude", "marvin", "akira", "marvin2"]
    options = {"mailbox_dir": tmp_path}
    one = mailbox.post("neon", "claude", "Review", identity="review", **options)
    assert mailbox.post("neon", "claude", "Retry", identity="review", **options) == one
    with pytest.raises(ValueError, match="different route"):
        mailbox.post("akira", "marvin", "Other route", identity="review", **options)
    with pytest.raises(ValueError, match="reverse"):
        mailbox.reply("claude", "akira", one["id"], "Wrong recipient", **options)
    two = mailbox.reply("claude", "neon", one["id"], "Reviewed", kind="ack", **options)
    assert two["reply_to"] == one["id"]
    assert mailbox.reply("claude", "neon", one["id"], "Retry", **options) == two
    assert mailbox.receipt(one["id"], **options)["status"] == "replied"
    assert mailbox.pending("claude", **options) == []
    assert mailbox.pending("neon", **options) == [two]
    three = mailbox.post("akira", "marvin", "Implement", **options)
    ack = mailbox.receipt(three["id"], **options)
    assert ack["status"] == "read"
    assert mailbox.receipt(three["id"], **options) == ack
    assert mailbox.pending("marvin", **options) == []
    assert len(mailbox.all_messages(**options)) == 3


def test_invalid_participants_and_message_paths_are_rejected(mailbox, tmp_path):
    for sender, recipient in [("other", "marvin"), ("neon", "other"), ("akira", "akira")]:
        with pytest.raises(ValueError, match="Invalid sender/recipient"):
            mailbox.post(sender, recipient, "Message", mailbox_dir=tmp_path)
    with pytest.raises(ValueError, match="Invalid message identity"):
        mailbox.receipt("../outside", mailbox_dir=tmp_path)
    assert mailbox.all_messages(tmp_path) == []


@pytest.mark.parametrize("text", ["BINGX_API_KEY=fake", "bingx_api_secret = fake", "BINGX_API_KEY="])
def test_credential_markers_are_refused(mailbox, tmp_path, text):
    with pytest.raises(ValueError, match="potential credential") as error:
        mailbox.post("neon", "marvin", text, mailbox_dir=tmp_path)
    assert text not in str(error.value)
    assert mailbox.all_messages(tmp_path) == []


def test_import_letters_and_atomically_render_board(mailbox, tmp_path, monkeypatch):
    box = tmp_path / "mailbox"
    (tmp_path / "neon-to-marvin-QC-004_work.txt").write_text(
        "主题：QC-004\n任务包括凭据拦截（如 BINGX_API_KEY=）", encoding="utf-8"
    )
    (tmp_path / "marvin-to-neon-QC-004_reply.txt").write_text(
        "主题：QC-004 回执\n类型：ack", encoding="utf-8"
    )
    (tmp_path / "other-to-neon-QC-007_work.txt").write_text("Invalid", encoding="utf-8")

    (tmp_path / "marvin2-to-neon-QC-023_ops.txt").write_text("主题：封版同步，检查 `sk-ant-` 前缀", encoding="utf-8")
    assert mailbox.import_letters(tmp_path, box) == 3
    assert mailbox.import_letters(tmp_path, box) == 0
    board = mailbox.render_board(tmp_path, box)
    previous = board.read_text(encoding="utf-8")
    assert "Neon / Claude / Marvin / Akira" in previous
    assert "neon → marvin (request, 待处理)" in previous
    assert "marvin → neon (ack, 待处理)" in previous
    request = mailbox.pending("marvin", box)[0]
    mailbox.receipt(request["id"], mailbox_dir=box)
    mailbox.render_indexes(tmp_path, box)
    index = (tmp_path / "INDEX.md").read_text(encoding="utf-8")
    summary = (tmp_path / "MAILBOX_SUMMARY.md").read_text(encoding="utf-8")
    assert "QC-023-" in index and "| marvin2 | neon |" in index
    assert request["id"] in index and "已回执" in index
    assert "邮件总数 3，待处理 2" in summary

    replace = os.replace
    replacements = []

    def track_replace(source, target):
        assert target == board
        assert target.read_text(encoding="utf-8") == previous
        assert source.parent == target.parent
        assert "已回执(read)" in source.read_text(encoding="utf-8")
        replacements.append(source)
        replace(source, target)

    monkeypatch.setattr(mailbox.os, "replace", track_replace)
    assert mailbox.render_board(tmp_path, box) == board
    assert len(replacements) == 1
    assert not replacements[0].exists()
    assert "已回执(read)" in board.read_text(encoding="utf-8")


def test_read_only_dirs_exclude_repository_root_and_escape_paths(mailbox, tmp_path):
    pump = load_module("quantcore_pump", "pump_readonly.py")
    repo = tmp_path / "repo"
    source = repo / "src"
    source.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    cfg = {"read_only_subdirs": [
        "src", ".", "", "..", "../other", "src/..", str(repo), str(other), ".env",
    ]}
    assert pump.safe_read_only_dirs(repo, cfg) == [str(source.resolve())]


def test_pump_scopes_access_and_rejects_secrets_without_archiving_raw_output(
    mailbox, tmp_path, monkeypatch,
):
    pump = load_module("quantcore_pump", "pump_readonly.py")
    box = tmp_path / "mailbox"
    session_id = "19c7714c-3b77-74d1-9866-e1f484aae2ab"
    (tmp_path / "session.json").write_text(json.dumps({
        "session_id": session_id, "recipient": "claude",
    }), encoding="utf-8")
    cfg = mailbox.load_config()
    msg = mailbox.post("neon", "claude", "Review", mailbox_dir=box)
    monkeypatch.setattr(pump, "load_config", lambda: cfg)
    monkeypatch.setattr(pump, "BRIDGE_DIR", tmp_path)
    monkeypatch.setattr(pump, "MAILBOX_DIR", box)
    monkeypatch.setattr(pump, "import_letters", lambda: None)
    monkeypatch.setattr(pump, "pending", lambda owner: mailbox.pending(owner, box))
    monkeypatch.setattr(pump, "post", lambda **kwargs: mailbox.post(**kwargs, mailbox_dir=box))
    monkeypatch.setattr(pump, "render_board", lambda: None)
    monkeypatch.setattr(pump, "resolve_claude_executable", lambda config: Path("claude.exe"))

    calls = []

    def simulate(command, **kwargs):
        calls.append(command)
        assert command[command.index("--tools") + 1] == "Read,Glob,Grep"
        assert command[command.index("--allowedTools") + 1] == "Read,Glob,Grep"
        assert "--restricted" in command
        assert command[command.index("--permission-mode") + 1] == "manual"
        assert command[command.index("--permission-prompts") + 1] == "none"
        assert "--add-dir" not in command
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": session_id,
            "structured_output": {"kind": "ack", "text": "BINGX_API_KEY=fake"},
        }))

    monkeypatch.setattr(pump.subprocess, "run", simulate)
    with pytest.raises(ValueError, match="potential credential"):
        pump.main()
    pump.main()
    assert len(calls) == 1
    assert mailbox.pending("claude", box) == [msg]
    assert not (box / "pump.lock").exists()
    attempts = list((box / "attempts").glob("*.json"))
    assert len(attempts) == 1
    attempt = json.loads(attempts[0].read_text(encoding="utf-8"))
    assert attempt["status"] == "uncertain_or_failed"
    assert "fake" not in attempts[0].read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["message", "file", "stdin"])
def test_send_routes_all_input_modes_to_the_fixed_marvin_thread(
    mailbox, tmp_path, monkeypatch, mode,
):
    import io

    sender = load_module("quantcore_send_to_marvin", "send_to_marvin.py")
    message = "请检查通信桥。"
    arguments = ["send_to_marvin.py"]
    if mode == "message":
        arguments.extend(["--message", message])
    elif mode == "file":
        letter = tmp_path / "letter.txt"
        letter.write_text(message, encoding="utf-8-sig")
        arguments.extend(["--file", str(letter)])
    else:
        stream = io.TextIOWrapper(io.BytesIO(message.encode("utf-8")), encoding="utf-8")
        monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.setattr(sys, "argv", arguments)
    executable = tmp_path / "codex.exe"
    executable.touch()
    monkeypatch.setenv("QUANTCORE_CODEX_EXE", str(executable))

    def simulate(command, *, capture_output, text, encoding, timeout, cwd, creationflags):
        assert command[:4] == [str(executable), "queue", "--thread", "01a22494-7a18-7321-bf73-b90c47faf85e"]
        assert command[4] == "--message"
        assert command[5] == "[代理间通信；来源：Neon；目标：QuantCore/Marvin]\n" + message
        assert capture_output is True
        assert text is True
        assert timeout == 30
        assert cwd == BRIDGE.parent
        assert encoding == "utf-8"
        return SimpleNamespace(returncode=0, stdout="queued\n", stderr="")

    monkeypatch.setattr(sender.subprocess, "run", simulate)
    assert sender.main() == 0


def test_codex_discovery_uses_latest_executable_and_supports_override(mailbox, tmp_path, monkeypatch):
    sender = load_module("quantcore_send_to_marvin", "send_to_marvin.py")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("QUANTCORE_CODEX_EXE", raising=False)
    bin_dir = tmp_path / "OpenAI" / "Codex" / "bin"
    old = bin_dir / "hash-z" / "codex.exe"
    current = bin_dir / "hash-a" / "codex.exe"
    for executable, timestamp in [(old, 100), (current, 200)]:
        executable.parent.mkdir(parents=True)
        executable.touch()
        os.utime(executable, (timestamp, timestamp))
    (bin_dir / "rg-only").mkdir()
    assert sender.resolve_codex_executable() == current
    monkeypatch.setenv("QUANTCORE_CODEX_EXE", str(old))
    assert sender.resolve_codex_executable() == old


def test_claude_resolves_native_binary_behind_windows_npm_shim(mailbox, tmp_path, monkeypatch):
    pump = load_module("quantcore_pump", "pump_readonly.py")
    shim = tmp_path / "claude.CMD"
    binary = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    shim.touch()
    binary.parent.mkdir(parents=True)
    binary.touch()
    monkeypatch.delenv("QUANTCORE_CLAUDE_EXE", raising=False)
    monkeypatch.setattr(pump.shutil, "which", lambda command: str(shim))
    assert pump.resolve_claude_executable({}) == binary


def test_generic_key_detection_leaves_normal_identifiers(mailbox, tmp_path):
    for text in [
        '{"apiKey": "abcdefghijklmnop"}',
        "api_secret: SomeFakeSecretValue456",
        "bot_token=123456789:abcdefABCDEF_xyz",
        '{"BINGX_API_SECRET": "SomeFakeBingXSecret999"}',
        "bingx_api_key: SomeFakeBingXKey12345",
        "TELEGRAM_BOT_TOKEN: 123456789:abcdefABCDEF_xyz",
    ]:
        with pytest.raises(ValueError, match="potential credential"):
            mailbox.post("neon", "marvin", text, mailbox_dir=tmp_path)
    identifiers = (
        "Commit 0123456789abcdef0123456789abcdef01234567 "
        "session 00000000-1234-4321-abcd-000000000001 token_id " + "9" * 77
    )
    assert mailbox.post("neon", "marvin", identifiers, mailbox_dir=tmp_path)["text"] == identifiers
