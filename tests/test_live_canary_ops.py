"""QC-022 scheduler, silent launcher, and safe logging checks."""

from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest

from quantcore.ops import live_job


ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "scripts/register_live_canary_task.ps1"
RUNNER = TASK.with_name("run_live_canary_silent.vbs")
NS = {"task": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
ALT = "configs/live_canary_s2d.yaml"


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUANTCORE_UV_EXE", "mock-uv")
    for key in live_job.TELEGRAM_KEYS:
        monkeypatch.delenv(key, raising=False)
    child = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(live_job.subprocess, "run", child)
    return tmp_path / "logs", child


def test_busy_canary_job_skips_without_starting_a_child(job):
    logs, child = job
    logs.mkdir()
    (logs / "live-canary.log").write_text("existing event\n", encoding="utf-8")
    with (logs / "live-canary.lock").open("a+b") as held:
        live_job._lock_file(held)
        assert live_job.main() == 0
    child.assert_not_called()
    content = (logs / "live-canary.log").read_text(encoding="utf-8")
    assert content.startswith("existing event\n") and "lock busy" in content
    assert "exit code 0" in content
    assert not (logs / "paper-update.lock").exists()


def test_single_live_confirmation_is_rejected_before_acquiring_lock(job):
    logs, child = job
    assert live_job.main(live=True, config=ALT) == 2
    child.assert_not_called()
    assert "Refused" in (logs / "live-canary.log").read_text(encoding="utf-8")
    assert not (logs / "live-canary.lock").exists()


@pytest.mark.parametrize("confirm_live", [False, True])
def test_default_rehearsal_does_not_forward_live_flags_and_ignores_paper_lock(job, confirm_live):
    logs, child = job
    logs.mkdir()
    with (logs / "paper-update.lock").open("a+b") as paper:
        live_job._lock_file(paper)
        assert live_job.main(confirm_live=confirm_live) == 0
    assert child.call_args.args[0] == [
        "mock-uv", "run", "--frozen", "qc", "live-step", "--config", live_job.DEFAULT_CONFIG, "--no-notify",
    ]
    assert "mode=dry-run" in (logs / "live-canary.log").read_text(encoding="utf-8")


def test_dual_flags_exact_command_and_no_raw_process_output_or_secrets(job, monkeypatch):
    logs, child = job
    names = ("BINGX_API_KEY", "BINGX_API_SECRET", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")
    secrets = {key: f"synthetic-value-{index}" for index, key in enumerate(names)}
    for key, value in secrets.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("UV_ENV_FILE", "secret-custom-env-file")
    child.return_value = Mock(returncode=7, stdout=secrets["BINGX_API_SECRET"],
                              stderr="exception " + secrets["TELEGRAM_CHAT_ID"])

    assert live_job.main(live=True, confirm_live=True, config=ALT, notify=True) == 7
    assert child.call_args.args[0] == [
        "mock-uv", "run", "--frozen", "qc", "live-step", "--config", ALT,
        "--live", "--i-confirm-live-orders", "--notify",
    ]
    forwarded = child.call_args.kwargs
    assert all(forwarded[key] == subprocess.DEVNULL for key in ("stdin", "stdout", "stderr"))
    assert forwarded["env"]["UV_NO_ENV_FILE"] == "1" and "UV_ENV_FILE" not in forwarded["env"]
    assert all(forwarded["env"][key] == value for key, value in secrets.items())
    content = (logs / "live-canary.log").read_text(encoding="utf-8")
    assert "mode=live" in content and "Finished with exit code 7" in content
    assert all(key not in content and value not in content for key, value in secrets.items())
    assert "secret-custom-env-file" not in content


def test_notification_without_process_credentials_cannot_trigger_dotenv(job, monkeypatch):
    logs, child = job
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "synthetic-token")
    assert live_job.main(notify=True, config=ALT) == 0
    assert child.call_args.args[0][-1] == "--no-notify"
    content = (logs / "live-canary.log").read_text(encoding="utf-8")
    assert "Notification skipped" in content and "synthetic-token" not in content


def test_launch_exception_does_not_log_raw_error(job):
    logs, child = job
    child.side_effect = OSError("secret-in-error-message")
    assert live_job.main() == 1
    content = (logs / "live-canary.log").read_text(encoding="utf-8")
    assert "Unable to start uv; exit code 1" in content and "secret" not in content


def _preview(*options):
    powershell = shutil.which("powershell.exe")
    if not powershell:
        pytest.skip("Windows PowerShell is required")
    process = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(TASK), *options],
        capture_output=True, text=True, check=True,
    )
    header, xml = process.stdout.split("\n", 1)
    assert 'Dry run. schtasks.exe /Create /F /TN "QuantCore Live Canary 4H"' in header
    assert 'encoding="UTF-16"' in xml
    return ElementTree.fromstring(xml)


@pytest.mark.parametrize("options", [(), ("-DryRun",)])
def test_task_preview_is_silent_utc_07_and_dry_by_default(options):
    task = _preview(*options)
    assert task.findtext(".//task:Exec/task:Command", namespaces=NS) == "wscript.exe"
    args = task.findtext(".//task:Exec/task:Arguments", namespaces=NS)
    assert args == f'//B //Nologo "{RUNNER}" --no-live --config "{live_job.DEFAULT_CONFIG}" --notify'
    assert "--i-confirm-live-orders" not in args
    assert task.findtext(".//task:TimeTrigger/task:Repetition/task:Interval", namespaces=NS) == "PT4H"
    boundary = task.findtext(".//task:TimeTrigger/task:StartBoundary", namespaces=NS)
    assert re.search(r"T(?:00|04|08|12|16|20):07:00Z$", boundary)
    assert task.findtext(".//task:MultipleInstancesPolicy", namespaces=NS) == "IgnoreNew"
    assert task.findtext(".//task:StartWhenAvailable", namespaces=NS) == "false"
    assert task.find(".//task:LogonTrigger", namespaces=NS) is None


def test_alt_preview_stays_dry_and_live_switch_is_rejected():
    dry = _preview("-DryRun", "-Config", ALT)
    args = dry.findtext(".//task:Exec/task:Arguments", namespaces=NS)
    assert args == f'//B //Nologo "{RUNNER}" --no-live --config "{ALT}" --notify'
    refused = subprocess.run(
        [shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(TASK), "-DryRun", "-EnableLiveOrders", "-Config", ALT],
        capture_output=True, check=False,
    )
    assert refused.returncode != 0
    assert b"deploy/VPS_DEPLOY_GUIDE_ZH.md" in refused.stderr
    assert b"ExecStart" not in refused.stdout and b"<Task " not in refused.stdout


def test_vbs_blocks_unknown_arguments_without_running_a_job():
    cscript = shutil.which("cscript.exe")
    if not cscript:
        pytest.skip("Windows Script Host is required")
    result = subprocess.run(
        [cscript, "//B", "//Nologo", str(RUNNER), "--config", "unsupported.yaml"],
        capture_output=True, check=False,
    )
    assert result.returncode == 2
