"""QC-023 checks with local Git fixtures and no real credentials."""

import json
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "deploy/pre_push_security_audit.py"
SYSTEMD = ROOT / "deploy/systemd"


def git(repo, *args, data=None):
    return subprocess.run(
        ("git", "-C", str(repo), "-c", "user.name=QC023 Fixture",
         "-c", "user.email=fixture@example.invalid", *args),
        input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    ).stdout.strip()


def run_audit(repo):
    result = subprocess.run(
        (sys.executable, "-B", str(AUDIT), "--repo", str(repo)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, text=True,
    )
    return result, json.loads(result.stdout)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("/data/\n/logs/\n/reports/\n/experiments/\n.env\n", encoding="utf-8")
    git(tmp_path, "add", "--", ".gitignore")
    return tmp_path


def fixture_revision(repo, message, parent=None):
    tree = git(repo, "write-tree").decode("ascii")
    args = [tree, "-m", message]
    if parent:
        args.extend(["-p", parent])
    return git(repo, "commit-tree", *args).decode("ascii")


def test_clean_repository_allows_normal_shas_and_uuids(repo):
    text = "commit=" + "1f" * 20 + "\nrequest_id=6c7fb285-0e5f-4ea4-a783-40cc94d14feb\n"
    (repo / "clean.txt").write_text(text, encoding="utf-8")
    (repo / ".env.example").write_text("BINGX_API_SECRET=\nTELEGRAM_BOT_TOKEN=\n", encoding="utf-8")
    git(repo, "add", "--", "clean.txt", ".env.example")
    result, payload = run_audit(repo)
    assert result.returncode == 0
    assert payload["status"] == "PASS"
    assert payload["findings"] == []


def test_blocks_matching_values_without_echoing_any_of_them(repo):
    synthetic_assignment = "T4b_" + "A9n6QmV73Yp1LxcUjN5s"
    synthetic_token = "sk-" + "ant-" + "Z9" * 16
    file = repo / "fixture.txt"
    file.write_text(f"BINGX_API_KEY={synthetic_assignment}\n", encoding="utf-8")
    git(repo, "add", "--", "fixture.txt")
    file.write_text(synthetic_token, encoding="utf-8")
    result, payload = run_audit(repo)
    assert result.returncode == 1
    hits = {(f["scope"], f["rule"]) for f in payload["findings"]}
    assert ("index", "credential_assignment") in hits
    assert ("worktree", "anthropic_key") in hits
    for secret in (synthetic_assignment, synthetic_token):
        assert secret not in result.stdout + result.stderr


def test_deleted_credential_in_another_ref_is_detected(repo):
    fixture = repo / "old.txt"
    fake = "123456789:" + "JKLmqw963" * 4
    fixture.write_text(fake, encoding="utf-8")
    git(repo, "add", "--", "old.txt")
    old = fixture_revision(repo, "synthetic history fixture")
    git(repo, "update-index", "--force-remove", "--", "old.txt")
    newer = fixture_revision(repo, "remove synthetic fixture", old)
    git(repo, "update-ref", "refs/heads/audit-fixture", newer)
    result, payload = run_audit(repo)
    assert result.returncode == 1
    assert fake not in result.stdout + result.stderr
    assert all(f["scope"] == "history" for f in payload["findings"])
    assert any(f["rule"] == "telegram_token" for f in payload["findings"])


def test_protected_paths_fail_from_metadata_without_scanning_payload(repo):
    fake = "sk-" + "ant-" + "Xy45" * 8
    blob = git(repo, "hash-object", "-w", "--stdin", data=fake.encode()).decode("ascii")
    for protected in (".env", "notes/claude/private.txt"):
        git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{protected}")
    revision = fixture_revision(repo, "protected path fixture")
    git(repo, "update-ref", "refs/heads/audit-fixture", revision)
    result, payload = run_audit(repo)
    assert result.returncode == 1
    assert {f["rule"] for f in payload["findings"]} == {"protected_env_path", "protected_notes_path"}
    assert fake not in result.stdout + result.stderr
    assert all(f["path"] == "<redacted path>" for f in payload["findings"])


def test_root_ignore_negation_is_detected(repo):
    with (repo / ".gitignore").open("a", encoding="utf-8") as handle:
        handle.write("!/.env\n")
    result, payload = run_audit(repo)
    assert result.returncode == 1
    assert {"scope": "ignore", "rule": "missing_root_ignore", "path": ".env"} in payload["findings"]


def test_new_deploy_files_are_clean_when_staged_in_a_fixture(repo):
    paths = [*AUDIT.parent.glob("*.py"), *AUDIT.parent.glob("*.md"), AUDIT.parent / "env.example",
             *SYSTEMD.iterdir(), Path(__file__).resolve()]
    for path in paths:
        target = repo / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    git(repo, "add", "--", "deploy", "tests")
    result, payload = run_audit(repo)
    assert result.returncode == 0, payload


def test_real_repository_audit():
    result, payload = run_audit(ROOT)
    assert result.returncode == 0, payload
    assert payload["status"] == "PASS"
    assert payload["coverage"]["scanned_git_blobs"] > 0


@pytest.mark.parametrize(("profile", "minute", "persistent"), [("paper", "05", "true"), ("canary", "07", "false")])
def test_systemd_schedule_and_service_hardening(profile, minute, persistent):
    service_name = f"quantcore-{profile}.service"
    lines = (SYSTEMD / service_name).read_text(encoding="utf-8").splitlines()
    options = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    assert options["EnvironmentFile"] == f"/etc/quantcore/{profile}.env"
    launcher = "/usr/bin/flock --wait 600 /var/lib/quantcore/market-data.lock /usr/local/bin/uv run --frozen qc "
    assert options["ExecStart"].startswith(launcher)
    assert "--i-confirm-live-orders" not in options["ExecStart"]
    assert "--live" not in options["ExecStart"].split()
    if profile == "canary":
        assert "--config configs/live_canary_tsmom.yaml" in options["ExecStart"]
        assert "--no-live" in options["ExecStart"]
        assert "--i-confirm-live-orders" not in options["ExecStart"]
    else:
        assert "--tier all" in options["ExecStart"]
    if profile == "canary":
        assert any(line.startswith("# ExecStart=" + launcher) and "--i-confirm-live-orders" in line for line in lines)
    assert options["User"] == "quantcore"
    assert options["NoNewPrivileges"] == "true"
    assert options["ProtectSystem"] == "strict"
    assert options["UMask"] == "0077"
    assert set(options["ReadWritePaths"].split()) == {"/opt/quantcore/data", "/opt/quantcore/reports"}
    timer = (SYSTEMD / f"quantcore-{profile}.timer").read_text(encoding="utf-8")
    assert f"OnCalendar=*-*-* 00,04,08,12,16,20:{minute}:00 UTC\n" in timer
    assert f"Persistent={persistent}\n" in timer
    assert f"Unit={service_name}\n" in timer


@pytest.mark.parametrize("script", ["pre_push_security_audit.py", "export_state.py"])
def test_deploy_script_rejects_older_python_before_running(script, monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "deploy" / script
    monkeypatch.setattr(sys, "version_info", (3, 9, 8, "final", 0))

    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(path), run_name="__main__")

    assert caught.value.code != 0
    output = capsys.readouterr()
    assert "Python 3.12+" in output.err
    assert f"uv run --frozen --no-env-file python deploy/{script}" in output.err
    assert output.out == "" and "PASS" not in output.err
    assert len(output.err.splitlines()) == 1


def test_deploy_guide_uses_project_python_for_both_scripts():
    guide = (Path(__file__).resolve().parents[1] / "deploy/VPS_DEPLOY_GUIDE_ZH.md").read_text(encoding="utf-8")
    assert re.search(r"(?m)(?:^\s*|`)python deploy/", guide) is None
    assert "`uv run --frozen --no-env-file python deploy/pre_push_security_audit.py`" in guide
    assert r'`uv run --frozen --no-env-file python deploy/export_state.py --out "$env:USERPROFILE\QuantCore-backups"`' in guide
