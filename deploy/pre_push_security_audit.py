#!/usr/bin/env python3
"""Read-only pre-push audit. Findings identify rules and locations, never matching values."""

from __future__ import annotations

import sys

if sys.version_info < (3, 12):
    print("Python 3.12+ is required. Run: uv run --frozen --no-env-file python deploy/pre_push_security_audit.py", file=sys.stderr)
    raise SystemExit(2)

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess

IGNORED_DIRS = {"data", "logs", "reports", "experiments"}
TRACKED_REPORTS = {"reports/tier_comparison.json", "reports/tier_comparison.md"}
# Scope exemptions to the exact SHA-256 of reviewed fake values in existing test fixtures.
TEST_FIXTURES = {
    "tests/test_bingx_broker_mock.py": {
        "dfe7ed3dca6c04829b439d6eef708640eb84e7618700f5663f089926b1fb99fe",
    },
    "tests/test_forward_paper_ops.py": {
        "dfe7ed3dca6c04829b439d6eef708640eb84e7618700f5663f089926b1fb99fe",
    },
    "tests/test_bridge_mailbox.py": {
        "f39dac6cbaba535e2c207cd0cd8f154974223c848f727f98b3564cea569b41cf",
        "c78a2fb697c82a8d1c64adc38b629025d47ffd90a73c9168cf22b5544ba42878",
        "a393f2bb2eea87ac0308c983454292f351164a255aac75c8a469b476de57b44b",
        "02427b5bd187e12f6663bba8f0b8132a4f58783330f7f3f254b799af0ba42f96",
        "10bb5dca66119aa2d70fa5d117ebdbfaa89c22974751f9aaaead2c5feb344963",
    },
    "tests/test_live_canary_qc014.py": {
        "90f40efc57310c08146d04c9233086b4082764775c0a2da25d49fc6a75ff832f",
    },
}
ENV_EXAMPLES = {".env.example", ".env.sample", ".env.template"}
PRIVATE_SUFFIXES = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".parquet")
ASSIGNMENT = re.compile(
    rb"""(?im)(?<![\w-])["']?(?:[a-z0-9]+_)*(?:api_?key|api_?secret|secret|bot_token)["']?"""
    rb"""[ \t]*[:=][ \t]*["']?([a-z0-9_./+=:@%~-]{16,})(?![a-z0-9_./+=:@%~-])"""
)
FORMATS = (
    ("anthropic_key", re.compile(rb"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai_key", re.compile(rb"\bsk-(?!ant-)(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}")),
    ("telegram_token", re.compile(rb"(?<![\w:])\d{6,15}:[A-Za-z0-9_-]{30,}(?![\w-])")),
    ("github_token", re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{55,})")),
    ("private_key_header", re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
)
OID = re.compile(rb"[0-9a-f]{40}|[0-9a-f]{64}")
RAW_CHANGE = re.compile(rb":\d+ \d+ ([0-9a-f]+) ([0-9a-f]+) [A-Z]\d*")
PLACEHOLDER = re.compile(rb"(?:replace|your|example|dummy|placeholder|change[_-]?me|insert|changeme)[_-].*", re.I)


class AuditError(Exception):
    pass


def filesystem_name(value: bytes) -> str:
    return value.decode("utf-8", errors="surrogateescape")


def path_problem(name: str) -> str | None:
    parts = PurePosixPath(name.replace("\\", "/").casefold()).parts
    if any((part == ".env" or part.startswith((".env.", ".env:"))) and part not in ENV_EXAMPLES for part in parts):
        return "protected_env_path"
    if any(pair == ("notes", "claude") for pair in zip(parts, parts[1:])):
        return "protected_notes_path"
    if parts and (
        (parts[0] in IGNORED_DIRS and "/".join(parts) not in TRACKED_REPORTS)
        or parts[-1].endswith(PRIVATE_SUFFIXES)
    ):
        return "runtime_artifact_path"
    return None


def credential_rules(data: bytes, name: str | None = None) -> set[str]:
    rules = {label for label, pattern in FORMATS if pattern.search(data)}
    for match in ASSIGNMENT.finditer(data):
        value = match[1]
        # Only named assignments are checked. Bare hashes and UUIDs are legitimate repository identifiers.
        if value.endswith(b"...") or PLACEHOLDER.fullmatch(value) or value.lower() in {
            b"abcdef1234567890", b"0123456789abcdef",
        }:
            continue
        if hashlib.sha256(value).hexdigest() not in TEST_FIXTURES.get(name, ()):
            rules.add("credential_assignment")
    return rules


def safe_path(name: str) -> str:
    if path_problem(name) or credential_rules(name.encode("utf-8", errors="surrogateescape")):
        return "<redacted path>"
    return name


def git_env() -> dict[str, str]:
    return {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}


def git(root: Path, *args: str, payload: bytes | None = None, statuses=(0,)) -> bytes:
    result = subprocess.run(
        ("git", "-C", str(root), *args), input=payload, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=git_env(), check=False,
    )
    if result.returncode not in statuses:
        raise AuditError(f"git command failed ({args[0]})")
    return result.stdout


def ignore_issues(root: Path) -> list[str]:
    ignore_file = root / ".gitignore"
    if ignore_file.is_symlink() or not ignore_file.is_file():
        return [".gitignore"]
    probes = {
        path: target for target in sorted(IGNORED_DIRS)
        for path in (f"{target}/.audit-probe", f"{target}/nested/another-audit-probe")
    }
    probes.update({".env": ".env", "subdir/.env": ".env"})
    output = git(
        root, "check-ignore", "--verbose", "--non-matching", "--no-index", "-z", "--stdin",
        payload=b"\0".join(name.encode() for name in probes) + b"\0", statuses=(0, 1),
    )
    fields = output.split(b"\0")
    if fields.pop() != b"" or len(fields) % 4:
        raise AuditError("invalid check-ignore output")
    good = {
        filesystem_name(path) for origin, _, pattern, path in zip(
            fields[::4], fields[1::4], fields[2::4], fields[3::4], strict=True,
        )
        if origin == b".gitignore" and pattern and not pattern.startswith(b"!")
    }
    return sorted({target for path, target in probes.items() if path not in good})


def index_entries(root: Path) -> list[tuple[str, bytes, bytes]]:
    rows = []
    for field in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if field:
            info, path = field.split(b"\t", 1)
            mode, oid, stage = info.split()
            rows.append((filesystem_name(path), mode, oid))
    return rows


def history_entries(root: Path):
    """Read the patch's raw metadata first, so protected paths can be filtered before blob access."""
    head = git(root, "rev-parse", "--verify", "--quiet", "HEAD", statuses=(0, 1))
    args = ["log", "--all", *(["HEAD"] if head else []), "--full-history", "--root", "-m",
            "--raw", "-z", "--format=%x00%H", "--no-abbrev", "--no-renames", "--no-ext-diff", "--"]
    tokens = iter(git(root, *args).split(b"\0"))
    commit = None
    for token in tokens:
        token = token.strip(b"\n")
        if not token:
            continue
        if OID.fullmatch(token):
            commit = token.decode("ascii")
            continue
        match = RAW_CHANGE.fullmatch(token)
        if match is None or commit is None:
            raise AuditError("invalid Git history change record")
        name = filesystem_name(next(tokens, b""))
        if not name:
            raise AuditError("Git history change has no path")
        old_mode, new_mode = token[1:].split(b" ", 2)[:2]
        for mode, oid in zip((old_mode, new_mode), match.groups(), strict=True):
            if oid.strip(b"0"):
                yield name, mode, oid, commit


def object_rules(root: Path, objects):
    if not objects:
        return
    with subprocess.Popen(
        ("git", "-C", str(root), "cat-file", "--batch"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=git_env(),
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            for oid in sorted(objects):
                proc.stdin.write(oid + b"\n")
                proc.stdin.flush()
                header = proc.stdout.readline().split()
                if len(header) != 3 or header[:2] != [oid, b"blob"]:
                    raise AuditError("a required Git blob is unavailable")
                size = int(header[2])
                content = proc.stdout.read(size)
                if len(content) != size or proc.stdout.read(1) != b"\n":
                    raise AuditError("incomplete Git blob")
                yield oid, content
        finally:
            proc.stdin.close()
        if proc.wait():
            raise AuditError("git cat-file failed")


def worktree_rules(root: Path, name: str) -> set[str]:
    path = root / name
    real = path.resolve()
    if not real.is_relative_to(root) or path_problem(real.relative_to(root).as_posix()):
        return {"protected_or_external_worktree_target"}
    if path.is_symlink():
        return credential_rules(os.fsencode(os.readlink(path)))
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return set()
    if not stat.S_ISREG(mode):
        return {"unsupported_worktree_file"}
    return credential_rules(path.read_bytes(), name)


def audit(root: Path) -> dict:
    issues = []
    for rule in ignore_issues(root):
        issues.append({"scope": "ignore", "rule": "missing_root_ignore", "path": rule})
    refs = defaultdict(set)
    forbidden_blobs = set()
    tracked = index_entries(root)
    history = list(history_entries(root))
    locations = [
        (name, mode, oid, "index", None) for name, mode, oid in tracked
    ] + [
        (name, mode, oid, "history", commit) for name, mode, oid, commit in history
    ]
    for name, mode, oid, scope, commit in locations:
        rule = path_problem(name)
        location = (scope, safe_path(name), commit)
        if rule:
            issues.append(issue_for(location, rule))
            forbidden_blobs.add(oid)
        elif mode == b"160000":
            issues.append(issue_for(location, "unaudited_submodule"))
        else:
            refs[oid].add(location)
        for credential in credential_rules(name.encode("utf-8", errors="surrogateescape")):
            issues.append(issue_for(location, credential))
    for oid in refs.keys() & forbidden_blobs:
        for location in refs[oid]:
            issues.append(issue_for(location, "protected_blob_alias"))
    for oid, content in object_rules(root, refs.keys() - forbidden_blobs):
        for location in refs[oid]:
            for rule in credential_rules(content, location[1]):
                issues.append(issue_for(location, rule))
    file_names = {name for name, mode, _ in tracked if mode != b"160000" and not path_problem(name)}
    for name in sorted(file_names):
        for rule in worktree_rules(root, name):
            issues.append({"scope": "worktree", "path": safe_path(name), "rule": rule})
    if git(root, "rev-parse", "--is-shallow-repository").strip() == b"true":
        issues.append({"scope": "history", "rule": "shallow_history_incomplete"})
    unique = {json.dumps(issue, sort_keys=True): issue for issue in issues}
    return {
        "status": "FAIL" if unique else "PASS",
        "coverage": {"index_entries": len(tracked), "tracked_worktree_paths": len(file_names),
                     "history_path_versions": len(history), "scanned_git_blobs": len(refs.keys() - forbidden_blobs)},
        "findings": [unique[key] for key in sorted(unique)],
    }


def issue_for(location, rule):
    scope, name, commit = location
    fields = {"scope": scope, "path": name, "rule": rule}
    if commit is not None:
        fields["commit"] = commit
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        root = Path(filesystem_name(git(args.repo.resolve(), "rev-parse", "--show-toplevel").rstrip(b"\r\n"))).resolve()
        summary = audit(root)
    except (AuditError, OSError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        summary = {"status": "FAIL", "findings": [{"scope": "audit", "rule": reason}]}
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    print(f"QuantCore pre-push audit: {summary['status']}", file=sys.stderr)
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
