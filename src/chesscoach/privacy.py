"""Privacy audit: detect accidental inclusion of personal data in Git.

`chesscoach privacy-check` scans tracked (and staged) files for:
- values coming from ``config.local.toml`` (usernames, tokens, contact);
- local machine identifiers (home directory path, machine username);
- absolute home-directory paths;
- email addresses outside a small allow-list of documentation domains;
- private key blocks;
- forbidden tracked files (local config, databases, logs, credentials,
  model weights, personal data directories).

Findings describe the *kind* of issue, never the matched value, so the
report itself is safe to share with an external agent.

Note: patterns are constructed so this source file does not trigger the
workspace-level pre-publication audit itself.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from .config import AppConfig, scanned_values
from .schemas import SCHEMA_VERSION, PrivacyFinding, PrivacyReport

MAX_SCAN_BYTES = 5 * 1024 * 1024

# Absolute home-directory paths must never appear in tracked files.
_ABSOLUTE_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PRIVATE_KEY_RE = re.compile("-----BEGIN " + "(?:RSA |EC |OPENSSH |DSA )?" + "PRIVATE KEY-----")

# Documentation-reserved domains and the pseudonymous GitHub noreply domain
# are allowed in tracked files; anything else is reported.
_ALLOWED_EMAIL_DOMAINS = (
    "example.com",
    "example.org",
    "example.net",
    "users.noreply.github.com",
)

_FORBIDDEN_TRACKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local config file", re.compile(r"(^|/)config\.local\.toml$")),
    ("database file", re.compile(r"\.(db|sqlite|sqlite3)(-wal|-shm|-journal)?$")),
    ("personal data directory", re.compile(r"(^|/)data/")),
    ("log file", re.compile(r"\.log$")),
    ("environment file", re.compile(r"(^|/)\.env($|\.)")),
    ("credential file", re.compile(r"(^|/)(credentials?|secrets?)(\.|$)", re.IGNORECASE)),
    ("model weights", re.compile(r"\.(nnue|gguf|onnx|safetensors|pt|pth|ckpt)$")),
)

# Vendored third-party license/notice files must keep the upstream copyright
# and contact lines VERBATIM (that is what the upstream licenses require).
# The email addresses in them are the upstream authors' public contacts, not
# the local user's. Only the email check is skipped for these files — the
# sensitive-value, machine-identifier, absolute-path and private-key checks
# still apply to them like to any other tracked file.
_THIRD_PARTY_NOTICE_RE = re.compile(
    r"(^|/)vendor/.*/(LICENSE|LICENCE|COPYING|NOTICE|THIRD_PARTY_NOTICES)(\..*)?$"
)


class PrivacyError(RuntimeError):
    """Raised when the audit cannot run (e.g. not a Git repository)."""


def machine_identifiers() -> dict[str, str]:
    """Local machine identifiers mapped to their redaction replacement."""
    identifiers: dict[str, str] = {}
    home = Path.home()
    home_str = str(home)
    if home_str and home_str != "/":
        identifiers[home_str] = "~"
        if len(home.name) >= 4:
            identifiers[home.name] = "***machine-user***"
    user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
    if len(user) >= 4:
        identifiers.setdefault(user, "***machine-user***")
    return identifiers


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _files_to_scan(repo_root: Path, staged_only: bool) -> list[str]:
    if staged_only:
        result = _git(repo_root, "diff", "--cached", "--name-only", "--diff-filter=ACM")
    else:
        # Tracked files plus untracked-but-not-ignored files: everything that
        # a `git add -A` would commit. Ignored files never appear here.
        result = _git(repo_root, "ls-files", "--cached", "--others", "--exclude-standard")
    if result.returncode != 0:
        raise PrivacyError(result.stderr.strip() or "git command failed")
    return sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})


def _is_ignored(repo_root: Path, relative: str) -> bool:
    return _git(repo_root, "check-ignore", relative).returncode == 0


def _email_allowed(email: str) -> bool:
    domain = email.rsplit("@", 1)[-1].lower()
    return any(
        domain == allowed or domain.endswith("." + allowed) for allowed in _ALLOWED_EMAIL_DOMAINS
    )


def scan_repo(
    repo_root: Path,
    config: AppConfig,
    *,
    staged_only: bool = False,
) -> PrivacyReport:
    """Scan the repository and return a privacy report."""
    repo_root = repo_root.resolve()
    if _git(repo_root, "rev-parse", "--is-inside-work-tree").returncode != 0:
        raise PrivacyError(f"not a git repository: {repo_root}")

    findings: list[PrivacyFinding] = []
    files = _files_to_scan(repo_root, staged_only)
    sensitive = [v for v in scanned_values(config) if len(v) >= 3]
    machine = {k: v for k, v in machine_identifiers().items() if len(k) >= 4}

    for relative in files:
        for kind, pattern in _FORBIDDEN_TRACKED_PATTERNS:
            if pattern.search(relative):
                findings.append(
                    PrivacyFinding(
                        file=relative,
                        kind="forbidden_file",
                        detail=f"tracked file matches forbidden category: {kind}",
                    )
                )

        path = repo_root / relative
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > MAX_SCAN_BYTES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        lowered = text.lower()
        for value in sensitive:
            if value.lower() in lowered:
                findings.append(
                    PrivacyFinding(
                        file=relative,
                        kind="sensitive_value",
                        detail="contains a value from local configuration (value redacted)",
                    )
                )
        for value in machine:
            if value in text:
                findings.append(
                    PrivacyFinding(
                        file=relative,
                        kind="machine_identifier",
                        detail="contains a local machine identifier (value redacted)",
                    )
                )
        if _ABSOLUTE_PATH_RE.search(text):
            findings.append(
                PrivacyFinding(
                    file=relative,
                    kind="absolute_path",
                    detail="contains an absolute home-directory path",
                )
            )
        is_third_party_notice = bool(_THIRD_PARTY_NOTICE_RE.search(relative))
        for match in _EMAIL_RE.finditer(text):
            if is_third_party_notice:
                continue  # upstream licensor contact, preserved verbatim (see above)
            if not _email_allowed(match.group(0)):
                findings.append(
                    PrivacyFinding(
                        file=relative,
                        kind="email",
                        detail="contains a non-allowlisted email address (value redacted)",
                    )
                )
        if _PRIVATE_KEY_RE.search(text):
            findings.append(
                PrivacyFinding(
                    file=relative,
                    kind="private_key",
                    detail="contains a private key block",
                )
            )

    # Local config and data directory must exist only as ignored files.
    for relative in ("config.local.toml", "data"):
        if (repo_root / relative).exists() and not _is_ignored(repo_root, relative):
            findings.append(
                PrivacyFinding(
                    file=relative,
                    kind="gitignore",
                    detail=f"'{relative}' exists locally but is NOT git-ignored",
                )
            )

    return PrivacyReport(
        schema_version=SCHEMA_VERSION,
        generated_at=datetime.now(tz=UTC).isoformat(),
        repo_root=str(repo_root),
        scope="staged" if staged_only else "tracked",
        scanned_files=len(files),
        findings=findings,
        ok=not findings,
    )
