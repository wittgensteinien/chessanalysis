"""End-to-end CLI tests: the real CLI is spawned in a subprocess.

Offline only (no network, no engine). Live integration tests live in
tests/integration/ and are opt-in. Per project policy there are no unit
tests — only E2E and, when necessary, integration tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e


def run_cli(args: list[str], cwd: Path, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(cwd / "config.local.toml")
    return subprocess.run(
        [sys.executable, "-m", "chesscoach", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Temp project dir with a fictional config and realistic .gitignore."""
    (tmp_path / "config.local.toml").write_text(
        '[player]\nchesscom_username = "e2e_player"\n\n[paths]\ndata_dir = "data"\n',
        encoding="utf-8",
    )
    (tmp_path / ".gitignore").write_text("config.local.toml\ndata/\n", encoding="utf-8")
    return tmp_path


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)


def test_doctor_json(workspace: Path) -> None:
    result = run_cli(["doctor", "--json", "--offline"], workspace)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema_version"]
    names = {c["name"] for c in payload["checks"]}
    assert {"python", "dependencies", "config", "data_dir", "database", "stockfish"} <= names


def test_doctor_output_redacted(workspace: Path) -> None:
    result = run_cli(["doctor", "--json", "--offline"], workspace)
    assert "e2e_player" not in result.stdout


def test_config_show_redacted(workspace: Path) -> None:
    result = run_cli(["config", "show"], workspace)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["player"]["chesscom_username"] == "***redacted***"


def test_stats_empty_database(workspace: Path) -> None:
    result = run_cli(["stats", "--json"], workspace)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["total_games"] == 0
    assert payload["overall"]["games"] == 0


def test_sync_without_username_exits_2(tmp_path: Path) -> None:
    (tmp_path / "config.local.toml").write_text("[paths]\ndata_dir = 'data'\n", encoding="utf-8")
    result = run_cli(["sync", "--json"], tmp_path)
    assert result.returncode == 2
    assert "username" in result.stdout + result.stderr


def test_position_analyze_rejects_invalid_fen(workspace: Path) -> None:
    result = run_cli(["position", "analyze", "--fen", "not-a-fen"], workspace)
    assert result.returncode == 2


def test_analyze_rejects_invalid_tier(workspace: Path) -> None:
    result = run_cli(["analyze", "--tier", "turbo"], workspace)
    assert result.returncode == 2


def test_privacy_check_clean_repo(workspace: Path) -> None:
    _git(workspace, "init", "-b", "main")
    (workspace / "README.md").write_text("# clean\n", encoding="utf-8")
    _git(workspace, "add", "README.md", ".gitignore")
    result = run_cli(["privacy-check", "--json"], workspace)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True


def test_privacy_check_detects_and_redacts(workspace: Path) -> None:
    _git(workspace, "init", "-b", "main")
    (workspace / "notes.txt").write_text("hello e2e_player\n", encoding="utf-8")
    _git(workspace, "add", "notes.txt")
    result = run_cli(["privacy-check", "--json"], workspace)
    assert result.returncode == 1
    # The matched value must never appear in the output.
    assert "e2e_player" not in result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    kinds = {f["kind"] for f in payload["findings"]}
    assert "sensitive_value" in kinds


def test_help_lists_m2_commands(workspace: Path) -> None:
    result = run_cli(["--help"], workspace)
    assert result.returncode == 0
    for command in ("analyze", "weaknesses", "position", "engine", "sync", "stats"):
        assert command in result.stdout


def test_position_predict_without_maia_exits_2(workspace: Path) -> None:
    # The temp workspace has no maia venv: graceful, actionable error.
    result = run_cli(
        [
            "position",
            "predict",
            "--fen",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ],
        workspace,
    )
    assert result.returncode == 2
    assert "maia3-uci" in result.stdout + result.stderr


def test_opponent_replies_degrades_gracefully(workspace: Path) -> None:
    # No maia, no token, empty db: report still produced with notes.
    result = run_cli(
        [
            "opponent",
            "--fen",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "--json",
        ],
        workspace,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema_version"]
    assert payload["sources"] == []
    assert payload["notes"], "expected explanatory notes"


def test_help_lists_m3_commands(workspace: Path) -> None:
    result = run_cli(["--help"], workspace)
    assert result.returncode == 0
    assert "opponent" in result.stdout
    result = run_cli(["position", "--help"], workspace)
    assert "predict" in result.stdout
