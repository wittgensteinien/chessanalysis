"""E2E tests for the `repertoire` command group.

Offline only: engine paths point to nonexistent binaries so no real engine
is started. Live pipeline tests live in tests/integration/ (opt-in).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

ROOT_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"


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
    """Temp project dir: fictional config, no engines, empty data dir."""
    (tmp_path / "config.local.toml").write_text(
        '[player]\nchesscom_username = "e2e_player"\n\n'
        '[paths]\ndata_dir = "data"\n\n'
        '[engine]\nstockfish_path = "/nonexistent/stockfish"\n\n'
        '[maia]\nuci_path = "nonexistent/maia3-uci"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_repertoire_help_lists_subcommands(workspace: Path) -> None:
    result = run_cli(["repertoire", "--help"], workspace)
    assert result.returncode == 0
    for command in ("generate", "validate", "export", "show"):
        assert command in result.stdout


def test_generate_requires_root_fen(workspace: Path) -> None:
    result = run_cli(["repertoire", "generate"], workspace)
    assert result.returncode == 2
    assert "root FEN required" in result.stdout + result.stderr


def test_generate_rejects_invalid_root_fen(workspace: Path) -> None:
    result = run_cli(["repertoire", "generate", "--root-fen", "not-a-fen"], workspace)
    assert result.returncode == 2
    assert "invalid root FEN" in result.stdout + result.stderr


def test_generate_without_stockfish_exits_2(workspace: Path) -> None:
    # Valid root, empty database, but the engine binary does not exist:
    # graceful, actionable error — no crash, no synthetic fallback.
    result = run_cli(
        ["repertoire", "generate", "--root-fen", ROOT_FEN, "--budget", "3"],
        workspace,
    )
    assert result.returncode == 2
    assert "Stockfish" in result.stdout + result.stderr


def test_validate_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(["repertoire", "validate", "--name", "nothing"], workspace)
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_export_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(
        ["repertoire", "export", "--name", "nothing", "--out", "out.pgn"],
        workspace,
    )
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_show_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(["repertoire", "show", "--name", "nothing"], workspace)
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_generate_json_error_is_redacted(workspace: Path) -> None:
    # Error output must not leak the configured (fictional) username.
    result = run_cli(["repertoire", "generate", "--root-fen", ROOT_FEN, "--json"], workspace)
    assert result.returncode == 2
    assert "e2e_player" not in result.stdout + result.stderr


def test_help_lists_repertoire_command(workspace: Path) -> None:
    result = run_cli(["--help"], workspace)
    assert result.returncode == 0
    assert "repertoire" in result.stdout
    payload_check = run_cli(["repertoire", "generate", "--help"], workspace)
    assert payload_check.returncode == 0
    assert "--budget" in payload_check.stdout
    assert "--root-fen" in payload_check.stdout


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--max-replies-per-node", "0", "max_replies_per_node must be >= 1"),
        ("--min-reach-probability", "0", "min_reach_probability must be in (0, 1]"),
        ("--min-reach-probability", "1.5", "min_reach_probability must be in (0, 1]"),
        (
            "--max-phase2-duration-seconds",
            "-1",
            "max_phase2_duration_seconds must be >= 0",
        ),
    ],
)
def test_generate_rejects_invalid_overrides(
    workspace: Path, option: str, value: str, message: str
) -> None:
    result = run_cli(
        ["repertoire", "generate", "--root-fen", ROOT_FEN, option, value],
        workspace,
    )
    assert result.returncode == 2
    assert message in result.stdout + result.stderr
