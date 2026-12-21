"""Live Maia-3 integration tests (opt-in).

Run with: CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration
Requires the dedicated venv at data/maia3/venv (commands run from repo root).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import chess
import pytest

RUN_INTEGRATION = os.environ.get("CHESSCOACH_RUN_INTEGRATION") == "1"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MAIA_UCI = REPO_ROOT / "data" / "maia3" / "venv" / "bin" / "maia3-uci"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not RUN_INTEGRATION, reason="set CHESSCOACH_RUN_INTEGRATION=1"),
    pytest.mark.skipif(not MAIA_UCI.exists(), reason="maia3 venv not installed (data/maia3/venv)"),
]

SCOTCH_FEN = "r1bq1rk1/p1p2ppp/5n2/3p2B1/1b6/2NB4/PPP2PPP/R2Q1RK1 b - - 3 10"


def _write_config(tmp_path: Path) -> Path:
    config_file = tmp_path / "config.local.toml"
    config_file.write_text(
        f'[maia]\nuci_path = "{MAIA_UCI}"\nmodel = "79m"\ndevice = "cpu"\n'
        f'cache_dir = "{REPO_ROOT / "data" / "maia3" / "hf"}"\nelo = 1500\nmultipv = 3\n'
        f'\n[paths]\ndata_dir = "{tmp_path / "data"}"\n',
        encoding="utf-8",
    )
    return config_file


def _run_cli(args: list[str], cwd: Path, config_file: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(config_file)
    return subprocess.run(
        [sys.executable, "-m", "chesscoach", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_maia_predict_cli(tmp_path: Path) -> None:
    config_file = _write_config(tmp_path)
    result = _run_cli(
        ["position", "predict", "--fen", SCOTCH_FEN, "--elo", "1500", "--json"],
        tmp_path,
        config_file,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema_version"]
    assert payload["engine"] == "Maia3"
    assert payload["model"] == "maia3-79m"
    assert payload["candidates"], "no candidates"
    # Candidates ordered by rank and legal in the position (python-chess authoritative).
    board = chess.Board(SCOTCH_FEN)
    ranks = [c["rank"] for c in payload["candidates"]]
    assert ranks == sorted(ranks)
    for candidate in payload["candidates"]:
        assert chess.Move.from_uci(candidate["move_uci"]) in board.legal_moves
        if candidate["wdl"] is not None:
            assert candidate["wdl"]["perspective"] == "side_to_move"
            total = candidate["wdl"]["win"] + candidate["wdl"]["draw"] + candidate["wdl"]["loss"]
            assert abs(total - 1000) <= 2  # permille, rounding tolerance


def test_maia_prediction_cache(tmp_path: Path) -> None:
    config_file = _write_config(tmp_path)
    args = ["position", "predict", "--fen", SCOTCH_FEN, "--json"]
    first = _run_cli(args, tmp_path, config_file)
    second = _run_cli(args, tmp_path, config_file)
    assert first.returncode == 0 and second.returncode == 0
    payload_first = json.loads(first.stdout)
    payload_second = json.loads(second.stdout)
    assert payload_first["cache_hit"] is False
    assert payload_second["cache_hit"] is True
    assert payload_second["analysed_at"] == payload_first["analysed_at"]


def test_opponent_replies_live(tmp_path: Path) -> None:
    """Opponent estimation combines maia + (empty) history gracefully."""
    config_file = _write_config(tmp_path)
    result = _run_cli(
        ["opponent", "--fen", SCOTCH_FEN, "--elo", "1500", "--json"],
        tmp_path,
        config_file,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "maia3" in payload["sources"]
    assert payload["replies"], "no replies"
    # Weights renormalized over active sources only.
    assert abs(sum(payload["weights"].values()) - 1.0) < 0.01
    for reply in payload["replies"]:
        assert reply["maia"] is not None or reply["history_count"] > 0
