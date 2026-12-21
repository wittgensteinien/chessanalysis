"""Live Stockfish integration tests (opt-in).

Run with: CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration
Skipped when the env var is unset or the Stockfish binary is missing.
Uses small depths/threads to stay fast; no personal data involved.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import chess
import pytest

from chesscoach.config import AppConfig

RUN_INTEGRATION = os.environ.get("CHESSCOACH_RUN_INTEGRATION") == "1"
STOCKFISH = shutil.which("stockfish") or "/opt/homebrew/bin/stockfish"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not RUN_INTEGRATION or not Path(STOCKFISH).exists(),
        reason="set CHESSCOACH_RUN_INTEGRATION=1 and install stockfish to run live engine tests",
    ),
]

# Mate-in-1 for White: Ra8# (public, synthetic position).
MATE_IN_1_FEN = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"


def _engine_config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "engine": {
                "stockfish_path": STOCKFISH,
                "threads": 2,
                "hash_mb": 64,
                "screening_depth": 10,
                "screening_multipv": 2,
            }
        }
    )


def test_engine_analyses_startpos(tmp_path: Path) -> None:
    from chesscoach.db import session
    from chesscoach.engine.stockfish import StockfishEngine

    config = _engine_config()
    with session(tmp_path / "t.db") as conn, StockfishEngine(config.engine, conn) as engine:
        analysis = engine.analyse_tier(chess.Board(), "screening")
    assert analysis.engine.startswith("Stockfish")
    assert analysis.lines, "no principal variation returned"
    best = analysis.lines[0]
    # Best move must be legal in the position (python-chess authoritative).
    assert chess.Move.from_uci(best.move_uci) in chess.Board().legal_moves
    # Score normalized: exactly one of cp / mate is set.
    assert (best.score.cp is None) != (best.score.mate is None)


def test_analysis_cache_hit(tmp_path: Path) -> None:
    from chesscoach.db import session
    from chesscoach.engine.stockfish import StockfishEngine

    config = _engine_config()
    with session(tmp_path / "t.db") as conn, StockfishEngine(config.engine, conn) as engine:
        first = engine.analyse_tier(chess.Board(), "screening")
        second = engine.analyse_tier(chess.Board(), "screening")
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.analysed_at == first.analysed_at  # served from cache
    assert engine.cache_hits >= 1


def test_mate_score_kept_separate(tmp_path: Path) -> None:
    from chesscoach.db import session
    from chesscoach.engine.stockfish import StockfishEngine

    config = _engine_config()
    with session(tmp_path / "t.db") as conn, StockfishEngine(config.engine, conn) as engine:
        analysis = engine.analyse(chess.Board(MATE_IN_1_FEN), depth=10, multipv=1, tier="screening")
    best = analysis.lines[0]
    assert best.score.mate == 1, f"expected mate in 1, got {best.score}"
    assert best.score.cp is None  # mate never converted to centipawns


def test_cli_position_analyze_json(tmp_path: Path) -> None:
    """E2E: the real CLI analyses a position and emits valid JSON."""
    config_file = tmp_path / "config.local.toml"
    config_file.write_text(
        f'[engine]\nstockfish_path = "{STOCKFISH}"\nthreads = 2\nhash_mb = 64\n'
        'screening_depth = 8\nscreening_multipv = 1\n\n[paths]\ndata_dir = "data"\n',
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(config_file)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "chesscoach",
            "position",
            "analyze",
            "--fen",
            chess.STARTING_FEN,
            "--tier",
            "screening",
            "--json",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema_version"]
    assert payload["lines"], "no lines in CLI JSON output"
    assert payload["engine"].startswith("Stockfish")


def test_cli_engine_benchmark_json(tmp_path: Path) -> None:
    config_file = tmp_path / "config.local.toml"
    config_file.write_text(
        f'[engine]\nstockfish_path = "{STOCKFISH}"\nthreads = 2\nhash_mb = 64\n'
        "screening_depth = 8\nstandard_depth = 10\ndeep_depth = 10\n"
        "screening_multipv = 1\nstandard_multipv = 1\ndeep_multipv = 1\n\n"
        '[paths]\ndata_dir = "data"\n',
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(config_file)
    result = subprocess.run(
        [sys.executable, "-m", "chesscoach", "engine", "benchmark", "--positions", "1", "--json"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [t["tier"] for t in payload["tiers"]] == ["screening", "standard", "deep"]
    assert all(t["ms_per_position"] > 0 for t in payload["tiers"])
