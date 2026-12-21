"""Full-pipeline E2E test on the real account (opt-in, live network + engine).

Run with: CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration

Pipeline: sync (1 month) -> analyze (2 games, screening) -> weaknesses.
Uses the real ./config.local.toml; only aggregate counts are asserted and
nothing personal is printed. Kept small on purpose.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

RUN_INTEGRATION = os.environ.get("CHESSCOACH_RUN_INTEGRATION") == "1"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not RUN_INTEGRATION,
        reason="set CHESSCOACH_RUN_INTEGRATION=1 to run the live pipeline E2E",
    ),
]


def test_full_pipeline(tmp_path: Path) -> None:
    from chesscoach.chesscom.ingest import sync_games
    from chesscoach.config import load_config
    from chesscoach.db import db_path_for
    from chesscoach.engine.analyzer import analyze_games
    from chesscoach.weaknesses import compute_weaknesses

    config, _ = load_config()
    if not config.player.chesscom_username:
        pytest.skip("no Chess.com username configured in config.local.toml")

    db_path = db_path_for(tmp_path / "data")

    # 1. Ingest the most recent month.
    sync_report = sync_games(config, db_path, limit_months=1)
    assert sync_report.error is None, "archive listing failed"
    if sync_report.total_inserted == 0:
        pytest.skip("no completed games in the most recent month")

    # 2. Analyse two games at screening tier (fast).
    analyze_report = analyze_games(config, db_path, limit=2, ply_limit=10, tier_mode="screening")
    assert analyze_report.games_analysed >= 1
    assert analyze_report.positions_analysed > 0
    assert analyze_report.engine.startswith("Stockfish")

    # 3. Aggregate weaknesses.
    report = compute_weaknesses(db_path, min_games=1, opening_ply_limit=10)
    payload = report.model_dump()
    assert payload["schema_version"]
    assert report.total_assessments >= 1
    assert report.games_with_assessments >= 1
