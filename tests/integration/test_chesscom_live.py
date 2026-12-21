"""Live integration tests against the real Chess.com Published Data API.

Skipped by default (offline test-suite). To run them:

    CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration

They read the username from the real ./config.local.toml (never printed),
keep requests minimal (archives listing + at most one month), and assert
only aggregate counts — no personal game records are emitted.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from chesscoach.config import AppConfig, load_config

pytestmark = pytest.mark.integration

RUN_INTEGRATION = os.environ.get("CHESSCOACH_RUN_INTEGRATION") == "1"


def _real_config() -> tuple[AppConfig, Path]:
    # Deliberately no shared fixture: integration tests use the real
    # local configuration file in the current working directory.
    config, path = load_config()
    return config, path


@pytest.mark.skipif(
    not RUN_INTEGRATION, reason="set CHESSCOACH_RUN_INTEGRATION=1 to run live tests"
)
def test_archives_listing() -> None:
    config, _ = _real_config()
    username = config.player.chesscom_username
    if not username:
        pytest.skip("no Chess.com username configured in config.local.toml")

    from chesscoach.chesscom.client import ChesscomClient

    with ChesscomClient(
        username,
        user_agent_contact=config.chesscom_api.user_agent_contact,
        request_delay=config.chesscom_api.request_delay_seconds,
    ) as client:
        archives = client.list_archives()
    assert isinstance(archives, list)
    # Archive URLs embed the username: never print them.


@pytest.mark.skipif(
    not RUN_INTEGRATION, reason="set CHESSCOACH_RUN_INTEGRATION=1 to run live tests"
)
def test_single_month_sync(tmp_path: Path) -> None:
    config, _ = _real_config()
    username = config.player.chesscom_username
    if not username:
        pytest.skip("no Chess.com username configured in config.local.toml")

    from chesscoach.chesscom.ingest import sync_games
    from chesscoach.db import db_path_for, session

    db_path = db_path_for(tmp_path / "data")
    report = sync_games(config, db_path, limit_months=1)
    assert report.error is None, "archive listing failed"
    assert report.months, "no months synced"
    with session(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM games").fetchone()["n"]
    assert count == report.total_inserted
    assert count >= 0
