"""Game ingestion: Chess.com monthly archives -> SQLite.

Guarantees:
- **Completed games only**: a game is imported only if its PGN parses and
  its Result header is definitive (``1-0``, ``0-1`` or ``1/2-1/2``).
- **Deduplication**: ``UNIQUE(site, external_id)`` + ``INSERT OR IGNORE``;
  re-fetching a month never creates duplicates.
- **Incremental sync**: months recorded in ``sync_state`` are skipped
  unless ``force=True``.
- **Preservation**: raw JSON per game in SQLite, raw monthly payload on
  disk under ``data/games/chesscom/`` (git-ignored), PGN verbatim.
- **Graceful degradation**: a failing month is reported in the sync report
  and never aborted silently; no synthetic data is substituted.
- **python-chess is authoritative** for PGN parsing, headers and results.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, cast

import chess.pgn

from ..config import AppConfig
from ..db import session
from ..models import Color, GameRecord, Result, result_for_color
from ..schemas import MonthSyncResult, SyncReport
from .client import ChesscomApiError, ChesscomClient

_ARCHIVE_RE = re.compile(r"/games/(\d{4})/(\d{2})(?:/)?$")

# Side-level API results that indicate an ONGOING game (everything else —
# win/loss/draw/resigned/checkmated/timeout/abandoned/repetition/insufficient/
# stalemate/agreed/... — is a completed game). The PGN Result header remains
# the primary authority (python-chess); this denylist only rejects clearly
# incomplete records. An allowlist here previously dropped legitimate draws
# (repetition/insufficient/stalemate terminations) — fixed 2026-12-21.
_INCOMPLETE_SIDE_RESULTS = frozenset({"playing", "unknown"})


def parse_archive_url(url: str) -> tuple[int, int] | None:
    """Extract ``(year, month)`` from an archive URL."""
    match = _ARCHIVE_RE.search(url)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


class ParsedPgn(NamedTuple):
    """Result of a full python-chess parse of one PGN game."""

    headers: chess.pgn.Headers
    eco: str | None
    opening: str | None
    result: str


def parse_pgn(pgn: str) -> ParsedPgn | None:
    """Fully parse a PGN game with python-chess (the authoritative parser).

    Returns ``None`` when the PGN is unparseable or contains illegal moves
    (``game.errors`` non-empty): corrupt records are filtered out rather
    than imported silently. Note: chess 2.0 records illegal moves in
    ``game.errors`` instead of raising.
    """
    try:
        game = chess.pgn.read_game(io.StringIO(pgn))
    except Exception:  # noqa: BLE001 - malformed PGN must not crash ingestion
        return None
    if game is None or game.errors:
        return None
    headers = game.headers
    return ParsedPgn(
        headers=headers,
        eco=headers.get("ECO"),
        opening=headers.get("Opening"),
        result=headers.get("Result", ""),
    )


def _side(username: str, game: dict[str, Any], key: str) -> dict[str, Any]:
    side = game.get(key)
    return side if isinstance(side, dict) else {}


def build_game_record(
    game: dict[str, Any], username: str, site: str = "chess.com"
) -> GameRecord | None:
    """Convert a raw Chess.com API game object into a GameRecord.

    Returns ``None`` when the game is not completed or unparseable — the
    caller counts it as filtered. python-chess is the authority on the
    result; the API side-results are only a secondary completeness check.
    """
    pgn = game.get("pgn")
    if not isinstance(pgn, str) or not pgn.strip():
        return None
    parsed = parse_pgn(pgn)
    if parsed is None:
        return None
    result = parsed.result
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return None  # ongoing or unknown: completed games only
    eco, opening = parsed.eco, parsed.opening

    white = _side(username, game, "white")
    black = _side(username, game, "black")
    white_name = str(white.get("username", ""))
    black_name = str(black.get("username", ""))

    # Secondary completeness check on API side results (when present):
    # reject only clearly ongoing games; the PGN Result header (checked
    # above) is the primary authority for completed games.
    for side in (white, black):
        side_result = side.get("result")
        if side_result is not None and str(side_result).lower() in _INCOMPLETE_SIDE_RESULTS:
            return None

    end_time = game.get("end_time")
    if isinstance(end_time, (int, float)):
        played_at = datetime.fromtimestamp(end_time, tz=UTC)
    else:
        played_at = _parse_pgn_date(parsed.headers) or datetime.now(tz=UTC)

    player_color: Color | None = None
    if white_name.lower() == username.lower():
        player_color = "white"
    elif black_name.lower() == username.lower():
        player_color = "black"
    player_result = result_for_color(result, player_color) if player_color else None

    def _rating(side: dict[str, Any]) -> int | None:
        value = side.get("rating")
        return int(value) if isinstance(value, (int, float)) else None

    external_id = str(game.get("url") or "")
    if not external_id:
        return None

    return GameRecord(
        site=site,
        external_id=external_id,
        url=str(game.get("url") or "") or None,
        played_at=played_at,
        time_class=str(game.get("time_class")) if game.get("time_class") else None,
        time_control=str(game.get("time_control")) if game.get("time_control") else None,
        rated=bool(game.get("rated", False)),
        game_type=str(game.get("rules")) if game.get("rules") else None,
        white_username=white_name or None,
        black_username=black_name or None,
        white_rating=_rating(white),
        black_rating=_rating(black),
        result=cast(Result, result),  # validated against VALID_RESULTS above
        eco=eco,
        opening=opening,
        player_color=player_color,
        player_result=player_result,
        pgn=pgn,
        raw_json=json.dumps(game, ensure_ascii=False, sort_keys=True),
    )


def _parse_pgn_date(headers: chess.pgn.Headers) -> datetime | None:
    raw = headers.get("Date", "")
    try:
        year, month, day = (int(part) for part in raw.split("."))
        return datetime(year, month, day, tzinfo=UTC)
    except (ValueError, AttributeError):
        return None


def insert_game(conn: sqlite3.Connection, record: GameRecord) -> bool:
    """Insert a game; returns True if inserted, False if duplicate."""
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO games (
            site, external_id, url, played_at, year, month, time_class, time_control,
            rated, game_type, white_username, black_username, white_rating, black_rating,
            result, eco, opening, player_color, player_result, pgn, raw_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.site,
            record.external_id,
            record.url,
            record.played_at.isoformat(),
            record.year,
            record.month,
            record.time_class,
            record.time_control,
            int(record.rated),
            record.game_type,
            record.white_username,
            record.black_username,
            record.white_rating,
            record.black_rating,
            record.result,
            record.eco,
            record.opening,
            record.player_color,
            record.player_result,
            record.pgn,
            record.raw_json,
            datetime.now(tz=UTC).isoformat(),
        ),
    )
    return cursor.rowcount > 0


def _already_synced(conn: sqlite3.Connection, site: str, year: int, month: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sync_state WHERE site = ? AND year = ? AND month = ?",
        (site, year, month),
    ).fetchone()
    return row is not None


def _mark_synced(conn: sqlite3.Connection, site: str, year: int, month: int, count: int) -> None:
    conn.execute(
        "INSERT INTO sync_state (site, year, month, game_count, synced_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT (site, year, month) DO UPDATE SET "
        "game_count = excluded.game_count, synced_at = excluded.synced_at",
        (site, year, month, count, datetime.now(tz=UTC).isoformat()),
    )


def _month_in_range(
    year: int,
    month: int,
    from_month: tuple[int, int] | None,
    to_month: tuple[int, int] | None,
) -> bool:
    index = year * 12 + month
    below_from = from_month is not None and index < from_month[0] * 12 + from_month[1]
    above_to = to_month is not None and index > to_month[0] * 12 + to_month[1]
    return not below_from and not above_to


def sync_games(
    config: AppConfig,
    db_path: Path,
    *,
    client: ChesscomClient | None = None,
    from_month: tuple[int, int] | None = None,
    to_month: tuple[int, int] | None = None,
    limit_months: int | None = None,
    time_classes: list[str] | None = None,
    rated: bool | None = None,
    game_types: list[str] | None = None,
    force: bool = False,
    raw_dir: Path | None = None,
) -> SyncReport:
    """Synchronize Chess.com games into SQLite. See module docstring."""
    username = config.player.chesscom_username
    if not username:
        raise ValueError(
            "no Chess.com username configured; set player.chesscom_username "
            "in config.local.toml (git-ignored)"
        )

    owns_client = client is None
    if client is None:
        client = ChesscomClient(
            username,
            user_agent_contact=config.chesscom_api.user_agent_contact,
            request_delay=config.chesscom_api.request_delay_seconds,
            max_retries=config.chesscom_api.max_retries,
            timeout=config.chesscom_api.timeout_seconds,
        )

    started_at = datetime.now(tz=UTC)
    report = SyncReport(
        player=username,
        started_at=started_at.isoformat(),
        finished_at=started_at.isoformat(),
    )
    allowed_game_types = set(game_types) if game_types else {"chess"}

    try:
        archives = client.list_archives()
    except ChesscomApiError as exc:
        report.error = f"archives listing failed: {exc}"
        report.finished_at = datetime.now(tz=UTC).isoformat()
        if owns_client:
            client.close()
        return report

    months: list[tuple[int, int]] = []
    for url in archives:
        parsed = parse_archive_url(url)
        if parsed and _month_in_range(*parsed, from_month, to_month):
            months.append(parsed)
    months.sort()
    if limit_months is not None:
        months = months[-limit_months:] if limit_months > 0 else []

    with session(db_path) as conn:
        for year, month in months:
            month_result = MonthSyncResult(year=year, month=month, status="ok")
            report.months.append(month_result)

            if not force and _already_synced(conn, "chess.com", year, month):
                month_result.status = "skipped_already_synced"
                continue

            try:
                payload = client.get_monthly_games(year, month)
            except ChesscomApiError as exc:
                month_result.status = "failed"
                month_result.error = str(exc)
                continue

            games = payload.get("games", [])
            month_result.fetched = len(games)
            report.total_fetched += len(games)

            if raw_dir is not None:
                raw_dir.mkdir(parents=True, exist_ok=True)
                (raw_dir / f"{year:04d}-{month:02d}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )

            inserted = 0
            for game in games:
                if not isinstance(game, dict):
                    month_result.skipped_filtered += 1
                    continue
                if game.get("rules") and str(game["rules"]) not in allowed_game_types:
                    month_result.skipped_filtered += 1
                    continue
                if time_classes and game.get("time_class") not in time_classes:
                    month_result.skipped_filtered += 1
                    continue
                if rated is not None and bool(game.get("rated", False)) != rated:
                    month_result.skipped_filtered += 1
                    continue
                record = build_game_record(game, username)
                if record is None:
                    month_result.skipped_filtered += 1
                    continue
                if insert_game(conn, record):
                    inserted += 1
                else:
                    month_result.skipped_duplicates += 1

            month_result.inserted = inserted
            report.total_inserted += inserted
            report.total_skipped_duplicates += month_result.skipped_duplicates
            report.total_skipped_filtered += month_result.skipped_filtered
            _mark_synced(conn, "chess.com", year, month, month_result.fetched)
            # Commit per month: a crash mid-sync must not lose every month
            # fetched so far, and progress becomes visible to other readers.
            conn.commit()

    if owns_client:
        client.close()
    report.finished_at = datetime.now(tz=UTC).isoformat()
    return report
