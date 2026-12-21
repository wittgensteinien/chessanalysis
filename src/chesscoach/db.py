"""SQLite persistence layer.

Stores imported games (PGN + raw JSON preserved), sync state for incremental
synchronization, and engine analysis caches. All data
lives under the git-ignored ``data/`` directory.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    site TEXT NOT NULL,                 -- e.g. 'chess.com'
    external_id TEXT NOT NULL,          -- stable unique id from the source (game URL)
    url TEXT,
    played_at TEXT NOT NULL,            -- ISO 8601 UTC
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    time_class TEXT,                    -- bullet | blitz | rapid | daily (never merged)
    time_control TEXT,                  -- raw value, e.g. '600' or '1/259200'
    rated INTEGER NOT NULL DEFAULT 0,
    game_type TEXT,                     -- e.g. 'chess' (variants excluded by default)
    white_username TEXT,
    black_username TEXT,
    white_rating INTEGER,
    black_rating INTEGER,
    result TEXT NOT NULL,               -- '1-0' | '0-1' | '1/2-1/2' (PGN perspective)
    eco TEXT,                           -- from PGN headers when present
    opening TEXT,                       -- from PGN headers when present
    player_color TEXT,                  -- 'white' | 'black' | NULL (relative to config player)
    player_result TEXT,                 -- 'win' | 'loss' | 'draw' | NULL
    pgn TEXT NOT NULL,
    raw_json TEXT NOT NULL,             -- original API record, preserved verbatim
    created_at TEXT NOT NULL,
    UNIQUE (site, external_id)
);

CREATE TABLE IF NOT EXISTS sync_state (
    site TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    game_count INTEGER NOT NULL,
    synced_at TEXT NOT NULL,
    PRIMARY KEY (site, year, month)
);

-- engine analysis cache and per-move assessments.
-- Cache key = FEN + engine version + analysis parameters (+ history digest
-- when the position is repetition-sensitive).
CREATE TABLE IF NOT EXISTS position_analysis (
    cache_key TEXT PRIMARY KEY,
    fen TEXT NOT NULL,
    engine TEXT NOT NULL,
    depth INTEGER NOT NULL,
    multipv INTEGER NOT NULL,
    tier TEXT NOT NULL,
    payload TEXT NOT NULL,              -- JSON PositionAnalysis
    analysed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS game_analysis (
    game_id INTEGER PRIMARY KEY REFERENCES games (id),
    max_ply INTEGER NOT NULL,           -- deepest ply analysed so far
    tier TEXT NOT NULL,                 -- highest tier reached
    analysed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS move_assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id INTEGER NOT NULL REFERENCES games (id),
    ply INTEGER NOT NULL,
    fen_before TEXT NOT NULL,
    move_san TEXT NOT NULL,
    move_uci TEXT NOT NULL,
    mover_color TEXT NOT NULL,          -- 'white' | 'black' (side that played the move)
    is_player INTEGER NOT NULL DEFAULT 0,
    eval_before_cp INTEGER,             -- White POV; NULL when mate score
    eval_before_mate INTEGER,           -- mate in N (positive = White mates)
    eval_after_cp INTEGER,
    eval_after_mate INTEGER,
    loss_cp INTEGER,                    -- mover perspective, >= 0; NULL when mate involved
    classification TEXT NOT NULL,       -- ok|inaccuracy|mistake|blunder|mate_missed|mate_allowed
    best_move_san TEXT,
    best_move_uci TEXT,
    tier TEXT NOT NULL,
    analysed_at TEXT NOT NULL,
    UNIQUE (game_id, ply)
);

CREATE INDEX IF NOT EXISTS idx_games_played_at ON games (played_at);
CREATE INDEX IF NOT EXISTS idx_games_eco ON games (eco);
CREATE INDEX IF NOT EXISTS idx_games_time_class ON games (time_class);
CREATE INDEX IF NOT EXISTS idx_games_player_result ON games (player_result);
CREATE INDEX IF NOT EXISTS idx_assessments_game ON move_assessments (game_id);
CREATE INDEX IF NOT EXISTS idx_assessments_class ON move_assessments (classification);
CREATE INDEX IF NOT EXISTS idx_position_analysis_fen ON position_analysis (fen);

-- Maia-3 prediction cache.
CREATE TABLE IF NOT EXISTS maia_cache (
    cache_key TEXT PRIMARY KEY,         -- fen|model|elo|oppo_elo|multipv|history digest
    payload TEXT NOT NULL,              -- JSON MaiaPrediction
    created_at TEXT NOT NULL
);

-- generated repertoires (full tree as JSON payload).
CREATE TABLE IF NOT EXISTS repertoires (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    root_fen TEXT NOT NULL,
    budget_positions INTEGER NOT NULL,
    max_depth_plies INTEGER NOT NULL,
    payload TEXT NOT NULL,              -- JSON RepertoireReport
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_repertoires_name ON repertoires (name, created_at);

-- Local web UI: spaced-repetition card state.
-- One row per (repertoire, position). SM-2-lite schedule, see srs.py.
CREATE TABLE IF NOT EXISTS srs_cards (
    repertoire_name TEXT NOT NULL,
    position_key TEXT NOT NULL,
    ease REAL NOT NULL DEFAULT 2.5,
    interval_days REAL NOT NULL DEFAULT 0,
    due TEXT NOT NULL,               -- ISO 8601 UTC
    reps INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    last_result TEXT,                -- 'correct' | 'wrong'
    updated_at TEXT NOT NULL,
    PRIMARY KEY (repertoire_name, position_key)
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize the schema once; skip writes when already up to date.

    Reads first: a read-mostly consumer (the web server) can then open the
    DB while a long writer (repertoire generation) holds the WAL write lock,
    instead of failing with "database is locked" on a redundant upsert.
    """
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    except sqlite3.OperationalError:
        row = None  # meta table does not exist yet
    if row is not None and row["value"] == str(SCHEMA_VERSION):
        return
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
        "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()


@contextmanager
def session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Connection with schema initialized; commits on clean exit."""
    conn = connect(db_path)
    try:
        init_db(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def db_path_for(data_dir: Path) -> Path:
    return data_dir / "chesscoach.db"
