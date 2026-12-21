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

SCHEMA_VERSION = 1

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

CREATE INDEX IF NOT EXISTS idx_games_played_at ON games (played_at);
CREATE INDEX IF NOT EXISTS idx_games_eco ON games (eco);
CREATE INDEX IF NOT EXISTS idx_games_time_class ON games (time_class);
CREATE INDEX IF NOT EXISTS idx_games_player_result ON games (player_result);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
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
