"""Spaced-repetition scheduling (SM-2-lite) for repertoire training.

Local-only tool: schedules the review of repertoire
positions — the repertoire owner's nodes (``report.player_color``) that
carry a recommended main move.
Transparent deterministic algorithm, no LLM, no network; state lives in the
git-ignored SQLite database (`srs_cards` table).

Schedule (given ``now``):
- **correct**: reps += 1; interval = 1 day (reps 1), 3 days (reps 2), else
  round(interval × ease); ease += 0.1 (capped at 3.0); due = now + interval.
- **wrong**: lapses += 1; reps = 0; interval = 0; ease -= 0.2 (floored at
  1.3); due = now + 10 minutes (same-day relearn).

This is a deliberately simple, inspectable scheduler for testing the
spaced-repetition loop — not a validated learning-science model.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from .schemas import RepertoireReport

DEFAULT_EASE = 2.5
MIN_EASE = 1.3
MAX_EASE = 3.0
RELEARN_MINUTES = 10


@dataclass(frozen=True)
class CardDef:
    """A trainable position: repertoire owner to move, with a main move."""

    position_key: str
    fen: str
    ply: int
    priority: float
    move_uci: str
    move_san: str
    alternatives: tuple[tuple[str, str], ...]  # (uci, san)


@dataclass(frozen=True)
class CardState:
    """SRS state of one card."""

    position_key: str
    ease: float
    interval_days: float
    due: datetime
    reps: int
    lapses: int
    last_result: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "position_key": self.position_key,
            "ease": round(self.ease, 3),
            "interval_days": self.interval_days,
            "due": self.due.isoformat(),
            "reps": self.reps,
            "lapses": self.lapses,
            "last_result": self.last_result,
        }


def build_cards(report: RepertoireReport) -> list[CardDef]:
    """Extract trainable cards from a stored repertoire report.

    Cards are the repertoire owner's positions (``report.player_color``)
    that carry a recommended main move.
    """
    cards = [
        CardDef(
            position_key=node.position_key,
            fen=node.fen,
            ply=node.ply,
            priority=node.priority,
            move_uci=node.main_move.uci,
            move_san=node.main_move.san,
            alternatives=tuple((a.uci, a.san) for a in node.alternatives),
        )
        for node in report.nodes
        if node.side_to_move == report.player_color and node.main_move is not None
    ]
    cards.sort(key=lambda c: (c.ply, -c.priority, c.position_key))
    return cards


def _row_to_state(row: sqlite3.Row) -> CardState:
    return CardState(
        position_key=row["position_key"],
        ease=row["ease"],
        interval_days=row["interval_days"],
        due=datetime.fromisoformat(row["due"]),
        reps=row["reps"],
        lapses=row["lapses"],
        last_result=row["last_result"],
    )


def get_state(conn: sqlite3.Connection, name: str, position_key: str) -> CardState | None:
    row = conn.execute(
        "SELECT * FROM srs_cards WHERE repertoire_name = ? AND position_key = ?",
        (name, position_key),
    ).fetchone()
    return _row_to_state(row) if row is not None else None


def all_states(conn: sqlite3.Connection, name: str) -> dict[str, CardState]:
    rows = conn.execute("SELECT * FROM srs_cards WHERE repertoire_name = ?", (name,)).fetchall()
    return {row["position_key"]: _row_to_state(row) for row in rows}


def record_answer(
    conn: sqlite3.Connection, name: str, position_key: str, correct: bool, now: datetime
) -> CardState:
    """Apply the SM-2-lite schedule and upsert the card state."""
    state = get_state(conn, name, position_key)
    ease = state.ease if state else DEFAULT_EASE
    interval = state.interval_days if state else 0.0
    reps = state.reps if state else 0
    lapses = state.lapses if state else 0

    if correct:
        reps += 1
        if reps == 1:
            interval = 1.0
        elif reps == 2:
            interval = 3.0
        else:
            interval = max(1.0, round(interval * ease))
        ease = min(MAX_EASE, ease + 0.1)
        due = now + timedelta(days=interval)
        last_result = "correct"
    else:
        lapses += 1
        reps = 0
        interval = 0.0
        ease = max(MIN_EASE, ease - 0.2)
        due = now + timedelta(minutes=RELEARN_MINUTES)
        last_result = "wrong"

    conn.execute(
        "INSERT INTO srs_cards (repertoire_name, position_key, ease, interval_days,"
        " due, reps, lapses, last_result, updated_at) VALUES (?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT (repertoire_name, position_key) DO UPDATE SET"
        " ease=excluded.ease, interval_days=excluded.interval_days, due=excluded.due,"
        " reps=excluded.reps, lapses=excluded.lapses, last_result=excluded.last_result,"
        " updated_at=excluded.updated_at",
        (
            name,
            position_key,
            ease,
            interval,
            due.isoformat(),
            reps,
            lapses,
            last_result,
            now.isoformat(),
        ),
    )
    return CardState(
        position_key=position_key,
        ease=ease,
        interval_days=interval,
        due=due,
        reps=reps,
        lapses=lapses,
        last_result=last_result,
    )


def reset_cards(conn: sqlite3.Connection, name: str) -> int:
    """Delete all card states for a repertoire; returns the deleted count."""
    cursor = conn.execute("DELETE FROM srs_cards WHERE repertoire_name = ?", (name,))
    return cursor.rowcount


def counts(
    conn: sqlite3.Connection, name: str, cards: list[CardDef], now: datetime
) -> dict[str, int]:
    """Due / new / total card counts for the training header."""
    states = all_states(conn, name)
    due = sum(1 for c in cards if c.position_key in states and states[c.position_key].due <= now)
    new = sum(1 for c in cards if c.position_key not in states)
    return {"due": due, "new": new, "total": len(cards)}


def pick_next_card(
    conn: sqlite3.Connection, name: str, cards: list[CardDef], now: datetime
) -> CardDef | None:
    """Pick the next card: due first (oldest due), then new (highest priority),
    else the earliest-due card (review ahead of schedule)."""
    if not cards:
        return None
    states = all_states(conn, name)
    due = [c for c in cards if c.position_key in states and states[c.position_key].due <= now]
    if due:
        due.sort(key=lambda c: (states[c.position_key].due, -c.priority))
        return due[0]
    new = [c for c in cards if c.position_key not in states]
    if new:
        new.sort(key=lambda c: (-c.priority, c.ply))
        return new[0]
    ahead = list(cards)
    ahead.sort(key=lambda c: (states[c.position_key].due, -c.priority))
    return ahead[0]


def utcnow() -> datetime:
    return datetime.now(tz=UTC)
