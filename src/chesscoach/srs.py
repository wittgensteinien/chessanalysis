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
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import chess

from .opponent import position_key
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
    conn: sqlite3.Connection,
    name: str,
    cards: list[CardDef],
    now: datetime,
    focus_rank: Mapping[str, int] | None = None,
) -> CardDef | None:
    """Pick the next card: due first (oldest due), then new (highest priority),
    else the earliest-due card (review ahead of schedule).

    ``focus_rank`` (see :func:`build_focus_rank`) reorders only the NEW cards:
    main line first, then probable early deviations, then the rest by priority.
    Due cards always keep the SM-2 schedule order.
    """
    if not cards:
        return None
    states = all_states(conn, name)
    due = [c for c in cards if c.position_key in states and states[c.position_key].due <= now]
    if due:
        due.sort(key=lambda c: (states[c.position_key].due, -c.priority))
        return due[0]
    new = [c for c in cards if c.position_key not in states]
    if new:
        if focus_rank:
            new.sort(
                key=lambda c: (
                    focus_rank.get(c.position_key, _UNFOCUSED_RANK),
                    -c.priority,
                    c.ply,
                )
            )
        else:
            new.sort(key=lambda c: (-c.priority, c.ply))
        return new[0]
    ahead = list(cards)
    ahead.sort(key=lambda c: (states[c.position_key].due, -c.priority))
    return ahead[0]


FOCUS_EARLY_MAX_PLY = 9
"""Opponent nodes up to this ply count as « early » for --focus-main-line."""

FOCUS_DEV_TOP_N = 2
"""Top-N non-main covered replies per early opponent node = probable deviations."""

_UNFOCUSED_RANK = 10**9


def build_focus_rank(report: RepertoireReport, cards: list[CardDef]) -> dict[str, int]:
    """Ordering rank for ``serve --focus-main-line`` (NEW cards only).

    Tier 1: the repertoire main line (``report.main_line_san`` replayed from the
    root), player cards ordered by ply. Tier 2: the recommended response to the
    top probable early deviations — at each main-line opponent node up to
    ``FOCUS_EARLY_MAX_PLY``, the ``FOCUS_DEV_TOP_N`` covered non-main replies with
    the highest encounter probability. Everything else keeps the default
    priority order. Due cards are never reordered (SM-2 stays authoritative).

    Returns ``position_key -> rank`` (lower = served earlier among new cards).
    """
    card_keys = {c.position_key for c in cards}
    nodes = {n.position_key: n for n in report.nodes}
    player_white = report.player_color == "white"

    # Replay the main line once: positions[ply] = board before main_line_san[ply].
    board = chess.Board(report.root_fen)
    positions: list[tuple[int, str, chess.Board]] = [
        (0, position_key(board), board.copy(stack=False))
    ]
    for san in report.main_line_san:
        move = next((m for m in board.legal_moves if board.san(m) == san), None)
        if move is None:
            break  # data drift between report and root FEN: stop gracefully
        board.push(move)
        positions.append((len(positions), position_key(board), board.copy(stack=False)))

    rank: dict[str, int] = {}
    next_rank = 0
    # Tier 1 — main-line player cards, by ply.
    main_keys = {key for _, key, _ in positions}
    for card in sorted((c for c in cards if c.position_key in main_keys), key=lambda c: c.ply):
        if card.position_key not in rank:
            rank[card.position_key] = next_rank
            next_rank += 1
    # Tier 2 — recommended responses to probable early deviations.
    devs: list[tuple[int, float, str]] = []
    for ply, key, pos_board in positions:
        if ply > FOCUS_EARLY_MAX_PLY:
            continue
        node = nodes.get(key)
        if node is None or not node.replies:
            continue
        is_opponent = (pos_board.turn == chess.WHITE) != player_white
        if not is_opponent:
            continue
        # The main reply is the move the main line plays from this position.
        main_uci = node.main_reply_uci
        if ply < len(report.main_line_san):
            san = report.main_line_san[ply]
            mv = next((m for m in pos_board.legal_moves if pos_board.san(m) == san), None)
            if mv is not None:
                main_uci = mv.uci()
        alts = [r for r in node.replies if r.uci != main_uci]
        alts.sort(key=lambda r: (-(r.probability or 0.0), r.uci))
        for reply in alts[:FOCUS_DEV_TOP_N]:
            try:
                mv = chess.Move.from_uci(reply.uci)
            except ValueError:
                continue
            if mv not in pos_board.legal_moves:
                continue
            child = pos_board.copy(stack=False)
            child.push(mv)
            child_key = position_key(child)
            if child_key in card_keys and child_key not in rank:
                devs.append((ply, -(reply.probability or 0.0), child_key))
    devs.sort()
    for _, _, child_key in devs:
        if child_key not in rank:
            rank[child_key] = next_rank
            next_rank += 1
    return rank


def utcnow() -> datetime:
    return datetime.now(tz=UTC)
