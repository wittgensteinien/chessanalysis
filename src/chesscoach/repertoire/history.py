"""Historical move statistics at each position, from the player's own games.

One pass over the filtered games builds two maps::

    position_key -> {uci: MoveStats}

- ``own``: moves played BY the player (familiarity, personal win rates);
- ``opp``: moves played by the player's OPPONENTS (likely replies).

Attribution uses the ``player_color`` column (relative to the configured
player). Games without attribution are skipped. The optimizer looks positions
up in O(1) instead of rescanning the database for every tree node.

Privacy: usernames are never read here; only ratings, results and moves.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass, field

import chess
import chess.pgn

from ..opponent import position_key


@dataclass
class MoveStats:
    """Aggregated outcomes for one move played at one position."""

    count: int = 0
    win: int = 0  # mover won
    draw: int = 0
    loss: int = 0

    @property
    def win_rate(self) -> float:
        """Laplace-smoothed win rate from the mover's perspective."""
        return (self.win + 1.0) / (self.count + 3.0)


@dataclass
class HistoryMap:
    """Position-keyed move statistics plus scan metadata."""

    own: dict[str, dict[str, MoveStats]] = field(default_factory=dict)
    opp: dict[str, dict[str, MoveStats]] = field(default_factory=dict)
    games_scanned: int = 0
    games_used: int = 0
    games_skipped_unattributed: int = 0
    games_skipped_rating: int = 0
    notes: list[str] = field(default_factory=list)

    def own_at(self, key: str) -> dict[str, MoveStats]:
        return self.own.get(key, {})

    def opp_at(self, key: str) -> dict[str, MoveStats]:
        return self.opp.get(key, {})

    def reply_count(self, key: str) -> int:
        """Distinct moves observed at a position (both sides) — complexity proxy."""
        return len(set(self.own.get(key, {})) | set(self.opp.get(key, {})))


def build_history_map(
    conn: sqlite3.Connection,
    *,
    time_class: str | None = None,
    eco: str | None = None,
    player_color: str | None = None,
    min_opponent_rating: int = 0,
    max_opponent_rating: int = 9999,
    scan_games: int = 500,
    ply_limit: int = 20,
) -> HistoryMap:
    """Replay filtered games once; record every move at each position.

    Only the first ``ply_limit`` plies of each game are replayed (opening
    focus). Filters: ``time_class`` (bullet/blitz/rapid/daily, kept separate),
    ``eco`` (comma-separated prefixes, e.g. ``"A4,E"``), ``player_color``
    (restrict to games the player played as that color — the repertoire
    owner's perspective), and an opponent-rating band applied at game level
    (the opponent is derived from ``player_color``). Most recent games first.
    """
    hmap = HistoryMap()
    where: list[str] = ["player_color IS NOT NULL"]
    params: list[object] = []
    if player_color:
        where.append("player_color = ?")
        params.append(player_color)
    if time_class:
        where.append("time_class = ?")
        params.append(time_class)
    if eco:
        prefixes = [p.strip() for p in eco.split(",") if p.strip()]
        if prefixes:
            where.append("(" + " OR ".join("eco LIKE ?" for _ in prefixes) + ")")
            params.extend(p + "%" for p in prefixes)
    rating_filter_active = (min_opponent_rating, max_opponent_rating) != (0, 9999)
    params.append(scan_games)
    rows = conn.execute(
        "SELECT pgn, white_rating, black_rating, result, player_color FROM games"
        " WHERE " + " AND ".join(where) + " ORDER BY played_at DESC LIMIT ?",
        params,
    ).fetchall()

    for pgn, white_rating, black_rating, result, player_color in rows:
        hmap.games_scanned += 1
        if player_color not in ("white", "black"):
            hmap.games_skipped_unattributed += 1
            continue
        if rating_filter_active:
            opponent_rating = black_rating if player_color == "white" else white_rating
            if opponent_rating is None or not (
                min_opponent_rating <= opponent_rating <= max_opponent_rating
            ):
                hmap.games_skipped_rating += 1
                continue
        try:
            game = chess.pgn.read_game(io.StringIO(pgn))
        except Exception:  # noqa: BLE001 - corrupt PGNs are skipped
            continue
        if game is None:
            continue
        if result not in ("1-0", "0-1", "1/2-1/2"):
            continue  # completed games only
        hmap.games_used += 1
        board = game.board()
        for ply, move in enumerate(game.mainline_moves()):
            if ply >= ply_limit:
                break
            key = position_key(board)
            mover_is_white = board.turn == chess.WHITE
            mover_is_player = mover_is_white == (player_color == "white")
            target = hmap.own if mover_is_player else hmap.opp
            stats = target.setdefault(key, {}).setdefault(move.uci(), MoveStats())
            stats.count += 1
            if result == "1/2-1/2":
                stats.draw += 1
            elif (result == "1-0") == mover_is_white:
                stats.win += 1
            else:
                stats.loss += 1
            board.push(move)

    hmap.notes.append(
        f"history scan: scanned={hmap.games_scanned} used={hmap.games_used} "
        f"unattributed={hmap.games_skipped_unattributed} "
        f"rating_filtered={hmap.games_skipped_rating} "
        f"positions_own={len(hmap.own)} positions_opp={len(hmap.opp)} "
        f"ply_limit={ply_limit}"
    )
    return hmap
