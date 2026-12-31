"""Opponent reply estimation.

Combines two strictly separate sources for the side to move at a position:
- **Maia-3**: human move prediction at a configurable Elo (rank-ordered
  candidates; absolute policy probabilities are not exposed by the UCI
  interface in this release, so the maia component uses a documented
  rank-decay heuristic);
- **Personal history**: how often the side to move played each move at this
  position in the player's own imported games (opening phase scan) — the
  reactions of the player's own opponents.

The `encounter_probability` is a **transparent, configurable weighted blend**
(weights in config `[opponent]`, missing sources redistribute proportionally).
It is a prioritization heuristic for repertoire work — NOT a validated
probability model, and the raw components always remain visible alongside it.

Note: a Lichess Opening Explorer source (empirical opening statistics
filtered by speed/rating bracket) is a documented potential future
improvement — see README "Future improvements". It is intentionally not
implemented: own-game history is considered sufficient for now.
"""

from __future__ import annotations

import io
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.pgn

from .config import AppConfig
from .db import session
from .maia.client import MaiaEngine, MaiaUnavailableError
from .schemas import MaiaCandidate, OpponentReply, OpponentReplyReport


def position_key(board: chess.Board) -> str:
    """Position identity ignoring move counters (first 4 FEN fields)."""
    return " ".join(board.fen().split()[:4])


def historical_replies(
    conn: sqlite3.Connection,
    target_key: str,
    *,
    scan_games: int,
    ply_limit: int,
) -> dict[str, dict[str, int]]:
    """Scan own games for the target position; count next moves by side to move.

    Returns {move_uci: {"count": n, "win": w, "draw": d, "loss": l}} where
    win/draw/loss are from the perspective of the side that played the move.
    """
    rows = list(
        conn.execute(
            "SELECT pgn FROM games WHERE player_color IS NOT NULL ORDER BY played_at DESC LIMIT ?",
            (scan_games,),
        ).fetchall()
    )
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        try:
            game = chess.pgn.read_game(io.StringIO(row["pgn"]))
        except Exception:  # noqa: BLE001 - corrupt PGNs are skipped
            continue
        if game is None:
            continue
        board = game.board()
        for ply, move in enumerate(game.mainline_moves(), start=1):
            if ply > ply_limit:
                break
            if position_key(board) == target_key:
                mover = "white" if board.turn == chess.WHITE else "black"
                # Result from the mover's perspective.
                result = game.headers.get("Result", "*")
                if result == "1/2-1/2":
                    outcome = "draw"
                elif (result == "1-0") == (mover == "white"):
                    outcome = "win"
                elif result in ("1-0", "0-1"):
                    outcome = "loss"
                else:
                    outcome = "unknown"
                entry = counts.setdefault(
                    move.uci(), {"count": 0, "win": 0, "draw": 0, "loss": 0, "unknown": 0}
                )
                entry["count"] += 1
                entry[outcome] = entry.get(outcome, 0) + 1
                # Only the first occurrence per game counts (avoid repeats).
                break
            board.push(move)
    return counts


def effective_history_weight(
    weight_history: float,
    hist_total: int,
    prior_strength: float,
    *,
    has_other_source: bool = True,
) -> float:
    """Bayesian-shrunk history weight so tiny samples cannot dominate the blend.

    When another source (Maia) is available and ``prior_strength > 0``, the
    weight scales smoothly as ``weight_history * n / (n + prior_strength)``:
    n=1 gets a small share instead of jumping straight to 60%, while large
    samples converge to ``weight_history``.
    """
    if hist_total <= 0 or weight_history <= 0.0:
        return 0.0
    if not has_other_source or prior_strength <= 0.0:
        return weight_history
    return weight_history * (hist_total / (hist_total + prior_strength))


def maia_rank_scores(
    candidates: list[MaiaCandidate],
    *,
    decay: float = 0.65,
) -> dict[str, float]:
    """Geometric rank-decay heuristic over Maia candidates (sums to 1).

    Absolute policy probabilities are not exposed by the maia3 UCI interface
    in this release; the candidate ORDER reflects policy probability, so a
    geometric rank decay ``decay ** (rank - 1)`` is used and documented as a
    heuristic.
    """
    if not candidates:
        return {}
    factor = decay if 0.0 < decay <= 1.0 else 0.65
    raw = {c.move_uci: factor ** max(0, c.rank - 1) for c in candidates}
    total = sum(raw.values())
    if total <= 0.0:
        return {}
    return {uci: weight / total for uci, weight in raw.items()}


def estimate_replies(
    config: AppConfig,
    db_path: Path,
    board: chess.Board,
    *,
    elo: int | None = None,
    multipv: int | None = None,
) -> OpponentReplyReport:
    """Estimate likely replies for the side to move at ``board``."""
    elo = elo if elo is not None else config.maia.elo
    multipv = multipv or config.maia.multipv

    notes: list[str] = []
    sources: list[str] = []
    replies: dict[str, OpponentReply] = {}

    def reply_for(uci: str, san: str) -> OpponentReply:
        if uci not in replies:
            replies[uci] = OpponentReply(uci=uci, san=san)
        return replies[uci]

    with session(db_path) as conn:
        # -- Maia-3 ------------------------------------------------------------
        maia_candidates: list[MaiaCandidate] = []
        maia_config = config.maia.model_copy(update={"elo": elo, "multipv": multipv})
        try:
            with MaiaEngine(maia_config, conn) as maia:
                prediction = maia.predict(board)
            maia_candidates = prediction.candidates
            for candidate in maia_candidates:
                reply_for(candidate.move_uci, candidate.move_san).maia = candidate
            sources.append("maia3")
        except MaiaUnavailableError as exc:
            notes.append(f"maia3 unavailable: {exc}")

        # -- Personal history (own opponents' reactions) -------------------------
        target_key = position_key(board)
        history = historical_replies(
            conn,
            target_key,
            scan_games=config.opponent.history_scan_games,
            ply_limit=config.opponent.history_ply_limit,
        )
        if history:
            sources.append("personal_history")
        else:
            notes.append(
                "no matching position in scanned own games "
                f"(last {config.opponent.history_scan_games} games, "
                f"ply <= {config.opponent.history_ply_limit})"
            )
        for uci, entry in history.items():
            reply = replies.get(uci)
            if reply is None:
                # Move never seen in maia candidates: resolve SAN from the board.
                try:
                    san = board.san(chess.Move.from_uci(uci))
                except ValueError:
                    san = uci
                reply = reply_for(uci, san)
            reply.history_count = entry["count"]
            reply.history_results = {
                key: entry[key] for key in ("win", "draw", "loss") if entry.get(key)
            }

        # -- Heuristic blend ------------------------------------------------------
        history_total = sum(e["count"] for e in history.values())
        w_maia = config.opponent.weight_maia if "maia3" in sources else 0.0
        w_hist = effective_history_weight(
            config.opponent.weight_history,
            history_total,
            config.opponent.history_prior_strength,
            has_other_source=w_maia > 0.0,
        )
        weights = {
            "maia3": w_maia,
            "personal_history": w_hist,
        }
        active = {name: w for name, w in weights.items() if name in sources and w > 0}
        total_weight = sum(active.values())
        applied_weights = (
            {name: round(w / total_weight, 4) for name, w in active.items()}
            if total_weight > 0
            else {}
        )

        maia_scores = maia_rank_scores(maia_candidates, decay=config.opponent.maia_rank_decay)
        history_denom = history_total or 1

        for reply in replies.values():
            score = 0.0
            if "maia3" in active and reply.maia is not None:
                score += active["maia3"] * maia_scores.get(reply.uci, 0.0)
            if "personal_history" in active and reply.history_count:
                score += active["personal_history"] * (reply.history_count / history_denom)
            if total_weight > 0:
                reply.encounter_probability = round(score / total_weight, 4)

        ordered = sorted(
            replies.values(),
            key=lambda r: (-(r.encounter_probability or 0.0), r.uci),
        )

    if not sources:
        notes.append("no source available — check maia setup and imported games")
    notes.append(
        "encounter_probability is a configurable heuristic blend for prioritization, "
        "not a validated probability model; raw components are kept separate above"
    )

    return OpponentReplyReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        fen=board.fen(),
        side_to_move="white" if board.turn == chess.WHITE else "black",
        elo=elo,
        sources=sources,
        weights=applied_weights,
        replies=ordered,
        notes=notes,
    )
