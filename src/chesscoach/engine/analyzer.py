"""Game analysis pipeline.

Progressive strategy:
- **screening** (shallow, MultiPV 1) runs on every analysed position;
- **standard** re-checks positions where screening detected a loss;
- **deep** is reserved for critical positions (mistake-or-worse after
  standard) — and for final repertoire validation.

Correctness rules:
- The played move is **always explicitly evaluated**: the position after the
  move is analysed (MultiPV 1, same depth), so a played move outside the
  MultiPV candidates never inherits the best line's evaluation.
- Evaluation loss is computed from the **mover's perspective**; all stored
  scores are White POV with mate kept separate from centipawns.
- Opening positions are analysed first (plies are walked in order, up to the
  configurable ply limit).
- Analysis is **incremental**: per-position results are cached and games
  already analysed to the requested depth/tier are skipped.
"""

from __future__ import annotations

import io
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import chess
import chess.pgn

from ..config import AppConfig, EngineConfig
from ..db import session
from ..schemas import AnalyzeReport, BenchmarkReport, GameAnalysisSummary, TierResult
from .stockfish import StockfishEngine, best_line, tier_params

TierMode = Literal["auto", "screening", "standard", "deep"]
CLASSIFICATIONS = (
    "ok",
    "inaccuracy",
    "mistake",
    "blunder",
    "mate_missed",
    "mate_allowed",
)
MISTAKE_OR_WORSE = ("mistake", "blunder", "mate_missed", "mate_allowed")
TIER_RANK = {"screening": 1, "standard": 2, "deep": 3}


@dataclass
class Assessment:
    ply: int
    fen_before: str
    move_san: str
    move_uci: str
    mover_color: str
    is_player: bool
    eval_before_cp: int | None
    eval_before_mate: int | None
    eval_after_cp: int | None
    eval_after_mate: int | None
    loss_cp: int | None
    classification: str
    best_move_san: str | None
    best_move_uci: str | None
    tier: str


def _mate_in_favor_of(mate: int | None, color: str) -> bool:
    """True when the mate score favors the given side."""
    if mate is None:
        return False
    return (mate > 0) if color == "white" else (mate < 0)


def _mate_against(mate: int | None, color: str) -> bool:
    if mate is None:
        return False
    return (mate < 0) if color == "white" else (mate > 0)


def classify(
    eval_before_cp: int | None,
    eval_before_mate: int | None,
    eval_after_cp: int | None,
    eval_after_mate: int | None,
    mover_color: str,
    config: EngineConfig,
) -> tuple[int | None, str]:
    """Return (loss_cp, classification) for a played move.

    Mate scores are handled separately from centipawns: a missed forced mate
    and an allowed mate are classified explicitly instead of being squeezed
    into a centipawn loss.
    """
    # Mate-based classifications first.
    if _mate_in_favor_of(eval_before_mate, mover_color) and not _mate_in_favor_of(
        eval_after_mate, mover_color
    ):
        return None, "mate_missed"
    if _mate_against(eval_after_mate, mover_color) and not _mate_against(
        eval_before_mate, mover_color
    ):
        return None, "mate_allowed"

    if eval_before_cp is None or eval_after_cp is None:
        # Mate scores on both sides that didn't trigger the rules above:
        # no meaningful centipawn loss to compute.
        return None, "ok"

    raw = (
        eval_before_cp - eval_after_cp if mover_color == "white" else eval_after_cp - eval_before_cp
    )
    loss = max(0, raw)
    if loss >= config.blunder_cp:
        return loss, "blunder"
    if loss >= config.mistake_cp:
        return loss, "mistake"
    if loss >= config.inaccuracy_cp:
        return loss, "inaccuracy"
    return loss, "ok"


def assess_move(
    engine: StockfishEngine,
    board_before: chess.Board,
    move: chess.Move,
    *,
    ply: int,
    mover_color: str,
    is_player: bool,
    tier: str,
    config: EngineConfig,
) -> Assessment:
    """Assess one played move at a given tier (see module docstring)."""
    depth, multipv = tier_params(config, tier)
    before = engine.analyse(board_before, depth=depth, multipv=multipv, tier=tier)
    best = best_line(before)
    eval_before = best.score if best is not None else None

    board_after = board_before.copy()
    board_after.push(move)
    # Explicit analysis of the played move: the resulting position is
    # evaluated directly (MultiPV 1, same depth).
    after = engine.analyse(board_after, depth=depth, multipv=1, tier=tier)
    after_best = best_line(after)
    eval_after = after_best.score if after_best is not None else None

    before_cp = eval_before.cp if eval_before else None
    before_mate = eval_before.mate if eval_before else None
    after_cp = eval_after.cp if eval_after else None
    after_mate = eval_after.mate if eval_after else None
    loss_cp, classification = classify(
        before_cp, before_mate, after_cp, after_mate, mover_color, config
    )

    return Assessment(
        ply=ply,
        fen_before=board_before.fen(),
        move_san=board_before.san(move),
        move_uci=move.uci(),
        mover_color=mover_color,
        is_player=is_player,
        eval_before_cp=before_cp,
        eval_before_mate=before_mate,
        eval_after_cp=after_cp,
        eval_after_mate=after_mate,
        loss_cp=loss_cp,
        classification=classification,
        best_move_san=best.move_san if best else None,
        best_move_uci=best.move_uci if best else None,
        tier=tier,
    )


def assess_with_escalation(
    engine: StockfishEngine,
    board_before: chess.Board,
    move: chess.Move,
    *,
    ply: int,
    mover_color: str,
    is_player: bool,
    tier_mode: TierMode,
    config: EngineConfig,
) -> Assessment:
    """Screening first; escalate to standard/deep on detected losses."""
    if tier_mode != "auto":
        return assess_move(
            engine,
            board_before,
            move,
            ply=ply,
            mover_color=mover_color,
            is_player=is_player,
            tier=tier_mode,
            config=config,
        )

    assessment = assess_move(
        engine,
        board_before,
        move,
        ply=ply,
        mover_color=mover_color,
        is_player=is_player,
        tier="screening",
        config=config,
    )
    if assessment.classification == "ok":
        return assessment
    assessment = assess_move(
        engine,
        board_before,
        move,
        ply=ply,
        mover_color=mover_color,
        is_player=is_player,
        tier="standard",
        config=config,
    )
    if assessment.classification not in MISTAKE_OR_WORSE:
        return assessment
    return assess_move(
        engine,
        board_before,
        move,
        ply=ply,
        mover_color=mover_color,
        is_player=is_player,
        tier="deep",
        config=config,
    )


def _store_assessment(conn: sqlite3.Connection, game_id: int, a: Assessment) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO move_assessments "
        "(game_id, ply, fen_before, move_san, move_uci, mover_color, is_player, "
        " eval_before_cp, eval_before_mate, eval_after_cp, eval_after_mate, "
        " loss_cp, classification, best_move_san, best_move_uci, tier, analysed_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            game_id,
            a.ply,
            a.fen_before,
            a.move_san,
            a.move_uci,
            a.mover_color,
            int(a.is_player),
            a.eval_before_cp,
            a.eval_before_mate,
            a.eval_after_cp,
            a.eval_after_mate,
            a.loss_cp,
            a.classification,
            a.best_move_san,
            a.best_move_uci,
            a.tier,
            datetime.now(tz=UTC).isoformat(),
        ),
    )


def _already_analysed(
    conn: sqlite3.Connection, game_id: int, ply_limit: int, tier_mode: TierMode
) -> bool:
    row = conn.execute(
        "SELECT max_ply, tier FROM game_analysis WHERE game_id = ?", (game_id,)
    ).fetchone()
    if row is None:
        return False
    required_rank = 3 if tier_mode == "auto" else TIER_RANK[tier_mode]
    stored_rank = TIER_RANK.get(str(row["tier"]), 0)
    return int(row["max_ply"]) >= ply_limit and stored_rank >= required_rank


def analyze_game(
    conn: sqlite3.Connection,
    engine: StockfishEngine,
    game_row: sqlite3.Row,
    *,
    ply_limit: int,
    tier_mode: TierMode,
    config: EngineConfig,
) -> GameAnalysisSummary:
    """Analyse one game's mainline up to ``ply_limit`` (opening first)."""
    game = chess.pgn.read_game(io.StringIO(game_row["pgn"]))
    if game is None:
        raise ValueError(f"game {game_row['id']}: unparseable PGN")
    player_color = game_row["player_color"]
    board = game.board()
    worst = "ok"
    max_loss: int | None = None
    assessed = 0
    plies_done = 0
    highest_tier = "screening"

    for move in game.mainline_moves():
        plies_done += 1
        if plies_done > ply_limit:
            plies_done -= 1
            break
        mover_color = "white" if board.turn == chess.WHITE else "black"
        is_player = mover_color == player_color
        if is_player:
            assessment = assess_with_escalation(
                engine,
                board,
                move,
                ply=plies_done,
                mover_color=mover_color,
                is_player=True,
                tier_mode=tier_mode,
                config=config,
            )
            _store_assessment(conn, int(game_row["id"]), assessment)
            assessed += 1
            if TIER_RANK[assessment.tier] > TIER_RANK[highest_tier]:
                highest_tier = assessment.tier
            if CLASSIFICATIONS.index(assessment.classification) > CLASSIFICATIONS.index(worst):
                worst = assessment.classification
            if assessment.loss_cp is not None and (
                max_loss is None or assessment.loss_cp > max_loss
            ):
                max_loss = assessment.loss_cp
        board.push(move)

    conn.execute(
        "INSERT INTO game_analysis (game_id, max_ply, tier, analysed_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT (game_id) DO UPDATE SET max_ply = excluded.max_ply, "
        "tier = excluded.tier, analysed_at = excluded.analysed_at",
        (
            int(game_row["id"]),
            plies_done,
            highest_tier if tier_mode == "auto" else tier_mode,
            datetime.now(tz=UTC).isoformat(),
        ),
    )
    return GameAnalysisSummary(
        game_id=int(game_row["id"]),
        plies_analysed=plies_done,
        player_moves_assessed=assessed,
        worst_classification=worst,
        max_loss_cp=max_loss,
    )


def analyze_games(
    config: AppConfig,
    db_path: Path,
    *,
    limit: int | None = None,
    ply_limit: int | None = None,
    tier_mode: TierMode = "auto",
    force: bool = False,
) -> AnalyzeReport:
    """Analyse imported games (most recent first), incrementally."""
    ply_limit = ply_limit or config.engine.max_analysis_ply
    started = time.monotonic()
    with session(db_path) as conn:
        query = "SELECT * FROM games WHERE player_color IS NOT NULL ORDER BY played_at DESC"
        params: tuple[object, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        rows = list(conn.execute(query, params).fetchall())

        engine = StockfishEngine(config.engine, conn)
        summaries: list[GameAnalysisSummary] = []
        skipped = 0
        try:
            engine_id = engine.engine_id
            for row in rows:
                if not force and _already_analysed(conn, int(row["id"]), ply_limit, tier_mode):
                    skipped += 1
                    continue
                summaries.append(
                    analyze_game(
                        conn,
                        engine,
                        row,
                        ply_limit=ply_limit,
                        tier_mode=tier_mode,
                        config=config.engine,
                    )
                )
        finally:
            engine.close()

        duration = time.monotonic() - started
        positions = engine.cache_misses
        return AnalyzeReport(
            generated_at=datetime.now(tz=UTC).isoformat(),
            engine=engine_id,
            tier_mode=tier_mode,
            ply_limit=ply_limit,
            games_considered=len(rows),
            games_analysed=len(summaries),
            games_skipped_incremental=skipped,
            positions_analysed=positions,
            cache_hits=engine.cache_hits,
            duration_seconds=round(duration, 2),
            positions_per_second=round(positions / duration, 2)
            if duration > 0 and positions
            else None,
            games=summaries,
        )


# Positions used by `engine benchmark`: synthetic, public, no personal data.
BENCHMARK_FENS = (
    chess.STARTING_FEN,
    # Scotch Game main line (public opening theory).
    "r1bq1rk1/p1p2ppp/5n2/3p2B1/1b6/2NB4/PPP2PPP/R2Q1RK1 b - - 3 10",
    # Middlegame with tactical tension.
    "r2q1rk1/ppp2ppp/2n1bn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
    # Simplified endgame.
    "8/2p5/3p4/1P1P2p1/5P2/2P1K3/8/8 w - - 0 1",
)


def run_benchmark(
    config: AppConfig,
    db_path: Path,
    *,
    positions_per_tier: int = 3,
) -> BenchmarkReport:
    """Time each analysis tier on the target machine (cache disabled)."""
    results: list[TierResult] = []
    with session(db_path) as conn:
        engine = StockfishEngine(config.engine, conn)
        try:
            engine_id = engine.engine_id
            for tier in ("screening", "standard", "deep"):
                depth, multipv = tier_params(config.engine, tier)
                fens = BENCHMARK_FENS[:positions_per_tier]
                started = time.monotonic()
                for fen in fens:
                    engine.analyse(
                        chess.Board(fen),
                        depth=depth,
                        multipv=multipv,
                        tier=tier,
                        use_cache=False,
                    )
                elapsed = time.monotonic() - started
                count = len(fens)
                results.append(
                    TierResult(
                        tier=tier,
                        depth=depth,
                        multipv=multipv,
                        positions=count,
                        total_seconds=round(elapsed, 2),
                        ms_per_position=round(elapsed / count * 1000, 1) if count else 0.0,
                    )
                )
        finally:
            engine.close()
    return BenchmarkReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        engine=engine_id,
        threads=config.engine.threads,
        hash_mb=config.engine.hash_mb,
        tiers=results,
    )
