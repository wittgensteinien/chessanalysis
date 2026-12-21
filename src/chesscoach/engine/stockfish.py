"""Stockfish UCI integration via python-chess.

Design rules (chess-specific correctness):
- **python-chess is authoritative** for boards, moves, SAN/UCI and FEN.
- **Evaluations are normalized to White's perspective** (positive = White is
  better). Mate scores are kept separate from centipawn scores — never
  converted into each other.
- **Caching**: results are keyed by FEN + engine version + analysis
  parameters. When a position is repetition-sensitive (a threefold repetition
  can be claimed or has occurred), a digest of the move history is added to
  the key, because the same FEN with different history is NOT semantically
  equivalent.
- The engine is treated as an **objective evaluation** source only. Human
  move prediction (Maia) and empirical outcomes live in separate modules and
  are never merged with engine scores.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

import chess
import chess.engine

from ..config import EngineConfig
from ..schemas import PositionAnalysis, PvLine, Score

TIER_NAMES = ("screening", "standard", "deep")


class EngineUnavailableError(RuntimeError):
    """Raised when the Stockfish binary cannot be started."""


def tier_params(config: EngineConfig, tier: str) -> tuple[int, int]:
    """(depth, multipv) for a tier name."""
    if tier == "screening":
        return config.screening_depth, config.screening_multipv
    if tier == "standard":
        return config.standard_depth, config.standard_multipv
    if tier == "deep":
        return config.deep_depth, config.deep_multipv
    raise ValueError(f"unknown tier: {tier!r} (expected one of {TIER_NAMES})")


def repetition_sensitive(board: chess.Board) -> bool:
    """True when move history can change the evaluation of this FEN."""
    return board.can_claim_threefold_repetition() or board.is_repetition(2)


def history_digest(board: chess.Board) -> str:
    """Short digest of the move history (for repetition-sensitive positions)."""
    moves = " ".join(move.uci() for move in board.move_stack)
    return hashlib.sha1(moves.encode()).hexdigest()[:12]


def cache_key(board: chess.Board, engine_id: str, depth: int, multipv: int) -> str:
    key = f"{board.fen()}|{engine_id}|d{depth}|m{multipv}"
    if repetition_sensitive(board):
        key += f"|h{history_digest(board)}"
    return key


def _normalize_score(pov_score: chess.engine.PovScore) -> Score:
    """Normalize a python-chess score to White's perspective, mate separate."""
    white = pov_score.white()
    mate = white.mate()
    if mate is not None:
        return Score(cp=None, mate=mate)
    return Score(cp=white.score(), mate=None)


class StockfishEngine:
    """Lazy, reusable UCI engine wrapper with SQLite-backed caching."""

    def __init__(self, config: EngineConfig, conn: sqlite3.Connection | None = None) -> None:
        self._config = config
        self._conn = conn
        self._engine: chess.engine.SimpleEngine | None = None
        self._engine_id: str | None = None
        self.cache_hits = 0
        self.cache_misses = 0

    # -- lifecycle -----------------------------------------------------------

    def _ensure_started(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            try:
                self._engine = chess.engine.SimpleEngine.popen_uci(
                    self._config.stockfish_path, timeout=30.0
                )
            except (OSError, chess.engine.EngineError) as exc:
                raise EngineUnavailableError(
                    f"cannot start Stockfish at {self._config.stockfish_path}: {exc}"
                ) from exc
            self._engine.configure({"Threads": self._config.threads, "Hash": self._config.hash_mb})
            name = (self._engine.id or {}).get("name", "stockfish")
            self._engine_id = str(name)
        return self._engine

    @property
    def engine_id(self) -> str:
        self._ensure_started()
        assert self._engine_id is not None
        return self._engine_id

    def close(self) -> None:
        if self._engine is not None:
            with contextlib.suppress(chess.engine.EngineError, OSError):
                self._engine.quit()
            self._engine = None

    def __enter__(self) -> StockfishEngine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- analysis ------------------------------------------------------------

    def analyse(
        self,
        board: chess.Board,
        *,
        depth: int,
        multipv: int,
        tier: str,
        use_cache: bool = True,
    ) -> PositionAnalysis:
        """Analyse a position; cached by FEN + engine + parameters."""
        engine = self._ensure_started()
        assert self._engine_id is not None
        key = cache_key(board, self._engine_id, depth, multipv)

        if use_cache and self._conn is not None:
            row = self._conn.execute(
                "SELECT payload FROM position_analysis WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is not None:
                self.cache_hits += 1
                payload = json.loads(row["payload"])
                return PositionAnalysis.model_validate({**payload, "cache_hit": True})

        self.cache_misses += 1
        infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
        if isinstance(infos, dict):  # multipv=1 returns a single info dict
            infos = [infos]

        lines: list[PvLine] = []
        for rank, info in enumerate(infos, start=1):
            pv: list[chess.Move] = info.get("pv", [])
            if not pv:
                continue
            # SAN list built move-by-move (chess 2.0 variation_san returns a str).
            pv_san: list[str] = []
            cursor = board.copy()
            for pv_move in pv[:5]:
                pv_san.append(cursor.san(pv_move))
                cursor.push(pv_move)
            lines.append(
                PvLine(
                    rank=rank,
                    move_uci=pv[0].uci(),
                    move_san=board.san(pv[0]),
                    score=_normalize_score(info["score"]),
                    pv_san=pv_san,
                )
            )

        analysis = PositionAnalysis(
            fen=board.fen(),
            tier=tier,
            depth=depth,
            multipv=multipv,
            engine=self._engine_id,
            side_to_move="white" if board.turn == chess.WHITE else "black",
            lines=lines,
            analysed_at=datetime.now(tz=UTC).isoformat(),
            cache_hit=False,
        )

        if use_cache and self._conn is not None:
            self._conn.execute(
                "INSERT OR REPLACE INTO position_analysis "
                "(cache_key, fen, engine, depth, multipv, tier, payload, analysed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    analysis.fen,
                    analysis.engine,
                    depth,
                    multipv,
                    tier,
                    analysis.model_dump_json(),
                    analysis.analysed_at,
                ),
            )
        return analysis

    def analyse_tier(
        self, board: chess.Board, tier: str, *, use_cache: bool = True
    ) -> PositionAnalysis:
        depth, multipv = tier_params(self._config, tier)
        return self.analyse(board, depth=depth, multipv=multipv, tier=tier, use_cache=use_cache)


def best_line(analysis: PositionAnalysis) -> PvLine | None:
    return analysis.lines[0] if analysis.lines else None


def score_of(line: PvLine | None) -> Score:
    return line.score if line is not None else Score(cp=0, mate=None)


def info_dict(analysis: PositionAnalysis) -> dict[str, Any]:
    """Compact dict view for logs/debugging (no personal data)."""
    return {
        "fen": analysis.fen,
        "tier": analysis.tier,
        "depth": analysis.depth,
        "engine": analysis.engine,
        "best": analysis.lines[0].move_san if analysis.lines else None,
        "cache_hit": analysis.cache_hit,
    }
