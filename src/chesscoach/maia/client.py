"""Maia-3 human move prediction client.

Runs the official `maia3-uci` engine (CSSLab/maia3, AGPL-3.0) as an external
subprocess from a dedicated venv — torch never enters the core project.
Weights come from HuggingFace (UofTCSSLab/Maia3-*) into the git-ignored
cache dir on first use.

Critical semantics — read before using the output:
- Maia predicts **human moves**, it is NOT an objective evaluation engine.
- Candidates are ordered by **policy probability** (descending). Absolute
  policy probabilities are NOT exposed by the UCI interface in this release
  (verified against maia3/uci.py, 2026-12); only the ranking is available.
- `wdl` = value-head prediction of the **human game outcome** (win/draw/loss
  permille) for the candidate line — not a search evaluation.
- `maia_score` = win−loss derived from that WDL (GUI-compat score). It is
  NOT centipawns and must never be mixed with Stockfish evaluations.
- History matters: launch with `--use-uci-history` and pass boards that
  carry their move stack, so the model sees real prior positions.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.engine

from ..config import MaiaConfig
from ..schemas import MaiaCandidate, MaiaPrediction, Wdl


class MaiaUnavailableError(RuntimeError):
    """Raised when the Maia-3 engine cannot be started or used."""


def _model_alias(model: str) -> str:
    return model if model.startswith("maia3-") else f"maia3-{model}"


def _history_digest(board: chess.Board) -> str:
    moves = " ".join(move.uci() for move in board.move_stack)
    return hashlib.sha1(moves.encode()).hexdigest()[:12]


class MaiaEngine:
    """Lazy Maia-3 UCI subprocess with SQLite-backed prediction cache."""

    def __init__(self, config: MaiaConfig, conn: sqlite3.Connection | None = None) -> None:
        self._config = config
        self._conn = conn
        self._engine: chess.engine.SimpleEngine | None = None
        self.cache_hits = 0
        self.cache_misses = 0

    # -- lifecycle -----------------------------------------------------------

    def _command(self) -> tuple[list[str], dict[str, str]]:
        cfg = self._config
        uci_path = Path(cfg.uci_path)
        if not uci_path.exists():
            raise MaiaUnavailableError(
                f"maia3-uci not found at {cfg.uci_path} — install Maia-3 in a dedicated "
                "venv or fix maia.uci_path"
            )
        cache_dir = Path(cfg.cache_dir).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(uci_path.resolve()),
            "--model",
            _model_alias(cfg.model),
            "--device",
            cfg.device,
            "--elo",
            str(cfg.elo),
            "--cache-dir",
            str(cache_dir),
        ]
        if cfg.use_history:
            cmd.append("--use-uci-history")
        if cfg.checkpoint_path:
            cmd += ["--checkpoint-path", str(Path(cfg.checkpoint_path).resolve())]
        if cfg.device == "cpu":
            cmd.append("--no-use-amp")
        env = {**os.environ, "HF_HOME": str(cache_dir)}
        return cmd, env

    def _ensure_started(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            cmd, env = self._command()
            try:
                # First start loads the checkpoint: allow a generous timeout.
                self._engine = chess.engine.SimpleEngine.popen_uci(cmd, timeout=180.0, env=env)
            except (OSError, chess.engine.EngineError) as exc:
                raise MaiaUnavailableError(f"cannot start Maia-3: {exc}") from exc
            cfg = self._config
            oppo_elo = cfg.opponent_elo if cfg.opponent_elo is not None else cfg.elo
            try:
                # MultiPV is managed by python-chess via analyse(multipv=...).
                self._engine.configure(
                    {
                        "SelfElo": cfg.elo,
                        "OppoElo": oppo_elo,
                        "Temperature": str(cfg.temperature),
                    }
                )
            except chess.engine.EngineError as exc:
                self.close()
                raise MaiaUnavailableError(f"cannot configure Maia-3: {exc}") from exc
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            import contextlib

            with contextlib.suppress(chess.engine.EngineError, OSError):
                self._engine.quit()
            self._engine = None

    def __enter__(self) -> MaiaEngine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- prediction ------------------------------------------------------------

    def _cache_key(self, board: chess.Board) -> str:
        cfg = self._config
        oppo_elo = cfg.opponent_elo if cfg.opponent_elo is not None else cfg.elo
        key = (
            f"{board.fen()}|{_model_alias(cfg.model)}|e{cfg.elo}|o{oppo_elo}"
            f"|m{cfg.multipv}|h{_history_digest(board)}"
        )
        return key

    def predict(self, board: chess.Board, *, use_cache: bool = True) -> MaiaPrediction:
        """Predict likely human moves for the side to move.

        ``board`` should carry its move stack (history) when available —
        Maia-3 conditions on prior positions.
        """
        cfg = self._config
        key = self._cache_key(board)
        if use_cache and self._conn is not None:
            row = self._conn.execute(
                "SELECT payload FROM maia_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is not None:
                self.cache_hits += 1
                payload = json.loads(row["payload"])
                return MaiaPrediction.model_validate({**payload, "cache_hit": True})

        self.cache_misses += 1
        engine = self._ensure_started()
        try:
            infos = engine.analyse(board, chess.engine.Limit(nodes=1), multipv=cfg.multipv)
        except chess.engine.EngineError as exc:
            raise MaiaUnavailableError(f"Maia-3 analysis failed: {exc}") from exc
        if isinstance(infos, dict):
            infos = [infos]

        candidates: list[MaiaCandidate] = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            move = pv[0]
            # Keep the raw engine perspective: side to move (UCI convention).
            wdl: Wdl | None = None
            raw_wdl = info.get("wdl")
            if raw_wdl is not None:
                relative = raw_wdl.relative
                wdl = Wdl(
                    win=int(relative.wins),
                    draw=int(relative.draws),
                    loss=int(relative.losses),
                    perspective="side_to_move",
                )
            score = info.get("score")
            maia_score: int | None = None
            if score is not None:
                # Relative (side-to-move) score: win−loss permille difference,
                # NOT centipawns. Never mix with Stockfish evaluations.
                maia_score = score.relative.score()
            candidates.append(
                MaiaCandidate(
                    rank=int(info.get("multipv", len(candidates) + 1)),
                    move_uci=move.uci(),
                    move_san=board.san(move),
                    wdl=wdl,
                    maia_score=maia_score,
                )
            )
        candidates.sort(key=lambda c: c.rank)

        oppo_elo = cfg.opponent_elo if cfg.opponent_elo is not None else cfg.elo
        best = candidates[0] if candidates else None
        prediction = MaiaPrediction(
            fen=board.fen(),
            elo=cfg.elo,
            opponent_elo=oppo_elo,
            model=_model_alias(cfg.model),
            device=cfg.device,
            engine="Maia3",
            candidates=candidates,
            best_move_uci=best.move_uci if best else None,
            best_move_san=best.move_san if best else None,
            history_plies=len(board.move_stack),
            analysed_at=datetime.now(tz=UTC).isoformat(),
            cache_hit=False,
        )

        if use_cache and self._conn is not None:
            self._conn.execute(
                "INSERT OR REPLACE INTO maia_cache (cache_key, payload, created_at) "
                "VALUES (?, ?, ?)",
                (key, prediction.model_dump_json(), prediction.analysed_at),
            )
        return prediction
