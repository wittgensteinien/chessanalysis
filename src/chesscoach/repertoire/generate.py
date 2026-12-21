"""Best-first repertoire optimization under a learning budget.

Algorithm (deterministic given cached engine results):

1. Build the history map ONCE (own moves + opponents' replies at each
   position, filtered by time class / ECO / opponent rating band).
2. Best-first expansion of the position graph from the root FEN. The
   frontier is ordered by reach probability; each unique position key
   (4-field FEN, transposition-deduplicated) costs 1 from the budget.
3. White nodes: candidates = Stockfish MultiPV lines within
   ``max_eval_loss_cp`` of the best line UNION historically played moves
   (explicitly analysed when outside MultiPV). Each candidate is scored with
   the transparent formula in :mod:`.scoring`; the best becomes the main
   move, the rest are recorded as alternatives (information only, not
   expanded).
4. Black nodes: replies = blend of Maia-3 rank-decay scores and personal
   history frequencies (same heuristic as ``chesscoach opponent``). The
   highest-probability replies are covered until ``min_opponent_coverage``
   or slot/budget limits; the rest are recorded as uncovered.
5. The main line (main moves + most likely replies) is re-checked at the
   deep tier when ``validate_mainline_deep`` is enabled.

Objective engine evaluation, human move prediction, empirical outcomes and
personal performance stay separate fields — never merged into one metric.
No Elo-gain claims are derived from the scoring.
"""

from __future__ import annotations

import heapq
import itertools
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chess

from ..config import AppConfig, RepertoireConfig
from ..db import session
from ..engine.stockfish import StockfishEngine, tier_params
from ..maia.client import MaiaEngine, MaiaUnavailableError
from ..opponent import maia_rank_scores, position_key
from ..schemas import (
    DeepValidationEntry,
    RepertoireMove,
    RepertoireNode,
    RepertoireReport,
    Score,
)
from .history import HistoryMap, MoveStats, build_history_map
from .scoring import ScoringWeights, complexity_proxy, score_to_cp, score_white_move


@dataclass
class _Candidate:
    uci: str
    san: str
    eval_cp: int | None = None
    eval_mate: int | None = None
    source: str = "stockfish"
    hist: MoveStats | None = None
    score: float = 0.0

    def score_model(self) -> Score:
        return Score(cp=self.eval_cp, mate=self.eval_mate)

    def to_move(self, *, probability: float | None) -> RepertoireMove:
        return RepertoireMove(
            uci=self.uci,
            san=self.san,
            probability=probability,
            eval_cp=self.eval_cp,
            eval_mate=self.eval_mate,
            source=self.source,
            hist_count=self.hist.count if self.hist else 0,
            hist_win_rate=(round(self.hist.win_rate, 4) if self.hist and self.hist.count else None),
        )


class _Generator:
    """Stateful best-first expander (one repertoire generation run)."""

    def __init__(
        self,
        config: AppConfig,
        conn: sqlite3.Connection,
        sf: StockfishEngine,
        maia: MaiaEngine,
        hmap: HistoryMap,
        *,
        budget: int,
        max_depth: int,
        notes: list[str],
        log: Callable[[str], None],
    ) -> None:
        self.config = config
        self.rep: RepertoireConfig = config.repertoire
        self.sf = sf
        self.maia = maia
        self.hmap = hmap
        self.budget = budget
        self.max_depth = max_depth
        self.notes = notes
        self.log = log
        self.weights = ScoringWeights(
            eval=self.rep.weight_eval,
            history=self.rep.weight_history,
            familiarity=self.rep.weight_familiarity,
            complexity=self.rep.weight_complexity,
        )
        self.depth, tier_multipv = tier_params(config.engine, self.rep.expansion_tier)
        self.multipv = max(tier_multipv, 5)
        self.nodes: dict[str, RepertoireNode] = {}
        self.boards: dict[str, chess.Board] = {}
        self.frontier: list[tuple[float, int, str]] = []
        self._seq = itertools.count(1)
        self.maia_available = True

    # -- graph management ------------------------------------------------------

    def add_node(self, board: chess.Board, ply: int, priority: float) -> str | None:
        """Add a position; returns its key, or None when the budget is exhausted.

        Transpositions merge into the existing node (highest priority wins).
        """
        key = position_key(board)
        existing = self.nodes.get(key)
        if existing is not None:
            if priority > existing.priority:
                existing.priority = round(priority, 4)
                if not existing.expanded:
                    heapq.heappush(self.frontier, (-priority, next(self._seq), key))
            return key
        if len(self.nodes) >= self.budget:
            return None
        self.nodes[key] = RepertoireNode(
            position_key=key,
            fen=board.fen(),
            ply=ply,
            side_to_move="white" if board.turn == chess.WHITE else "black",
            priority=round(priority, 4),
        )
        # Keep the move stack: Maia-3 conditions on history.
        self.boards[key] = board.copy(stack=True)
        heapq.heappush(self.frontier, (-priority, next(self._seq), key))
        return key

    def run(self, root_board: chess.Board) -> str:
        root_key = self.add_node(root_board, 0, 1.0)
        assert root_key is not None  # budget >= 1 guaranteed by caller
        while self.frontier and len(self.nodes) < self.budget:
            neg_priority, _, key = heapq.heappop(self.frontier)
            node = self.nodes[key]
            if node.expanded:
                continue
            board = self.boards[key]
            if node.ply >= self.max_depth:
                node.expanded = True  # leaf at the depth limit
                continue
            if board.turn == chess.WHITE:
                self.expand_white(node, board, -neg_priority)
            else:
                self.expand_black(node, board, -neg_priority)
            node.expanded = True
            self.log(
                f"  [{len(self.nodes)}/{self.budget}] ply={node.ply} "
                f"{node.side_to_move} priority={-neg_priority:.3f} expanded"
            )
        return root_key

    # -- White nodes: choose the repertoire move --------------------------------

    def expand_white(self, node: RepertoireNode, board: chess.Board, priority: float) -> None:
        rep = self.rep
        analysis = self.sf.analyse(
            board, depth=self.depth, multipv=self.multipv, tier=rep.expansion_tier
        )
        if not analysis.lines:
            self.notes.append(f"no engine lines at ply {node.ply}; node left as leaf")
            return
        best_cp = score_to_cp(analysis.lines[0].score)
        candidates: dict[str, _Candidate] = {}
        for line in analysis.lines:
            line_cp = score_to_cp(line.score)
            if (
                best_cp is not None
                and line_cp is not None
                and best_cp - line_cp > rep.max_eval_loss_cp
            ):
                continue  # objectively too costly vs the best line
            candidates[line.move_uci] = _Candidate(
                uci=line.move_uci,
                san=line.move_san,
                eval_cp=line.score.cp,
                eval_mate=line.score.mate,
                source="stockfish",
            )

        # Historically played moves outside MultiPV must be analysed
        # explicitly before their evaluation loss can be computed.
        for uci, stats in self.hmap.own_at(node.position_key).items():
            if uci in candidates:
                candidates[uci].hist = stats
                continue
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                continue
            if move not in board.legal_moves:
                continue
            child = board.copy(stack=True)
            child.push(move)
            child_analysis = self.sf.analyse(
                child, depth=self.depth, multipv=1, tier=rep.expansion_tier
            )
            child_best = child_analysis.lines[0] if child_analysis.lines else None
            cand = _Candidate(
                uci=uci,
                san=board.san(move),
                eval_cp=child_best.score.cp if child_best else None,
                eval_mate=child_best.score.mate if child_best else None,
                source="history+stockfish",
                hist=stats,
            )
            cand_cp = score_to_cp(cand.score_model())
            if best_cp is not None and cand_cp is not None:
                loss = best_cp - cand_cp
                if loss > rep.max_eval_loss_cp:
                    self.notes.append(
                        f"ply {node.ply}: historical move {cand.san} excluded "
                        f"(eval loss {loss:.0f}cp > {rep.max_eval_loss_cp}cp)"
                    )
                    continue
            candidates[uci] = cand

        if not candidates:
            self.notes.append(f"no candidates at ply {node.ply}; node left as leaf")
            return

        for cand in candidates.values():
            child = board.copy(stack=True)
            child.push(chess.Move.from_uci(cand.uci))
            complexity = complexity_proxy(self.hmap.reply_count(position_key(child)))
            cand.score = score_white_move(
                eval_cp=cand.eval_cp,
                eval_mate=cand.eval_mate,
                hist_count=cand.hist.count if cand.hist else 0,
                hist_win_rate=(cand.hist.win_rate if cand.hist and cand.hist.count else None),
                complexity=complexity,
                weights=self.weights,
            )

        def rank_key(cand: _Candidate) -> tuple[float, float, str]:
            eval_cp = score_to_cp(cand.score_model())
            return (-cand.score, -(eval_cp if eval_cp is not None else -1e18), cand.uci)

        ordered = sorted(candidates.values(), key=rank_key)
        main = ordered[0]
        node.main_move = main.to_move(probability=1.0)
        node.alternatives = [cand.to_move(probability=None) for cand in ordered[1:4]]

        # Only the main move is expanded; alternatives are information only.
        child = board.copy(stack=True)
        child.push(chess.Move.from_uci(main.uci))
        child_key = self.add_node(child, node.ply + 1, priority)
        if child_key is None:
            node.budget_limited = True
            self.notes.append(
                f"budget reached before expanding main move {main.san} at ply {node.ply}"
            )
            return
        if child_key not in node.children:
            node.children.append(child_key)

    # -- Black nodes: cover likely opponent replies ------------------------------

    def expand_black(self, node: RepertoireNode, board: chess.Board, priority: float) -> None:
        rep = self.rep

        # Maia-3 human move prediction (rank order only, rank-decay heuristic).
        maia_scores: dict[str, float] = {}
        maia_sans: dict[str, str] = {}
        if self.maia_available:
            try:
                prediction = self.maia.predict(board)
                maia_scores = maia_rank_scores(prediction.candidates)
                maia_sans = {c.move_uci: c.move_san for c in prediction.candidates}
            except MaiaUnavailableError as exc:
                self.maia_available = False
                self.notes.append(f"maia3 unavailable, continuing with history only: {exc}")

        # Personal history: opponents' replies at this position.
        opp_here = self.hmap.opp_at(node.position_key)
        hist_total = sum(s.count for s in opp_here.values())

        # Transparent blend (same heuristic as `chesscoach opponent`).
        w_maia = self.config.opponent.weight_maia if maia_scores else 0.0
        w_hist = self.config.opponent.weight_history if hist_total else 0.0
        total_w = w_maia + w_hist
        if total_w <= 0:
            self.notes.append(f"no reply source at ply {node.ply}; node left as leaf")
            return

        probs: dict[str, float] = {}
        sans: dict[str, str] = {}
        sources: dict[str, str] = {}
        for uci in set(maia_scores) | set(opp_here):
            raw = 0.0
            if w_maia and uci in maia_scores:
                raw += w_maia * maia_scores[uci]
            if w_hist and uci in opp_here:
                raw += w_hist * (opp_here[uci].count / hist_total)
            probs[uci] = raw / total_w
            if uci in maia_sans:
                sans[uci] = maia_sans[uci]
            else:
                try:
                    sans[uci] = board.san(chess.Move.from_uci(uci))
                except ValueError:
                    sans[uci] = uci
            parts = []
            if uci in maia_scores:
                parts.append("maia")
            if uci in opp_here:
                parts.append("history")
            sources[uci] = "+".join(parts)

        # Normalize over the full candidate set so probabilities sum to 1.
        total_p = sum(probs.values())
        if total_p <= 0:
            return
        probs = {uci: p / total_p for uci, p in probs.items()}
        ordered = sorted(probs, key=lambda u: (-probs[u], u))
        significant = [u for u in ordered if probs[u] >= rep.min_reply_probability]
        dropped = len(ordered) - len(significant)
        if dropped:
            self.notes.append(
                f"ply {node.ply}: {dropped} replies below "
                f"min_reply_probability={rep.min_reply_probability} ignored"
            )

        # Cover the highest-probability replies until the coverage target or
        # the slot limit is reached.
        selected: list[str] = []
        cumulative = 0.0
        for uci in significant:
            if len(selected) >= rep.max_replies_per_node:
                break
            if selected and cumulative >= rep.min_opponent_coverage:
                break
            selected.append(uci)
            cumulative += probs[uci]

        # Expand covered replies as children (budget permitting); replies that
        # cannot be expanded are recorded as uncovered.
        covered: list[str] = []
        for uci in selected:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                continue
            if move not in board.legal_moves:
                self.notes.append(f"illegal reply {uci} at ply {node.ply} — skipped")
                continue
            child = board.copy(stack=True)
            child.push(move)
            child_key = self.add_node(child, node.ply + 1, priority * probs[uci])
            if child_key is None:
                node.budget_limited = True
                self.notes.append(f"budget reached before reply {sans[uci]} at ply {node.ply}")
                continue
            covered.append(uci)
            if child_key not in node.children:
                node.children.append(child_key)

        def reply_move(uci: str) -> RepertoireMove:
            stats = opp_here.get(uci)
            return RepertoireMove(
                uci=uci,
                san=sans[uci],
                probability=round(probs[uci], 4),
                source=sources[uci],
                hist_count=stats.count if stats else 0,
            )

        node.replies = [reply_move(u) for u in covered]
        node.coverage = round(sum(probs[u] for u in covered), 4)
        covered_set = set(covered)
        node.uncovered_replies = [reply_move(u) for u in significant if u not in covered_set]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _main_line(
    nodes: dict[str, RepertoireNode], root_board: chess.Board, root_key: str
) -> tuple[list[str], list[tuple[str, chess.Board, RepertoireNode]]]:
    """Follow main moves (White) and most likely replies (Black) from root.

    Returns (SAN list, [(key, board_before, node)] for White-to-move nodes).
    """
    san_line: list[str] = []
    white_nodes: list[tuple[str, chess.Board, RepertoireNode]] = []
    key: str | None = root_key
    board = root_board.copy(stack=True)
    visited: set[str] = set()
    while key is not None and key not in visited:
        visited.add(key)
        node = nodes.get(key)
        if node is None:
            break
        if board.turn == chess.WHITE:
            if node.main_move is None:
                break
            white_nodes.append((key, board.copy(stack=True), node))
            san_line.append(node.main_move.san)
            move = chess.Move.from_uci(node.main_move.uci)
            if move not in board.legal_moves:
                break
            board.push(move)
        else:
            if not node.replies:
                break
            best_reply = max(node.replies, key=lambda r: (r.probability or 0.0, r.uci))
            san_line.append(best_reply.san)
            move = chess.Move.from_uci(best_reply.uci)
            if move not in board.legal_moves:
                break
            board.push(move)
        child_key = position_key(board)
        key = child_key if child_key in nodes else None
    return san_line, white_nodes


def generate_repertoire(
    config: AppConfig,
    db_path: Path,
    *,
    name: str,
    root_fen: str | None = None,
    budget: int | None = None,
    max_depth: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> RepertoireReport:
    """Generate and store an optimized repertoire tree. Returns the report."""
    rep = config.repertoire
    root_fen = root_fen or rep.root_fen
    if not root_fen:
        raise ValueError(
            "root FEN required: pass --root-fen or set repertoire.root_fen in config.local.toml"
        )
    try:
        root_board = chess.Board(root_fen)
    except ValueError as exc:
        raise ValueError(f"invalid root FEN: {exc}") from None
    budget = budget if budget is not None else rep.learning_budget_positions
    max_depth = max_depth if max_depth is not None else rep.max_opening_depth_plies
    if budget < 1 or max_depth < 1:
        raise ValueError("budget and max depth must be >= 1")
    time_class = rep.history_time_class or rep.target_time_control
    notes: list[str] = []

    def log(message: str) -> None:
        if progress is not None:
            progress(message)

    with session(db_path) as conn:
        log(
            f"history scan: time_class={time_class} eco={rep.history_eco or '*'} "
            f"opponent_rating={rep.history_min_opponent_rating}-"
            f"{rep.history_max_opponent_rating} games<={rep.history_scan_games}"
        )
        hmap = build_history_map(
            conn,
            time_class=time_class,
            eco=rep.history_eco or None,
            min_opponent_rating=rep.history_min_opponent_rating,
            max_opponent_rating=rep.history_max_opponent_rating,
            scan_games=rep.history_scan_games,
            ply_limit=rep.history_ply_limit,
        )
        notes.extend(hmap.notes)
        log(
            f"history: {hmap.games_used} games used, "
            f"{len(hmap.own)} own / {len(hmap.opp)} opponent positions"
        )

        maia_cfg = config.maia.model_copy(
            update={"multipv": max(config.maia.multipv, rep.max_replies_per_node + 2)}
        )
        engine_id = ""
        with StockfishEngine(config.engine, conn) as sf, MaiaEngine(maia_cfg, conn) as maia:
            engine_id = sf.engine_id
            generator = _Generator(
                config,
                conn,
                sf,
                maia,
                hmap,
                budget=budget,
                max_depth=max_depth,
                notes=notes,
                log=log,
            )
            root_key = generator.run(root_board)
            nodes = generator.nodes

            # Main line + deep validation of mainline White decisions.
            main_line_san, white_nodes = _main_line(nodes, root_board, root_key)
            deep_entries: list[DeepValidationEntry] = []
            if rep.validate_mainline_deep and white_nodes:
                deep_depth, deep_multipv = tier_params(config.engine, rep.validation_tier)
                log(f"deep validation of {len(white_nodes)} mainline White positions")
                for key, board, node in white_nodes:
                    assert node.main_move is not None
                    main_uci = node.main_move.uci
                    deep = sf.analyse(
                        board, depth=deep_depth, multipv=deep_multipv, tier=rep.validation_tier
                    )
                    if not deep.lines:
                        continue
                    deep_best = deep.lines[0]
                    main_line = next((ln for ln in deep.lines if ln.move_uci == main_uci), None)
                    if main_line is not None:
                        main_score = main_line.score
                    else:
                        # Main move outside deep MultiPV: analyse it explicitly.
                        child = board.copy(stack=True)
                        child.push(chess.Move.from_uci(main_uci))
                        child_analysis = sf.analyse(
                            child, depth=deep_depth, multipv=1, tier=rep.validation_tier
                        )
                        main_score = (
                            child_analysis.lines[0].score
                            if child_analysis.lines
                            else Score(cp=None, mate=None)
                        )
                    best_cp = score_to_cp(deep_best.score)
                    main_cp = score_to_cp(main_score)
                    loss = (
                        round(best_cp - main_cp, 1)
                        if best_cp is not None and main_cp is not None
                        else None
                    )
                    ok = loss is not None and loss <= rep.max_eval_loss_cp
                    deep_entries.append(
                        DeepValidationEntry(
                            position_key=key,
                            fen=board.fen(),
                            main_move_san=node.main_move.san,
                            deep_best_san=deep_best.move_san,
                            eval_cp=main_score.cp,
                            eval_mate=main_score.mate,
                            loss_cp=loss,
                            ok=ok,
                        )
                    )
                    log(
                        f"  deep {'OK' if ok else 'FAIL'} {node.main_move.san}: "
                        f"loss={loss}cp best={deep_best.move_san}"
                    )

        coverages = [
            n.coverage
            for n in nodes.values()
            if n.side_to_move == "black"
            and n.expanded
            and n.coverage is not None
            and not n.budget_limited
        ]
        report = RepertoireReport(
            generated_at=datetime.now(tz=UTC).isoformat(),
            name=name,
            root_fen=root_board.fen(),
            budget_positions=budget,
            max_depth_plies=max_depth,
            nodes=sorted(nodes.values(), key=lambda n: (n.ply, n.position_key)),
            total_positions=len(nodes),
            main_line_san=main_line_san,
            min_coverage=(min(coverages) if coverages else None),
            avg_coverage=(round(sum(coverages) / len(coverages), 4) if coverages else None),
            engine=engine_id,
            maia_elo=config.maia.elo,
            expansion_tier=rep.expansion_tier,
            deep_validation=deep_entries,
            notes=notes,
        )
        conn.execute(
            "INSERT INTO repertoires "
            "(name, root_fen, budget_positions, max_depth_plies, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                name,
                report.root_fen,
                budget,
                max_depth,
                report.model_dump_json(),
                report.generated_at,
            ),
        )
        return report
