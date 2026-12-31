"""Best-first repertoire optimization under a learning budget.

Algorithm (deterministic given cached engine results):

1. Build the history map ONCE (own moves + opponents' replies at each
   position, filtered by time class / ECO / opponent rating band).
2. Two-phase expansion of the position graph from the root FEN:
   - **Phase 1 (main line)**: follow the main line explicitly (player main
     moves + most likely opponent replies) up to ``max_depth``. This
     guarantees the repertoire backbone is complete — reach probability
     decays with depth (multiplied by reply probabilities), so a pure
     best-first order would stop the main line early in favor of shallow
     side branches.
   - **Phase 2 (best-first)**: expand all remaining frontier nodes ordered
     by TRUE reach probability, until the trainable budget is exhausted.
     This allocates the remaining budget across the entire tree,
     prioritizing frequently encountered positions.
   Only unique TRAINABLE positions (player to move) count against the
   budget — opponent nodes are free: the player does not choose the
   opponent's move.
3. Player nodes (side to move = repertoire owner, derived from the root FEN):
   candidates = Stockfish MultiPV lines within ``max_eval_loss_cp`` of the
   best line UNION historically played moves (explicitly analysed when
   outside MultiPV). Each candidate is scored with the transparent formula
   in :mod:`.scoring` (evaluations flipped to the player's perspective for
   a Black repertoire); the best becomes the main move, the rest are
   recorded as alternatives (information only, not expanded).
4. Opponent nodes: replies = blend of Maia-3 rank-decay heuristic scores
   and personal history frequencies (same heuristic as
   ``chesscoach opponent``). The highest-probability replies are covered
   until ``min_opponent_coverage`` or slot/budget limits; the rest are
   recorded as uncovered. A reply is only "covered" when its child player
   position was actually expanded (has a recommended main move) — covered
   replies without a subsequent player move are pruned post-hoc and
   reported as incomplete branches.
5. The main line (main moves + most likely replies) is re-checked at the
   deep tier when ``validate_mainline_deep`` is enabled.

Objective engine evaluation, human move prediction, empirical outcomes and
personal performance stay separate fields — never merged into one metric.
No Elo-gain claims are derived from the scoring.

Maia semantics: absolute policy probabilities are NOT exposed by the maia3
UCI interface; only the candidate ORDER reflects policy probability. The
rank-decay scores derived from that order are a HEURISTIC — they are
labelled ``maia-rank-heuristic`` in move sources, never bare ``maia``.
"""

from __future__ import annotations

import heapq
import itertools
import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chess

from ..config import AppConfig, RepertoireConfig
from ..db import session
from ..engine.stockfish import StockfishEngine, tier_params
from ..maia.client import MaiaEngine, MaiaUnavailableError
from ..opponent import effective_history_weight, maia_rank_scores, position_key
from ..schemas import (
    DeepValidationEntry,
    RepertoireMove,
    RepertoireNode,
    RepertoireReport,
    Score,
)
from .history import HistoryMap, MoveStats, build_history_map
from .scoring import (
    ScoringWeights,
    complexity_proxy,
    eval_loss_cp,
    score_to_cp,
    score_white_move,
)
from .theory import TheoryIndex, load_theory

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Source label for the Maia rank-decay heuristic. Absolute Maia policy
# probabilities are not exposed by the UCI interface — only the candidate
# ordering is. Labelling the derived scores as bare "maia" would misrepresent
# a heuristic as a model prediction.
MAIA_HEURISTIC_SOURCE = "maia-rank-heuristic"

# Audit threshold: when the same normalized probability pattern appears at
# this many unrelated opponent positions, the pattern is flagged in the
# report notes as a likely heuristic artifact (not genuine Maia inference).
MAIA_PATTERN_AUDIT_THRESHOLD = 3

# Graph-size safety cap multiplier: the position graph can hold up to
# budget * GRAPH_SIZE_MULTIPLIER nodes. This is NOT the learning budget —
# it prevents unbounded memory growth. The learning budget is consumed at
# expansion time (expand_own), counting only positions actually expanded
# with a recommended move.
GRAPH_SIZE_MULTIPLIER = 5

_PIECE_VALUES_CP: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}


def _material_balance_cp(board: chess.Board, *, player_white: bool) -> int:
    """Standard material balance in centipawns from the repertoire owner's POV."""
    diff = 0
    for piece_type, value in _PIECE_VALUES_CP.items():
        diff += value * (
            len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK))
        )
    return diff if player_white else -diff


def _is_tactically_settled(board: chess.Board, *, player_white: bool) -> bool:
    """True when a winning position has already converted material cleanly.

    Prevents stopping a branch right after a sacrifice (e.g. Bxh7+) or a
    piece-trapping move (e.g. b4 trapping a bishop) before the player learns
    to handle the opponent's forcing checks/desperados.
    """
    return not board.is_check() and _material_balance_cp(board, player_white=player_white) >= 200


def _resolve_preference(board: chess.Board, raw: str) -> str | None:
    """Resolve a preference value (UCI or SAN) to a UCI move on this board."""
    raw = raw.strip()
    try:
        return chess.Move.from_uci(raw).uci()
    except ValueError:
        pass
    try:
        return board.parse_san(raw).uci()
    except ValueError:
        return None


def load_preferences(db_path: Path, name: str) -> dict[str, str]:
    """Load local move preferences: ``data/repertoires/<name>.prefs.json``.

    Maps position_key -> move (UCI or SAN). A preference forces the main move
    at a player node when history/scoring would pick another move. The override
    is always recorded in the report notes and the move's ``source`` field —
    never silent. Missing file -> no preferences.
    """
    path = db_path.parent / "repertoires" / f"{name}.prefs.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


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
        player: chess.Color,
        budget: int,
        max_depth: int,
        notes: list[str],
        log: Callable[[str], None],
        prefs: dict[str, str] | None = None,
        theory: TheoryIndex | None = None,
    ) -> None:
        self.config = config
        self.rep: RepertoireConfig = config.repertoire
        self.sf = sf
        self.maia = maia
        self.hmap = hmap
        self.player = player  # repertoire owner: side to move at the root
        self.player_white = player == chess.WHITE
        self.budget = budget
        self.max_depth = max_depth
        self.notes = notes
        self.log = log
        self.prefs = prefs or {}
        self.theory: TheoryIndex = theory if theory is not None else TheoryIndex()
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
        # Separate priority queue for required branches (multi-variation theory
        # must-cover replies and empirical-floor replies) so Phase 2 expands
        # them ahead of speculative branches and never drops them below tau.
        self.forced_frontier: list[tuple[float, int, str]] = []
        self._forced_keys: set[str] = set()
        # Cumulative reach accounting across transpositions:
        # child_key -> {(parent_key, move_uci): edge_reach}.
        self._incoming_reach: dict[str, dict[tuple[str, str], float]] = {}
        # Trainable positions: unique player-to-move position keys that were
        # actually EXPANDED (main_move set). Only these count against the
        # learning budget — merely adding a position to the graph is free.
        self.trainable: set[str] = set()
        # Maia pattern audit: map normalized probability pattern -> count of
        # unrelated opponent positions exhibiting it.
        self._maia_patterns: dict[tuple[float, ...], int] = {}
        self._seq = itertools.count(1)
        self.maia_available = True
        # Count of covered replies demoted to uncovered during pruning
        # (child player position never expanded — incomplete branch).
        self.incomplete_branch_count = 0

    # -- graph management ------------------------------------------------------

    def _is_trainable(self, board: chess.Board) -> bool:
        """A position is trainable when the repertoire owner is to move."""
        return board.turn == self.player

    def add_node(
        self,
        board: chess.Board,
        ply: int,
        edge_reach: float,
        *,
        parent_edge: tuple[str, str] = ("__root__", ""),
        forced: bool = False,
    ) -> str | None:
        """Add a position; returns its key, or None when the graph is full.

        Transpositions merge into the existing node and accumulate reach
        across distinct parent edges (capped at 1.0). The learning budget is
        NOT consumed here — it is consumed at expansion time in ``expand_own``.
        """
        key = position_key(board)
        incoming = self._incoming_reach.setdefault(key, {})
        prev_edge = incoming.get(parent_edge, 0.0)
        if edge_reach > prev_edge:
            incoming[parent_edge] = edge_reach
        cumulative_reach = min(1.0, sum(incoming.values()))

        if forced:
            self._forced_keys.add(key)

        existing = self.nodes.get(key)
        if existing is not None:
            updated = False
            if cumulative_reach > existing.priority:
                existing.priority = round(cumulative_reach, 4)
                updated = True
            if not existing.expanded and (updated or forced):
                target_heap = self.forced_frontier if key in self._forced_keys else self.frontier
                heapq.heappush(target_heap, (-cumulative_reach, next(self._seq), key))
            return key
        # Graph-size safety cap (not the learning budget): prevents unbounded
        # memory growth from adding all covered replies at every node.
        if len(self.nodes) >= self.budget * GRAPH_SIZE_MULTIPLIER:
            return None
        self.nodes[key] = RepertoireNode(
            position_key=key,
            fen=board.fen(),
            ply=ply,
            side_to_move="white" if board.turn == chess.WHITE else "black",
            priority=round(cumulative_reach, 4),
        )
        # Keep the move stack: Maia-3 conditions on history.
        self.boards[key] = board.copy(stack=True)
        target_heap = self.forced_frontier if key in self._forced_keys else self.frontier
        heapq.heappush(target_heap, (-cumulative_reach, next(self._seq), key))
        return key

    def run(self, root_board: chess.Board) -> str:
        """Two-phase expansion.

        Phase 1 — main line: follow the main line explicitly (player main
        moves + most likely opponent replies) up to ``max_depth``. This
        guarantees the repertoire backbone is complete regardless of how
        reach probability decays with depth. Side branches encountered along
        the way are added to the frontier but NOT expanded yet.

        Phase 2 — best-first: expand all remaining frontier nodes ordered by
        true reach probability, until the trainable budget is exhausted.
        This allocates the remaining budget across the entire tree,
        prioritizing frequently encountered positions.
        """
        root_key = self.add_node(root_board, 0, 1.0)
        assert root_key is not None  # budget >= 1 guaranteed by caller

        # -- Phase 1: main line to max_depth ------------------------------------
        # When the root position is covered by the theory PGN, Phase 1 follows
        # the theoretical main line exclusively. When the theory is exhausted
        # (position not in the index), the main line STOPS — it never silently
        # falls back to Maia. Without theory, Phase 1 follows main moves and
        # highest-probability replies as before.
        theory_active = self.theory.has_root(root_key)
        key: str | None = root_key
        visited: set[str] = set()
        while key is not None and key not in visited:
            visited.add(key)
            node = self.nodes[key]
            if node.expanded:
                break
            board = self.boards[key]
            if node.ply >= self.max_depth:
                node.expanded = True
                break
            if len(self.trainable) >= self.budget:
                break

            theory_uci = (
                self.theory.player_move(node.position_key)
                if board.turn == self.player
                else self.theory.main_reply(node.position_key)
            )

            # Theory exhausted on the main line — stop here and leave the
            # boundary as a leaf. Expanding it here would create a non-theory
            # main move/reply that _main_line and the PGN export could follow.
            # Side branches already in the frontier remain available in Phase 2.
            if theory_active and theory_uci is None:
                if board.turn == self.player:
                    # The last theory move was an opponent reply. Keeping it
                    # covered would require a player response that the source
                    # does not provide; silently dropping it would lose theory.
                    raise ValueError(
                        f"theory source ends after an opponent move at ply {node.ply}; "
                        "add the player's response or end the source at a player move"
                    )
                self.notes.append(
                    f"Main line: theory exhausted at ply {node.ply} — "
                    "stopping (no silent fallback to Maia; boundary left as leaf)"
                )
                node.expanded = True
                break

            if board.turn == self.player:
                self.expand_own(node, board, node.priority)
            else:
                self.expand_opp(node, board, node.priority)
            node.expanded = True
            self.log(
                f"  [main] [{len(self.trainable)}/{self.budget}] ply={node.ply} "
                f"{node.side_to_move} priority={node.priority:.3f}"
                f"{' [theory]' if theory_uci else ''}"
            )
            # Follow the main line: theory move when present, main move at
            # player nodes, main_reply_uci at opponent nodes.
            child_key: str | None = None
            if theory_uci is not None:
                move = chess.Move.from_uci(theory_uci)
                if move in board.legal_moves:
                    reply_board = board.copy(stack=True)
                    reply_board.push(move)
                    candidate = position_key(reply_board)
                    if candidate in node.children:
                        child_key = candidate
            elif board.turn == self.player:
                if node.main_move is not None and node.children:
                    child_key = node.children[0]
            elif node.replies:
                reply_uci = (
                    node.main_reply_uci
                    or max(node.replies, key=lambda r: (r.probability or 0.0, r.uci)).uci
                )
                reply_board = board.copy(stack=True)
                reply_board.push(chess.Move.from_uci(reply_uci))
                candidate = position_key(reply_board)
                if candidate in node.children:
                    child_key = candidate
            key = child_key

        # -- Phase 2: forced branches first, then best-first by reach -----------
        # Forced frontier holds multi-variation theory must-cover branches and
        # empirical-floor branches; they are expanded first without being cut
        # by min_reach_probability. Remaining frontier nodes expand best-first
        # until budget, min_reach_probability, or max_duration is hit.
        phase2_start = time.monotonic()
        min_prob = self.rep.min_reach_probability
        max_duration = self.rep.max_phase2_duration_seconds
        while (self.forced_frontier or self.frontier) and len(self.trainable) < self.budget:
            if max_duration > 0:
                elapsed = time.monotonic() - phase2_start
                if elapsed > max_duration:
                    self.notes.append(
                        f"Phase 2 stopped: duration {elapsed:.0f}s > "
                        f"max_phase2_duration_seconds {max_duration}s"
                    )
                    break
            if self.forced_frontier:
                neg_priority, _, key = heapq.heappop(self.forced_frontier)
                priority = -neg_priority
                from_forced = True
            else:
                neg_priority, _, key = heapq.heappop(self.frontier)
                priority = -neg_priority
                from_forced = False
                if priority < min_prob:
                    self.notes.append(
                        f"Phase 2 stopped: priority {priority:.4f} < "
                        f"min_reach_probability {min_prob}"
                    )
                    break
            node = self.nodes[key]
            if node.expanded:
                continue
            board = self.boards[key]
            if node.ply >= self.max_depth:
                node.expanded = True  # leaf at the depth limit
                continue
            if board.turn == self.player:
                self.expand_own(node, board, node.priority)
            else:
                self.expand_opp(node, board, node.priority)
            node.expanded = True
            self.log(
                f"  [{len(self.trainable)}/{self.budget}] ply={node.ply} "
                f"{node.side_to_move} priority={node.priority:.3f} "
                f"{'forced ' if from_forced else ''}expanded"
            )
        self._prune_incomplete_branches()
        self._audit_maia_patterns()
        return root_key

    # -- post-processing -------------------------------------------------------

    def _prune_incomplete_branches(self) -> None:
        """Demote covered replies whose child player node was never expanded.

        A covered opponent reply MUST have at least one subsequent recommended
        player move. When the budget or depth limit prevented the child player
        node from being expanded (no ``main_move``), the reply is demoted to
        ``uncovered_replies`` and the branch is reported as incomplete.
        """
        opponent_str = "black" if self.player_white else "white"
        for node in self.nodes.values():
            if node.side_to_move != opponent_str or not node.replies:
                continue
            parent_board = self.boards.get(node.position_key)
            if parent_board is None:
                continue
            still_covered: list[RepertoireMove] = []
            live_children: list[str] = []
            for reply in node.replies:
                try:
                    move = chess.Move.from_uci(reply.uci)
                except ValueError:
                    node.uncovered_replies.append(reply)
                    continue
                if move not in parent_board.legal_moves:
                    node.uncovered_replies.append(reply)
                    continue
                child = parent_board.copy(stack=True)
                child.push(move)
                child_key = position_key(child)
                child_node = self.nodes.get(child_key)
                if child_node is not None and child_node.main_move is not None:
                    still_covered.append(reply)
                    if child_key not in live_children:
                        live_children.append(child_key)
                else:
                    # Child player position missing or never expanded
                    # (budget/depth limit) — no recommended response exists.
                    node.uncovered_replies.append(reply)
                    self.incomplete_branch_count += 1
                    self.notes.append(
                        f"ply {node.ply}: reply {reply.san} demoted to uncovered — "
                        "child player position has no recommended move "
                        "(incomplete branch)"
                    )
            if len(still_covered) != len(node.replies):
                node.replies = still_covered
                node.children = live_children
                node.coverage = (
                    round(sum(r.probability or 0.0 for r in still_covered), 4)
                    if still_covered
                    else None
                )

    def _audit_maia_patterns(self) -> None:
        """Flag identical probability patterns across unrelated positions.

        The Maia rank-decay heuristic produces the same normalized scores for
        any position with the same number of candidates and no history blend.
        When the same pattern appears at many unrelated opponent nodes, it is
        a heuristic artifact — not genuine per-position Maia inference — and
        must be reported as such.
        """
        if not self._maia_patterns:
            return
        flagged = [
            (pattern, count)
            for pattern, count in self._maia_patterns.items()
            if count >= MAIA_PATTERN_AUDIT_THRESHOLD
        ]
        if flagged:
            total_flagged = sum(count for _, count in flagged)
            self.notes.append(
                f"MAIA AUDIT: identical probability pattern(s) detected across "
                f"{total_flagged} unrelated opponent positions "
                f"({len(flagged)} distinct pattern(s)). These are rank-decay "
                f"HEURISTIC values ({MAIA_HEURISTIC_SOURCE}), not genuine "
                "per-position Maia policy probabilities — absolute probabilities "
                "are not exposed by the maia3 UCI interface."
            )

    # -- Player nodes: choose the repertoire move -------------------------------

    def expand_own(self, node: RepertoireNode, board: chess.Board, priority: float) -> None:
        rep = self.rep

        # Learning budget: consumed at expansion time, not at graph-add time.
        # Only player positions actually expanded (main_move set) count.
        if node.position_key not in self.trainable:
            if len(self.trainable) >= self.budget:
                self.notes.append(
                    f"ply {node.ply}: budget exhausted ({self.budget}) — "
                    "node left as leaf (not expanded)"
                )
                return
            self.trainable.add(node.position_key)

        analysis = self.sf.analyse(
            board, depth=self.depth, multipv=self.multipv, tier=rep.expansion_tier
        )
        if not analysis.lines:
            self.notes.append(f"no engine lines at ply {node.ply}; node left as leaf")
            return
        best_score = analysis.lines[0].score
        candidates: dict[str, _Candidate] = {}
        for line in analysis.lines:
            loss = eval_loss_cp(best_score, line.score, mover_white=self.player_white)
            if loss is not None and loss > rep.max_eval_loss_cp:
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
            loss = eval_loss_cp(best_score, cand.score_model(), mover_white=self.player_white)
            if loss is not None and loss > rep.max_eval_loss_cp:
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
                mover_white=self.player_white,
            )

        def rank_key(cand: _Candidate) -> tuple[float, float, str]:
            # Tiebreak on mover-POV evaluation (stored scores are White POV).
            eval_cp = score_to_cp(cand.score_model())
            mover_cp = eval_cp if self.player_white else (-eval_cp if eval_cp is not None else None)
            return (-cand.score, -(mover_cp if mover_cp is not None else -1e18), cand.uci)

        ordered = sorted(candidates.values(), key=rank_key)
        main = ordered[0]

        # Explicit move preference: force the main move at this node.
        # The override is recorded in the
        # report notes and in the move's source field — never silent.
        pref_raw = self.prefs.get(node.position_key)
        pref_uci: str | None = None
        if pref_raw:
            pref_uci = _resolve_preference(board, pref_raw)
            if pref_uci is None:
                self.notes.append(
                    f"ply {node.ply}: preference {pref_raw!r} could not be resolved — ignored"
                )
            elif pref_uci not in candidates:
                move = chess.Move.from_uci(pref_uci)
                if move in board.legal_moves:
                    child = board.copy(stack=True)
                    child.push(move)
                    child_analysis = self.sf.analyse(
                        child, depth=self.depth, multipv=1, tier=rep.expansion_tier
                    )
                    child_best = child_analysis.lines[0] if child_analysis.lines else None
                    cand = _Candidate(
                        uci=pref_uci,
                        san=board.san(move),
                        eval_cp=child_best.score.cp if child_best else None,
                        eval_mate=child_best.score.mate if child_best else None,
                        source="preference",
                    )
                    pref_child_key = position_key(child)
                    cand.score = score_white_move(
                        eval_cp=cand.eval_cp,
                        eval_mate=cand.eval_mate,
                        hist_count=0,
                        hist_win_rate=None,
                        complexity=complexity_proxy(self.hmap.reply_count(pref_child_key)),
                        weights=self.weights,
                        mover_white=self.player_white,
                    )
                    candidates[pref_uci] = cand
                    ordered = sorted(candidates.values(), key=rank_key)
            if pref_uci is not None and pref_uci in candidates:
                main = candidates[pref_uci]
                main.source = "preference"
                best = ordered[0]
                self.notes.append(
                    f"ply {node.ply}: preference override — {main.san} forced "
                    f"(scored best was {best.san})"
                )
                loss = eval_loss_cp(best_score, main.score_model(), mover_white=self.player_white)
                if loss is not None and loss > rep.max_eval_loss_cp:
                    self.notes.append(
                        f"ply {node.ply}: WARNING preference {main.san} loses "
                        f"{loss:.0f}cp vs best (max {rep.max_eval_loss_cp}cp) — "
                        "applied anyway (explicit choice)"
                    )
            elif pref_uci is not None:
                self.notes.append(
                    f"ply {node.ply}: preference {pref_raw!r} is not legal here — ignored"
                )

        # Theoretical move from source PGN — highest-priority override.
        # Theory defines what the repertoire owner wants to learn; it overrides
        # both scoring and prefs. Recorded in notes and source — never silent.
        theory_uci = self.theory.player_move(node.position_key)
        if theory_uci is not None:
            move = chess.Move.from_uci(theory_uci)
            if move in board.legal_moves:
                if theory_uci not in candidates:
                    child = board.copy(stack=True)
                    child.push(move)
                    child_analysis = self.sf.analyse(
                        child, depth=self.depth, multipv=1, tier=rep.expansion_tier
                    )
                    child_best = child_analysis.lines[0] if child_analysis.lines else None
                    cand = _Candidate(
                        uci=theory_uci,
                        san=board.san(move),
                        eval_cp=child_best.score.cp if child_best else None,
                        eval_mate=child_best.score.mate if child_best else None,
                        source="theory",
                    )
                    candidates[theory_uci] = cand
                    ordered = sorted(candidates.values(), key=rank_key)
                main = candidates[theory_uci]
                main.source = "theory"
                best = ordered[0]
                if best.uci != theory_uci:
                    self.notes.append(
                        f"ply {node.ply}: theory override — {main.san} forced "
                        f"(scored best was {best.san})"
                    )
            else:
                self.notes.append(
                    f"ply {node.ply}: theory move {theory_uci} is illegal here — ignored"
                )

        node.main_move = main.to_move(probability=1.0)
        node.alternatives = [
            cand.to_move(probability=None) for cand in ordered if cand.uci != main.uci
        ][:3]

        # Only the main move is expanded; alternatives are information only.
        child = board.copy(stack=True)
        child.push(chess.Move.from_uci(main.uci))
        child_has_theory = bool(self.theory.required_replies(position_key(child)))
        child_key = self.add_node(
            child,
            node.ply + 1,
            priority,
            parent_edge=(node.position_key, main.uci),
            forced=child_has_theory,
        )
        if child_key is None:
            node.budget_limited = True
            self.notes.append(
                f"budget reached before expanding main move {main.san} at ply {node.ply}"
            )
            return
        if child_key not in node.children:
            node.children.append(child_key)

        # Winning threshold with tactical conversion guard: only stop early
        # when the winning position has already converted material cleanly
        # (not mid-sacrifice or mid-tactic where opponent desperados/checks
        # must still be learned). Synthetic low thresholds (< 150 cp) keep
        # immediate stopping behavior. Theory moves with downstream theory
        # replies are never cut short.
        if main.source != "theory" and not child_has_theory:
            mover_cp = score_to_cp(main.score_model())
            if mover_cp is not None and not self.player_white:
                mover_cp = -mover_cp
            if mover_cp is not None and mover_cp >= rep.winning_threshold_cp:
                if rep.winning_threshold_cp < 150 or _is_tactically_settled(
                    child, player_white=self.player_white
                ):
                    self.notes.append(
                        f"ply {node.ply}: winning position after {main.san} "
                        f"({mover_cp:+.0f}cp >= {rep.winning_threshold_cp}cp) — "
                        "branch stopped (winning threshold reached)"
                    )
                    self.nodes[child_key].expanded = True
                    return
                self.notes.append(
                    f"ply {node.ply}: winning eval after {main.san} ({mover_cp:+.0f}cp) "
                    "but material/check not settled — continuing for tactical conversion"
                )

    # -- Opponent nodes: cover likely replies ------------------------------------

    def expand_opp(self, node: RepertoireNode, board: chess.Board, priority: float) -> None:
        rep = self.rep

        # Maia-3 human move prediction (rank order only, rank-decay heuristic).
        # Absolute policy probabilities are NOT exposed by the maia3 UCI
        # interface — maia_rank_scores is a documented HEURISTIC over the
        # candidate ordering, not a model probability output.
        maia_scores: dict[str, float] = {}
        maia_sans: dict[str, str] = {}
        if self.maia_available:
            try:
                prediction = self.maia.predict(board)
                maia_scores = maia_rank_scores(
                    prediction.candidates,
                    decay=self.config.opponent.maia_rank_decay,
                )
                maia_sans = {c.move_uci: c.move_san for c in prediction.candidates}
            except MaiaUnavailableError as exc:
                self.maia_available = False
                self.notes.append(f"maia3 unavailable, continuing with history only: {exc}")

        # Personal history: opponents' replies at this position.
        opp_here = self.hmap.opp_at(node.position_key)
        hist_total = sum(s.count for s in opp_here.values())

        # Transparent blend with Bayesian shrinkage on history weight so tiny
        # samples (e.g. 1 game) cannot dominate Maia.
        w_maia = self.config.opponent.weight_maia if maia_scores else 0.0
        w_hist = effective_history_weight(
            self.config.opponent.weight_history,
            hist_total,
            self.config.opponent.history_prior_strength,
            has_other_source=w_maia > 0.0,
        )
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
                parts.append(MAIA_HEURISTIC_SOURCE)
            if uci in opp_here:
                parts.append("history")
            sources[uci] = "+".join(parts)

        # Normalize over the full candidate set so probabilities sum to 1.
        total_p = sum(probs.values())
        if total_p <= 0:
            return
        probs = {uci: p / total_p for uci, p in probs.items()}

        # Theoretical opponent replies from source PGN (mainline + must-cover
        # variations): always covered regardless of probability or slot limit.
        theory_main = self.theory.main_reply(node.position_key)
        theory_required = self.theory.required_replies(node.position_key)
        theory_replies: list[str] = []
        for t_uci in theory_required:
            try:
                theory_move = chess.Move.from_uci(t_uci)
            except ValueError:
                theory_move = None
            if theory_move is not None and theory_move in board.legal_moves:
                theory_replies.append(t_uci)
                pre_p = probs.get(t_uci, 0.0)
                if t_uci not in probs:
                    probs[t_uci] = 0.0
                    try:
                        sans[t_uci] = board.san(theory_move)
                    except ValueError:
                        sans[t_uci] = t_uci
                    sources[t_uci] = "theory"
                elif not sources[t_uci].startswith("theory"):
                    sources[t_uci] = "theory+" + sources[t_uci]
                self.notes.append(
                    f"ply {node.ply}: theory reply {sans[t_uci]} forced "
                    f"(pre-override blend probability was {pre_p:.4f})"
                )
            else:
                self.notes.append(f"ply {node.ply}: theory reply {t_uci} is illegal — ignored")
        if theory_replies:
            total_p = sum(probs.values())
            if total_p > 0:
                probs = {uci: p / total_p for uci, p in probs.items()}

        # Maia pattern audit: record the normalized probability pattern (sorted
        # descending, rounded) to detect heuristic artifacts across positions.
        pattern = tuple(sorted((round(p, 4) for p in probs.values()), reverse=True))
        self._maia_patterns[pattern] = self._maia_patterns.get(pattern, 0) + 1

        ordered = sorted(probs, key=lambda u: (-probs[u], u))
        theory_set = set(theory_replies)

        # Empirical floor: replies actually faced repeatedly in personal games
        # (or repeatedly with a <50% score) are always covered so real blind
        # spots cannot be dropped by local coverage caps or heuristic noise.
        empirical_forced: set[str] = set()
        for uci, stats in opp_here.items():
            if uci in theory_set:
                continue
            count_hit = (
                rep.min_history_count_to_cover > 0 and stats.count >= rep.min_history_count_to_cover
            )
            player_score = (stats.loss + 0.5 * stats.draw) / stats.count if stats.count else 0.5
            loss_hit = (
                rep.min_loss_history_count > 0
                and stats.count >= rep.min_loss_history_count
                and player_score < 0.5
            )
            if count_hit or loss_hit:
                empirical_forced.add(uci)
                self.notes.append(
                    f"ply {node.ply}: empirical floor — reply {sans.get(uci, uci)} forced "
                    f"(hist={stats.count}, player_score={player_score:.2f})"
                )

        significant = [
            u
            for u in ordered
            if probs[u] >= rep.min_reply_probability or u in theory_set or u in empirical_forced
        ]
        dropped = len(ordered) - len(significant)
        if dropped:
            self.notes.append(
                f"ply {node.ply}: {dropped} replies below "
                f"min_reply_probability={rep.min_reply_probability} ignored"
            )

        selected: list[str] = []
        selected_set: set[str] = set()

        def _add_selected(uci: str) -> None:
            if uci not in selected_set:
                selected.append(uci)
                selected_set.add(uci)

        # 1. Theory replies (mainline + must-cover variations) first.
        for uci in theory_replies:
            _add_selected(uci)
        # 2. Empirical-floor replies (sorted by descending probability).
        for uci in significant:
            if uci in empirical_forced:
                _add_selected(uci)

        # 3. Remaining replies: reach-first (cumulative reach >= tau without
        #    early min_opponent_coverage cutoff) or legacy local coverage mode.
        if rep.reach_first:
            non_forced_added = 0
            for uci in significant:
                if uci in selected_set:
                    continue
                if non_forced_added >= rep.max_replies_per_node:
                    break
                if priority * probs[uci] < rep.min_reach_probability:
                    continue
                _add_selected(uci)
                non_forced_added += 1
        else:
            cumulative = sum(probs.get(u, 0.0) for u in selected)
            for uci in significant:
                if uci in selected_set:
                    continue
                if len(selected) >= rep.max_replies_per_node:
                    break
                if selected and cumulative >= rep.min_opponent_coverage:
                    break
                _add_selected(uci)
                cumulative += probs[uci]

        # Expand covered replies as children (budget permitting); replies that
        # cannot be expanded are recorded as uncovered. Reply children are
        # always trainable player positions — they consume the learning budget.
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
            is_forced_child = uci in theory_set or uci in empirical_forced
            child_key = self.add_node(
                child,
                node.ply + 1,
                priority * probs[uci],
                parent_edge=(node.position_key, uci),
                forced=is_forced_child,
            )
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

        # Main reply: the primary theoretical reply when present, otherwise the
        # highest-probability covered reply. Phase 1 and _main_line follow
        # this — never a silent Maia fallback when theory exists.
        if theory_main is not None and theory_main in covered_set:
            node.main_reply_uci = theory_main
        elif covered:
            node.main_reply_uci = max(covered, key=lambda u: (probs.get(u, 0.0), u))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _main_line(
    nodes: dict[str, RepertoireNode],
    root_board: chess.Board,
    root_key: str,
    player: chess.Color,
) -> tuple[list[str], list[tuple[str, chess.Board, RepertoireNode]]]:
    """Follow main moves (player nodes) and main replies (opponent nodes).

    At opponent nodes, follows ``main_reply_uci`` (theoretical reply when
    present, otherwise highest-probability covered reply). Falls back to
    highest probability for pre-1.6.0 reports without ``main_reply_uci``.

    Returns (SAN list, [(key, board_before, node)] for player-to-move nodes).
    """
    san_line: list[str] = []
    player_nodes: list[tuple[str, chess.Board, RepertoireNode]] = []
    key: str | None = root_key
    board = root_board.copy(stack=True)
    visited: set[str] = set()
    while key is not None and key not in visited:
        visited.add(key)
        node = nodes.get(key)
        if node is None:
            break
        if board.turn == player:
            if node.main_move is None:
                break
            player_nodes.append((key, board.copy(stack=True), node))
            san_line.append(node.main_move.san)
            move = chess.Move.from_uci(node.main_move.uci)
            if move not in board.legal_moves:
                break
            board.push(move)
        else:
            if not node.replies:
                break
            if node.main_reply_uci is not None:
                reply = next(
                    (r for r in node.replies if r.uci == node.main_reply_uci),
                    None,
                )
                if reply is None:
                    break
            else:
                reply = max(node.replies, key=lambda r: (r.probability or 0.0, r.uci))
            san_line.append(reply.san)
            move = chess.Move.from_uci(reply.uci)
            if move not in board.legal_moves:
                break
            board.push(move)
        child_key = position_key(board)
        key = child_key if child_key in nodes else None
    return san_line, player_nodes


def generate_repertoire(
    config: AppConfig,
    db_path: Path,
    *,
    name: str,
    root_fen: str | None = None,
    budget: int | None = None,
    max_depth: int | None = None,
    history_eco: str | None = None,
    history_time_class: str | None = None,
    history_scan_games: int | None = None,
    max_replies_per_node: int | None = None,
    min_reach_probability: float | None = None,
    max_phase2_duration_seconds: int | None = None,
    reach_first: bool | None = None,
    min_history_count_to_cover: int | None = None,
    history_prior_strength: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> RepertoireReport:
    """Generate and store an optimized repertoire tree. Returns the report.

    The repertoire owner is the side to move at the root FEN (White for a
    White repertoire, Black for a Black repertoire). History filter overrides
    (``history_*``) default to the ``[repertoire]`` config values; pass
    ``""``/``"any"`` for ``history_time_class`` to disable the time filter.
    Per-run overrides (``max_replies_per_node``, ``min_reach_probability``,
    ``max_phase2_duration_seconds``, ``reach_first``,
    ``min_history_count_to_cover``, ``history_prior_strength``) apply to this
    run only without editing ``config.local.toml``.
    """
    rep = config.repertoire
    updates: dict[str, object] = {}
    if max_replies_per_node is not None:
        if max_replies_per_node < 1:
            raise ValueError("max_replies_per_node must be >= 1")
        updates["max_replies_per_node"] = max_replies_per_node
    if min_reach_probability is not None:
        if not 0.0 < min_reach_probability <= 1.0:
            raise ValueError("min_reach_probability must be in (0, 1]")
        updates["min_reach_probability"] = min_reach_probability
    if max_phase2_duration_seconds is not None:
        if max_phase2_duration_seconds < 0:
            raise ValueError("max_phase2_duration_seconds must be >= 0")
        updates["max_phase2_duration_seconds"] = max_phase2_duration_seconds
    if reach_first is not None:
        updates["reach_first"] = reach_first
    if min_history_count_to_cover is not None:
        if min_history_count_to_cover < 0:
            raise ValueError("min_history_count_to_cover must be >= 0")
        updates["min_history_count_to_cover"] = min_history_count_to_cover
    if updates:
        rep = rep.model_copy(update=updates)
        config = config.model_copy(update={"repertoire": rep})
    if history_prior_strength is not None:
        if history_prior_strength < 0.0:
            raise ValueError("history_prior_strength must be >= 0")
        opp = config.opponent.model_copy(update={"history_prior_strength": history_prior_strength})
        config = config.model_copy(update={"opponent": opp})
    root_fen = root_fen or rep.root_fen
    if not root_fen:
        raise ValueError(
            "root FEN required: pass --root-fen or set repertoire.root_fen in config.local.toml"
        )
    try:
        root_board = chess.Board(root_fen)
    except ValueError as exc:
        raise ValueError(f"invalid root FEN: {exc}") from None
    player = root_board.turn
    player_str = "white" if player == chess.WHITE else "black"
    player_white = player == chess.WHITE
    budget = budget if budget is not None else rep.learning_budget_positions
    max_depth = max_depth if max_depth is not None else rep.max_opening_depth_plies
    if budget < 1 or max_depth < 1:
        raise ValueError("budget and max depth must be >= 1")
    eco = history_eco if history_eco is not None else rep.history_eco
    if history_time_class is not None:
        time_class = None if history_time_class in ("", "any") else history_time_class
    else:
        time_class = rep.history_time_class or rep.target_time_control
    scan_games = history_scan_games if history_scan_games is not None else rep.history_scan_games
    notes: list[str] = []

    def log(message: str) -> None:
        if progress is not None:
            progress(message)

    with session(db_path) as conn:
        log(
            f"history scan: player={player_str} time_class={time_class} eco={eco or '*'} "
            f"opponent_rating={rep.history_min_opponent_rating}-"
            f"{rep.history_max_opponent_rating} games<={scan_games}"
        )
        hmap = build_history_map(
            conn,
            time_class=time_class,
            eco=eco or None,
            player_color=player_str,
            min_opponent_rating=rep.history_min_opponent_rating,
            max_opponent_rating=rep.history_max_opponent_rating,
            scan_games=scan_games,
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
            theory = load_theory(
                db_path.parent / "repertoires" / f"{name}.source.pgn",
                player=player,
            )
            if theory:
                log(f"theory: {len(theory)} positions indexed from {name}.source.pgn")
                notes.append(f"Theory source: {len(theory)} positions from {name}.source.pgn")
            generator = _Generator(
                config,
                conn,
                sf,
                maia,
                hmap,
                player=player,
                budget=budget,
                max_depth=max_depth,
                notes=notes,
                log=log,
                prefs=load_preferences(db_path, name),
                theory=theory,
            )
            root_key = generator.run(root_board)
            nodes = generator.nodes

            # Main line + deep validation of mainline (and optional theory) player decisions.
            main_line_san, player_nodes = _main_line(nodes, root_board, root_key, player)
            validation_targets: list[tuple[str, chess.Board, RepertoireNode]] = list(player_nodes)
            if rep.validate_theory_deep and theory:
                seen_keys = {k for k, _, _ in validation_targets}
                extra_theory = sorted(
                    (
                        n
                        for n in nodes.values()
                        if n.side_to_move == player_str
                        and n.main_move is not None
                        and n.main_move.source == "theory"
                        and n.position_key not in seen_keys
                    ),
                    key=lambda n: (n.ply, n.position_key),
                )
                for n in extra_theory:
                    board_for_node = generator.boards.get(n.position_key) or chess.Board(n.fen)
                    validation_targets.append((n.position_key, board_for_node, n))
            deep_entries: list[DeepValidationEntry] = []
            if rep.validate_mainline_deep and validation_targets:
                deep_depth, deep_multipv = tier_params(config.engine, rep.validation_tier)
                log(f"deep validation of {len(validation_targets)} {player_str} positions")
                for key, board, node in validation_targets:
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
                    loss_raw = eval_loss_cp(deep_best.score, main_score, mover_white=player_white)
                    loss = round(loss_raw, 1) if loss_raw is not None else None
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

        opponent_str = "black" if player_white else "white"
        coverages = [
            n.coverage
            for n in nodes.values()
            if n.side_to_move == opponent_str
            and n.expanded
            and n.coverage is not None
            and not n.budget_limited
        ]
        # Learning-budget accounting (schema 1.5.0).
        trainable_positions = sum(
            1 for n in nodes.values() if n.side_to_move == player_str and n.main_move is not None
        )
        covered_replies = sum(
            len(n.replies) for n in nodes.values() if n.side_to_move == opponent_str
        )
        # Incomplete branches: covered replies demoted during pruning because
        # their child player position was never expanded (budget/depth limit).
        incomplete_branches = generator.incomplete_branch_count
        report = RepertoireReport(
            generated_at=datetime.now(tz=UTC).isoformat(),
            name=name,
            root_fen=root_board.fen(),
            player_color=player_str,
            budget_positions=budget,
            max_depth_plies=max_depth,
            nodes=sorted(nodes.values(), key=lambda n: (n.ply, n.position_key)),
            total_positions=len(nodes),
            trainable_positions=trainable_positions,
            covered_replies=covered_replies,
            incomplete_branches=incomplete_branches,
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
