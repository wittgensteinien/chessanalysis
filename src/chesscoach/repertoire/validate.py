"""Repertoire validation — no new engine calls.

Checks, using only the stored report:
- **Legality**: every stored move is replayed from the root with
  python-chess (authoritative); illegal moves and broken tree links are
  reported.
- **Budget**: stored position count within the learning budget.
- **Coverage**: expanded Black nodes meet ``min_opponent_coverage``.
- **Eval tolerance**: main moves stay within ``max_eval_loss_cp`` of the
  best evaluated alternative (stored evaluations), and deep-validation
  entries are all OK.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import chess

from ..config import AppConfig
from ..db import session
from ..opponent import position_key
from ..schemas import (
    RepertoireReport,
    RepertoireValidationReport,
    Score,
    ValidationIssue,
)
from .scoring import score_to_cp


def load_repertoire_report(db_path: Path, name: str) -> RepertoireReport:
    """Load the most recent stored repertoire with this name."""
    with session(db_path) as conn:
        row = conn.execute(
            "SELECT payload FROM repertoires WHERE name = ? ORDER BY id DESC LIMIT 1",
            (name,),
        ).fetchone()
    if row is None:
        raise ValueError(
            f"no stored repertoire named {name!r} — run `chesscoach repertoire generate` first"
        )
    return RepertoireReport.model_validate_json(row["payload"])


def validate_repertoire(config: AppConfig, db_path: Path, name: str) -> RepertoireValidationReport:
    """Validate a stored repertoire. Raises ValueError when not found."""
    rep = config.repertoire
    report = load_repertoire_report(db_path, name)
    issues: list[ValidationIssue] = []
    nodes = {n.position_key: n for n in report.nodes}
    moves_checked = 0
    player = chess.WHITE if report.player_color == "white" else chess.BLACK
    player_white = player == chess.WHITE

    root = chess.Board(report.root_fen)
    root_key = position_key(root)
    if root_key not in nodes:
        issues.append(
            ValidationIssue(
                kind="fen_mismatch",
                detail="root position key not present in stored nodes",
                position_key=root_key,
            )
        )

    # BFS replay from the root; python-chess is authoritative for legality.
    def check_move(
        key: str, board: chess.Board, uci: str, san: str, label: str
    ) -> chess.Board | None:
        """Validate one move; return the child board when legal."""
        nonlocal moves_checked
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            issues.append(
                ValidationIssue(
                    kind="illegal_move",
                    detail=f"{label} {san}: malformed UCI {uci!r}",
                    position_key=key,
                )
            )
            return None
        if move not in board.legal_moves:
            issues.append(
                ValidationIssue(
                    kind="illegal_move",
                    detail=f"{label} {san} is illegal in this position",
                    position_key=key,
                )
            )
            return None
        moves_checked += 1
        child = board.copy(stack=True)
        child.push(move)
        return child

    queue: list[tuple[str, chess.Board]] = [(root_key, root)]
    seen: set[str] = set()
    coverages: list[float] = []
    eval_ok = True
    while queue:
        key, board = queue.pop()
        if key in seen:
            continue
        seen.add(key)
        node = nodes.get(key)
        if node is None:
            issues.append(
                ValidationIssue(
                    kind="fen_mismatch",
                    detail="tree links to a position missing from stored nodes",
                    position_key=key,
                )
            )
            continue

        if board.turn == player and node.main_move is not None:
            main = node.main_move
            child = check_move(key, board, main.uci, main.san, "main move")
            if child is not None:
                child_key = position_key(child)
                if child_key not in node.children:
                    issues.append(
                        ValidationIssue(
                            kind="fen_mismatch",
                            detail="main move child not linked in node.children",
                            position_key=key,
                        )
                    )
                elif child_key in nodes:
                    queue.append((child_key, child))
            # Eval tolerance vs stored alternatives (no new engine calls).
            # Stored evaluations are White POV; the player minimizes them
            # when Black, so "best" and the loss sign flip accordingly.
            evaluated = [main, *node.alternatives]
            values = [(m, score_to_cp(Score(cp=m.eval_cp, mate=m.eval_mate))) for m in evaluated]
            valid = [(m, v) for m, v in values if v is not None]
            main_value = score_to_cp(Score(cp=main.eval_cp, mate=main.eval_mate))
            if valid and main_value is not None:
                best_value = (max if player_white else min)(v for _, v in valid)
                loss = (best_value - main_value) if player_white else (main_value - best_value)
                if loss > rep.max_eval_loss_cp:
                    eval_ok = False
                    issues.append(
                        ValidationIssue(
                            kind="eval_loss",
                            detail=(
                                f"main move {main.san} is {loss:.0f}cp below the best "
                                f"evaluated candidate (max {rep.max_eval_loss_cp}cp)"
                            ),
                            position_key=key,
                        )
                    )
        elif board.turn != player:
            reply_keys: set[str] = set()
            for reply in node.replies:
                child = check_move(key, board, reply.uci, reply.san, "reply")
                if child is not None:
                    child_key = position_key(child)
                    reply_keys.add(child_key)
                    if child_key in node.children and child_key in nodes:
                        queue.append((child_key, child))
            unlinked = set(node.children) - reply_keys
            if unlinked:
                issues.append(
                    ValidationIssue(
                        kind="fen_mismatch",
                        detail=f"children not reachable via stored replies: {sorted(unlinked)}",
                        position_key=key,
                    )
                )
            # Coverage target applies to nodes whose expansion was NOT cut
            # short by the learning budget (budget trade-offs are reported
            # separately via budget_limited + notes + uncovered_replies).
            if node.expanded and node.coverage is not None and not node.budget_limited:
                coverages.append(node.coverage)

        # Alternatives and uncovered replies must still be legal moves.
        for alt in [*node.alternatives, *node.uncovered_replies]:
            check_move(key, board, alt.uci, alt.san, "alternative")

    for entry in report.deep_validation:
        if not entry.ok:
            eval_ok = False
            issues.append(
                ValidationIssue(
                    kind="eval_loss",
                    detail=(
                        f"deep validation failed: {entry.main_move_san} loses "
                        f"{entry.loss_cp}cp vs {entry.deep_best_san}"
                    ),
                    position_key=entry.position_key,
                )
            )

    # Budget check (schema 1.5.0): the learning budget counts unique
    # TRAINABLE positions (player to move with a recommended move), not all
    # nodes — opponent nodes are free. Fall back to total_positions for
    # pre-1.5.0 reports that lack the trainable_positions field.
    budget_consumed = (
        report.trainable_positions if report.trainable_positions > 0 else report.total_positions
    )
    budget_ok = (
        budget_consumed <= report.budget_positions and len(report.nodes) == report.total_positions
    )
    if not budget_ok:
        issues.append(
            ValidationIssue(
                kind="budget_exceeded",
                detail=(
                    f"trainable_positions={budget_consumed} "
                    f"budget={report.budget_positions} nodes={len(report.nodes)}"
                ),
            )
        )

    min_coverage = min(coverages) if coverages else None
    coverage_ok = min_coverage is None or min_coverage >= rep.min_opponent_coverage
    if not coverage_ok:
        issues.append(
            ValidationIssue(
                kind="coverage_low",
                detail=(f"min coverage {min_coverage} below target {rep.min_opponent_coverage}"),
            )
        )

    structural_ok = not any(issue.kind in ("illegal_move", "fen_mismatch") for issue in issues)
    ok = structural_ok and budget_ok and coverage_ok and eval_ok
    return RepertoireValidationReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        repertoire_name=name,
        ok=ok,
        positions_checked=len(seen),
        moves_checked=moves_checked,
        budget_ok=budget_ok,
        coverage_ok=coverage_ok,
        eval_ok=eval_ok,
        min_coverage=min_coverage,
        issues=issues,
    )
