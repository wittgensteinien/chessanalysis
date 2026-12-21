"""PGN export — standards-compliant repertoire tree via python-chess.

- Main line: player main moves + most likely covered opponent replies.
- Variations: alternative player candidates (information only), alternative
  and uncovered Black replies.
- Comments contain STRUCTURED ANALYSIS DATA ONLY (evaluation, probability,
  source, historical counts) — no fabricated strategic explanations and no
  personal identifiers. Headers are generic.
- The exported file is re-parsed with python-chess as a sanity check.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.pgn

from ..opponent import position_key
from ..schemas import RepertoireMove, RepertoireReport


def _fmt_eval(move: RepertoireMove) -> str:
    if move.eval_mate is not None:
        return f"mate {move.eval_mate:+d}"
    if move.eval_cp is not None:
        return f"{move.eval_cp:+d}cp"
    return "eval=n/a"


def _move_comment(move: RepertoireMove, *, kind: str) -> str:
    """Structured data comment — deliberately no strategic prose."""
    parts = [kind, _fmt_eval(move)]
    if move.probability is not None:
        parts.append(f"p={move.probability:.2f}")
    if move.source:
        parts.append(f"src={move.source}")
    if move.hist_count:
        win = f" win={move.hist_win_rate:.2f}" if move.hist_win_rate is not None else ""
        parts.append(f"hist={move.hist_count}x{win}")
    return "[" + " | ".join(parts) + "]"


def export_pgn(report: RepertoireReport, out_path: Path) -> Path:
    """Write the repertoire as a PGN file; re-parse it to verify validity."""
    nodes = {n.position_key: n for n in report.nodes}
    root = chess.Board(report.root_fen)
    player = chess.WHITE if report.player_color == "white" else chess.BLACK
    game = chess.pgn.Game.from_board(root)
    game.headers["Event"] = f"chesscoach repertoire: {report.name}"
    game.headers["Site"] = "local"
    game.headers["Date"] = datetime.now(tz=UTC).strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    game.headers["White"] = "White"
    game.headers["Black"] = "Black"
    game.headers["Result"] = "*"
    game.headers["RepertoireBudget"] = str(report.budget_positions)
    game.headers["RepertoireMaxDepth"] = str(report.max_depth_plies)

    def build(key: str, parent: chess.pgn.GameNode, board: chess.Board, depth: int) -> None:
        if depth > report.max_depth_plies + 2:
            return
        node = nodes.get(key)
        if node is None:
            return
        if board.turn == player:
            main = node.main_move
            if main is None:
                return
            try:
                move = chess.Move.from_uci(main.uci)
            except ValueError:
                return
            if move not in board.legal_moves:
                return
            child_node = parent.add_variation(move, comment=_move_comment(main, kind="main"))
            child_board = board.copy(stack=True)
            child_board.push(move)
            # Alternative player candidates as variations (information only).
            for alt in node.alternatives[:3]:
                try:
                    alt_move = chess.Move.from_uci(alt.uci)
                except ValueError:
                    continue
                if alt_move in board.legal_moves:
                    parent.add_variation(alt_move, comment=_move_comment(alt, kind="alternative"))
            build(position_key(child_board), child_node, child_board, depth + 1)
        else:
            replies = sorted(node.replies, key=lambda r: (-(r.probability or 0.0), r.uci))
            for index, reply in enumerate(replies):
                try:
                    move = chess.Move.from_uci(reply.uci)
                except ValueError:
                    continue
                if move not in board.legal_moves:
                    continue
                kind = "reply" if index == 0 else "alt-reply"
                child_node = parent.add_variation(move, comment=_move_comment(reply, kind=kind))
                child_board = board.copy(stack=True)
                child_board.push(move)
                child_key = position_key(child_board)
                if child_key in node.children:
                    build(child_key, child_node, child_board, depth + 1)
            for reply in node.uncovered_replies:
                try:
                    move = chess.Move.from_uci(reply.uci)
                except ValueError:
                    continue
                if move in board.legal_moves:
                    parent.add_variation(move, comment=_move_comment(reply, kind="uncovered-reply"))

    build(position_key(root), game, root, 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        print(game, file=handle)

    # Sanity check: the exported PGN must re-parse without errors.
    with out_path.open(encoding="utf-8") as handle:
        parsed = chess.pgn.read_game(handle)
    if parsed is None:
        raise ValueError("exported PGN re-parse returned no game")
    if parsed.errors:
        raise ValueError(f"exported PGN re-parse errors: {parsed.errors}")
    return out_path
