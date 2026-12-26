"""PGN export — standards-compliant repertoire tree via python-chess.

Default export (clean, optimized for ChessTempo/Chessbook training):
- Main line: player main moves + most likely covered opponent replies.
- Variations: COVERED opponent replies only ("reply" / "alt-reply"), each
  guaranteed to have at least one subsequent recommended player move.
- NO alternative player candidates (information only, noise for training).
- NO uncovered-reply leaves (dead ends without a recommended response).

Use ``full=True`` for the verbose export that includes alternative player
candidates and uncovered-reply leaves (useful for analysis, not training).

- Comments contain STRUCTURED ANALYSIS DATA ONLY (evaluation, probability,
  source, historical counts) — no fabricated strategic explanations and no
  personal identifiers. Headers are generic. With ``notes=`` (CLI ``--notes``),
  local coaching notes are appended to the player main-move comments for
  ChessTempo import.
- The exported file is re-parsed with python-chess as a sanity check.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.pgn

from ..opponent import position_key
from ..schemas import RepertoireMove, RepertoireReport


def load_notes_file(path: Path) -> dict[str, str]:
    """Load a local coaching-notes JSON file (``position_key -> text``).

    Same contract as the web server: missing/invalid file or non-string
    entries yield an empty/filtered dict, never an exception.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def _sanitize_note(text: str) -> str:
    """Make a coaching note safe to embed in a PGN comment.

    PGN comments run until the next ``}`` and should stay on one line:
    collapse whitespace and neutralize braces.
    """
    collapsed = " ".join(text.split())
    return collapsed.replace("{", "(").replace("}", ")")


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


def export_pgn(
    report: RepertoireReport,
    out_path: Path,
    *,
    full: bool = False,
    winning_threshold_cp: int = 300,
    notes: Mapping[str, str] | None = None,
) -> Path:
    """Write the repertoire as a PGN file; re-parse it to verify validity.

    Default (``full=False``): clean training tree — main line + covered
    opponent replies with continuations only. No alternative player moves,
    no uncovered-reply leaves. Optimized for ChessTempo/Chessbook.

    ``full=True``: verbose export including alternative player candidates
    and uncovered-reply leaves (analysis aid, not for training).

    ``winning_threshold_cp``: when a player main move's evaluation (from the
    player's perspective) reaches this threshold, the comment is marked
    ``GAGNANT`` — the branch was stopped at generation time because the
    position is already won.

    ``notes``: optional coaching notes (``position_key -> text``, e.g. loaded
    from ``data/repertoires/<name>.notes.json`` via :func:`load_notes_file`).
    Each note is appended to the comment of the player main move played FROM
    that position, so ChessTempo shows it in the comment panel once the move
    is reached during training (same "after the answer" semantics as the
    local web UI — never before the player chooses).
    """
    nodes = {n.position_key: n for n in report.nodes}
    root = chess.Board(report.root_fen)
    player = chess.WHITE if report.player_color == "white" else chess.BLACK
    player_white = player == chess.WHITE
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
            # Winning marker: if the evaluation from the player's perspective
            # reaches the threshold, the branch was stopped at generation time.
            comment = _move_comment(main, kind="main")
            mover_cp = (
                main.eval_cp
                if player_white
                else (-main.eval_cp if main.eval_cp is not None else None)
            )
            if mover_cp is not None and mover_cp >= winning_threshold_cp:
                comment = comment[:-1] + " | GAGNANT — avantage décisif, convertir]"
            if notes is not None:
                note = notes.get(key)
                if note:
                    comment = f"{comment} {_sanitize_note(note)}"
            child_node = parent.add_variation(move, comment=comment)
            child_board = board.copy(stack=True)
            child_board.push(move)
            # Alternative player candidates: verbose mode only. In the default
            # clean export they are noise for ChessTempo training.
            if full:
                for alt in node.alternatives[:3]:
                    try:
                        alt_move = chess.Move.from_uci(alt.uci)
                    except ValueError:
                        continue
                    if alt_move in board.legal_moves:
                        parent.add_variation(
                            alt_move, comment=_move_comment(alt, kind="alternative")
                        )
            build(position_key(child_board), child_node, child_board, depth + 1)
        else:
            # Main line = main_reply_uci (theoretical reply when present,
            # otherwise highest-probability). PGN variations[0] MUST be the
            # main line. Side variations are ordered by probability DESCENDING:
            # the most probable deviations come right after the main line, so
            # depth-first exploration reads the main line, then likely deviations,
            # then the rest.
            replies = list(node.replies)
            if node.main_reply_uci is not None:
                main_reply = next(
                    (r for r in replies if r.uci == node.main_reply_uci),
                    None,
                )
                if main_reply is not None:
                    alt_replies = sorted(
                        (r for r in replies if r.uci != node.main_reply_uci),
                        key=lambda r: (-(r.probability or 0.0), r.uci),
                    )
                    replies = [main_reply, *alt_replies]
                else:
                    replies = sorted(replies, key=lambda r: (-(r.probability or 0.0), r.uci))
            else:
                replies = sorted(replies, key=lambda r: (-(r.probability or 0.0), r.uci))
                if len(replies) > 1:
                    main_reply = replies[0]
                    alt_replies = sorted(
                        replies[1:], key=lambda r: (-(r.probability or 0.0), r.uci)
                    )
                    replies = [main_reply, *alt_replies]
            for index, reply in enumerate(replies):
                try:
                    move = chess.Move.from_uci(reply.uci)
                except ValueError:
                    continue
                if move not in board.legal_moves:
                    continue
                child_board = board.copy(stack=True)
                child_board.push(move)
                child_key = position_key(child_board)
                child_rep_node = nodes.get(child_key)
                # A covered reply MUST lead to a player position with a
                # recommended move. If the child was never expanded, the reply
                # is skipped in clean mode (no dead-end leaves) or exported as
                # an explicitly-labelled uncovered leaf in full mode.
                if child_rep_node is None or child_rep_node.main_move is None:
                    if full:
                        parent.add_variation(
                            move, comment=_move_comment(reply, kind="uncovered-reply")
                        )
                    continue
                kind = "reply" if index == 0 else "alt-reply"
                child_pgn_node = parent.add_variation(move, comment=_move_comment(reply, kind=kind))
                if child_key in node.children:
                    build(child_key, child_pgn_node, child_board, depth + 1)
            # Uncovered-reply leaves: verbose mode only.
            if full:
                for reply in node.uncovered_replies:
                    try:
                        move = chess.Move.from_uci(reply.uci)
                    except ValueError:
                        continue
                    if move in board.legal_moves:
                        parent.add_variation(
                            move, comment=_move_comment(reply, kind="uncovered-reply")
                        )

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
