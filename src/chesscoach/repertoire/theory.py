"""Parse theoretical PGN source files into a position → move index.

The source PGN (``data/repertoires/<name>.source.pgn``) encodes the opening
theory the repertoire owner wants to learn. Both player moves and opponent
replies on the theoretical main line are indexed by position key, so the
generator can force theoretical moves regardless of engine evaluation or
Maia probability.

Design rules:
- The theoretical opponent reply is followed EVEN when Maia assigns it a
  very low probability — theory overrides prediction on the main line.
- When the theory is exhausted (position not in the index), the main line
  STOPS. It never silently falls back to Maia on the main line. A source that
  ends after an opponent move is rejected: every covered opponent reply must
  have a subsequent player response.
- Transpositions are handled natively: the same position key always maps to
  the same theoretical move. Each position has exactly one theoretical move;
  conflicting variations are a blocking error. Alternative lines can be
  supplied as separate FEN-rooted games in the source PGN.
- Illegal moves in the source PGN are a blocking error — the PGN is validated
  before generation starts.
"""

from __future__ import annotations

from pathlib import Path

import chess
import chess.pgn

from ..opponent import position_key


def load_theory(path: Path) -> dict[str, str]:
    """Parse a source PGN and build a position_key → UCI move index.

    Covers both player and opponent moves along the theoretical main line
    and variations, provided each position keeps a single theoretical move.
    Raises ``ValueError`` on illegal moves, parse errors, or conflicting
    moves at the same position — the source PGN must be valid before
    generation starts.

    Returns an empty dict when the file does not exist (no theory override).
    """
    if not path.exists():
        return {}

    theory: dict[str, str] = {}
    errors: list[str] = []

    with path.open(encoding="utf-8") as f:
        game_idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            game_idx += 1
            _index_game(game, theory, errors, game_idx)

    if errors:
        raise ValueError(
            f"Invalid theory PGN {path.name}:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    return theory


def _index_game(
    game: chess.pgn.Game,
    theory: dict[str, str],
    errors: list[str],
    game_idx: int,
) -> None:
    """Walk a parsed game (mainline + variations) and index every position."""
    # Use a stack of (node, board) to traverse mainline and variations.
    stack: list[tuple[chess.pgn.GameNode, chess.Board]] = [(game, game.board())]

    while stack:
        node, board = stack.pop()
        for child in node.variations:
            move = child.move
            if move not in board.legal_moves:
                errors.append(f"game {game_idx}: illegal move {move.uci()} at FEN {board.fen()}")
                continue
            key = position_key(board)
            uci = move.uci()
            existing = theory.get(key)
            if existing is not None and existing != uci:
                # A position has one theoretical move. Never silently keep one
                # side of a conflict: the source must be unambiguous.
                errors.append(
                    f"game {game_idx}: conflicting theory at {key}: "
                    f"{existing} vs {uci}; one theoretical move per position is allowed"
                )
                continue
            theory[key] = uci
            child_board = board.copy(stack=True)
            child_board.push(move)
            stack.append((child, child_board))
