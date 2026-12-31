"""Parse theoretical PGN source files into a multi-variation theory index.

The source PGN (``data/repertoires/<name>.source.pgn``) encodes the opening
theory the repertoire owner wants to learn:
- At **player** positions, at most ONE theoretical move is allowed per
  position key (conflicting player moves are a blocking error).
- At **opponent** positions, MULTIPLE variations are supported: the first
  variation encountered (primary game main line) defines the main-line
  theoretical reply, while ALL variations are registered as required
  ``must_cover`` opponent replies that the generator always covers regardless
  of Maia probability or slot limits.

Design rules:
- The primary theoretical opponent reply is followed on the main line EVEN
  when Maia assigns it a very low probability.
- When the primary theory is exhausted on the main line, the main line STOPS
  (no silent fallback to Maia). A source whose primary main line ends after an
  opponent move is rejected by the generator.
- Non-mainline ``must_cover`` opponent variations may either include the
  player's response (which is then forced) or stop right after the opponent
  move (forcing coverage while letting the optimizer choose the best player
  response via Stockfish + scoring + preferences).
- Transpositions are handled natively: the same position key always maps to
  the same player move and accumulates required opponent replies.
- Illegal moves in the source PGN are a blocking error — the PGN is validated
  before generation starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn

from ..opponent import position_key


@dataclass
class TheoryIndex:
    """Indexed multi-variation theory from ``<name>.source.pgn``."""

    player_moves: dict[str, str] = field(default_factory=dict)
    opponent_main: dict[str, str] = field(default_factory=dict)
    opponent_must_cover: dict[str, list[str]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.player_moves or self.opponent_main or self.opponent_must_cover)

    def __len__(self) -> int:
        return len(set(self.player_moves) | set(self.opponent_must_cover))

    def has_root(self, key: str) -> bool:
        return key in self.player_moves or key in self.opponent_main

    def player_move(self, key: str) -> str | None:
        return self.player_moves.get(key)

    def main_reply(self, key: str) -> str | None:
        return self.opponent_main.get(key)

    def required_replies(self, key: str) -> list[str]:
        return list(self.opponent_must_cover.get(key, ()))


def load_theory(path: Path, *, player: chess.Color | None = None) -> TheoryIndex:
    """Parse a source PGN and build a :class:`TheoryIndex`.

    When ``player`` is specified, player-to-move positions enforce a single
    unambiguous move (conflicting variations raise ``ValueError``), while
    opponent-to-move positions allow multiple required replies (main variation
    first, side variations appended to ``opponent_must_cover``).

    When ``player`` is ``None``, every position enforces a single move.
    Returns an empty :class:`TheoryIndex` when the file does not exist.
    """
    index = TheoryIndex()
    if not path.exists():
        return index

    errors: list[str] = []

    with path.open(encoding="utf-8") as f:
        game_idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            game_idx += 1
            for parse_err in game.errors:
                errors.append(f"game {game_idx}: PGN parse error: {parse_err}")
            _index_game(game, index, errors, game_idx, player=player)

    if errors:
        raise ValueError(
            f"Invalid theory PGN {path.name}:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    return index


def _index_game(
    game: chess.pgn.Game,
    index: TheoryIndex,
    errors: list[str],
    game_idx: int,
    *,
    player: chess.Color | None,
) -> None:
    """Walk a parsed game (mainline first, then variations) and index positions."""
    # Pre-order DFS: process variations in forward order so variations[0] (the
    # main line) is ALWAYS recorded first as opponent_main, and push children
    # in reverse so variations[0] is also descended into first.
    stack: list[tuple[chess.pgn.GameNode, chess.Board]] = [(game, game.board())]

    while stack:
        node, board = stack.pop()
        next_items: list[tuple[chess.pgn.GameNode, chess.Board]] = []
        for child in node.variations:
            move = child.move
            if move not in board.legal_moves:
                errors.append(f"game {game_idx}: illegal move {move.uci()} at FEN {board.fen()}")
                continue
            key = position_key(board)
            uci = move.uci()
            is_player_turn = player is None or board.turn == player
            if is_player_turn:
                existing = index.player_moves.get(key)
                if existing is not None and existing != uci:
                    errors.append(
                        f"game {game_idx}: conflicting theory at {key}: "
                        f"{existing} vs {uci}; one theoretical player move per position is allowed"
                    )
                    continue
                index.player_moves[key] = uci
            else:
                if key not in index.opponent_main:
                    index.opponent_main[key] = uci
                bucket = index.opponent_must_cover.setdefault(key, [])
                if uci not in bucket:
                    bucket.append(uci)
            child_board = board.copy(stack=True)
            child_board.push(move)
            next_items.append((child, child_board))
        for item in reversed(next_items):
            stack.append(item)
