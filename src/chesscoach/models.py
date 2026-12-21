"""Internal domain models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

Result = Literal["1-0", "0-1", "1/2-1/2"]
PlayerResult = Literal["win", "loss", "draw"]
Color = Literal["white", "black"]

VALID_RESULTS: frozenset[str] = frozenset({"1-0", "0-1", "1/2-1/2"})


class GameRecord(BaseModel):
    """A single imported game, ready for SQLite insertion."""

    site: str
    external_id: str
    url: str | None = None
    played_at: datetime
    time_class: str | None = None
    time_control: str | None = None
    rated: bool = False
    game_type: str | None = None
    white_username: str | None = None
    black_username: str | None = None
    white_rating: int | None = None
    black_rating: int | None = None
    result: Result
    eco: str | None = None
    opening: str | None = None
    player_color: Color | None = None
    player_result: PlayerResult | None = None
    pgn: str
    raw_json: str

    @property
    def year(self) -> int:
        return self.played_at.year

    @property
    def month(self) -> int:
        return self.played_at.month


def result_for_color(result: str, color: Color) -> PlayerResult:
    """Convert a PGN-perspective result to a player-perspective outcome."""
    if result == "1/2-1/2":
        return "draw"
    white_won = result == "1-0"
    if color == "white":
        return "win" if white_won else "loss"
    return "loss" if white_won else "win"
