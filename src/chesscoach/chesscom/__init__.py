"""Chess.com Published Data API adapter."""

from .client import ChesscomApiError, ChesscomClient
from .ingest import sync_games

__all__ = ["ChesscomApiError", "ChesscomClient", "sync_games"]
