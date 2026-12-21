"""Chess.com Published Data API adapter.

Official documentation:
https://support.chess.com/en/articles/9650547-published-data-api

Key facts verified against the live API (2026-12):
- A descriptive ``User-Agent`` with contact info is required (403 otherwise).
- Sequential requests are unlimited; *parallel* requests may trigger 429.
  This client is strictly sequential and throttled.
- Monthly archives are immutable once the month is complete.
- Games are available as JSON (with embedded PGN) per month.

Graceful degradation: network errors raise ``ChesscomApiError``; callers
decide how to report. No synthetic data is ever substituted.
"""

from __future__ import annotations

import time
from typing import Any, cast
from urllib.parse import quote

import httpx

from .. import __version__

BASE_URL = "https://api.chess.com/pub"
USER_AGENT_PREFIX = f"chesscoach/{__version__}"


class ChesscomApiError(RuntimeError):
    """Raised when the Chess.com API cannot serve a request."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ChesscomClient:
    """Sequential, throttled, retrying client for the Published Data API."""

    def __init__(
        self,
        username: str,
        *,
        user_agent_contact: str = "",
        request_delay: float = 1.0,
        max_retries: int = 4,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not username:
            raise ValueError("a Chess.com username is required")
        self._username = username
        self._delay = max(0.0, request_delay)
        self._max_retries = max(0, max_retries)
        contact = user_agent_contact or "not-configured"
        self._client = httpx.Client(
            base_url=BASE_URL,
            headers={
                "User-Agent": f"{USER_AGENT_PREFIX} (contact: {contact})",
                "Accept": "application/json",
            },
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )
        self._last_request_at = 0.0

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ChesscomClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- low level -----------------------------------------------------------

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self._delay:
            time.sleep(self._delay - elapsed)

    def _get(self, path: str) -> dict[str, Any]:
        url = path if path.startswith("http") else f"{BASE_URL}{path}"
        last_error: ChesscomApiError | None = None
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                response = self._client.get(url)
            except httpx.HTTPError as exc:  # network-level failure
                last_error = ChesscomApiError(f"network error on {path}: {exc}")
                if attempt < self._max_retries:
                    time.sleep(float(2**attempt))
                    continue
                raise last_error from exc
            self._last_request_at = time.monotonic()

            if response.status_code == 200:
                return cast(dict[str, Any], response.json())
            if response.status_code == 404:
                raise ChesscomApiError(f"not found: {path}", status_code=404)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = ChesscomApiError(
                    f"HTTP {response.status_code} on {path}", status_code=response.status_code
                )
                if attempt < self._max_retries:
                    retry_after = response.headers.get("Retry-After", "")
                    wait = float(retry_after) if retry_after.isdigit() else float(2**attempt)
                    time.sleep(wait)
                    continue
                raise last_error
            raise ChesscomApiError(
                f"HTTP {response.status_code} on {path}", status_code=response.status_code
            )
        assert last_error is not None  # pragma: no cover - loop always raises or returns
        raise last_error

    # -- endpoints -----------------------------------------------------------

    def list_archives(self) -> list[str]:
        """URLs of available monthly archives, oldest first."""
        data = self._get(f"/player/{quote(self._username, safe='')}/games/archives")
        archives = data.get("archives", [])
        if not isinstance(archives, list):
            raise ChesscomApiError("unexpected archives payload")
        return [str(item) for item in archives]

    def get_monthly_games(self, year: int, month: int) -> dict[str, Any]:
        """Raw monthly archive payload (``{"games": [...]}``)."""
        if not 1 <= month <= 12:
            raise ValueError(f"invalid month: {month}")
        data = self._get(f"/player/{quote(self._username, safe='')}/games/{year:04d}/{month:02d}")
        if not isinstance(data, dict) or "games" not in data:
            raise ChesscomApiError(f"unexpected payload for {year:04d}-{month:02d}")
        return data

    def get_player_profile(self) -> dict[str, Any]:
        return self._get(f"/player/{quote(self._username, safe='')}")
