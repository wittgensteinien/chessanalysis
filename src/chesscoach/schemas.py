"""Versioned JSON output schemas.

Every CLI command emitting ``--json`` produces one of these models, each
carrying a ``schema_version`` field. The JSON Schema documents under
``schemas/`` are generated from these models by ``scripts/export_schemas.py``
and committed; a test guarantees they stay in sync.

Versioning policy: bump ``SCHEMA_VERSION`` (semver) whenever an output
shape changes; additive changes bump the minor version, breaking changes
bump the major version.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0.0"

Status = Literal["ok", "warn", "fail"]


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


class CheckResult(BaseModel):
    name: str
    status: Status
    detail: str = ""


class DoctorReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    overall_status: Status
    checks: list[CheckResult]


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------


class MonthSyncResult(BaseModel):
    year: int
    month: int
    status: Literal["ok", "failed", "skipped_already_synced"]
    fetched: int = 0
    inserted: int = 0
    skipped_duplicates: int = 0
    skipped_filtered: int = 0
    error: str | None = None


class SyncReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    site: str = "chess.com"
    player: str = ""  # redacted in agent-facing output
    started_at: str
    finished_at: str
    error: str | None = None  # top-level failure (e.g. archives listing)
    months: list[MonthSyncResult] = Field(default_factory=list)
    total_fetched: int = 0
    total_inserted: int = 0
    total_skipped_duplicates: int = 0
    total_skipped_filtered: int = 0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


class OutcomeCounts(BaseModel):
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    win_rate: float | None = None
    draw_rate: float | None = None
    loss_rate: float | None = None


class EcoStat(BaseModel):
    eco: str
    opening: str | None = None
    games: int
    wins: int
    losses: int
    draws: int
    win_rate: float | None


class RatingBracketStat(BaseModel):
    bracket: str
    games: int
    wins: int
    losses: int
    draws: int
    win_rate: float | None


class RatingPoint(BaseModel):
    month: str  # YYYY-MM
    avg_rating: float
    games: int


class StatsReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    filters: dict[str, object] = Field(default_factory=dict)
    total_games: int
    analyzed_games: int  # games attributed to the configured player
    unattributed_games: int
    overall: OutcomeCounts
    by_color: dict[str, OutcomeCounts]
    by_time_class: dict[str, OutcomeCounts]  # bullet/blitz/rapid/daily kept separate
    openings_by_frequency: list[EcoStat]  # most encountered variations
    openings_by_performance: list[EcoStat]  # best win rate (min sample applied)
    by_opponent_rating: list[RatingBracketStat]
    rating_evolution: list[RatingPoint]


# ---------------------------------------------------------------------------
# privacy-check
# ---------------------------------------------------------------------------


class PrivacyFinding(BaseModel):
    file: str
    kind: str
    # Deliberately describes the *kind* of issue, never the matched value.
    detail: str


class PrivacyReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    repo_root: str
    scope: Literal["tracked", "staged"]
    scanned_files: int
    findings: list[PrivacyFinding] = Field(default_factory=list)
    ok: bool
