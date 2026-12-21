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

SCHEMA_VERSION = "1.1.0"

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


# ---------------------------------------------------------------------------
# engine / position analysis
# ---------------------------------------------------------------------------


class Score(BaseModel):
    """Evaluation normalized to White's perspective.

    Exactly one of ``cp`` / ``mate`` is set: mate scores are never converted
    to centipawns (they are handled separately everywhere downstream).
    """

    cp: int | None = None  # centipawns, positive = White is better
    mate: int | None = None  # mate in N moves, positive = White mates


class PvLine(BaseModel):
    rank: int
    move_uci: str
    move_san: str
    score: Score
    pv_san: list[str] = Field(default_factory=list)


class PositionAnalysis(BaseModel):
    schema_version: str = SCHEMA_VERSION
    fen: str
    tier: str
    depth: int
    multipv: int
    engine: str
    side_to_move: str  # 'white' | 'black'
    lines: list[PvLine]
    analysed_at: str
    cache_hit: bool = False


class TierResult(BaseModel):
    tier: str
    depth: int
    multipv: int
    positions: int
    total_seconds: float
    ms_per_position: float


class BenchmarkReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    engine: str
    threads: int
    hash_mb: int
    tiers: list[TierResult]


class GameAnalysisSummary(BaseModel):
    game_id: int
    plies_analysed: int
    player_moves_assessed: int
    worst_classification: str
    max_loss_cp: int | None


class AnalyzeReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    engine: str
    tier_mode: str
    ply_limit: int
    games_considered: int
    games_analysed: int
    games_skipped_incremental: int
    positions_analysed: int
    cache_hits: int
    duration_seconds: float
    positions_per_second: float | None
    games: list[GameAnalysisSummary] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# weaknesses
# ---------------------------------------------------------------------------


class ClassificationCounts(BaseModel):
    ok: int = 0
    inaccuracy: int = 0
    mistake: int = 0
    blunder: int = 0
    mate_missed: int = 0
    mate_allowed: int = 0


class EcoWeakness(BaseModel):
    eco: str
    opening: str | None = None
    games: int  # games with at least one assessment in this ECO
    assessments: int
    opening_assessments: int  # ply <= opening_ply_limit
    avg_loss_cp: float | None  # mover perspective, opening phase
    avg_loss_all_cp: float | None
    mistakes_or_worse: int  # mistake + blunder + mate_*
    win_rate: float | None  # empirical results in this ECO (context, not eval)


class PlyBucketWeakness(BaseModel):
    bucket: str  # e.g. '1-10', '11-20', '21-30', '31+'
    assessments: int
    avg_loss_cp: float | None
    mistakes_or_worse: int


class LossPosition(BaseModel):
    fen: str
    eco: str | None
    ply: int
    move_san: str
    best_move_san: str | None
    loss_cp: int | None
    classification: str
    tier: str
    played_month: str  # YYYY-MM


class WeaknessReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    min_games: int
    opening_ply_limit: int
    games_with_assessments: int
    total_assessments: int
    classifications: ClassificationCounts
    avg_loss_cp: float | None
    by_eco: list[EcoWeakness] = Field(default_factory=list)
    by_ply_bucket: list[PlyBucketWeakness] = Field(default_factory=list)
    top_losses: list[LossPosition] = Field(default_factory=list)
