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

SCHEMA_VERSION = "1.6.0"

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


# ---------------------------------------------------------------------------
# Maia-3 human move prediction
# ---------------------------------------------------------------------------


class Wdl(BaseModel):
    """Win/draw/loss in permille — Maia value-head human outcome prediction.

    Perspective is the SIDE TO MOVE (UCI convention, raw engine output).
    NOT an objective engine evaluation: these are predicted human game
    outcomes for the candidate line.
    """

    win: int
    draw: int
    loss: int
    perspective: str = "side_to_move"


class MaiaCandidate(BaseModel):
    rank: int  # ordered by policy probability (descending)
    move_uci: str
    move_san: str
    wdl: Wdl | None = None
    # win−loss permille difference from the side-to-move perspective.
    # GUI-compat score derived from the value head — NOT centipawns.
    maia_score: int | None = None


class MaiaPrediction(BaseModel):
    schema_version: str = SCHEMA_VERSION
    fen: str
    elo: int  # side-to-move Elo (SelfElo)
    opponent_elo: int  # OppoElo
    model: str  # e.g. 'maia3-79m'
    device: str
    engine: str  # 'Maia3'
    candidates: list[MaiaCandidate] = Field(default_factory=list)
    best_move_uci: str | None = None
    best_move_san: str | None = None
    history_plies: int = 0  # move history provided to the model
    note: str = (
        "Human move prediction (Maia-3 policy/value heads), side-to-move perspective. "
        "Candidates are ordered by policy probability; absolute probabilities are not "
        "exposed by the UCI interface in this release. WDL = predicted human game "
        "outcome (permille, side to move); maia_score = win−loss difference, NOT "
        "centipawns. Never mix with Stockfish evaluations."
    )
    analysed_at: str
    cache_hit: bool = False


# ---------------------------------------------------------------------------
# Opponent reply estimation
# ---------------------------------------------------------------------------


class OpponentReply(BaseModel):
    uci: str
    san: str
    # Components kept strictly separate — never merged silently.
    maia: MaiaCandidate | None = None
    history_count: int = 0  # times the side to move played this move in own games
    history_results: dict[str, int] = Field(default_factory=dict)  # win/draw/loss
    encounter_probability: float | None = None  # heuristic blend (see notes)


class OpponentReplyReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    fen: str
    side_to_move: str  # 'white' | 'black'
    elo: int  # Maia Elo used for the prediction component
    sources: list[str] = Field(default_factory=list)  # contributing sources
    weights: dict[str, float] = Field(default_factory=dict)  # blend weights applied
    replies: list[OpponentReply] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Repertoire optimization
# ---------------------------------------------------------------------------


class RepertoireMove(BaseModel):
    uci: str
    san: str
    probability: float | None = None  # encounter probability (Black replies); 1.0 mainline
    eval_cp: int | None = None  # White POV after the move; None when mate
    eval_mate: int | None = None  # mate in N (positive = White mates)
    # 'stockfish' | 'history' | 'preference' | 'history+stockfish' for player
    # moves; 'maia-rank-heuristic' | 'history' | 'maia-rank-heuristic+history'
    # for opponent replies. NEVER bare 'maia': absolute Maia policy
    # probabilities are not exposed by UCI — only a documented rank-decay
    # heuristic over the candidate ordering is available.
    source: str = ""
    hist_count: int = 0  # times played at this position in own games
    hist_win_rate: float | None = None  # own results with this move (mover perspective)


class RepertoireNode(BaseModel):
    position_key: str  # 4-field FEN (transposition-deduplicated)
    fen: str
    ply: int  # depth from root
    side_to_move: str  # 'white' | 'black'
    priority: float  # reach probability from root
    expanded: bool = False
    budget_limited: bool = False  # expansion cut short by the learning budget
    main_move: RepertoireMove | None = None  # recommended move (player nodes)
    alternatives: list[RepertoireMove] = Field(default_factory=list)  # evaluated, not chosen
    replies: list[RepertoireMove] = Field(default_factory=list)  # covered opponent replies
    main_reply_uci: str | None = None  # theoretical/main reply (opponent nodes)
    uncovered_replies: list[RepertoireMove] = Field(default_factory=list)  # beyond budget/depth
    coverage: float | None = None  # covered probability mass (Black nodes)
    children: list[str] = Field(default_factory=list)  # position keys


class DeepValidationEntry(BaseModel):
    """Deep-tier re-check of one mainline White decision."""

    position_key: str
    fen: str
    main_move_san: str
    deep_best_san: str | None = None
    eval_cp: int | None = None  # main move evaluation, White POV; None when mate
    eval_mate: int | None = None
    loss_cp: float | None = None  # vs deep best (mate compared as ±10000cp)
    ok: bool = True


class RepertoireReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    name: str
    root_fen: str
    player_color: str = "white"  # repertoire owner: side to move at the root
    budget_positions: int
    max_depth_plies: int
    nodes: list[RepertoireNode] = Field(default_factory=list)
    total_positions: int = 0
    # Learning-budget accounting (schema 1.5.0):
    # only unique player-to-move positions with a recommended move consume
    # the budget — opponent nodes are free (the player does not choose them).
    trainable_positions: int = 0  # unique player nodes with main_move set
    covered_replies: int = 0  # opponent replies with a subsequent player move
    incomplete_branches: int = 0  # covered replies demoted: child never expanded
    main_line_san: list[str] = Field(default_factory=list)
    min_coverage: float | None = None
    avg_coverage: float | None = None
    engine: str = ""
    maia_elo: int = 0
    expansion_tier: str = ""
    deep_validation: list[DeepValidationEntry] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    kind: str  # 'illegal_move' | 'fen_mismatch' | 'budget_exceeded' | 'coverage_low' | 'eval_loss'
    detail: str
    position_key: str | None = None


class RepertoireValidationReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    repertoire_name: str
    ok: bool
    positions_checked: int = 0
    moves_checked: int = 0
    budget_ok: bool = True
    coverage_ok: bool = True
    eval_ok: bool = True
    min_coverage: float | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)


class InBookDepthMetric(BaseModel):
    """Probability / empirical rate of staying in the repertoire at ply N."""

    plies: int
    inbook_model: float
    history_global_count: int = 0
    history_global_rate: float | None = None
    history_conditional_count: int = 0
    history_conditional_total: int = 0
    history_conditional_rate: float | None = None


class AuditExitEntry(BaseModel):
    """An uncovered opponent reply observed in real games."""

    ply: int
    context_san: str
    move_san: str
    position_key: str
    games: int
    wins: int
    draws: int
    losses: int
    score_rate: float
    in_uncovered_replies: bool = False


class AuditDeviationEntry(BaseModel):
    """A position where the player deviated from their own repertoire."""

    ply: int
    context_san: str
    played_san: str
    recommended_san: str
    position_key: str
    games: int
    wins: int
    draws: int
    losses: int
    score_rate: float


class LowReachCardEntry(BaseModel):
    """A trainable card with ultra-low reach and zero personal games."""

    ply: int
    move_san: str
    position_key: str
    priority: float
    source: str


class RepertoireAuditReport(BaseModel):
    """Structured comparison of a stored repertoire against real imported games.

    Keeps model metrics (InBook_model) strictly separate from empirical metrics
    (InBook_history). Contains aggregate statistics only — no usernames or raw
    game records.
    """

    schema_version: str = SCHEMA_VERSION
    generated_at: str
    repertoire_name: str
    player_color: str
    trainable_positions: int
    total_positions: int
    covered_replies: int
    incomplete_branches: int
    time_class_filter: str | None = None
    games_scanned: int = 0
    games_reaching_root: int = 0
    exits_opponent_uncovered: int = 0
    exits_player_deviated: int = 0
    stayed_in_book: int = 0
    depths: list[InBookDepthMetric] = Field(default_factory=list)
    top_uncovered_exits: list[AuditExitEntry] = Field(default_factory=list)
    top_player_deviations: list[AuditDeviationEntry] = Field(default_factory=list)
    low_reach_cards: list[LowReachCardEntry] = Field(default_factory=list)
    high_reach_zero_coverage_leaves: int = 0
    notes: list[str] = Field(default_factory=list)
