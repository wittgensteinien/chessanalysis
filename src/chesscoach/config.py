"""Configuration loading, validation and redaction.

All user-specific values live in ``config.local.toml`` (git-ignored, never
committed). Tracked files must only ever contain fictional placeholders —
see ``config.example.toml``.

Resolution order for the config file path:
1. explicit path passed to the CLI (``--config``)
2. ``CHESSCOACH_CONFIG`` environment variable
3. ``config.local.toml`` in the current working directory

A missing config file is not an error: defaults (non-sensitive) are used and
commands that need personal values report a clear, actionable message.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

CONFIG_FILENAME = "config.local.toml"
ENV_CONFIG_VAR = "CHESSCOACH_CONFIG"
REDACTED = "***redacted***"


class PlayerConfig(BaseModel):
    """Personal identifiers — sensitive, local only."""

    chesscom_username: str = ""
    lichess_username: str = ""  # kept for future use; no Lichess integration yet
    rating: int | None = None  # Chess.com scale
    preferred_openings: list[str] = Field(default_factory=list)
    preferred_style: str = ""


class PathsConfig(BaseModel):
    # Relative paths only. Absolute paths would leak the local machine layout.
    data_dir: str = "data"


class ChesscomApiConfig(BaseModel):
    # Chess.com requires a descriptive User-Agent with contact info (else 403).
    user_agent_contact: str = ""
    request_delay_seconds: float = 1.0
    max_retries: int = 4
    timeout_seconds: float = 30.0


class EngineConfig(BaseModel):
    """Stockfish parameters."""

    stockfish_path: str = "/opt/homebrew/bin/stockfish"
    threads: int = 4
    hash_mb: int = 256
    # Progressive analysis tiers — screening is cheap, deep is reserved for
    # critical positions and final repertoire validation.
    screening_depth: int = 13
    screening_multipv: int = 1
    standard_depth: int = 19
    standard_multipv: int = 3
    deep_depth: int = 22
    deep_multipv: int = 5
    # Opening phase boundary: positions up to this ply are analysed first.
    opening_ply_limit: int = 20
    # Default maximum ply depth of the `analyze` command.
    max_analysis_ply: int = 40
    # Evaluation-loss classification thresholds (centipawns, mover perspective).
    inaccuracy_cp: int = 50
    mistake_cp: int = 150
    blunder_cp: int = 300


class MaiaConfig(BaseModel):
    """Maia-3 human move prediction. NOT an evaluation engine.

    Runs the official maia3-uci engine (CSSLab/maia3, AGPL-3.0) as an external
    subprocess from a dedicated venv, so torch never enters the core project.
    Weights are downloaded from HuggingFace (UofTCSSLab/Maia3-*) into the
    git-ignored cache dir on first use.
    """

    uci_path: str = "data/maia3/venv/bin/maia3-uci"  # executable (dedicated venv)
    model: str = "79m"  # built-in alias: 5m | 23m | 79m (79m = best accuracy)
    checkpoint_path: str = ""  # optional local .pt override (keeps built-in alias config)
    cache_dir: str = "data/maia3/hf"  # HF checkpoint cache (git-ignored)
    device: str = "cpu"  # cpu | mps | cuda
    elo: int = 1500  # side-to-move Elo (UCI SelfElo)
    opponent_elo: int | None = None  # UCI OppoElo; defaults to elo
    multipv: int = 5  # candidate human moves (UCI MultiPV, max 20)
    use_history: bool = True  # --use-uci-history: rebuild history from moves
    temperature: float = 0.0  # 0 = argmax bestmove (deterministic)


class OpponentConfig(BaseModel):
    """Opponent reply estimation blend weights.

    Heuristic prioritization only — components stay separate in the output;
    the blend is a transparent, configurable weighted sum, not a validated
    probability model. Defaults favor personal history (the reactions of the
    player's own opponents), per user preference.
    """

    weight_maia: float = 0.4
    weight_history: float = 0.6
    # Bayesian shrinkage strength for personal history weight when Maia is also
    # present: effective_w_hist = weight_history * n / (n + prior_strength).
    # Prevents 1-game samples from dominating the probability blend. 0 disables.
    history_prior_strength: float = 10.0
    # Geometric rank-decay factor in (0, 1] for Maia candidate ordering.
    maia_rank_decay: float = 0.65
    history_scan_games: int = 200  # most recent games scanned for positions
    history_ply_limit: int = 20  # opening phase depth scanned per game


class RepertoireConfig(BaseModel):
    """Repertoire optimization constraints."""

    learning_budget_positions: int = 50
    max_opening_depth_plies: int = 20
    min_opponent_coverage: float = 0.8
    max_eval_loss_cp: int = 50
    target_rating: int = 1500
    target_time_control: str = "rapid"
    # Scoring weights (transparent formula, see repertoire/scoring.py).
    weight_eval: float = 1.0
    weight_history: float = 1.0
    weight_familiarity: float = 0.5
    weight_complexity: float = 0.3
    # History filters for the optimization (own games).
    history_time_class: str = ""  # "" = use target_time_control
    history_eco: str = ""  # "" = all ECO codes
    history_min_opponent_rating: int = 0
    history_max_opponent_rating: int = 9999
    history_scan_games: int = 500
    history_ply_limit: int = 20
    # Engine tiers: expansion is cheaper, final mainline gets deep validation.
    expansion_tier: str = "standard"
    validation_tier: str = "deep"
    validate_mainline_deep: bool = True  # deep re-check of mainline player moves
    validate_theory_deep: bool = False  # opt-in deep re-check of non-mainline theory moves
    # Opponent reply coverage at each node.
    # Reach-first mode covers replies whose cumulative reach (summing
    # transpositions) meets min_reach_probability, without cutting early at a
    # local min_opponent_coverage cap. Empirical floors guarantee coverage of
    # replies actually faced in personal games.
    reach_first: bool = True
    max_replies_per_node: int = 4
    min_reply_probability: float = 0.02
    min_history_count_to_cover: int = 3  # always cover replies faced >= N times (0 = off)
    # Always cover replies faced >= N times with personal score < 50% (0 = off).
    min_loss_history_count: int = 2
    # Winning threshold: when the evaluation from the player's perspective
    # reaches this centipawn value, the branch is considered won and expansion
    # stops (avoids "engine punishment" lines where Maia replies become
    # unrealistic and evaluations skyrocket). The main move is still recorded
    # with a "winning" comment in the export.
    winning_threshold_cp: int = 300
    # Phase 2 stop criteria: stop expanding side branches when reach
    # probability drops below this threshold (avoids spending budget on
    # anecdotal variations). 0.01 = 1% chance of reaching the position.
    min_reach_probability: float = 0.01
    # Phase 2 max duration in seconds (0 = no limit). Safety valve to
    # prevent unbounded generation time on large graphs.
    max_phase2_duration_seconds: int = 300
    # Default root position for `repertoire generate` (empty = required via CLI).
    root_fen: str = ""


class AppConfig(BaseModel):
    player: PlayerConfig = Field(default_factory=PlayerConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    chesscom_api: ChesscomApiConfig = Field(default_factory=ChesscomApiConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    maia: MaiaConfig = Field(default_factory=MaiaConfig)
    opponent: OpponentConfig = Field(default_factory=OpponentConfig)
    repertoire: RepertoireConfig = Field(default_factory=RepertoireConfig)


# Fields treated as sensitive: redacted in agent-facing output and scanned
# for by `chesscoach privacy-check`. Rating is redacted in output but not
# scanned in files (a bare integer would cause false positives).
SENSITIVE_FIELDS: tuple[tuple[str, str], ...] = (
    ("player", "chesscom_username"),
    ("player", "lichess_username"),
    ("player", "rating"),
    ("chesscom_api", "user_agent_contact"),
)

# Fields scanned in tracked files by privacy-check (string values only).
SCANNED_FIELDS: tuple[tuple[str, str], ...] = (
    ("player", "chesscom_username"),
    ("player", "lichess_username"),
    ("chesscom_api", "user_agent_contact"),
)


def resolve_config_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    env = os.environ.get(ENV_CONFIG_VAR)
    if env:
        return Path(env)
    return Path.cwd() / CONFIG_FILENAME


def load_config(path: Path | None = None) -> tuple[AppConfig, Path]:
    """Load and validate configuration. Missing file -> defaults."""
    resolved = resolve_config_path(path)
    if not resolved.exists():
        return AppConfig(), resolved
    with resolved.open("rb") as fh:
        raw = tomllib.load(fh)
    return AppConfig.model_validate(raw), resolved


def _field_value(config: AppConfig, section: str, field: str) -> Any:
    return getattr(getattr(config, section), field)


def sensitive_values(config: AppConfig) -> list[str]:
    """All non-empty sensitive values (for redaction)."""
    values: list[str] = []
    for section, field in SENSITIVE_FIELDS:
        value = _field_value(config, section, field)
        if value not in (None, "", []):
            values.append(str(value))
    return values


def scanned_values(config: AppConfig) -> list[str]:
    """Sensitive string values to search for in tracked files."""
    values: list[str] = []
    for section, field in SCANNED_FIELDS:
        value = _field_value(config, section, field)
        if isinstance(value, str) and len(value) >= 3:
            values.append(value)
    return values


def redaction_map(config: AppConfig, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Mapping of sensitive string -> replacement, for output redaction."""
    mapping = {value: REDACTED for value in sensitive_values(config)}
    if extra:
        mapping.update(extra)
    # Longest first so overlapping values redact completely.
    return dict(sorted(mapping.items(), key=lambda kv: len(kv[0]), reverse=True))


def redact_text(text: str, mapping: dict[str, str]) -> str:
    for value, replacement in mapping.items():
        if value:
            text = text.replace(value, replacement)
    return text


def redacted_config_dict(config: AppConfig) -> dict[str, Any]:
    """Config as a dict, with sensitive fields masked. Safe for JSON output."""
    data = config.model_dump()
    for section, field in SENSITIVE_FIELDS:
        if data[section].get(field) not in (None, "", []):
            data[section][field] = REDACTED
    return data
