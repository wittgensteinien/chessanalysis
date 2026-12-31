"""Command-line interface (Typer).

Every command supports ``--json`` for machine-readable output. Output is
redacted by default (values from ``config.local.toml`` and local machine
identifiers are masked) so that an external coding agent can safely inspect
it; pass ``--no-redact`` for local, unmasked output.

Exit codes: 0 = success, 1 = check failed / privacy findings, 2 = usage or
configuration error.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import typer
from pydantic import BaseModel

from . import __version__
from .config import (
    AppConfig,
    load_config,
    redact_text,
    redacted_config_dict,
    redaction_map,
)
from .db import db_path_for, session
from .privacy import PrivacyError, machine_identifiers, scan_repo
from .schemas import CheckResult, DoctorReport, EcoStat, OutcomeCounts
from .stats import compute_stats

app = typer.Typer(
    name="chesscoach",
    help="Personalized opening repertoires from your own games, adapted to your level.",
    no_args_is_help=True,
    add_completion=False,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


@app.callback()
def main(
    ctx: typer.Context,
    config: Path | None = typer.Option(
        None, "--config", help="Path to the local config file (default: ./config.local.toml)."
    ),
) -> None:
    # Engine subprocess stderr (checkpoint loading, HF notices) is echoed by
    # python-chess at WARNING level — suppress it for clean CLI output.
    # Real failures still surface as EngineError exceptions.
    import logging

    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    ctx.obj = {"config_path": config}


def _load(ctx: typer.Context) -> tuple[AppConfig, Path]:
    config_path = (ctx.obj or {}).get("config_path")
    return load_config(config_path)


def _data_dir(config: AppConfig) -> Path:
    return Path(config.paths.data_dir)


def _redact(text: str, config: AppConfig, enabled: bool) -> str:
    if not enabled:
        return text
    return redact_text(text, redaction_map(config, machine_identifiers()))


def _emit(
    payload: BaseModel | dict[str, object], config: AppConfig, as_json: bool, redact: bool
) -> None:
    """Print a report as JSON (redacted by default) or raise if not JSON."""
    data = payload.model_dump() if isinstance(payload, BaseModel) else payload
    text = json.dumps(data, indent=2, ensure_ascii=False)
    typer.echo(_redact(text, config, redact))


def _echo(text: str, config: AppConfig, redact: bool) -> None:
    typer.echo(_redact(text, config, redact))


def _parse_month(value: str) -> tuple[int, int]:
    try:
        year_str, month_str = value.split("-")
        year, month = int(year_str), int(month_str)
        if not 1 <= month <= 12:
            raise ValueError
        return year, month
    except ValueError:
        raise typer.BadParameter(f"invalid month {value!r}, expected YYYY-MM") from None


def _pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "n/a"


def _outcome_line(label: str, outcome: OutcomeCounts) -> str:
    return (
        f"  {label:<22} games={outcome.games:<5} W={outcome.wins:<4} D={outcome.draws:<4} "
        f"L={outcome.losses:<4} win={_pct(outcome.win_rate)}"
    )


def _eco_line(stat: EcoStat) -> str:
    opening = (stat.opening or "")[:40]
    return f"  {stat.eco:<6} {opening:<42} games={stat.games:<4} win={_pct(stat.win_rate)}"


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


@app.command()
def doctor(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    offline: bool = typer.Option(False, "--offline", help="Skip network checks."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Check the local environment: Python, dependencies, config, data dir, engines."""
    config, config_path = _load(ctx)
    redact = not no_redact
    checks: list[CheckResult] = []

    def add(name: str, status: Literal["ok", "warn", "fail"], detail: str = "") -> None:
        checks.append(CheckResult(name=name, status=status, detail=detail))

    # Python version
    ok = sys.version_info >= (3, 12)
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    add("python", "ok" if ok else "fail", f"{version} (>=3.12 required)")

    # Core dependencies
    versions: list[str] = []
    missing: list[str] = []
    for module in ("chess", "typer", "pydantic", "httpx"):
        try:
            imported = __import__(module)
            versions.append(f"{module}={getattr(imported, '__version__', '?')}")
        except ImportError:
            missing.append(module)
    add(
        "dependencies",
        "fail" if missing else "ok",
        "missing: " + ", ".join(missing) if missing else ", ".join(versions),
    )

    # Config file
    if config_path.exists():
        add("config", "ok", f"loaded from {config_path.name}")
    else:
        add(
            "config",
            "warn",
            f"{config_path.name} not found; using defaults. "
            "Copy config.example.toml to config.local.toml and edit it (git-ignored).",
        )

    # Data directory
    data_dir = _data_dir(config)
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        add("data_dir", "ok", str(data_dir))
    except OSError as exc:
        add("data_dir", "fail", f"cannot create {data_dir}: {exc}")

    # Database
    try:
        with session(db_path_for(data_dir)):
            pass
        add("database", "ok", str(db_path_for(data_dir)))
    except Exception as exc:  # noqa: BLE001 - report any storage failure
        add("database", "fail", f"cannot initialize SQLite database: {exc}")

    # Stockfish
    stockfish = config.engine.stockfish_path
    resolved = stockfish if Path(stockfish).exists() else shutil.which("stockfish")
    if resolved:
        version = ""
        try:
            proc = subprocess.run(
                [resolved, "--help"], capture_output=True, text=True, timeout=10, check=False
            )
            version = proc.stdout.splitlines()[0] if proc.stdout else ""
        except (OSError, subprocess.SubprocessError):
            pass
        add("stockfish", "ok", version or resolved)
    else:
        add(
            "stockfish",
            "warn",
            f"not found at {stockfish}",
        )

    # Maia-3
    maia_uci = Path(config.maia.uci_path)
    if maia_uci.exists():
        add("maia", "ok", f"{config.maia.model} via {config.maia.uci_path} ({config.maia.device})")
    else:
        add(
            "maia",
            "warn",
            f"maia3-uci not found at {config.maia.uci_path}",
        )

    # Network
    if offline:
        add("network", "warn", "skipped (--offline)")
    else:
        try:
            import httpx

            with httpx.Client(timeout=5.0) as client:
                client.get("https://api.chess.com/")
            add("network", "ok", "api.chess.com reachable")
        except Exception as exc:  # noqa: BLE001
            add("network", "warn", f"api.chess.com unreachable: {exc.__class__.__name__}")

    # Git repository + ignore rules
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True
    )
    if inside.returncode == 0:
        add("git", "ok", "inside a git repository")
        if config_path.exists():
            ignored = subprocess.run(
                ["git", "check-ignore", config_path.name], capture_output=True, text=True
            )
            if ignored.returncode == 0:
                add("gitignore", "ok", f"{config_path.name} is git-ignored")
            else:
                add(
                    "gitignore",
                    "fail",
                    f"{config_path.name} is NOT git-ignored — fix .gitignore now",
                )
    else:
        add("git", "warn", "not a git repository")

    overall = "ok"
    if any(c.status == "fail" for c in checks):
        overall = "fail"
    elif any(c.status == "warn" for c in checks):
        overall = "warn"

    report = DoctorReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        overall_status=overall,  # type: ignore[arg-type]
        checks=checks,
    )

    if json_output:
        _emit(report, config, True, redact)
    else:
        _echo(f"chesscoach {__version__} — doctor", config, redact)
        for check in checks:
            _echo(f"[{check.status}] {check.name}: {check.detail}", config, redact)
        _echo(f"overall: {overall}", config, redact)

    if overall == "fail":
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------


@app.command()
def sync(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    from_month: str | None = typer.Option(None, "--from-month", help="First month, YYYY-MM."),
    to_month: str | None = typer.Option(None, "--to-month", help="Last month, YYYY-MM."),
    limit: int | None = typer.Option(None, "--limit", help="Only the N most recent months."),
    time_class: list[str] | None = typer.Option(
        None, "--time-class", help="Filter: bullet, blitz, rapid, daily (repeatable)."
    ),
    rated: bool | None = typer.Option(
        None, "--rated/--no-rated", help="Filter rated (or casual-only) games."
    ),
    force: bool = typer.Option(False, "--force", help="Re-fetch already synced months."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Synchronize Chess.com games into the local SQLite database (incremental)."""
    from .chesscom import sync_games

    config, _ = _load(ctx)
    redact = not no_redact
    data_dir = _data_dir(config)

    try:
        report = sync_games(
            config,
            db_path_for(data_dir),
            from_month=_parse_month(from_month) if from_month else None,
            to_month=_parse_month(to_month) if to_month else None,
            limit_months=limit,
            time_classes=list(time_class) if time_class else None,
            rated=rated,
            force=force,
            raw_dir=data_dir / "games" / "chesscom",
        )
    except ValueError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
    else:
        _echo(f"sync — {report.site}", config, redact)
        if report.error:
            _echo(f"  error: {report.error}", config, redact)
        for month in report.months:
            if month.status == "ok":
                _echo(
                    f"  {month.year:04d}-{month.month:02d}: fetched={month.fetched} "
                    f"inserted={month.inserted} duplicates={month.skipped_duplicates} "
                    f"filtered={month.skipped_filtered}",
                    config,
                    redact,
                )
            else:
                _echo(
                    f"  {month.year:04d}-{month.month:02d}: {month.status} {month.error or ''}",
                    config,
                    redact,
                )
        _echo(
            f"total: fetched={report.total_fetched} inserted={report.total_inserted} "
            f"duplicates={report.total_skipped_duplicates} "
            f"filtered={report.total_skipped_filtered}",
            config,
            redact,
        )

    if report.error or any(m.status == "failed" for m in report.months):
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


@app.command()
def stats(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    time_class: str | None = typer.Option(None, "--time-class", help="bullet|blitz|rapid|daily."),
    color: str | None = typer.Option(None, "--color", help="white|black."),
    rated: bool | None = typer.Option(
        None, "--rated/--no-rated", help="Rated games only (or casual)."
    ),
    from_date: str | None = typer.Option(None, "--from-date", help="YYYY-MM-DD."),
    to_date: str | None = typer.Option(None, "--to-date", help="YYYY-MM-DD."),
    top: int = typer.Option(10, "--top", help="Number of openings to list."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Descriptive statistics over imported games (frequency vs performance)."""
    config, _ = _load(ctx)
    redact = not no_redact
    db_path = db_path_for(_data_dir(config))

    if color and color not in ("white", "black"):
        raise typer.BadParameter("--color must be 'white' or 'black'")

    report = compute_stats(
        db_path,
        time_class=time_class,
        color=color,
        rated=rated,
        from_date=from_date,
        to_date=to_date,
        top_n=top,
    )

    if json_output:
        _emit(report, config, True, redact)
        return

    _echo(f"games: {report.total_games} total, {report.analyzed_games} analyzed", config, redact)
    if report.unattributed_games:
        _echo(f"  (unattributed: {report.unattributed_games})", config, redact)
    _echo("overall:", config, redact)
    _echo(_outcome_line("all", report.overall), config, redact)
    _echo("by color:", config, redact)
    for name, outcome in report.by_color.items():
        _echo(_outcome_line(name, outcome), config, redact)
    _echo("by time class (kept separate):", config, redact)
    for name, outcome in report.by_time_class.items():
        _echo(_outcome_line(name, outcome), config, redact)
    _echo("openings by frequency:", config, redact)
    for eco_stat in report.openings_by_frequency:
        _echo(_eco_line(eco_stat), config, redact)
    _echo("openings by performance (min sample):", config, redact)
    for eco_stat in report.openings_by_performance:
        _echo(_eco_line(eco_stat), config, redact)
    _echo("by opponent rating:", config, redact)
    for bracket_stat in report.by_opponent_rating:
        _echo(
            f"  {bracket_stat.bracket:<12} games={bracket_stat.games:<4} "
            f"W={bracket_stat.wins:<3} D={bracket_stat.draws:<3} "
            f"L={bracket_stat.losses:<3} win={_pct(bracket_stat.win_rate)}",
            config,
            redact,
        )
    _echo("rating evolution (monthly average):", config, redact)
    for point in report.rating_evolution:
        _echo(f"  {point.month}: {point.avg_rating} ({point.games} games)", config, redact)


# ---------------------------------------------------------------------------
# privacy-check
# ---------------------------------------------------------------------------


@app.command("privacy-check")
def privacy_check(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    staged: bool = typer.Option(False, "--staged", help="Scan only staged files (pre-commit)."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Audit tracked/staged files for personal data, credentials and local paths."""
    config, _ = _load(ctx)
    redact = not no_redact
    try:
        report = scan_repo(Path.cwd(), config, staged_only=staged)
    except PrivacyError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
    else:
        _echo(
            f"privacy-check ({report.scope}) — {report.scanned_files} files scanned", config, redact
        )
        if report.ok:
            _echo("OK: no findings", config, redact)
        else:
            for finding in report.findings:
                _echo(
                    f"[finding] {finding.file}: {finding.kind} — {finding.detail}", config, redact
                )

    if not report.ok:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


config_app = typer.Typer(
    help="Inspect the effective (redacted) configuration.", no_args_is_help=True
)
app.add_typer(config_app, name="config")


@config_app.command("show")
def config_show(
    ctx: typer.Context,
    json_output: bool = typer.Option(
        True, "--json/--toml", help="JSON (default) or TOML-like output."
    ),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Show the effective configuration with sensitive values masked."""
    config, config_path = _load(ctx)
    redact = not no_redact
    data = redacted_config_dict(config) if redact else config.model_dump()
    data["_config_file"] = config_path.name
    data["_version"] = __version__
    if json_output:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        for section, values in data.items():
            typer.echo(f"[{section}]")
            if isinstance(values, dict):
                for key, value in values.items():
                    typer.echo(f"{key} = {value!r}")


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    limit: int | None = typer.Option(None, "--limit", help="Max games (most recent first)."),
    ply_limit: int | None = typer.Option(None, "--ply-limit", help="Max ply depth per game."),
    tier: str = typer.Option("auto", "--tier", help="auto|screening|standard|deep."),
    force: bool = typer.Option(False, "--force", help="Re-analyse already analysed games."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Analyse imported games with Stockfish (progressive tiers, incremental)."""
    from typing import cast

    from .engine.analyzer import TierMode, analyze_games
    from .engine.stockfish import EngineUnavailableError

    config, _ = _load(ctx)
    redact = not no_redact
    if tier not in ("auto", "screening", "standard", "deep"):
        raise typer.BadParameter("--tier must be one of: auto, screening, standard, deep")
    try:
        report = analyze_games(
            config,
            db_path_for(_data_dir(config)),
            limit=limit,
            ply_limit=ply_limit,
            tier_mode=cast(TierMode, tier),
            force=force,
        )
    except EngineUnavailableError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
    else:
        _echo(f"analyze — {report.engine} (tier mode: {report.tier_mode})", config, redact)
        for game in report.games:
            _echo(
                f"  game {game.game_id}: plies={game.plies_analysed} "
                f"assessed={game.player_moves_assessed} worst={game.worst_classification} "
                f"max_loss={game.max_loss_cp}",
                config,
                redact,
            )
        throughput = (
            f" · {report.positions_per_second} pos/s" if report.positions_per_second else ""
        )
        _echo(
            f"games: {report.games_analysed}/{report.games_considered} analysed "
            f"({report.games_skipped_incremental} skipped incremental) · "
            f"positions={report.positions_analysed} · cache_hits={report.cache_hits} · "
            f"{report.duration_seconds}s{throughput}",
            config,
            redact,
        )


# ---------------------------------------------------------------------------
# weaknesses
# ---------------------------------------------------------------------------


@app.command()
def weaknesses(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    min_games: int = typer.Option(3, "--min-games", help="Min games per ECO to be listed."),
    top: int = typer.Option(10, "--top", help="Number of top loss positions to list."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Recurring weakness report over analysed games (player moves only)."""
    from .weaknesses import compute_weaknesses

    config, _ = _load(ctx)
    redact = not no_redact
    report = compute_weaknesses(
        db_path_for(_data_dir(config)),
        min_games=min_games,
        opening_ply_limit=config.engine.opening_ply_limit,
        top_n=top,
    )

    if json_output:
        _emit(report, config, True, redact)
        return

    _echo(
        f"weaknesses — {report.total_assessments} assessments over "
        f"{report.games_with_assessments} games (min {report.min_games} games/ECO)",
        config,
        redact,
    )
    c = report.classifications
    _echo(
        f"classifications: ok={c.ok} inaccuracy={c.inaccuracy} mistake={c.mistake} "
        f"blunder={c.blunder} mate_missed={c.mate_missed} mate_allowed={c.mate_allowed} · "
        f"avg_loss={report.avg_loss_cp}cp",
        config,
        redact,
    )
    _echo("by ECO (recurring, opening phase avg loss):", config, redact)
    for eco in report.by_eco:
        _echo(
            f"  {eco.eco:<6} games={eco.games:<4} opening_assess={eco.opening_assessments:<4} "
            f"avg_opening_loss={eco.avg_loss_cp}cp mistakes+={eco.mistakes_or_worse} "
            f"win_rate={_pct(eco.win_rate)}",
            config,
            redact,
        )
    _echo("by game phase:", config, redact)
    for bucket in report.by_ply_bucket:
        _echo(
            f"  ply {bucket.bucket:<6} assessments={bucket.assessments:<4} "
            f"avg_loss={bucket.avg_loss_cp}cp mistakes+={bucket.mistakes_or_worse}",
            config,
            redact,
        )
    _echo("top loss positions:", config, redact)
    for pos in report.top_losses:
        _echo(
            f"  {pos.played_month} ply={pos.ply:<3} {pos.classification:<12} "
            f"loss={pos.loss_cp}cp played={pos.move_san} best={pos.best_move_san} eco={pos.eco}",
            config,
            redact,
        )


# ---------------------------------------------------------------------------
# position
# ---------------------------------------------------------------------------

position_app = typer.Typer(help="Single-position operations.", no_args_is_help=True)
app.add_typer(position_app, name="position")


@position_app.command("analyze")
def position_analyze(
    ctx: typer.Context,
    fen: str = typer.Option(..., "--fen", help="Position in FEN notation."),
    tier: str = typer.Option("standard", "--tier", help="screening|standard|deep."),
    depth: int | None = typer.Option(None, "--depth", help="Override tier depth."),
    multipv: int | None = typer.Option(None, "--multipv", help="Override tier MultiPV."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Analyse a single position with Stockfish (cached by FEN+engine+params)."""
    import chess

    from .engine.stockfish import (
        TIER_NAMES,
        EngineUnavailableError,
        StockfishEngine,
        tier_params,
    )

    config, _ = _load(ctx)
    redact = not no_redact
    if tier not in TIER_NAMES:
        raise typer.BadParameter(f"--tier must be one of: {', '.join(TIER_NAMES)}")
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise typer.BadParameter(f"invalid FEN: {exc}") from None

    with session(db_path_for(_data_dir(config))) as conn:
        engine = StockfishEngine(config.engine, conn)
        try:
            if depth is not None or multipv is not None:
                base_depth, base_multipv = tier_params(config.engine, tier)
                analysis = engine.analyse(
                    board,
                    depth=depth if depth is not None else base_depth,
                    multipv=multipv if multipv is not None else base_multipv,
                    tier=tier,
                )
            else:
                analysis = engine.analyse_tier(board, tier)
        except EngineUnavailableError as exc:
            _echo(f"error: {exc}", config, redact)
            raise typer.Exit(code=2) from None
        finally:
            engine.close()

    if json_output:
        _emit(analysis, config, True, redact)
        return
    cache_label = "cache hit" if analysis.cache_hit else "fresh"
    _echo(
        f"position — {analysis.engine} depth={analysis.depth} "
        f"multipv={analysis.multipv} ({cache_label})",
        config,
        redact,
    )
    for line in analysis.lines:
        score = (
            f"mate in {line.score.mate}" if line.score.mate is not None else f"{line.score.cp}cp"
        )
        _echo(
            f"  {line.rank}. {line.move_san:<8} {score:>12}  pv: {' '.join(line.pv_san)}",
            config,
            redact,
        )


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------

engine_app = typer.Typer(help="Engine operations.", no_args_is_help=True)
app.add_typer(engine_app, name="engine")


@engine_app.command("benchmark")
def engine_benchmark(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    positions: int = typer.Option(3, "--positions", help="Positions timed per tier (max 4)."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Benchmark analysis tiers on this machine (cache disabled)."""
    from .engine.analyzer import run_benchmark
    from .engine.stockfish import EngineUnavailableError

    config, _ = _load(ctx)
    redact = not no_redact
    positions = max(1, min(positions, 4))
    try:
        report = run_benchmark(config, db_path_for(_data_dir(config)), positions_per_tier=positions)
    except EngineUnavailableError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
        return
    _echo(
        f"benchmark — {report.engine} threads={report.threads} hash={report.hash_mb}MB",
        config,
        redact,
    )
    for tier in report.tiers:
        _echo(
            f"  {tier.tier:<10} depth={tier.depth:<3} multipv={tier.multipv} "
            f"positions={tier.positions} total={tier.total_seconds}s "
            f"({tier.ms_per_position} ms/position)",
            config,
            redact,
        )


# ---------------------------------------------------------------------------
# position predict — Maia-3 human move prediction
# ---------------------------------------------------------------------------


@position_app.command("predict")
def position_predict(
    ctx: typer.Context,
    fen: str = typer.Option(..., "--fen", help="Position in FEN notation."),
    elo: int | None = typer.Option(None, "--elo", help="Side-to-move Elo (SelfElo)."),
    opponent_elo: int | None = typer.Option(None, "--opponent-elo", help="OppoElo."),
    multipv: int | None = typer.Option(None, "--multipv", help="Candidate moves (1-20)."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Predict likely HUMAN moves with Maia-3 (not an evaluation engine)."""
    import chess

    from .maia.client import MaiaEngine, MaiaUnavailableError

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise typer.BadParameter(f"invalid FEN: {exc}") from None

    maia_config = config.maia.model_copy(
        update={
            "elo": elo if elo is not None else config.maia.elo,
            "opponent_elo": opponent_elo,
            "multipv": multipv if multipv is not None else config.maia.multipv,
        }
    )
    with session(db_path_for(_data_dir(config))) as conn:
        try:
            with MaiaEngine(maia_config, conn) as maia:
                prediction = maia.predict(board)
        except MaiaUnavailableError as exc:
            _echo(f"error: {exc}", config, redact)
            raise typer.Exit(code=2) from None

    if json_output:
        _emit(prediction, config, True, redact)
        return
    _echo(
        f"maia predict — {prediction.model} elo={prediction.elo} "
        f"device={prediction.device} ({'cache hit' if prediction.cache_hit else 'fresh'})",
        config,
        redact,
    )
    _echo("human move prediction — NOT an objective evaluation", config, redact)
    for candidate in prediction.candidates:
        wdl = candidate.wdl
        wdl_str = f"wdl {wdl.win}/{wdl.draw}/{wdl.loss}‰" if wdl is not None else "wdl n/a"
        _echo(
            f"  {candidate.rank}. {candidate.move_san:<8} {wdl_str:<24} "
            f"maia_score={candidate.maia_score}",
            config,
            redact,
        )


# ---------------------------------------------------------------------------
# opponent replies — combined estimation
# ---------------------------------------------------------------------------


@app.command()
def opponent(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    fen: str = typer.Option(..., "--fen", help="Position in FEN notation."),
    elo: int | None = typer.Option(None, "--elo", help="Side-to-move Elo for Maia."),
    multipv: int | None = typer.Option(None, "--multipv", help="Maia candidate moves."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Estimate likely replies: Maia-3 + personal history (components separate)."""
    import chess

    from .opponent import estimate_replies

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise typer.BadParameter(f"invalid FEN: {exc}") from None

    report = estimate_replies(
        config,
        db_path_for(_data_dir(config)),
        board,
        elo=elo,
        multipv=multipv,
    )

    if json_output:
        _emit(report, config, True, redact)
        return
    _echo(
        f"opponent replies — side to move: {report.side_to_move} · sources: "
        f"{', '.join(report.sources) or 'none'}",
        config,
        redact,
    )
    for note in report.notes:
        _echo(f"  note: {note}", config, redact)
    for reply in report.replies:
        parts = [f"  {reply.san:<8}"]
        if reply.maia is not None:
            parts.append(f"maia_rank={reply.maia.rank}")
        if reply.history_count:
            parts.append(f"history={reply.history_count}")
        parts.append(f"p={reply.encounter_probability}")
        _echo(" ".join(parts), config, redact)


# ---------------------------------------------------------------------------
# repertoire
# ---------------------------------------------------------------------------

repertoire_app = typer.Typer(
    help="Repertoire optimization under a learning budget.", no_args_is_help=True
)
app.add_typer(repertoire_app, name="repertoire")


@repertoire_app.command("generate")
def repertoire_generate(
    ctx: typer.Context,
    name: str = typer.Option("default", "--name", help="Repertoire name (stored locally)."),
    root_fen: str | None = typer.Option(
        None, "--root-fen", help="Root position FEN (default: repertoire.root_fen)."
    ),
    budget: int | None = typer.Option(
        None, "--budget", help="Learning budget: max unique positions."
    ),
    depth: int | None = typer.Option(None, "--depth", help="Max opening depth in plies."),
    history_eco: str | None = typer.Option(
        None,
        "--history-eco",
        help="ECO prefix filter for own-game history (comma-separated, e.g. 'B2' or 'A4,E').",
    ),
    history_time_class: str | None = typer.Option(
        None,
        "--history-time-class",
        help="Time class filter for history (bullet/blitz/rapid/daily, or 'any').",
    ),
    history_scan_games: int | None = typer.Option(
        None, "--history-scan-games", help="Max own games scanned for history."
    ),
    max_replies_per_node: int | None = typer.Option(
        None,
        "--max-replies-per-node",
        help="Override repertoire.max_replies_per_node for this run only.",
    ),
    min_reach_probability: float | None = typer.Option(
        None,
        "--min-reach-probability",
        help="Override repertoire.min_reach_probability for this run only.",
    ),
    max_phase2_duration_seconds: int | None = typer.Option(
        None,
        "--max-phase2-duration-seconds",
        help="Override repertoire.max_phase2_duration_seconds for this run only.",
    ),
    reach_first: bool | None = typer.Option(
        None,
        "--reach-first/--no-reach-first",
        help="Cover opponent replies by cumulative reach (default: config value).",
    ),
    min_history_cover: int | None = typer.Option(
        None,
        "--min-history-cover",
        help="Empirical floor: always cover replies faced >= N times (0 disables).",
    ),
    history_prior_strength: float | None = typer.Option(
        None,
        "--history-prior-strength",
        help="Bayesian shrinkage strength k for opponent history weight (0 disables).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Generate an optimized repertoire tree (Stockfish + Maia-3 + own history)."""
    from .engine.stockfish import EngineUnavailableError
    from .repertoire import generate_repertoire

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        report = generate_repertoire(
            config,
            db_path_for(_data_dir(config)),
            name=name,
            root_fen=root_fen,
            budget=budget,
            max_depth=depth,
            history_eco=history_eco,
            history_time_class=history_time_class,
            history_scan_games=history_scan_games,
            max_replies_per_node=max_replies_per_node,
            min_reach_probability=min_reach_probability,
            max_phase2_duration_seconds=max_phase2_duration_seconds,
            reach_first=reach_first,
            min_history_count_to_cover=min_history_cover,
            history_prior_strength=history_prior_strength,
            progress=lambda message: typer.echo(message, err=True),
        )
    except (ValueError, EngineUnavailableError) as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
        return
    _echo(
        f"repertoire {report.name!r} — {report.trainable_positions}/{report.budget_positions} "
        f"trainable positions ({report.total_positions} total nodes), "
        f"depth<= {report.max_depth_plies} plies",
        config,
        redact,
    )
    _echo(
        f"engine: {report.engine} (expansion tier: {report.expansion_tier}) · "
        f"maia elo={report.maia_elo}",
        config,
        redact,
    )
    _echo("main line: " + " ".join(report.main_line_san), config, redact)
    _echo(
        f"coverage: min={report.min_coverage} avg={report.avg_coverage} · "
        f"covered replies={report.covered_replies} · "
        f"incomplete branches={report.incomplete_branches}",
        config,
        redact,
    )
    for entry in report.deep_validation:
        _echo(
            f"  deep {'OK' if entry.ok else 'FAIL'} {entry.main_move_san}: "
            f"loss={entry.loss_cp}cp best={entry.deep_best_san}",
            config,
            redact,
        )
    for note in report.notes:
        _echo(f"  note: {note}", config, redact)


@repertoire_app.command("validate")
def repertoire_validate(
    ctx: typer.Context,
    name: str = typer.Option("default", "--name", help="Repertoire name."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Validate a stored repertoire: legality, budget, coverage, eval tolerance."""
    from .repertoire import validate_repertoire

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        report = validate_repertoire(config, db_path_for(_data_dir(config)), name)
    except ValueError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
    else:
        _echo(
            f"validate {report.repertoire_name!r} — ok={report.ok} · "
            f"positions={report.positions_checked} moves={report.moves_checked} · "
            f"budget_ok={report.budget_ok} coverage_ok={report.coverage_ok} "
            f"eval_ok={report.eval_ok} min_coverage={report.min_coverage}",
            config,
            redact,
        )
        for issue in report.issues:
            _echo(f"  [{issue.kind}] {issue.detail}", config, redact)
    if not report.ok:
        raise typer.Exit(code=1)


@repertoire_app.command("export")
def repertoire_export(
    ctx: typer.Context,
    name: str = typer.Option("default", "--name", help="Repertoire name."),
    out: Path = typer.Option(
        Path("data/repertoires/repertoire.pgn"), "--out", help="Output PGN path."
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help="Verbose export: include alternative player moves and uncovered-reply leaves. "
        "Default is a clean training tree (main line + covered replies only).",
    ),
    notes: bool = typer.Option(
        False,
        "--notes",
        help="Embed the local coaching notes (data/repertoires/<name>.notes.json) "
        "into the player move comments — ChessTempo shows them in the comment panel.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Export a stored repertoire as PGN (ChessTempo/Chessbook compatible)."""
    from .repertoire import export_pgn, load_notes_file, load_repertoire_report

    config, _ = _load(ctx)
    redact = not no_redact
    db_path = db_path_for(_data_dir(config))
    notes_map: dict[str, str] | None = None
    if notes:
        notes_path = db_path.parent / "repertoires" / f"{name}.notes.json"
        if not notes_path.is_file():
            _echo(f"error: notes file not found: {notes_path}", config, redact)
            raise typer.Exit(code=2)
        notes_map = load_notes_file(notes_path)
    try:
        report = load_repertoire_report(db_path, name)
        path = export_pgn(
            report,
            out,
            full=full,
            winning_threshold_cp=config.repertoire.winning_threshold_cp,
            notes=notes_map,
        )
    except (ValueError, OSError) as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(
            {
                "out": str(path),
                "repertoire": name,
                "positions": report.total_positions,
                "trainable_positions": report.trainable_positions,
                "covered_replies": report.covered_replies,
                "incomplete_branches": report.incomplete_branches,
                "main_line_san": report.main_line_san,
                "notes_embedded": len(notes_map) if notes_map is not None else 0,
            },
            config,
            True,
            redact,
        )
        return
    message = (
        f"exported {report.total_positions} positions "
        f"({report.trainable_positions} trainable, "
        f"{report.covered_replies} covered replies, "
        f"{report.incomplete_branches} incomplete branches) to {path} "
        f"(main line: {' '.join(report.main_line_san)})"
    )
    if notes_map is not None:
        message += f" — {len(notes_map)} coaching notes embedded"
    _echo(message, config, redact)


@repertoire_app.command("show")
def repertoire_show(
    ctx: typer.Context,
    name: str = typer.Option("default", "--name", help="Repertoire name."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Show the most recent stored repertoire with this name."""
    from .repertoire import load_repertoire_report

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        report = load_repertoire_report(db_path_for(_data_dir(config)), name)
    except ValueError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
        return
    _echo(
        f"repertoire {report.name!r} ({report.player_color}) — "
        f"{report.total_positions} positions · root={report.root_fen}",
        config,
        redact,
    )
    _echo("main line: " + " ".join(report.main_line_san), config, redact)
    player_str = report.player_color
    opp_str = "black" if player_str == "white" else "white"
    for node in report.nodes:
        if node.side_to_move == player_str and node.main_move is not None:
            _echo(
                f"  ply {node.ply:<3} {player_str.upper()} main={node.main_move.san:<8} "
                f"eval={node.main_move.eval_cp}cp alts="
                f"{','.join(a.san for a in node.alternatives)}",
                config,
                redact,
            )
        elif node.side_to_move == opp_str and node.replies:
            replies = ", ".join(f"{r.san}(p={r.probability})" for r in node.replies)
            _echo(
                f"  ply {node.ply:<3} {opp_str.upper()} replies: {replies} "
                f"coverage={node.coverage}",
                config,
                redact,
            )


@repertoire_app.command("audit")
def repertoire_audit(
    ctx: typer.Context,
    name: str = typer.Option("default", "--name", help="Repertoire name."),
    time_class: str | None = typer.Option(
        None,
        "--time-class",
        help="Time class filter (bullet/blitz/rapid/daily, or 'any').",
    ),
    scan_games: int | None = typer.Option(None, "--scan-games", help="Max recent games scanned."),
    top: int = typer.Option(12, "--top", help="Top uncovered exits / deviations to show."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Audit a stored repertoire against real imported games and model InBook."""
    from .repertoire import audit_repertoire

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        report = audit_repertoire(
            config,
            db_path_for(_data_dir(config)),
            name,
            time_class=time_class,
            scan_games=scan_games,
            top_n=max(1, top),
        )
    except ValueError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None

    if json_output:
        _emit(report, config, True, redact)
        return
    _echo(
        f"audit {report.repertoire_name!r} ({report.player_color}) — "
        f"{report.trainable_positions} cards, {report.total_positions} positions, "
        f"{report.incomplete_branches} incomplete branches",
        config,
        redact,
    )
    _echo(
        f"games reaching root: {report.games_reaching_root} (scanned {report.games_scanned}, "
        f"time_class={report.time_class_filter or 'any'}) · "
        f"opp_uncovered={report.exits_opponent_uncovered} · "
        f"own_deviated={report.exits_player_deviated} · "
        f"stayed={report.stayed_in_book}",
        config,
        redact,
    )
    for d in report.depths:
        g_str = (
            f"{d.history_global_rate * 100:.1f}%" if d.history_global_rate is not None else "n/a"
        )
        c_str = (
            f"{d.history_conditional_rate * 100:.1f}% "
            f"({d.history_conditional_count}/{d.history_conditional_total})"
            if d.history_conditional_rate is not None
            else "n/a"
        )
        _echo(
            f"  ply {d.plies:<2}: InBook_model={d.inbook_model:.4f} | "
            f"InBook_history global={g_str} cond={c_str}",
            config,
            redact,
        )
    if report.top_uncovered_exits:
        _echo("top uncovered opponent exits (by losses, then games):", config, redact)
        for ex in report.top_uncovered_exits:
            pct = f"{ex.score_rate * 100:4.0f}%"
            _echo(
                f"  {ex.games:3d}g (W{ex.wins}/D{ex.draws}/L{ex.losses}, {pct}) "
                f"ply={ex.ply:<2} after [{ex.context_san}] -> {ex.move_san}",
                config,
                redact,
            )
    if report.low_reach_cards:
        _echo(
            f"ultra-low-reach cards (priority < 0.001, 0 games): {len(report.low_reach_cards)} "
            + ", ".join(f"{c.move_san}(p{c.ply})" for c in report.low_reach_cards[:10]),
            config,
            redact,
        )
    _echo(
        f"high-reach zero-coverage opponent leaves (priority >= 0.02): "
        f"{report.high_reach_zero_coverage_leaves}",
        config,
        redact,
    )


# ---------------------------------------------------------------------------
# serve — local web UI for spaced-repetition training
# ---------------------------------------------------------------------------


@app.command()
def serve(
    ctx: typer.Context,
    name: str = typer.Option("default", "--name", help="Repertoire name to train."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address (keep loopback: no auth)."),
    port: int = typer.Option(8765, "--port", help="Port to listen on."),
    open_browser: bool = typer.Option(
        False, "--open", help="Open the training page in the default browser."
    ),
    focus_main_line: bool = typer.Option(
        False,
        "--focus-main-line",
        help="Serve NEW cards main line first (ply order), then the recommended "
        "responses to the top probable early deviations, then the rest by priority. "
        "Due cards keep the SM-2 schedule order.",
    ),
    no_redact: bool = typer.Option(False, "--no-redact", help="Do not mask sensitive values."),
) -> None:
    """Local web UI for spaced-repetition training (loopback only, no LLM)."""
    from .server import serve_repertoire

    config, _ = _load(ctx)
    redact = not no_redact
    try:
        serve_repertoire(
            config,
            db_path_for(_data_dir(config)),
            name=name,
            host=host,
            port=port,
            open_browser=open_browser,
            focus_main_line=focus_main_line,
        )
    except ValueError as exc:
        _echo(f"error: {exc}", config, redact)
        raise typer.Exit(code=2) from None
