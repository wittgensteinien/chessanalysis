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
    help="Local-first, privacy-preserving chess coaching toolkit.",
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


def _emit(payload: BaseModel | dict, config: AppConfig, as_json: bool, redact: bool) -> None:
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
    if Path(stockfish).exists() or shutil.which("stockfish"):
        add("stockfish", "ok", stockfish)
    else:
        add(
            "stockfish",
            "warn",
            f"not found at {stockfish}",
        )

    # Maia
    if config.maia.model_path and Path(config.maia.model_path).exists():
        add("maia", "ok", "model present")
    else:
        add")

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
    for stat in report.openings_by_frequency:
        _echo(_eco_line(stat), config, redact)
    _echo("openings by performance (min sample):", config, redact)
    for stat in report.openings_by_performance:
        _echo(_eco_line(stat), config, redact)
    _echo("by opponent rating:", config, redact)
    for stat in report.by_opponent_rating:
        _echo(
            f"  {stat.bracket:<12} games={stat.games:<4} W={stat.wins:<3} D={stat.draws:<3} "
            f"L={stat.losses:<3} win={_pct(stat.win_rate)}",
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
