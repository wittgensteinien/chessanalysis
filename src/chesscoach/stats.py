"""Descriptive statistics over imported games.

All metrics are computed relative to the configured player (``player_result``
column). Keep these concepts distinct — they are never merged:
- **opening frequency**: how often a variation was encountered;
- **opening performance**: win rate within that variation;
- **time classes**: bullet / blitz / rapid / daily are always separate;
- **rating scales**: Chess.com and Lichess ratings are never mixed (only
  Chess.com games are imported).

Sample sizes are always reported alongside rates. No elo-improvement
claims are made anywhere in this module.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .db import session
from .schemas import EcoStat, OutcomeCounts, RatingBracketStat, RatingPoint, StatsReport

DEFAULT_RATING_BRACKETS: tuple[tuple[int, int], ...] = (
    (0, 1000),
    (1000, 1200),
    (1200, 1400),
    (1400, 1600),
    (1600, 1800),
    (1800, 2000),
    (2000, 10_000),
)

MIN_SAMPLE_PERFORMANCE = 3  # minimum games before a win rate ranks as "performance"


def _rates(wins: int, losses: int, draws: int) -> tuple[float | None, float | None, float | None]:
    total = wins + losses + draws
    if total == 0:
        return None, None, None
    return wins / total, draws / total, losses / total


def _outcome(wins: int, losses: int, draws: int) -> OutcomeCounts:
    win_rate, draw_rate, loss_rate = _rates(wins, losses, draws)
    return OutcomeCounts(
        games=wins + losses + draws,
        wins=wins,
        losses=losses,
        draws=draws,
        win_rate=win_rate,
        draw_rate=draw_rate,
        loss_rate=loss_rate,
    )


def _fetch_games(
    conn: sqlite3.Connection,
    *,
    time_class: str | None = None,
    color: str | None = None,
    rated: bool | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
) -> list[sqlite3.Row]:
    """All games matching the filters (attributed and unattributed)."""
    query = (
        "SELECT played_at, time_class, eco, opening, player_color, player_result, "
        "white_rating, black_rating FROM games"
    )
    clauses: list[str] = []
    params: list[Any] = []
    if time_class:
        clauses.append("time_class = ?")
        params.append(time_class)
    if color:
        clauses.append("player_color = ?")
        params.append(color)
    if rated is not None:
        clauses.append("rated = ?")
        params.append(int(rated))
    if from_date:
        clauses.append("played_at >= ?")
        params.append(from_date)
    if to_date:
        clauses.append("played_at <= ?")
        params.append(to_date)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY played_at"
    return list(conn.execute(query, params).fetchall())


def _bracket_for(rating: int, brackets: tuple[tuple[int, int], ...]) -> str:
    for low, high in brackets:
        if low <= rating < high:
            return f"{low}-{high - 1}" if high < 10_000 else f"{low}+"
    return "unknown"


def compute_stats(
    db_path: Path,
    *,
    time_class: str | None = None,
    color: str | None = None,
    rated: bool | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    rating_brackets: tuple[tuple[int, int], ...] = DEFAULT_RATING_BRACKETS,
    top_n: int = 10,
    min_sample_performance: int = MIN_SAMPLE_PERFORMANCE,
) -> StatsReport:
    """Compute the full descriptive statistics report."""
    with session(db_path) as conn:
        total_row = conn.execute("SELECT COUNT(*) AS n FROM games").fetchone()
        total_games = int(total_row["n"]) if total_row else 0
        rows = _fetch_games(
            conn,
            time_class=time_class,
            color=color,
            rated=rated,
            from_date=from_date,
            to_date=to_date,
        )

    attributed = [r for r in rows if r["player_result"] is not None]
    analyzed = len(attributed)
    unattributed = len(rows) - analyzed

    def tally(subset: list[sqlite3.Row]) -> OutcomeCounts:
        wins = sum(1 for r in subset if r["player_result"] == "win")
        losses = sum(1 for r in subset if r["player_result"] == "loss")
        draws = sum(1 for r in subset if r["player_result"] == "draw")
        return _outcome(wins, losses, draws)

    overall = tally(attributed)
    by_color = {
        c: tally([r for r in attributed if r["player_color"] == c]) for c in ("white", "black")
    }
    classes = sorted({r["time_class"] for r in attributed if r["time_class"]})
    by_time_class = {tc: tally([r for r in attributed if r["time_class"] == tc]) for tc in classes}

    # -- openings: frequency vs performance ----------------------------------
    eco_groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"games": 0, "wins": 0, "losses": 0, "draws": 0, "opening": None}
    )
    for row in attributed:
        eco = row["eco"] or "Unknown"
        group = eco_groups[eco]
        group["games"] += 1
        group["opening"] = group["opening"] or row["opening"]
        if row["player_result"] == "win":
            group["wins"] += 1
        elif row["player_result"] == "loss":
            group["losses"] += 1
        else:
            group["draws"] += 1

    def to_eco_stat(eco: str, group: dict[str, Any]) -> EcoStat:
        win_rate, _, _ = _rates(group["wins"], group["losses"], group["draws"])
        return EcoStat(
            eco=eco,
            opening=group["opening"],
            games=group["games"],
            wins=group["wins"],
            losses=group["losses"],
            draws=group["draws"],
            win_rate=win_rate,
        )

    all_eco = [to_eco_stat(eco, g) for eco, g in eco_groups.items()]
    by_frequency = sorted(all_eco, key=lambda s: (-s.games, s.eco))[:top_n]
    by_performance = sorted(
        (s for s in all_eco if s.games >= min_sample_performance),
        key=lambda s: (-(s.win_rate or 0.0), -s.games, s.eco),
    )[:top_n]

    # -- opponent rating brackets ---------------------------------------------
    bracket_groups: dict[str, dict[str, int]] = defaultdict(
        lambda: {"games": 0, "wins": 0, "losses": 0, "draws": 0}
    )
    for row in attributed:
        opponent_rating = (
            row["black_rating"] if row["player_color"] == "white" else row["white_rating"]
        )
        if opponent_rating is None:
            continue
        bracket = _bracket_for(int(opponent_rating), rating_brackets)
        group = bracket_groups[bracket]
        group["games"] += 1
        if row["player_result"] == "win":
            group["wins"] += 1
        elif row["player_result"] == "loss":
            group["losses"] += 1
        else:
            group["draws"] += 1

    bracket_order = [_bracket_for(low, rating_brackets) for low, _ in rating_brackets]
    by_opponent_rating = []
    for bracket in bracket_order:
        if bracket not in bracket_groups:
            continue
        group = bracket_groups[bracket]
        win_rate, _, _ = _rates(group["wins"], group["losses"], group["draws"])
        by_opponent_rating.append(
            RatingBracketStat(
                bracket=bracket,
                games=group["games"],
                wins=group["wins"],
                losses=group["losses"],
                draws=group["draws"],
                win_rate=win_rate,
            )
        )

    # -- rating evolution (player's own rating, monthly average) --------------
    monthly: dict[str, list[int]] = defaultdict(list)
    for row in attributed:
        own_rating = row["white_rating"] if row["player_color"] == "white" else row["black_rating"]
        if own_rating is None:
            continue
        month_key = str(row["played_at"])[:7]  # YYYY-MM from the ISO timestamp
        monthly[month_key].append(int(own_rating))

    rating_evolution = [
        RatingPoint(
            month=month,
            avg_rating=round(sum(ratings) / len(ratings), 1),
            games=len(ratings),
        )
        for month, ratings in sorted(monthly.items())
    ]

    filters: dict[str, object] = {
        key: value
        for key, value in {
            "time_class": time_class,
            "color": color,
            "rated": rated,
            "from_date": from_date,
            "to_date": to_date,
        }.items()
        if value is not None
    }

    return StatsReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        filters=filters,
        total_games=total_games,
        analyzed_games=analyzed,
        unattributed_games=unattributed,
        overall=overall,
        by_color=by_color,
        by_time_class=by_time_class,
        openings_by_frequency=by_frequency,
        openings_by_performance=by_performance,
        by_opponent_rating=by_opponent_rating,
        rating_evolution=rating_evolution,
    )
