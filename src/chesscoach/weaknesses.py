"""Weakness identification over analysed games.

Aggregates per-move engine assessments into structured, agent-ready reports:
- recurring **early-game** weaknesses: ECO codes where the player repeatedly
  loses evaluation in the opening phase (ply <= opening_ply_limit), with
  sample sizes always shown;
- loss distribution by game phase (ply buckets);
- the largest individual evaluation losses (positions + played move vs best
  move) for pedagogical review.

Keep distinct (never merged): engine evaluation loss (this module), empirical
game outcomes (win rates shown as context only), human move probability
 and personal performance trends. No Elo-improvement claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .db import session
from .schemas import (
    ClassificationCounts,
    EcoWeakness,
    LossPosition,
    PlyBucketWeakness,
    WeaknessReport,
)

MISTAKE_OR_WORSE = ("mistake", "blunder", "mate_missed", "mate_allowed")


@dataclass
class _EcoAgg:
    opening: str | None = None
    games: set[int] = field(default_factory=set)
    assessments: int = 0
    opening_assessments: int = 0
    opening_losses: list[int] = field(default_factory=list)
    all_losses: list[int] = field(default_factory=list)
    mistakes_or_worse: int = 0


@dataclass
class _BucketAgg:
    assessments: int = 0
    losses: list[int] = field(default_factory=list)
    mistakes: int = 0


def _ply_bucket(ply: int) -> str:
    if ply <= 10:
        return "1-10"
    if ply <= 20:
        return "11-20"
    if ply <= 30:
        return "21-30"
    return "31+"


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def compute_weaknesses(
    db_path: Path,
    *,
    min_games: int = 3,
    opening_ply_limit: int = 20,
    top_n: int = 10,
) -> WeaknessReport:
    """Aggregate move assessments into a WeaknessReport (player moves only)."""
    with session(db_path) as conn:
        rows = list(
            conn.execute(
                "SELECT a.ply AS ply, a.loss_cp AS loss_cp, a.classification AS classification, "
                "       a.fen_before AS fen_before, a.move_san AS move_san, "
                "       a.best_move_san AS best_move_san, a.tier AS tier, "
                "       g.eco AS eco, g.opening AS opening, g.played_at AS played_at, "
                "       g.id AS game_id "
                "FROM move_assessments a JOIN games g ON g.id = a.game_id "
                "WHERE a.is_player = 1"
            ).fetchall()
        )
        eco_results: dict[str, list[str]] = {}
        for row in conn.execute(
            "SELECT eco, player_result FROM games WHERE player_result IS NOT NULL"
        ).fetchall():
            eco_results.setdefault(str(row["eco"] or "Unknown"), []).append(
                str(row["player_result"])
            )

    classifications = ClassificationCounts()
    losses: list[int] = []
    eco_groups: dict[str, _EcoAgg] = {}
    buckets: dict[str, _BucketAgg] = {}

    for row in rows:
        cls = str(row["classification"])
        if hasattr(classifications, cls):
            setattr(classifications, cls, getattr(classifications, cls) + 1)
        loss_cp = int(row["loss_cp"]) if row["loss_cp"] is not None else None
        if loss_cp is not None:
            losses.append(loss_cp)
        ply = int(row["ply"])

        eco = str(row["eco"] or "Unknown")
        agg = eco_groups.setdefault(eco, _EcoAgg(opening=row["opening"]))
        agg.games.add(int(row["game_id"]))
        agg.assessments += 1
        if ply <= opening_ply_limit:
            agg.opening_assessments += 1
            if loss_cp is not None:
                agg.opening_losses.append(loss_cp)
        if loss_cp is not None:
            agg.all_losses.append(loss_cp)
        if cls in MISTAKE_OR_WORSE:
            agg.mistakes_or_worse += 1

        bucket = buckets.setdefault(_ply_bucket(ply), _BucketAgg())
        bucket.assessments += 1
        if loss_cp is not None:
            bucket.losses.append(loss_cp)
        if cls in MISTAKE_OR_WORSE:
            bucket.mistakes += 1

    by_eco: list[EcoWeakness] = []
    for eco, agg in eco_groups.items():
        if len(agg.games) < min_games:
            continue
        results = eco_results.get(eco, [])
        wins = sum(1 for r in results if r == "win")
        by_eco.append(
            EcoWeakness(
                eco=eco,
                opening=agg.opening,
                games=len(agg.games),
                assessments=agg.assessments,
                opening_assessments=agg.opening_assessments,
                avg_loss_cp=_mean(agg.opening_losses),
                avg_loss_all_cp=_mean(agg.all_losses),
                mistakes_or_worse=agg.mistakes_or_worse,
                win_rate=round(wins / len(results), 3) if results else None,
            )
        )
    by_eco.sort(key=lambda e: (-(e.avg_loss_cp or 0.0), -e.games, e.eco))

    by_ply_bucket = [
        PlyBucketWeakness(
            bucket=bucket,
            assessments=agg.assessments,
            avg_loss_cp=_mean(agg.losses),
            mistakes_or_worse=agg.mistakes,
        )
        for bucket, agg in sorted(buckets.items())
    ]

    top_rows = sorted(
        (row for row in rows if row["loss_cp"] is not None),
        key=lambda row: -int(row["loss_cp"]),
    )[:top_n]
    top_losses = [
        LossPosition(
            fen=str(row["fen_before"]),
            eco=str(row["eco"]) if row["eco"] else None,
            ply=int(row["ply"]),
            move_san=str(row["move_san"]),
            best_move_san=str(row["best_move_san"]) if row["best_move_san"] else None,
            loss_cp=int(row["loss_cp"]),
            classification=str(row["classification"]),
            tier=str(row["tier"]),
            played_month=str(row["played_at"])[:7],
        )
        for row in top_rows
    ]

    games_with_assessments = len({int(row["game_id"]) for row in rows})

    return WeaknessReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        min_games=min_games,
        opening_ply_limit=opening_ply_limit,
        games_with_assessments=games_with_assessments,
        total_assessments=len(rows),
        classifications=classifications,
        avg_loss_cp=_mean(losses),
        by_eco=by_eco,
        by_ply_bucket=by_ply_bucket,
        top_losses=top_losses,
    )
