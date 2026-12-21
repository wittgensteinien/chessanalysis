"""Transparent, configurable scoring for candidate repertoire moves.

White-node score (higher is better)::

    score = w_eval * eval_score
          + w_history * smoothed_win_rate
          + w_familiarity * log1p(times_played)
          - w_complexity * complexity

- ``eval_score``: Stockfish evaluation mapped to [0, 1] from White's
  perspective (centipawns squashed with a tanh; mate scores handled
  separately and mapped near the extremes).
- ``smoothed_win_rate``: Laplace-smoothed historical win rate with this move.
- ``familiarity``: log-scaled count of times the player already played it
  (retention-friendly: prefer what the player knows).
- ``complexity``: proxy for the learning cost of the resulting position
  (number of distinct opponent replies observed historically, capped).

All weights come from ``[repertoire]`` config. The formula is deliberately
simple and inspectable; no Elo-gain claims are derived from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..schemas import Score

MATE_CP_EQUIVALENT = 10000.0  # comparison only; never stored as a cp value


def score_to_cp(score: Score | None) -> float | None:
    """cp-equivalent of a Score for LOSS COMPARISONS only.

    Mate scores dominate any centipawn score (±10000). The stored evaluation
    fields (eval_cp / eval_mate) always keep mate separate — this conversion
    is never persisted.
    """
    if score is None:
        return None
    if score.mate is not None:
        return MATE_CP_EQUIVALENT if score.mate > 0 else -MATE_CP_EQUIVALENT
    return float(score.cp) if score.cp is not None else None


@dataclass(frozen=True)
class ScoringWeights:
    eval: float = 1.0
    history: float = 1.0
    familiarity: float = 0.5
    complexity: float = 0.3


def eval_to_score(eval_cp: int | None, eval_mate: int | None) -> float:
    """Map an evaluation (White POV) to [0, 1]; 0.5 = equal."""
    if eval_mate is not None:
        # Mate in N for White -> near 1; mate against White -> near 0.
        if eval_mate > 0:
            return 1.0 - 0.01 * min(eval_mate, 10)
        return 0.01 * min(-eval_mate, 10)
    if eval_cp is None:
        return 0.5
    # tanh squash: +/-100cp -> ~0.76/0.24, +/-300cp -> ~0.995/0.005
    return 0.5 * (1.0 + math.tanh(eval_cp / 150.0))


def score_white_move(
    *,
    eval_cp: int | None,
    eval_mate: int | None,
    hist_count: int,
    hist_win_rate: float | None,
    complexity: int,
    weights: ScoringWeights,
) -> float:
    """Score one candidate White move. Higher is better."""
    score = weights.eval * eval_to_score(eval_cp, eval_mate)
    if hist_win_rate is not None:
        score += weights.history * hist_win_rate
    score += weights.familiarity * math.log1p(hist_count)
    score -= weights.complexity * complexity
    return score


def complexity_proxy(reply_count: int) -> int:
    """Learning-cost proxy: 1 + capped number of distinct historical replies."""
    return 1 + min(5, reply_count)
