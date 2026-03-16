"""
Risk-Adjusted Contextual Value (RACV) metric.

    RACV = α · E[value] − β · CVaR_τ(value) + γ · UnpredictabilityBonus

Combines expected outcome, downside-risk penalty, and strategic
unpredictability into a single play-evaluation score.
"""

import torch
import numpy as np
from typing import Dict, Optional

QUANTILE_LEVELS = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def expected_yards(yards_quantiles: torch.Tensor) -> torch.Tensor:
    """Approximate E[yards] via the mean of predicted quantiles."""
    return yards_quantiles.mean(dim=-1)


def cvar(yards_quantiles: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """CVaR at level τ — average outcome in the worst τ-fraction.

    With quantiles at 0.1 … 0.9, the 0.1 quantile is our best proxy for
    the expected value in the bottom 10 % of outcomes.
    """
    return yards_quantiles[..., 0]


def unpredictability_bonus(play_scores: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Entropy of the softmax over RACV scores across play types.

    Higher entropy → offense is not overly reliant on one play → harder
    to predict → strategic benefit (per Ötting 2020 / MIT thesis findings).
    """
    scores = torch.stack(list(play_scores.values()), dim=-1)
    probs = torch.softmax(scores, dim=-1)
    eps = 1e-8
    entropy = -(probs * torch.log(probs + eps)).sum(dim=-1)
    return entropy


def compute_play_value(preds: dict) -> torch.Tensor:
    """Combine outcome predictions into a single value estimate per play."""
    yards = expected_yards(preds["yards_quantiles"])
    td_bonus = preds["touchdown_prob"] * 6.0
    fd_bonus = preds["first_down_prob"] * 2.0
    to_penalty = preds["turnover_prob"] * 5.0
    return yards + td_bonus + fd_bonus - to_penalty


def compute_play_risk(preds: dict) -> torch.Tensor:
    """Downside-risk estimate: CVaR of yards minus turnover penalty."""
    worst_yards = cvar(preds["yards_quantiles"])
    to_penalty = preds["turnover_prob"] * 5.0
    return worst_yards - to_penalty


def compute_racv(
    predictions_by_play: Dict[int, dict],
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.2,
) -> Dict[int, torch.Tensor]:
    """Compute RACV for every candidate play type.

    Args:
        predictions_by_play: {play_type_idx: model_output_dict}
        alpha: weight on expected value
        beta: weight on downside-risk penalty
        gamma: weight on unpredictability bonus

    Returns:
        {play_type_idx: RACV score tensor (batch,)}
    """
    raw_scores: Dict[int, torch.Tensor] = {}
    for pt_idx, preds in predictions_by_play.items():
        value = compute_play_value(preds)
        risk = compute_play_risk(preds)
        raw_scores[pt_idx] = alpha * value - beta * risk

    if gamma > 0:
        unpred = unpredictability_bonus(raw_scores)
        for pt_idx in raw_scores:
            raw_scores[pt_idx] = raw_scores[pt_idx] + gamma * unpred

    return raw_scores


def recommend_play(
    racv_scores: Dict[int, torch.Tensor],
    play_type_names: list,
) -> list:
    """Return play recommendations sorted by RACV (descending).

    Each entry: (play_name, play_idx, score_float)
    """
    score_stack = torch.stack([racv_scores[i] for i in sorted(racv_scores)], dim=-1)
    best_idx = score_stack.argmax(dim=-1)

    recommendations = []
    for pt_idx in sorted(racv_scores):
        score = racv_scores[pt_idx].item() if racv_scores[pt_idx].dim() == 0 else racv_scores[pt_idx].mean().item()
        recommendations.append((play_type_names[pt_idx], pt_idx, score))

    recommendations.sort(key=lambda x: x[2], reverse=True)
    return recommendations
