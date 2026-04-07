"""
Stage 2 return statistics and objective helpers.

These functions are intentionally small and isolated because they are reused by
both training and evaluation. Keeping them in one place makes it easier to
verify that the repo uses the same Sharpe / mean-variance definitions
everywhere.
"""

from __future__ import annotations

import logging
from typing import Callable, Tuple

import torch


def b_sharpe(x: torch.Tensor, holding_days: int) -> torch.Tensor:
    """Compute the annualized Sharpe ratio for one holding-period bucket."""

    return torch.sqrt(torch.tensor(252 / holding_days)) * torch.mean(x, axis=0) / torch.std(x, axis=0)


def b_ret(x: torch.Tensor, holding_days: int) -> torch.Tensor:
    """Compute the annualized mean return for one holding-period bucket."""

    return 252 / holding_days * torch.mean(x, axis=0)


def b_std(x: torch.Tensor, holding_days: int) -> torch.Tensor:
    """Compute the annualized volatility for one holding-period bucket."""

    return torch.sqrt(torch.tensor(252 / holding_days)) * torch.std(x, axis=0)


def b_stat(
    x: torch.Tensor,
    holding_days: int,
    stat_func: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor:
    """
    Average a per-bucket statistic across all holding-day alignments.
    """

    stats = torch.zeros(holding_days, device=x.device)
    for offset in range(holding_days):
        stats[offset] = stat_func(x[offset::holding_days], holding_days)
    return torch.mean(stats)


def compute_stats(rets: torch.Tensor, holding_days: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute annualized mean return, volatility, and Sharpe ratio.
    """

    eps = 1e-8
    if holding_days == 1:
        mean = torch.mean(rets) * 252
        std = torch.std(rets) * torch.sqrt(torch.tensor(252))
        if std == 0:
            logging.warning("std = 0 in compute_stats()")
        std = std + eps
        sharpe = mean / std
        return mean, std, sharpe

    mean = b_stat(rets * holding_days, holding_days, b_ret)
    std = b_stat(rets * holding_days, holding_days, b_std)
    if std == 0:
        logging.warning("std = 0 in compute_stats()")
    std = std + eps
    sharpe = b_stat(rets * holding_days, holding_days, b_sharpe)
    return mean, std, sharpe


def get_loss(
    rets: torch.Tensor,
    objective: str,
    holding_days: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the training objective from a return series.
    """

    mean, std, sharpe = compute_stats(rets, holding_days)
    risk = std

    objective_key = str(objective).lower()
    if objective_key == "sharpe":
        loss = -sharpe
    elif objective_key == "meanvar":
        loss = -(mean - risk)
    else:
        raise ValueError(f"Invalid objective '{objective}'.")
    return loss, mean, std, sharpe


def get_holding_days_returns(
    holding_days: int,
    weights: torch.Tensor,
    asset_weights: torch.Tensor,
    returns: torch.Tensor,
    trans_cost: float,
    hold_cost: float,
) -> torch.Tensor:
    """
    Compute multi-day holding-period returns using the historical semantics.
    """

    num_days = len(returns)
    rets = torch.zeros(num_days, device=returns.device)
    for t in range(holding_days, num_days):
        period_weights = weights[t - holding_days + 1 : t - holding_days + 2, :].expand(holding_days, -1)
        period_returns = returns[t - holding_days + 1 : t + 1]
        period_ret = torch.sum(period_weights * period_returns, axis=1)
        cost = 0.0
        if trans_cost > 0 or hold_cost > 0:
            # The loop starts at ``t = holding_days``, so every cost-aware step
            # compares today's position against the position from one holding
            # interval earlier. The old ``if t < holding_days`` branch was dead
            # code and made the turnover semantics harder to read.
            turnover = (
                torch.sum(torch.abs(weights[t, :] - weights[t - holding_days, :]))
                if asset_weights is None
                else torch.sum(torch.abs(asset_weights[t, :] - asset_weights[t - holding_days, :]))
            )
            short = (
                torch.sum(torch.abs(weights[t, weights[t, :] < 0]))
                if asset_weights is None
                else torch.sum(torch.abs(asset_weights[t, asset_weights[t, :] < 0]))
            )
            cost = trans_cost * turnover + hold_cost * short
        rets[t] = (torch.cumprod(1 + period_ret, dim=0)[-1] - 1) - cost
    rets /= holding_days
    return rets
