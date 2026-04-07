"""
Portfolio transformation helpers for Stage 2.

This module contains the numerical logic that converts model outputs into
tradable portfolio weights. It is one of the most sensitive parts of the whole
pipeline because small changes here can silently affect:

- leverage,
- turnover,
- short exposure,
- transaction costs,
- and therefore the final performance statistics.

For that reason the implementation below stays deliberately close to the legacy
code path while using repo-local imports only.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import torch

from ...stage1.chunked_comp_mtx import ChunkedCompMtxReader
from ..utils import moving_average_pytorch


def is_chunked_comp_mtx(comp_mtx: Optional[Any]) -> bool:
    """Return ``True`` when the composition matrix backend is chunked."""

    return isinstance(comp_mtx, ChunkedCompMtxReader)


def get_comp_mtx_shape(comp_mtx: Optional[Any]) -> Optional[Tuple[int, int, int]]:
    """Return the logical ``(time, residual, asset)`` shape of the comp matrix."""

    if comp_mtx is None:
        return None
    return tuple(comp_mtx.shape)


def filter_comp_mtx_rows(comp_mtx: Optional[Any], indexer: np.ndarray) -> Optional[Any]:
    """
    Filter the residual dimension of a composition matrix.

    The residual dimension is the second axis in the ``(time, residual, asset)``
    convention used throughout the project.
    """

    if comp_mtx is None:
        return None
    if is_chunked_comp_mtx(comp_mtx):
        return comp_mtx.filter_rows(indexer)
    return comp_mtx[:, indexer, :]


def filter_comp_mtx_cols(comp_mtx: Optional[Any], indexer: np.ndarray) -> Optional[Any]:
    """
    Filter the asset dimension of a composition matrix.
    """

    if comp_mtx is None:
        return None
    if is_chunked_comp_mtx(comp_mtx):
        return comp_mtx.filter_cols(indexer)
    return comp_mtx[:, :, indexer]


def slice_comp_mtx_time(
    comp_mtx: Optional[Any],
    start_idx: int,
    end_idx: int,
) -> Optional[Any]:
    """
    Slice the time dimension of a composition matrix.
    """

    if comp_mtx is None:
        return None
    if is_chunked_comp_mtx(comp_mtx):
        return comp_mtx.window(start_idx, end_idx)
    return comp_mtx[start_idx:end_idx]


def materialize_comp_mtx(comp_mtx: Optional[Any]) -> Optional[np.ndarray]:
    """
    Convert a chunked comp matrix into an in-memory dense array when required.
    """

    if comp_mtx is None:
        return None
    if is_chunked_comp_mtx(comp_mtx):
        return comp_mtx.get_slice(0, comp_mtx.shape[0])
    return comp_mtx


def weight_policy_name(config: dict) -> str:
    """Read the configured weight policy name with the historical default."""

    weight_policy = config.get("weight_policy", {})
    return str(weight_policy.get("name", "normal")).lower()


def can_lazy_eval_chunked_comp_mtx(config: dict, comp_mtx: Optional[Any]) -> bool:
    """
    Determine whether chunked comp matrices can stay lazy during evaluation.

    This optimization is only safe for the same narrow case as in the legacy
    implementation: holding period one day and the default "normal" weight
    policy.
    """

    return (
        is_chunked_comp_mtx(comp_mtx)
        and config["holding_days"] == 1
        and weight_policy_name(config) == "normal"
    )


def transform_weights(
    weights: torch.Tensor,
    residuals: torch.Tensor,
    comp_mtx_t: torch.Tensor,
    config: dict,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Transform residual-space model outputs into normalized portfolio weights.

    The historical code supported two kinds of policy operations:

    1. operations on residual-space weights, such as residual moving averages,
    2. operations on asset-space weights after the composition matrix mapping.

    The native implementation keeps the same ordering so that default behaviour
    is numerically aligned with the historical experiments.
    """

    eps = 1e-8

    if comp_mtx_t is None:
        time_steps, num_residuals = weights.shape
        num_assets = None
    else:
        time_steps, num_residuals, num_assets = comp_mtx_t.shape
        assert weights.shape == comp_mtx_t.shape[:2]

    asset_weights = None

    has_weight_policy = (
        "weight_policy" in config and config["weight_policy"]["name"] != "normal"
    )
    normalize_residual_leverage = has_weight_policy or (
        config["weight_policy"]["type"] == "residuals"
    )
    if has_weight_policy and "normalize_leverage" in config["weight_policy"]:
        if not config["weight_policy"]["normalize_leverage"]:
            normalize_residual_leverage = False

    # First apply any residual-space weight policy.
    if has_weight_policy and config["weight_policy"]["type"] == "residuals":
        if config["weight_policy"]["name"] == "moving_average":
            ma_window = config["weight_policy"]["window"]
            weights = moving_average_pytorch(
                weights,
                n=ma_window,
                axis=0,
                device=weights.device,
            )
        elif config["weight_policy"]["name"] == "sparse_percent":
            raise NotImplementedError("sparse_percent policy is not implemented.")
        else:
            raise ValueError(
                f"Invalid residual weight policy '{config['weight_policy']['name']}'."
            )

    # Then normalize leverage if required. When a composition matrix exists, the
    # leverage is measured in the tradable asset space rather than the residual
    # basis.
    if normalize_residual_leverage:
        if comp_mtx_t is None:
            abs_sum = torch.sum(torch.abs(weights), axis=1, keepdim=True)
        else:
            # ``torch.bmm`` returns ``(time_steps, 1, num_assets)``. We must
            # only remove the known singleton middle dimension here. Using a
            # bare ``squeeze()`` would also remove the time dimension when
            # ``time_steps == 1``, turning the tensor into 1-D and causing the
            # subsequent ``axis=1`` reductions to crash.
            asset_weights = torch.bmm(
                weights.reshape(time_steps, 1, num_residuals),
                comp_mtx_t,
            ).squeeze(1)
            abs_sum = torch.sum(torch.abs(asset_weights), axis=1, keepdim=True)
            asset_weights = asset_weights / (abs_sum + eps)
        weights = weights / (abs_sum + eps)
    else:
        if not has_weight_policy:
            asset_weights = (
                torch.bmm(
                    weights.reshape(time_steps, 1, num_residuals),
                    comp_mtx_t,
                ).squeeze(1)
                if comp_mtx_t is not None
                else weights
            )
        elif config["weight_policy"]["type"] != "assets":
            asset_weights = (
                torch.bmm(
                    weights.reshape(time_steps, 1, num_residuals),
                    comp_mtx_t,
                ).squeeze(1)
                if comp_mtx_t is not None
                else weights
            )

    # Asset-space post-processing policies are applied after the comp-matrix
    # mapping and before final cost calculations.
    if has_weight_policy and config["weight_policy"]["type"] == "assets":
        if config["weight_policy"]["name"] == "moving_average":
            abs_sum = torch.sum(torch.abs(weights), axis=1, keepdim=True)
            weights = weights / (abs_sum + eps)
            ma_window = config["weight_policy"]["window"]
            weights = moving_average_pytorch(
                weights,
                n=ma_window,
                axis=0,
                device=weights.device,
            )
            asset_weights = torch.bmm(
                weights.reshape(time_steps, 1, num_residuals),
                comp_mtx_t,
            ).squeeze(1)
        elif config["weight_policy"]["name"] == "sparse_percent":
            raise NotImplementedError("sparse_percent policy is not implemented.")
        else:
            raise ValueError(
                f"Invalid asset weight policy '{config['weight_policy']['name']}'."
            )

    return weights, asset_weights if comp_mtx_t is not None else None
