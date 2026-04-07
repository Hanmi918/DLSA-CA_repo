"""
Stage 2 evaluation utilities.

This module covers the "test-time" path:

- optionally loading saved checkpoints,
- generating residual-space weights,
- mapping them into asset-space weights when a comp-matrix exists,
- computing returns and trading diagnostics.

The code stays intentionally close to the validated legacy implementation
because evaluation logic is one of the easiest places to introduce a silent
performance drift.
"""

from __future__ import annotations

import glob
import logging
import os
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..engine.metrics import get_holding_days_returns, get_loss
from ..engine.portfolio import (
    can_lazy_eval_chunked_comp_mtx,
    filter_comp_mtx_rows,
    get_comp_mtx_shape,
    is_chunked_comp_mtx,
    materialize_comp_mtx,
    transform_weights,
)
from ..utils import get_model_attr


def load_model_from_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: str,
) -> None:
    """
    Load model weights from a checkpoint while handling DataParallel prefixes.
    """

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    is_data_parallel = isinstance(model, torch.nn.DataParallel)
    has_module_prefix = any(k.startswith("module.") for k in state_dict.keys())

    if has_module_prefix and not is_data_parallel:
        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    elif (not has_module_prefix) and is_data_parallel:
        new_state_dict = {f"module.{k}": v for k, v in state_dict.items()}
    else:
        new_state_dict = state_dict

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()


def _load_and_predict(
    model: nn.Module,
    inputs: torch.Tensor,
    additional_input: Optional[torch.Tensor] = None,
    checkpoint_filepaths: Optional[List[str]] = None,
    load_model_tag: Optional[str] = None,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Generate predictions from one or multiple checkpoints.

    When multiple checkpoint files are passed, their predictions are averaged to
    create a simple ensemble, preserving the historical behaviour.
    """

    if not checkpoint_filepaths:
        return model(inputs) if additional_input is None else model(inputs, additional_input)

    combined = None
    for checkpoint_path in checkpoint_filepaths:
        if load_model_tag is not None:
            load_model_from_checkpoint(model, checkpoint_path, device)
            logging.info("Loaded model from checkpoint: %s", checkpoint_path)
        prediction = model(inputs) if additional_input is None else model(inputs, additional_input)
        combined = prediction if combined is None else combined + prediction
    return combined


def get_returns(
    model: nn.Module,
    config: dict,
    preprocess: Callable,
    data_test: np.ndarray,
    comp_mtx: Optional[Any],
    device: Optional[str],
    device_ids: List[int],
    load_model_tag: Optional[str] = None,
    load_model_dir: Optional[str] = None,
    ensemble: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    np.ndarray,
]:
    """
    Evaluate one policy instance on one test window.
    """

    objective = config["objective"]
    lookback = config["model"]["lookback"]
    trans_cost = config["trans_cost"]
    hold_cost = config["hold_cost"]
    holding_days = config["holding_days"]
    parallelize = device == "cuda" and len(device_ids) > 0
    checkpoint_filepaths: List[str] = []

    if load_model_tag is not None:
        model_dir = load_model_dir if load_model_dir is not None else config["output_dir"]
        checkpoint_pattern = os.path.join(
            model_dir,
            "Checkpoint-*_seed_" + load_model_tag + ".tar",
        )
        logging.info("Attempting to find models like: %s", checkpoint_pattern)
        matching_files = glob.glob(checkpoint_pattern)
        if len(matching_files) == 0:
            raise ValueError(f"No checkpoint files found matching pattern '{checkpoint_pattern}'.")
        if len(matching_files) == 1:
            checkpoint_filepaths = [matching_files[0]]
        elif not ensemble:
            logging.warning(
                "Multiple checkpoint files found for '%s'; using the most recent because ensemble=False.",
                checkpoint_pattern,
            )
            matching_files.sort(key=os.path.getmtime, reverse=True)
            checkpoint_filepaths = [matching_files[0]]
        else:
            matching_files.sort(key=os.path.getmtime, reverse=True)
            checkpoint_filepaths = matching_files
        logging.info("Evaluation will use checkpoint(s): %s", checkpoint_filepaths)

    if device is None:
        device = getattr(model, "device", "cpu")
    if parallelize:
        model = nn.DataParallel(model, device_ids=device_ids).to(device)

    is_frictions_model = get_model_attr(model, "is_frictions_model")
    is_vol_signal_model = get_model_attr(model, "is_vol_signal_model")

    # For evaluation we intentionally keep every residual series available and
    # then let the point-in-time preprocessor handle missing-window filtering.
    assets_to_trade = np.ones(data_test.shape[1], dtype=bool)
    data_test = data_test[:, assets_to_trade]
    if comp_mtx is not None:
        comp_mtx = filter_comp_mtx_rows(comp_mtx, assets_to_trade)
    total_days, num_residuals = data_test.shape

    windows, idxs_selected = preprocess(data_test, lookback, config)

    rets_test = torch.zeros(total_days - lookback, device=device)
    weights = torch.zeros((total_days - lookback, num_residuals), device=device)
    model.eval()

    lazy_chunked_eval = can_lazy_eval_chunked_comp_mtx(config, comp_mtx)
    if is_chunked_comp_mtx(comp_mtx) and not lazy_chunked_eval:
        logging.info(
            "Materializing chunked comp_mtx for evaluation because the current config "
            "requires full-window semantics."
        )
        comp_mtx = materialize_comp_mtx(comp_mtx)

    with torch.no_grad():
        if is_frictions_model:
            logging.info("Using friction-aware policy evaluation path.")
            for t in range(lookback, total_days):
                idxs_window = ~np.any(data_test[(t - lookback) : t, :] == 0, axis=0).ravel()
                old_weights = torch.zeros(num_residuals, device=device) if t == lookback else weights[t - lookback - 1]
                inputs = np.cumsum(data_test[(t - lookback) : t, idxs_window], axis=0).T
                inputs = torch.tensor(inputs, device=device)
                weights[t - lookback, idxs_window] = _load_and_predict(
                    model,
                    inputs,
                    old_weights[idxs_window],
                    checkpoint_filepaths,
                    load_model_tag,
                    device,
                )
        elif is_vol_signal_model:
            logging.info("Using volatility-signal policy evaluation path.")
            inputs = torch.tensor(windows[idxs_selected], device=device)
            std_data = inputs.std(axis=1)
            weights[idxs_selected] = _load_and_predict(
                model,
                inputs,
                std_data,
                checkpoint_filepaths,
                load_model_tag,
                device,
            )
        else:
            inputs = torch.tensor(windows[idxs_selected], device=device)
            weights[idxs_selected] = _load_and_predict(
                model,
                inputs,
                None,
                checkpoint_filepaths,
                load_model_tag,
                device,
            )

        if len(checkpoint_filepaths) > 1:
            weights /= len(checkpoint_filepaths)

        data_test_tensor = torch.tensor(data_test[lookback:total_days, :], device=device)

        if lazy_chunked_eval:
            eval_batch_days = max(1, int(config.get("comp_mtx_batch_days", config["batch_size"])))
            portfolio_weights = torch.zeros(
                (total_days - lookback, get_comp_mtx_shape(comp_mtx)[2]),
                device=device,
            )
            for batch_start in range(0, total_days - lookback, eval_batch_days):
                batch_end = min(batch_start + eval_batch_days, total_days - lookback)
                comp_mtx_t = torch.tensor(
                    comp_mtx.get_slice(lookback + batch_start, lookback + batch_end),
                    device=device,
                )
                weights_batch, asset_weights_batch = transform_weights(
                    weights[batch_start:batch_end],
                    data_test,
                    comp_mtx_t,
                    config,
                )
                rets_test[batch_start:batch_end] = torch.sum(
                    weights_batch * data_test_tensor[batch_start:batch_end],
                    axis=1,
                )
                portfolio_weights[batch_start:batch_end] = asset_weights_batch
            weights = portfolio_weights
        else:
            comp_mtx_t = torch.tensor(comp_mtx[lookback:total_days, :, :], device=device) if comp_mtx is not None else None
            weights, asset_weights = transform_weights(weights, data_test, comp_mtx_t, config)
            if holding_days == 1:
                rets_test = torch.sum(weights * data_test_tensor, axis=1)
            else:
                rets_test = get_holding_days_returns(
                    holding_days,
                    weights,
                    asset_weights,
                    data_test_tensor,
                    trans_cost,
                    hold_cost,
                )
            if comp_mtx is not None:
                weights = asset_weights

        if holding_days != 1 and lazy_chunked_eval:
            raise ValueError("Lazy chunked evaluation is only supported for holding_days == 1.")

        turnover = torch.cat(
            (
                torch.zeros(1, device=device),
                torch.sum(torch.abs(weights[1:] - weights[:-1]), axis=1),
            )
        )
        short_proportion = torch.sum(
            torch.abs(torch.min(weights, torch.zeros(1, device=device))),
            axis=1,
        )
        leverage = torch.sum(torch.abs(weights), axis=1)

        if holding_days == 1:
            rets_test = rets_test - trans_cost * turnover - hold_cost * short_proportion

        turnover[0] = torch.mean(turnover[1:])
        loss, mean, std, sharpe = get_loss(rets_test, objective, holding_days)

    return (
        rets_test,
        loss,
        sharpe,
        mean,
        std,
        turnover,
        short_proportion,
        leverage,
        weights,
        assets_to_trade,
    )
