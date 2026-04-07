"""
Stage 2 training loop.

The loop in this module is intentionally conservative. It follows the historical
implementation closely because this is one of the core places where numerical
behaviour can change due to tiny structural differences such as batching order,
checkpoint naming, or how validation statistics are accumulated.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ...stage1.utils import compute_residual_filter
from ..engine.evaluation import get_returns
from ..engine.metrics import compute_stats, get_holding_days_returns, get_loss
from ..engine.portfolio import is_chunked_comp_mtx, transform_weights
from ..utils import get_model_attr, import_string


def train(
    model: nn.Module,
    config: dict,
    preprocess: Callable,
    data_train: np.ndarray,
    data_val: Optional[np.ndarray],
    comp_mtx_train: Optional[Any],
    comp_mtx_val: Optional[Any],
    save_params: bool,
    output_path: str,
    model_tag: str,
    device: str,
    device_ids: List[int],
    subperiod: int,
    num_total_subperiods: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Train one policy model on one rolling training subperiod.
    """

    validation_freq = config["validation_freq"]
    num_epochs = config["num_epochs"]
    optimizer_name = config["optimizer_name"]
    optimizer_opts = config["optimizer_opts"]
    lookback = config["model"]["lookback"]
    batchsize = config["batch_size"]
    trans_cost = config["trans_cost"]
    hold_cost = config["hold_cost"]
    holding_days = config["holding_days"]
    objective = config["objective"]

    if device is None:
        device = model.device
    parallelize = device == "cuda" and len(device_ids) > 0

    # Pre-filter residual series that can never satisfy the lookback window.
    assets_to_trade = compute_residual_filter(data_train)
    data_train = data_train[:, assets_to_trade]
    data_train_tensor = torch.tensor(data_train, device=device)
    chunked_comp_mtx_train = is_chunked_comp_mtx(comp_mtx_train)
    if comp_mtx_train is not None:
        if chunked_comp_mtx_train:
            comp_mtx_train = comp_mtx_train.filter_rows(assets_to_trade)
        else:
            comp_mtx_train = comp_mtx_train[:, assets_to_trade, :]

    total_days, num_residuals = data_train.shape
    logging.info("train: T %s N %s", total_days, num_residuals)
    windows, idxs_selected = preprocess(data_train, lookback, config)
    if config.get("gpu_data", False):
        windows = torch.tensor(windows, device=device)
        idxs_selected = idxs_selected.to(device)

    if parallelize:
        model = nn.DataParallel(model, device_ids=device_ids)
    is_frictions_model = get_model_attr(model, "is_frictions_model")
    is_vol_signal_model = get_model_attr(model, "is_vol_signal_model")
    is_trainable = get_model_attr(model, "is_trainable")
    model.to(device)
    model.train()

    if is_trainable:
        try:
            optimizer_func = import_string(f"torch.optim.{optimizer_name}")
        except ImportError as exc:
            raise ValueError(
                f"Unknown optimizer_name '{optimizer_name}' in Stage 2 training config. "
                "Use a valid torch.optim class name such as 'Adam' or 'SGD'."
            ) from exc
        optimizer = optimizer_func(model.parameters(), **optimizer_opts)
    else:
        optimizer = None

    begin_time = time.time()
    # Keep the historical batching rule exactly as before, but compute it once
    # so every downstream structure is guaranteed to iterate over the same
    # number of slices.
    num_batches = int((total_days - lookback) / batchsize) + 1
    comp_mtx_ts = None
    if comp_mtx_train is not None and not chunked_comp_mtx_train:
        comp_mtx_ts = [
            torch.tensor(comp_mtx_train[lookback + batchsize * i : min(lookback + batchsize * (i + 1), total_days)])
            for i in range(num_batches)
        ]
    idxs_selected_ts = [
        idxs_selected[batchsize * i : min(batchsize * (i + 1), total_days - lookback), :]
        for i in range(num_batches)
    ]
    windows_ts = [
        windows[batchsize * i : min(batchsize * (i + 1), total_days - lookback)][idxs_selected_ts[i]]
        for i in range(num_batches)
    ]

    rets_full = torch.zeros(total_days - lookback, device=device)
    short_proportion = torch.zeros(total_days - lookback, device=device)
    turnover = torch.zeros(total_days - lookback, device=device)
    leverage = torch.zeros(total_days - lookback, device=device)

    for epoch in range(num_epochs):
        for i in range(num_batches):
            weights = torch.zeros(
                (min(batchsize * (i + 1), total_days - lookback) - batchsize * i, num_residuals),
                device=device,
            )

            if is_frictions_model:
                if epoch == 0:
                    old_weights = torch.zeros(
                        (min(batchsize * (i + 1), total_days - lookback) - batchsize * i, num_residuals),
                        device=device,
                    )
                else:
                    rseed = model.module.random_seed if parallelize else model.random_seed
                    ow_filepath = os.path.join(output_path, f"Weights{i}-{rseed}_seed_{model_tag}.pt")
                    old_weights = torch.load(ow_filepath, map_location=device)[:-1]
                    old_weights = torch.cat((torch.zeros((1, num_residuals), device=device), old_weights), 0)

            idxs_batch_i = idxs_selected_ts[i]
            input_data_batch_i = windows_ts[i]
            input_tensor = input_data_batch_i if config.get("gpu_data", False) else torch.tensor(input_data_batch_i, device=device)

            if is_frictions_model:
                old_weights_i = old_weights[idxs_selected[batchsize * i : min(batchsize * (i + 1), total_days - lookback), :]]
                weights[idxs_batch_i] = model(input_tensor, old_weights_i)
            elif is_vol_signal_model:
                weights[idxs_batch_i] = model(input_tensor, input_tensor.std(axis=1))
            else:
                weights[idxs_batch_i] = model(input_tensor)

            if comp_mtx_train is not None:
                if chunked_comp_mtx_train:
                    comp_mtx_slice = comp_mtx_train.get_slice(
                        lookback + batchsize * i,
                        min(lookback + batchsize * (i + 1), total_days),
                    )
                    comp_mtx_t = torch.tensor(comp_mtx_slice, device=device)
                else:
                    comp_mtx_t = comp_mtx_ts[i].to(device)
            else:
                comp_mtx_t = None

            weights, asset_weights = transform_weights(weights, data_train, comp_mtx_t, config)
            if comp_mtx_ts is not None and comp_mtx_ts[i] is not None and not config.get("gpu_data", False):
                comp_mtx_ts[i] = comp_mtx_ts[i].cpu()

            if holding_days == 1:
                rets_train = torch.sum(
                    weights * data_train_tensor[lookback + batchsize * i : min(lookback + batchsize * (i + 1), total_days), :],
                    axis=1,
                )
                calc_weights = weights if (comp_mtx_train is None) else asset_weights
                turnover_tensor = torch.cat(
                    (torch.zeros(1, device=device), torch.sum(torch.abs(calc_weights[1:] - calc_weights[:-1]), axis=1))
                )
                short_positions_tensor = torch.sum(
                    torch.abs(torch.min(calc_weights, torch.zeros(1, device=device))),
                    axis=1,
                )
                rets_train = rets_train - trans_cost * turnover_tensor - hold_cost * short_positions_tensor
            else:
                rets_train = get_holding_days_returns(
                    holding_days,
                    weights,
                    asset_weights,
                    data_train_tensor[lookback + batchsize * i : min(lookback + batchsize * (i + 1), total_days), :],
                    trans_cost,
                    hold_cost,
                )

            loss, _, _, _ = get_loss(rets_train, objective, holding_days)

            if is_trainable:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if is_frictions_model:
                model_seed = model.module.random_seed if parallelize else model.random_seed
                ow_filepath = os.path.join(output_path, f"Weights{i}-{model_seed}_seed_{model_tag}.pt")
                torch.save(weights, ow_filepath)

            if epoch % validation_freq == 0:
                with torch.no_grad():
                    if i == 0:
                        rets_full[:] = 0
                        short_proportion[:] = 0
                        turnover[:] = 0
                        leverage[:] = 0
                    effective_weights = weights.detach() if (comp_mtx_train is None) else asset_weights.detach()
                    rets_full[batchsize * i : min(batchsize * (i + 1), total_days - lookback)] = rets_train.detach()
                    turnover[batchsize * i : (min(batchsize * (i + 1), total_days - lookback) - 1)] = torch.sum(
                        torch.abs(effective_weights[1:] - effective_weights[:-1]),
                        axis=1,
                    )
                    turnover[min(batchsize * (i + 1), total_days - lookback) - 1] = turnover[
                        min(batchsize * (i + 1), total_days - lookback) - 2
                    ]
                    short_proportion[batchsize * i : min(batchsize * (i + 1), total_days - lookback)] = torch.sum(
                        torch.abs(torch.clamp(effective_weights, min=None, max=0)),
                        axis=1,
                    )
                    leverage[batchsize * i : min(batchsize * (i + 1), total_days - lookback)] = torch.sum(
                        torch.abs(effective_weights),
                        axis=1,
                    )

        if epoch % validation_freq == 0:
            val_loss_description = ""
            if data_val is not None:
                (
                    rets_val,
                    val_loss,
                    val_sharpe,
                    val_mean_ret,
                    val_std,
                    val_turnovers,
                    val_short_proportions,
                    val_leverages,
                    weights_val,
                    a2t,
                ) = get_returns(
                    model=model,
                    config=config,
                    preprocess=preprocess,
                    data_test=data_val,
                    device=device,
                    comp_mtx=comp_mtx_val,
                    device_ids=device_ids,
                )
                model.train()

                val_turnover = torch.mean(val_turnovers)
                val_short_proportion = torch.mean(val_short_proportions)
                val_leverage = torch.mean(val_leverages)
                val_loss_description = (
                    "      "
                    f"val   Sharpe: {val_sharpe:0.2f}, "
                    f"ret: {val_mean_ret:0.4f}, "
                    f"std: {val_std:0.4f}, "
                    f"turnover: {val_turnover:0.3f}, "
                    f"short proportion: {val_short_proportion:0.3f}, "
                    f"leverage: {val_leverage:0.3f}, "
                    f"val loss {val_loss:0.2f}\n"
                )
            else:
                logging.info("No validation data provided; computing stats using full training data.")

            with torch.no_grad():
                full_ret, full_std, full_sharpe = compute_stats(rets_full, holding_days)
                full_turnover = torch.mean(turnover)
                full_short_proportion = torch.mean(short_proportion)
                full_leverage = torch.mean(leverage)

            logging.info(
                f"Epoch: {epoch}/{num_epochs}, Subperiod: {(subperiod + 1)}/{num_total_subperiods}, "
                f"Time per epoch: {(time.time() - begin_time) / (epoch + 1):0.2f}s \n"
                "      "
                f"train Sharpe: {full_sharpe:0.2f}, "
                f"ret: {full_ret:0.4f}, "
                f"std: {full_std:0.4f}, "
                f"turnover: {full_turnover:0.3f}, "
                f"short proportion: {full_short_proportion:0.3f}, "
                f"leverage: {full_leverage:0.3f} \n"
                + val_loss_description
            )

    if save_params:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
        }
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
            checkpoint["loss"] = loss

        checkpoint_fname = f"Checkpoint-{model.module.random_seed if parallelize else model.random_seed}_seed_{model_tag}.tar"
        torch.save(checkpoint, os.path.join(output_path, checkpoint_fname))
        logging.info("Checkpoint saved to %s", os.path.join(output_path, checkpoint_fname))

    logging.info(
        "Training done - Model: %s, seed: %s",
        model_tag,
        model.module.random_seed if parallelize else model.random_seed,
    )
    if data_val is not None:
        return rets_val, val_turnovers, val_short_proportions, val_leverages, weights_val, a2t
    return rets_full, turnover, short_proportion, leverage, weights, assets_to_trade
