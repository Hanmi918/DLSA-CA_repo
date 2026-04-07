"""
Native Stage 2 simulation driver.

This module orchestrates rolling training and testing over one Stage 1 artifact.
The code is adapted from the validated legacy implementation, but the data
alignment logic now consumes the standard Stage 1 artifact contract instead of
reconstructing filenames from factor-model-specific naming conventions.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn

from ...stage1.artifacts import Stage1ArtifactBundle
from ...stage1.utils import MINIMUM_LOOKBACK, compute_residual_filter
from .evaluation import get_returns
from .metrics import compute_stats
from .portfolio import (
    filter_comp_mtx_cols,
    filter_comp_mtx_rows,
    get_comp_mtx_shape,
    slice_comp_mtx_time,
)
from .training import train
from ..utils import get_model_attr

# Stage 2 only saves plots to files; it does not require an interactive GUI.
# Forcing the Agg backend keeps the repo portable to headless machines where
# Tcl/Tk may be unavailable.
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt


def _persist_partial_stage2_state(
    *,
    output_path: str,
    model_tag: str,
    daily_dates: np.ndarray,
    returns: np.ndarray,
    turnovers: np.ndarray,
    short_proportions: np.ndarray,
    leverages: np.ndarray,
    completed_subperiods: int,
    num_total_subperiods: int,
    latest_subperiod_index: int,
    latest_start_date: Any,
    latest_end_date: Any,
    status: str,
) -> None:
    """
    Persist lightweight Stage 2 progress after each finished subperiod.

    Long-running portfolio experiments should leave behind enough intermediate
    state that users can answer three operational questions without guessing:

    1. Did the run make progress?
    2. Which subperiod finished last?
    3. Can the already-computed statistics be recovered if the final summary
       writer fails?

    The partial files written here address all three points. They intentionally
    store the exact return and diagnostics series accumulated by the live run,
    so a future recovery path can reuse them directly instead of re-evaluating
    checkpoints and risking a small metric drift.
    """

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_dates = np.asarray(daily_dates[-len(returns) :])
    np.savez_compressed(
        output_dir / "repo_stage2_partial.npz",
        dates=test_dates,
        # Keep float64 here so partial recovery matches the live-run arrays as
        # closely as possible. These files are small relative to Stage 2
        # training time, so preserving numerical fidelity is the better tradeoff.
        returns=np.asarray(returns, dtype=np.float64),
        turnover=np.asarray(turnovers, dtype=np.float64),
        short_proportion=np.asarray(short_proportions, dtype=np.float64),
        leverage=np.asarray(leverages, dtype=np.float64),
        completed_subperiods=np.asarray([completed_subperiods], dtype=np.int64),
        num_total_subperiods=np.asarray([num_total_subperiods], dtype=np.int64),
    )

    progress_payload = {
        "model_tag": model_tag,
        "status": status,
        "completed_subperiods": int(completed_subperiods),
        "num_total_subperiods": int(num_total_subperiods),
        "percent_complete": (
            float(completed_subperiods) / float(num_total_subperiods)
            if num_total_subperiods > 0
            else 1.0
        ),
        "latest_subperiod_index": int(latest_subperiod_index),
        "latest_start_date": str(latest_start_date),
        "latest_end_date": str(latest_end_date),
    }
    with (output_dir / "repo_stage2_progress.json").open("w", encoding="utf-8") as handle:
        json.dump(progress_payload, handle, indent=2)


def set_up_data(
    data: np.ndarray,
    config: dict,
    artifact_bundle: Stage1ArtifactBundle,
    model_tag: str,
    comp_mtx: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate settings, align the residual panel with the comp matrix, and build
    the arrays that the rolling simulation loop will fill.

    The key repo-native change is that all auxiliary files are read from the
    Stage 1 artifact bundle instead of reconstructed from old naming rules.
    """

    length_training = config["length_training"]
    lookback = config["model"]["lookback"]
    assert lookback >= MINIMUM_LOOKBACK, f"`lookback` must be at least {MINIMUM_LOOKBACK}"

    stage1_model = str(artifact_bundle.metadata["layer_b"]["stage1_model"]).lower()
    residuals_to_consider = compute_residual_filter(data)

    filter_assets = False
    comp_mtx_shape = get_comp_mtx_shape(comp_mtx)

    if comp_mtx is None:
        logging.info("No composition matrix provided; skipping comp-matrix asset alignment.")
    elif residuals_to_consider.sum() == comp_mtx_shape[1]:
        logging.info("Using pre-filtered composition matrix.")
        data = data[:, residuals_to_consider]
    elif residuals_to_consider.sum() < comp_mtx_shape[1]:
        filter_assets = True
        fm_assets_to_consider = np.load(artifact_bundle.assets_to_consider_path)
        if config.get("disable_prefilter", False):
            residuals_to_consider = fm_assets_to_consider
        data = data[:, residuals_to_consider]
        logging.info("Filtering composition matrix rows to match the active residual universe.")
        if comp_mtx is not None and not config.get("disable_prefilter", False):
            prefilter = residuals_to_consider[fm_assets_to_consider]
            comp_mtx = filter_comp_mtx_rows(comp_mtx, prefilter)
    else:
        raise ValueError(
            "Number of residuals selected for Stage 2 exceeds the residual dimension "
            "of the composition matrix, which indicates an inconsistent artifact."
        )

    total_days, _ = data.shape
    # ``initial_t`` is a subperiod offset, not a day offset. The output arrays
    # therefore always span the full post-training horizon. When a run resumes
    # from a later subperiod, the already-computed prefix is restored from the
    # partial Stage 2 state instead of shrinking the arrays.
    length_testing = total_days - length_training

    returns = np.zeros(length_testing)
    turnovers = np.zeros(length_testing)
    short_proportions = np.zeros(length_testing)
    leverages = np.zeros(length_testing)

    if comp_mtx is not None and stage1_model == "fama_french":
        n_ff_factor_assets = get_comp_mtx_shape(comp_mtx)[2] - residuals_to_consider.sum()
        if n_ff_factor_assets > 0:
            all_weights = np.zeros((length_testing, len(residuals_to_consider) + n_ff_factor_assets))
            assets_to_consider = np.append(residuals_to_consider, np.ones(n_ff_factor_assets, dtype=bool))
        else:
            all_weights = np.zeros((length_testing, len(residuals_to_consider)))
            assets_to_consider = residuals_to_consider
    elif comp_mtx is not None and stage1_model in {"ipca", "ca"}:
        assets_to_consider = np.load(artifact_bundle.super_mask_path)
        all_weights = np.zeros((length_testing, len(assets_to_consider)))
    elif comp_mtx is not None and stage1_model == "pca":
        assets_to_consider = residuals_to_consider
        if filter_assets:
            fm_assets_to_consider = np.load(artifact_bundle.assets_to_consider_path)
            filter_assets_in_comp_mtx = config.get("filter_assets_in_comp_mtx", True)
            if filter_assets_in_comp_mtx:
                comp_mtx = filter_comp_mtx_cols(
                    comp_mtx,
                    assets_to_consider[fm_assets_to_consider],
                )
                all_weights = np.zeros((length_testing, assets_to_consider[fm_assets_to_consider].sum()))
            else:
                logging.info("Not filtering assets in composition matrix.")
                assets_to_consider = fm_assets_to_consider
                assert fm_assets_to_consider.sum() == get_comp_mtx_shape(comp_mtx)[2]
                all_weights = np.zeros((length_testing, len(assets_to_consider)))
        else:
            all_weights = np.zeros((length_testing, len(assets_to_consider)))
    elif comp_mtx is None:
        assets_to_consider = np.ones(len(residuals_to_consider), dtype=bool)
        all_weights = np.zeros((length_testing, len(assets_to_consider)))
    else:
        raise ValueError(f"Unsupported Stage 1 model '{stage1_model}' for Stage 2 alignment.")

    return (
        data,
        comp_mtx,
        assets_to_consider,
        returns,
        turnovers,
        short_proportions,
        leverages,
        all_weights,
    )


def _load_partial_prefix_state(
    *,
    output_path: str,
    expected_length: int,
    initial_t: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load prior Stage 2 series when resuming from a later subperiod.

    ``initial_t`` means "the first subperiod that still needs work". To make
    that semantics safe, any non-zero ``initial_t`` must be paired with a
    previously written ``repo_stage2_partial.npz`` file that already contains
    the prefix results for earlier subperiods. Otherwise the simulation would
    silently report zeros for the skipped prefix, which is far worse than
    failing loudly.
    """

    if initial_t == 0:
        return None

    partial_path = Path(output_path) / "repo_stage2_partial.npz"
    if not partial_path.exists():
        raise ValueError(
            f"initial_t={initial_t} requires an existing partial Stage 2 state at "
            f"'{partial_path}', but no such file was found."
        )

    with np.load(partial_path, allow_pickle=False) as payload:
        completed_subperiods = int(payload["completed_subperiods"][0])
        if completed_subperiods < initial_t:
            raise ValueError(
                f"initial_t={initial_t} requires at least {initial_t} completed subperiods "
                f"in '{partial_path}', but the file only records {completed_subperiods}."
            )

        returns = np.asarray(payload["returns"], dtype=np.float64)
        turnovers = np.asarray(payload["turnover"], dtype=np.float64)
        short_proportions = np.asarray(payload["short_proportion"], dtype=np.float64)
        leverages = np.asarray(payload["leverage"], dtype=np.float64)

    if len(returns) != expected_length:
        raise ValueError(
            "The saved partial Stage 2 arrays do not match the current experiment horizon. "
            f"Expected length {expected_length}, but found {len(returns)} in '{partial_path}'."
        )

    return returns, turnovers, short_proportions, leverages


def process_and_save_output(
    returns: np.ndarray,
    all_weights: np.ndarray,
    turnovers: np.ndarray,
    short_proportions: np.ndarray,
    leverages: np.ndarray,
    holding_days: int,
    daily_dates: np.ndarray,
    output_path: str,
    model_tag: str,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """
    Compute and persist summary outputs for one Stage 2 run.
    """

    cumulative_rets = np.cumprod(1 + returns)
    np.save(os.path.join(output_path, "WeightsComplete_" + model_tag + ".npy"), all_weights)

    full_ret, full_std, full_sharpe = compute_stats(torch.tensor(returns), holding_days)
    logging.info(
        "==> Sharpe: %.2f, ret: %.4f, std: %.4f, turnover: %.4f, short_proportion: %.4f, leverage: %.4f",
        full_sharpe,
        full_ret,
        full_std,
        np.mean(turnovers),
        np.mean(short_proportions),
        np.mean(leverages),
    )

    if save_plots:
        try:
            plt.figure()
            plt.plot(daily_dates[-len(cumulative_rets) :], cumulative_rets)
            plt.savefig(os.path.join(output_path, model_tag + "_cumulative-returns.png"))
            plt.close()

            plt.figure()
            plt.plot(daily_dates[-len(cumulative_rets) :], turnovers)
            plt.savefig(os.path.join(output_path, model_tag + "_turnover.png"))
            plt.close()

            plt.figure()
            plt.plot(daily_dates[-len(cumulative_rets) :], short_proportions)
            plt.savefig(os.path.join(output_path, model_tag + "_short-proportion.png"))
            plt.close()

            plt.figure()
            plt.plot(daily_dates[-len(cumulative_rets) :], leverages)
            plt.savefig(os.path.join(output_path, model_tag + "_leverage.png"))
            plt.close()
        except Exception as exc:
            logging.warning("Plot generation failed.", exc_info=exc)
    else:
        logging.info("Skipping plots because config['save_plots'] is False.")

    return {
        "dates": daily_dates[-len(cumulative_rets) :],
        "returns": returns,
        "sharpe": full_sharpe,
        "ret": full_ret,
        "std": full_std,
        "turnover": turnovers,
        "short_proportion": short_proportions,
        "leverage": leverages,
    }


def simulate(
    data: np.ndarray,
    daily_dates: np.ndarray,
    model: nn.Module,
    preprocess: Callable,
    config: Dict[str, Any],
    output_path: str,
    model_tag: str,
    comp_mtx: Optional[np.ndarray],
    save_params: bool,
    device: str,
    device_ids: List[int],
    artifact_bundle: Stage1ArtifactBundle,
) -> Dict[str, Any]:
    """
    Run rolling Stage 2 training and testing on a standard Stage 1 artifact.
    """

    lookback = config["model"]["lookback"]
    length_training = config["length_training"]
    stride = config["stride"]
    holding_days = config["holding_days"]
    mode = config.get("mode", "train").lower()
    assert mode in ["train", "test"], f"Mode must be 'train' or 'test'; got '{mode}'."

    (
        data,
        comp_mtx,
        assets_to_consider,
        returns,
        turnovers,
        short_proportions,
        leverages,
        all_weights,
    ) = set_up_data(
        data=data,
        config=config,
        artifact_bundle=artifact_bundle,
        model_tag=model_tag,
        comp_mtx=comp_mtx,
    )
    total_days, _ = data.shape

    # A rolling Stage 2 run needs at least one day beyond the training window.
    # Without this guard the simulation loop would quietly skip all subperiods,
    # return zero-filled arrays, and produce outputs that look valid on disk but
    # are numerically meaningless. Failing loudly is much safer for users.
    if total_days <= length_training:
        raise ValueError(
            f"total_days ({total_days}) must exceed length_training ({length_training}). "
            "Choose a shorter training window or provide a longer Stage 1 artifact."
        )

    initial_t = int(config["initial_t"])
    if initial_t != 0:
        logging.info("Starting from initial_t=%s", initial_t)
        partial_state = _load_partial_prefix_state(
            output_path=output_path,
            expected_length=len(returns),
            initial_t=initial_t,
        )
        returns, turnovers, short_proportions, leverages = partial_state

    old_model_t = None
    # Use a ceiling count rather than the legacy ``+1`` formula. The older
    # expression over-counted by one when ``(T - length_training)`` was exactly
    # divisible by ``stride``, which could push the final subperiod one step
    # past the daily date axis. The ceiling form still keeps the final partial
    # window when needed, but avoids the out-of-bounds case.
    num_subperiods = int(np.ceil((total_days - length_training) / stride))
    for t in range(initial_t, num_subperiods):
        start_date = daily_dates[t * stride]
        end_date = daily_dates[length_training + t * stride]
        logging.info(
            "At subperiod %s/%s (t=%s, start_date=%s, end_date=%s)",
            t + 1,
            num_subperiods,
            t,
            start_date,
            end_date,
        )
        data_train_t = data[t * stride : length_training + t * stride]
        data_test_t = data[length_training + t * stride - lookback : min(length_training + (t + 1) * stride, total_days)]
        comp_mtx_train_t = slice_comp_mtx_time(comp_mtx, t * stride, length_training + t * stride)
        comp_mtx_test_t = slice_comp_mtx_time(
            comp_mtx,
            length_training + t * stride - lookback,
            min(length_training + (t + 1) * stride, total_days),
        )
        model_tag_t = model_tag + f"__sp{t}"
        model_t = model(**config["model"])
        is_trainable = get_model_attr(model_t, "is_trainable")
        test_mode = mode == "test"

        if is_trainable and (not test_mode) and (config.get("rolling_retrain", True) or t == 0):
            logging.info("Running training for subperiod.")
            rets_t, turns_t, shorts_t, levs_t, weights_t, a2t = train(
                model=model_t,
                config=config,
                preprocess=preprocess,
                data_train=data_train_t,
                data_val=data_test_t,
                comp_mtx_train=comp_mtx_train_t,
                comp_mtx_val=comp_mtx_test_t,
                save_params=save_params,
                output_path=output_path,
                model_tag=model_tag_t,
                device=device,
                device_ids=device_ids,
                subperiod=t,
                num_total_subperiods=num_subperiods,
            )
        else:
            if test_mode:
                raise NotImplementedError(
                    "Native Stage 2 currently supports the training mode path only. "
                    "Add explicit checkpoint-loading config before enabling test mode."
                )
            logging.info("Running evaluation for subperiod using the previously trained model.")
            if old_model_t is not None:
                model_t = old_model_t
            else:
                if is_trainable:
                    raise ValueError(
                        "Model is trainable but no previous model is available for evaluation."
                    )
                model_t = model(**config["model"])

            rets_t, loss, sharpe, mean, std, turns_t, shorts_t, levs_t, weights_t, a2t = get_returns(
                model=model_t,
                config=config,
                preprocess=preprocess,
                data_test=data_test_t,
                comp_mtx=comp_mtx_test_t,
                device=device,
                device_ids=device_ids,
            )
            logging.info(
                "==> Performance Metrics: Loss: %.2f, Sharpe: %.2f, Mean: %.1f%%, Std: %.1f%%",
                loss,
                sharpe,
                mean * 100,
                std * 100,
            )

        old_model_t = model_t

        returns[t * stride : min((t + 1) * stride, total_days - length_training)] = rets_t.cpu().numpy()
        turnovers[t * stride : min((t + 1) * stride, total_days - length_training)] = turns_t.cpu().numpy()
        short_proportions[t * stride : min((t + 1) * stride, total_days - length_training)] = shorts_t.cpu().numpy()
        leverages[t * stride : min((t + 1) * stride, total_days - length_training)] = levs_t.cpu().numpy()

        if comp_mtx is None:
            weight_block = np.zeros((min((t + 1) * stride, total_days - length_training) - t * stride, len(a2t)))
            weight_block[:, a2t] = weights_t.cpu().numpy()
        else:
            weight_block = weights_t.cpu().numpy()

        all_weights[t * stride : min((t + 1) * stride, total_days - length_training), assets_to_consider] = weight_block

        _persist_partial_stage2_state(
            output_path=output_path,
            model_tag=model_tag,
            daily_dates=daily_dates,
            returns=returns,
            turnovers=turnovers,
            short_proportions=short_proportions,
            leverages=leverages,
            completed_subperiods=t + 1,
            num_total_subperiods=num_subperiods,
            latest_subperiod_index=t,
            latest_start_date=start_date,
            latest_end_date=end_date,
            status="running",
        )

    if "cpu" not in device:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    logging.info("Simulation complete for: %s", model_tag)
    _persist_partial_stage2_state(
        output_path=output_path,
        model_tag=model_tag,
        daily_dates=daily_dates,
        returns=returns,
        turnovers=turnovers,
        short_proportions=short_proportions,
        leverages=leverages,
        completed_subperiods=num_subperiods,
        num_total_subperiods=num_subperiods,
        latest_subperiod_index=num_subperiods - 1,
        latest_start_date=daily_dates[(num_subperiods - 1) * stride],
        latest_end_date=daily_dates[length_training + (num_subperiods - 1) * stride],
        status="completed",
    )

    return process_and_save_output(
        returns=returns,
        all_weights=all_weights,
        turnovers=turnovers,
        short_proportions=short_proportions,
        leverages=leverages,
        holding_days=holding_days,
        daily_dates=daily_dates,
        output_path=output_path,
        model_tag=model_tag,
        save_plots=config.get("save_plots", True),
    )


def recover_from_checkpoints(
    data: np.ndarray,
    daily_dates: np.ndarray,
    model: nn.Module,
    preprocess: Callable,
    config: Dict[str, Any],
    output_path: str,
    model_tag: str,
    comp_mtx: Optional[np.ndarray],
    device: str,
    device_ids: List[int],
    artifact_bundle: Stage1ArtifactBundle,
) -> Dict[str, Any]:
    """
    Reconstruct Stage 2 outputs from previously saved rolling checkpoints.

    This path exists for two practical reasons:

    1. users may already have completed a long Stage 2 run before a newer repo
       version starts saving summary CSV/JSON files automatically,
    2. recovery from checkpoints is much cheaper than retraining when only the
       final reporting artifacts are missing.

    The implementation intentionally mirrors the main simulation loop's window
    slicing so that the recovered statistics match what a full run would have
    produced. The only difference is that each subperiod uses `get_returns()`
    in checkpoint-loading mode instead of re-entering the training routine.
    """

    lookback = config["model"]["lookback"]
    length_training = config["length_training"]
    stride = config["stride"]
    holding_days = config["holding_days"]

    (
        data,
        comp_mtx,
        assets_to_consider,
        returns,
        turnovers,
        short_proportions,
        leverages,
        all_weights,
    ) = set_up_data(
        data=data,
        config=config,
        artifact_bundle=artifact_bundle,
        model_tag=model_tag,
        comp_mtx=comp_mtx,
    )
    total_days, _ = data.shape

    if total_days <= length_training:
        raise ValueError(
            f"total_days ({total_days}) must exceed length_training ({length_training}). "
            "Choose a shorter training window or provide a longer Stage 1 artifact."
        )

    initial_t = int(config["initial_t"])
    if initial_t != 0:
        partial_state = _load_partial_prefix_state(
            output_path=output_path,
            expected_length=len(returns),
            initial_t=initial_t,
        )
        returns, turnovers, short_proportions, leverages = partial_state

    num_subperiods = int(np.ceil((total_days - length_training) / stride))
    logging.info(
        "Recovering Stage 2 outputs from checkpoints for %s across %s subperiods.",
        model_tag,
        num_subperiods - initial_t,
    )

    for t in range(initial_t, num_subperiods):
        start_date = daily_dates[t * stride]
        end_date = daily_dates[length_training + t * stride]
        logging.info(
            "Recovering subperiod %s/%s (t=%s, start_date=%s, end_date=%s)",
            t + 1,
            num_subperiods,
            t,
            start_date,
            end_date,
        )

        data_test_t = data[
            length_training + t * stride - lookback : min(length_training + (t + 1) * stride, total_days)
        ]
        comp_mtx_test_t = slice_comp_mtx_time(
            comp_mtx,
            length_training + t * stride - lookback,
            min(length_training + (t + 1) * stride, total_days),
        )
        model_tag_t = model_tag + f"__sp{t}"
        model_t = model(**config["model"])

        rets_t, loss, sharpe, mean, std, turns_t, shorts_t, levs_t, weights_t, a2t = get_returns(
            model=model_t,
            config=config,
            preprocess=preprocess,
            data_test=data_test_t,
            comp_mtx=comp_mtx_test_t,
            device=device,
            device_ids=device_ids,
            load_model_tag=model_tag_t,
            load_model_dir=output_path,
        )
        logging.info(
            "Recovered subperiod %s metrics: loss=%.4f sharpe=%.4f mean=%.6f std=%.6f",
            t,
            float(loss),
            float(sharpe),
            float(mean),
            float(std),
        )

        block_end = min((t + 1) * stride, total_days - length_training)
        block_slice = slice(t * stride, block_end)
        returns[block_slice] = rets_t.cpu().numpy()
        turnovers[block_slice] = turns_t.cpu().numpy()
        short_proportions[block_slice] = shorts_t.cpu().numpy()
        leverages[block_slice] = levs_t.cpu().numpy()

        if comp_mtx is None:
            weight_block = np.zeros((block_end - t * stride, len(a2t)))
            weight_block[:, a2t] = weights_t.cpu().numpy()
        else:
            weight_block = weights_t.cpu().numpy()

        all_weights[block_slice, assets_to_consider] = weight_block

        _persist_partial_stage2_state(
            output_path=output_path,
            model_tag=model_tag,
            daily_dates=daily_dates,
            returns=returns,
            turnovers=turnovers,
            short_proportions=short_proportions,
            leverages=leverages,
            completed_subperiods=t + 1,
            num_total_subperiods=num_subperiods,
            latest_subperiod_index=t,
            latest_start_date=start_date,
            latest_end_date=end_date,
            status="recovering",
        )

    logging.info("Checkpoint-based recovery complete for: %s", model_tag)
    _persist_partial_stage2_state(
        output_path=output_path,
        model_tag=model_tag,
        daily_dates=daily_dates,
        returns=returns,
        turnovers=turnovers,
        short_proportions=short_proportions,
        leverages=leverages,
        completed_subperiods=num_subperiods,
        num_total_subperiods=num_subperiods,
        latest_subperiod_index=num_subperiods - 1,
        latest_start_date=daily_dates[(num_subperiods - 1) * stride],
        latest_end_date=daily_dates[length_training + (num_subperiods - 1) * stride],
        status="completed",
    )
    return process_and_save_output(
        returns=returns,
        all_weights=all_weights,
        turnovers=turnovers,
        short_proportions=short_proportions,
        leverages=leverages,
        holding_days=holding_days,
        daily_dates=daily_dates,
        output_path=output_path,
        model_tag=model_tag,
        save_plots=config.get("save_plots", True),
    )
