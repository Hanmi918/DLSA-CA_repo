"""
Native Stage 2 runner.

This runner is responsible for connecting four pieces:

1. the typed Stage 2 config,
2. the standard Stage 1 artifact bundle,
3. the native Stage 2 policy/preprocessor registry,
4. the native Stage 2 numerical engine.

The earlier prototype translated the new config into calls into the old project.
That bridge has now been removed: the runner below executes the native
repo-local engine directly.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from ..shared.config import load_config
from ..shared.paths import resolve_from_repo
from ..stage1.chunked_comp_mtx import ChunkedCompMtxReader
from .artifacts import load_stage2_artifact_context
from .engine.simulation import recover_from_checkpoints, simulate
from .engine.metrics import compute_stats
from .execution import (
    NoConstraint,
    build_constraint,
    build_cost_model,
    build_objective,
    build_weight_policy,
)
from .policies.registry import get_policy_class
from .preprocessors.registry import get_preprocessor
from .schema import Stage2Config
from .utils import choose_device_configuration


def _load_daily_dates(daily_returns_path: Path) -> np.ndarray:
    """Load the daily date axis from the preprocessed daily returns artifact."""

    with np.load(daily_returns_path, allow_pickle=True) as payload:
        if "daily_dates" in payload:
            return payload["daily_dates"]
        if "date" in payload:
            return payload["date"]
    raise ValueError(f"Could not find a daily date axis in '{daily_returns_path}'.")


def _format_date_like(value: Any) -> str:
    """
    Convert a date-like scalar into a stable string representation.

    Stage 1 and Stage 2 currently move through a mix of integer ``YYYYMMDD``
    values and string dates such as ``2004-01-02``. Persisting both as strings
    avoids accidental lossy casts and keeps summaries easy to read.
    """

    try:
        return str(int(value))
    except Exception:
        return str(value)


def _prepare_effective_daily_dates(
    artifact_context,
    config: Stage2Config,
    residual_num_days: int,
) -> tuple[np.ndarray, Dict[str, str]]:
    """
    Align the full daily date axis to the Stage 1 artifact's residual panel.

    A Stage 1 artifact always records the first out-of-sample daily index.
    Stage 2 therefore must not consume the raw full-history daily date axis
    directly; doing so would silently mislabel every subperiod date after the
    residual panel had already been trimmed by Stage 1. We slice the date axis
    here and validate that it matches the residual matrix length exactly.

    The historical implementation prioritised the Stage 1 first-OOS marker over
    the user-provided ``start_date`` / ``end_date`` fields. We keep that
    behaviour for numerical parity, but log the effective ranges explicitly so
    the config is no longer silently ignored.
    """

    full_daily_dates = _load_daily_dates(artifact_context.daily_returns_path)
    first_oos_index = int(artifact_context.bundle.metadata["layer_a"]["first_oos_date_index"])
    daily_dates = np.asarray(
        full_daily_dates[first_oos_index : first_oos_index + residual_num_days]
    )
    if len(daily_dates) != residual_num_days:
        raise ValueError(
            "The Stage 2 daily date axis does not align with the Stage 1 residual panel. "
            f"Expected {residual_num_days} dates after first_oos_index={first_oos_index}, "
            f"but found {len(daily_dates)}."
        )

    length_training = int(config.training.length_training)
    if residual_num_days <= length_training:
        raise ValueError(
            f"residual_num_days ({residual_num_days}) must exceed length_training ({length_training})."
        )

    date_context = {
        "artifact_oos_start_date": _format_date_like(daily_dates[0]),
        "artifact_oos_end_date": _format_date_like(daily_dates[-1]),
        "effective_test_start_date": _format_date_like(daily_dates[length_training]),
        "effective_test_end_date": _format_date_like(daily_dates[-1]),
        "configured_start_date": str(config.evaluation.start_date),
        "configured_end_date": str(config.evaluation.end_date),
    }
    logging.info(
        "Stage 2 date alignment uses the Stage 1 artifact OOS range %s -> %s. "
        "Effective test range after the training window is %s -> %s.",
        date_context["artifact_oos_start_date"],
        date_context["artifact_oos_end_date"],
        date_context["effective_test_start_date"],
        date_context["effective_test_end_date"],
    )
    logging.info(
        "Configured start/end dates are %s -> %s. The native repo keeps the "
        "historical semantics here: Stage 2 follows the Stage 1 artifact OOS "
        "panel rather than re-trimming it by config date.",
        date_context["configured_start_date"],
        date_context["configured_end_date"],
    )
    return daily_dates, date_context


def _load_recoverable_partial_series(
    output_dir: Path,
    holding_days: int,
) -> Dict[str, Any] | None:
    """
    Recover exact Stage 2 series from ``repo_stage2_partial.npz`` when present.

    This file is written during the live Stage 2 run itself, so it captures the
    exact arrays accumulated by the simulation loop. When it exists and is
    marked complete, it is a better recovery source than re-evaluating the
    final checkpoint because it avoids the validation-checkpoint mismatch that
    can otherwise change Sharpe slightly.
    """

    partial_path = output_dir / "repo_stage2_partial.npz"
    if not partial_path.exists():
        return None

    with np.load(partial_path, allow_pickle=False) as payload:
        completed_subperiods = int(payload["completed_subperiods"][0])
        num_total_subperiods = int(payload["num_total_subperiods"][0])
        if completed_subperiods < num_total_subperiods:
            return None

        dates = np.asarray(payload["dates"])
        returns = np.asarray(payload["returns"], dtype=np.float64)
        turnover = np.asarray(payload["turnover"], dtype=np.float64)
        short_proportion = np.asarray(payload["short_proportion"], dtype=np.float64)
        leverage = np.asarray(payload["leverage"], dtype=np.float64)

    full_ret, full_std, full_sharpe = compute_stats(torch.tensor(returns), holding_days)
    return {
        "dates": dates,
        "returns": returns,
        "sharpe": full_sharpe,
        "ret": full_ret,
        "std": full_std,
        "turnover": turnover,
        "short_proportion": short_proportion,
        "leverage": leverage,
    }


def _convert_to_native_engine_config(config: Stage2Config) -> Dict[str, Any]:
    """
    Convert the typed Stage 2 config into the flat engine config expected by the
    migrated numerical core.

    The engine-facing config intentionally remains close to the historical
    dictionary layout. That choice lowers the risk of numerical drift while the
    native repo is still converging toward full parity with the validated
    experiments.
    """

    weight_policy = build_weight_policy(config.evaluation.weight_policy)
    constraint = build_constraint(config.evaluation.constraint)
    cost_model = build_cost_model(config.evaluation.cost_model)
    objective = build_objective(config.evaluation.objective)

    if bool(config.training.early_stopping):
        raise NotImplementedError(
            "Stage 2 config requested training.early_stopping=True, but the native "
            "training loop does not yet implement early stopping. Set it to false "
            "for now so the run configuration is not silently ignored."
        )

    if int(config.evaluation.initial_t) != 0:
        raise NotImplementedError(
            "Stage 2 config requested evaluation.initial_t > 0, but native resume "
            "from a later subperiod is not fully implemented yet. The repo can "
            "persist exact partial return series, but it does not yet rebuild the "
            "historical WeightsComplete prefix safely. Keep initial_t=0 for now so "
            "the run semantics remain fully correct."
        )

    # Constraints are part of the new architecture, but only the no-op variant
    # is implemented in the first fully-native pass. Raising loudly here avoids
    # giving a false impression that hard trading constraints are already active.
    if not isinstance(constraint, NoConstraint):
        raise NotImplementedError(
            "Only the no-op Stage 2 constraint is implemented at the moment. "
            "The interface is already present so hard projections can be added "
            "later without changing the overall pipeline structure."
        )

    trans_cost, hold_cost = cost_model.export_costs()

    return {
        "results_tag": config.runtime.results_tag,
        "debug": config.runtime.debug,
        "device": config.runtime.device,
        "output_dir": str(resolve_from_repo(config.runtime.output_root) / config.runtime.run_name),
        "start_date": config.evaluation.start_date,
        "end_date": config.evaluation.end_date,
        "use_comp_mtx": config.evaluation.use_comp_mtx,
        "num_epochs": config.training.num_epochs,
        "optimizer_name": config.training.optimizer_name,
        "optimizer_opts": config.training.optimizer_opts,
        "batch_size": config.training.batch_size,
        "stride": config.training.stride,
        "rolling_retrain": config.training.rolling_retrain,
        "length_training": config.training.length_training,
        "early_stopping": config.training.early_stopping,
        "validation_freq": config.training.validation_freq,
        "weight_policy": weight_policy.export_config(),
        "holding_days": config.evaluation.holding_days,
        "trans_cost": trans_cost,
        "hold_cost": hold_cost,
        "initial_t": config.evaluation.initial_t,
        "filter_assets_in_comp_mtx": config.evaluation.filter_assets_in_comp_mtx,
        "gpu_data": config.training.gpu_data,
        "disable_prefilter": config.evaluation.disable_prefilter,
        "save_plots": config.training.save_plots,
        "objective": objective.export_name(),
        "model": dict(config.policy.params),
        "mode": "train",
    }


def _to_float(value: Any) -> float:
    """
    Convert numpy / torch scalar-like values into plain Python floats.

    Stage 2 statistics are assembled from numpy arrays and tensors. Persisting
    them to JSON/CSV is much more reliable when we normalize them into standard
    Python numeric types first.
    """

    try:
        return float(value)
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise TypeError(f"Could not convert statistic value '{value!r}' to float.") from exc


def _build_summary_row(
    config: Stage2Config,
    artifact_context,
    output_dir: Path,
    performance_stats: Dict[str, Any],
    date_context: Dict[str, str],
) -> Dict[str, Any]:
    """
    Build one flat summary record for easy spreadsheet inspection.

    The native simulation engine returns rich in-memory arrays such as daily
    returns and turnover series. Those are useful for deeper analysis, but the
    first thing users typically want after a run is a compact table with the
    headline metrics. This helper extracts exactly that one-line summary.
    """

    turnover = np.asarray(performance_stats["turnover"], dtype=np.float64)
    short_proportion = np.asarray(performance_stats["short_proportion"], dtype=np.float64)
    leverage = np.asarray(performance_stats["leverage"], dtype=np.float64)
    metadata_b = artifact_context.bundle.metadata["layer_b"]

    return {
        "run_name": config.runtime.run_name,
        "results_tag": config.runtime.results_tag,
        "policy_name": config.policy.name,
        "preprocessor_name": config.preprocessor.name,
        "stage1_model": metadata_b["stage1_model"],
        "num_factors": metadata_b["num_factors"],
        "artifact_path": str(artifact_context.bundle.artifact_dir),
        "output_dir": str(output_dir),
        "sharpe": _to_float(performance_stats["sharpe"]),
        "ret": _to_float(performance_stats["ret"]),
        "std": _to_float(performance_stats["std"]),
        "mean_turnover": _to_float(np.mean(turnover)),
        "mean_short_proportion": _to_float(np.mean(short_proportion)),
        "mean_leverage": _to_float(np.mean(leverage)),
        "num_test_days": int(len(np.asarray(performance_stats["returns"]))),
        "holding_days": int(config.evaluation.holding_days),
        # Preserve the original config representation here. Some experiments use
        # integer YYYYMMDD values while others use ISO date strings. For a
        # human-facing summary table, retaining the user-provided form is more
        # robust than forcing an integer cast.
        "start_date": str(config.evaluation.start_date),
        "end_date": str(config.evaluation.end_date),
        "artifact_oos_start_date": date_context["artifact_oos_start_date"],
        "artifact_oos_end_date": date_context["artifact_oos_end_date"],
        "effective_test_start_date": date_context["effective_test_start_date"],
        "effective_test_end_date": date_context["effective_test_end_date"],
    }


def _persist_stage2_outputs(
    config: Stage2Config,
    artifact_context,
    output_dir: Path,
    performance_stats: Dict[str, Any],
    date_context: Dict[str, str],
) -> Dict[str, str]:
    """
    Persist user-facing Stage 2 result files.

    The native simulation engine already writes heavy artifacts such as
    checkpoints and `WeightsComplete_*.npy`, but users also need lightweight
    outputs that can be inspected immediately after a run. We therefore save:

    1. a one-row CSV summary for quick spreadsheet inspection,
    2. a JSON summary for scripting and metadata-rich consumption,
    3. an `.npz` bundle with the full daily result series.
    """

    summary_row = _build_summary_row(
        config=config,
        artifact_context=artifact_context,
        output_dir=output_dir,
        performance_stats=performance_stats,
        date_context=date_context,
    )

    summary_csv_path = output_dir / "repo_stage2_summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)

    summary_json_payload = {
        "summary": summary_row,
        "manifest": {
            "run_name": config.runtime.run_name,
            "results_tag": config.runtime.results_tag,
            "policy_name": config.policy.name,
            "preprocessor_name": config.preprocessor.name,
            "artifact_path": str(artifact_context.bundle.artifact_dir),
            "output_dir": str(output_dir),
        },
    }
    with (output_dir / "repo_stage2_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_json_payload, handle, indent=2)

    # Save the full daily series separately so downstream analysis can read a
    # compact binary file instead of scraping plots or re-running Stage 2.
    timeseries_path = output_dir / "repo_stage2_timeseries.npz"
    np.savez_compressed(
        timeseries_path,
        dates=np.asarray(performance_stats["dates"]),
        returns=np.asarray(performance_stats["returns"], dtype=np.float32),
        turnover=np.asarray(performance_stats["turnover"], dtype=np.float32),
        short_proportion=np.asarray(performance_stats["short_proportion"], dtype=np.float32),
        leverage=np.asarray(performance_stats["leverage"], dtype=np.float32),
    )

    status_payload = {
        "status": "completed",
        "summary_csv_path": str(summary_csv_path),
        "summary_json_path": str(output_dir / "repo_stage2_summary.json"),
        "timeseries_path": str(timeseries_path),
        "progress_path": str(output_dir / "repo_stage2_progress.json"),
        "status_path": str(output_dir / "repo_stage2_status.json"),
        "artifact_path": str(artifact_context.bundle.artifact_dir),
        "output_dir": str(output_dir),
    }
    status_path = output_dir / "repo_stage2_status.json"
    with status_path.open("w", encoding="utf-8") as handle:
        json.dump(status_payload, handle, indent=2)

    return status_payload


def run_stage2(config_path: str | Path) -> Dict[str, Any]:
    """
    Execute Stage 2 against a standardised Stage 1 artifact bundle.
    """

    raw_config = load_config(config_path, expected_kind="stage2")
    config = Stage2Config.from_dict(raw_config)

    if config.runtime.backend != "native":
        raise NotImplementedError(
            f"Stage 2 backend '{config.runtime.backend}' is unsupported. "
            "The fully native repo only supports backend='native'."
        )

    artifact_context = load_stage2_artifact_context(config.artifact.artifact_path)
    policy_class = get_policy_class(config.policy.name)
    preprocessor = get_preprocessor(config.preprocessor.name)

    engine_config = _convert_to_native_engine_config(config)
    output_dir = Path(engine_config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_tag = (
        f"{config.runtime.run_name}"
        f"__{artifact_context.bundle.metadata['layer_b']['stage1_model']}"
        f"{artifact_context.bundle.metadata['layer_b']['num_factors']}"
    )

    residuals = np.load(artifact_context.bundle.residuals_path).astype(np.float32)
    daily_dates, date_context = _prepare_effective_daily_dates(
        artifact_context=artifact_context,
        config=config,
        residual_num_days=int(residuals.shape[0]),
    )

    comp_mtx_backend_obj: Any = None
    if config.evaluation.use_comp_mtx:
        if artifact_context.bundle.comp_mtx_path is None:
            raise ValueError(
                "Stage 2 requested use_comp_mtx=True, but the selected Stage 1 artifact "
                "does not contain a comp-matrix payload."
            )
        comp_kind = artifact_context.bundle.metadata["layer_a"]["comp_mtx_kind"]
        if comp_kind == "dense":
            comp_mtx_backend_obj = np.load(artifact_context.bundle.comp_mtx_path, mmap_mode="r")
        elif comp_kind == "chunked":
            comp_mtx_backend_obj = ChunkedCompMtxReader(str(artifact_context.bundle.comp_mtx_path))
        else:
            raise ValueError(f"Unknown comp_mtx_kind '{comp_kind}'.")

    device_ids, device = choose_device_configuration(
        requested_device=config.runtime.device,
        gpu_device_ids=config.runtime.gpu_device_ids,
    )
    logging.info("Stage 2 will run on device '%s' with device_ids=%s", device, device_ids)

    manifest = {
        "stage2_config_path": str(Path(config.config_path).resolve()),
        "artifact_path": str(artifact_context.bundle.artifact_dir),
        "native_output_dir": str(output_dir),
        "policy_name": config.policy.name,
        "preprocessor_name": config.preprocessor.name,
        "results_tag": config.runtime.results_tag,
        "backend": "native",
        "status": "running",
        "date_context": date_context,
    }
    with (output_dir / "repo_stage2_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    performance_stats = simulate(
        data=residuals,
        daily_dates=daily_dates,
        model=policy_class,
        preprocess=preprocessor.transform,
        config=engine_config,
        output_path=str(output_dir),
        model_tag=model_tag,
        comp_mtx=comp_mtx_backend_obj,
        save_params=True,
        device=device,
        device_ids=device_ids,
        artifact_bundle=artifact_context.bundle,
    )

    manifest["status"] = "completed"
    with (output_dir / "repo_stage2_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    output_paths = _persist_stage2_outputs(
        config=config,
        artifact_context=artifact_context,
        output_dir=output_dir,
        performance_stats=performance_stats,
        date_context=date_context,
    )
    manifest["summary_csv_path"] = output_paths["summary_csv_path"]
    manifest["summary_json_path"] = output_paths["summary_json_path"]
    manifest["timeseries_path"] = output_paths["timeseries_path"]
    manifest["progress_path"] = output_paths["progress_path"]
    with (output_dir / "repo_stage2_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    performance_stats["output_dir"] = str(output_dir)
    performance_stats["summary_csv_path"] = output_paths["summary_csv_path"]
    performance_stats["summary_json_path"] = output_paths["summary_json_path"]
    performance_stats["timeseries_path"] = output_paths["timeseries_path"]
    performance_stats["progress_path"] = output_paths["progress_path"]
    performance_stats["status_path"] = output_paths["status_path"]
    performance_stats["effective_test_start_date"] = date_context["effective_test_start_date"]
    performance_stats["effective_test_end_date"] = date_context["effective_test_end_date"]

    return performance_stats


def recover_stage2_from_checkpoints(config_path: str | Path) -> Dict[str, Any]:
    """
    Recover missing Stage 2 summary artifacts from an already completed run.

    This function reuses the saved rolling checkpoints instead of retraining the
    policy. It is primarily intended for cases where older runs finished before
    the repo started saving user-facing summary CSV/JSON files automatically.
    """

    raw_config = load_config(config_path, expected_kind="stage2")
    config = Stage2Config.from_dict(raw_config)

    if config.runtime.backend != "native":
        raise NotImplementedError(
            f"Stage 2 backend '{config.runtime.backend}' is unsupported. "
            "The fully native repo only supports backend='native'."
        )

    artifact_context = load_stage2_artifact_context(config.artifact.artifact_path)
    policy_class = get_policy_class(config.policy.name)
    preprocessor = get_preprocessor(config.preprocessor.name)

    engine_config = _convert_to_native_engine_config(config)
    output_dir = Path(engine_config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_tag = (
        f"{config.runtime.run_name}"
        f"__{artifact_context.bundle.metadata['layer_b']['stage1_model']}"
        f"{artifact_context.bundle.metadata['layer_b']['num_factors']}"
    )

    residuals = np.load(artifact_context.bundle.residuals_path).astype(np.float32)
    daily_dates, date_context = _prepare_effective_daily_dates(
        artifact_context=artifact_context,
        config=config,
        residual_num_days=int(residuals.shape[0]),
    )

    comp_mtx_backend_obj: Any = None
    if config.evaluation.use_comp_mtx:
        if artifact_context.bundle.comp_mtx_path is None:
            raise ValueError(
                "Stage 2 requested use_comp_mtx=True, but the selected Stage 1 artifact "
                "does not contain a comp-matrix payload."
            )
        comp_kind = artifact_context.bundle.metadata["layer_a"]["comp_mtx_kind"]
        if comp_kind == "dense":
            comp_mtx_backend_obj = np.load(artifact_context.bundle.comp_mtx_path, mmap_mode="r")
        elif comp_kind == "chunked":
            comp_mtx_backend_obj = ChunkedCompMtxReader(str(artifact_context.bundle.comp_mtx_path))
        else:
            raise ValueError(f"Unknown comp_mtx_kind '{comp_kind}'.")

    device_ids, device = choose_device_configuration(
        requested_device=config.runtime.device,
        gpu_device_ids=config.runtime.gpu_device_ids,
    )
    logging.info("Stage 2 recovery will run on device '%s' with device_ids=%s", device, device_ids)

    manifest = {
        "stage2_config_path": str(Path(config.config_path).resolve()),
        "artifact_path": str(artifact_context.bundle.artifact_dir),
        "native_output_dir": str(output_dir),
        "policy_name": config.policy.name,
        "preprocessor_name": config.preprocessor.name,
        "results_tag": config.runtime.results_tag,
        "backend": "native",
        "status": "recovering",
        "date_context": date_context,
    }
    with (output_dir / "repo_stage2_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    performance_stats = _load_recoverable_partial_series(
        output_dir=output_dir,
        holding_days=int(config.evaluation.holding_days),
    )
    recovered_from_partials = performance_stats is not None
    if performance_stats is None:
        logging.info(
            "No completed repo_stage2_partial.npz found; falling back to checkpoint-based recovery."
        )
        performance_stats = recover_from_checkpoints(
            data=residuals,
            daily_dates=daily_dates,
            model=policy_class,
            preprocess=preprocessor.transform,
            config=engine_config,
            output_path=str(output_dir),
            model_tag=model_tag,
            comp_mtx=comp_mtx_backend_obj,
            device=device,
            device_ids=device_ids,
            artifact_bundle=artifact_context.bundle,
        )
    else:
        logging.info(
            "Recovered exact Stage 2 series from repo_stage2_partial.npz without re-evaluating checkpoints."
        )

    manifest["status"] = "completed"
    manifest["recovered_from_checkpoints"] = not recovered_from_partials
    manifest["recovered_from_partials"] = recovered_from_partials
    with (output_dir / "repo_stage2_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    output_paths = _persist_stage2_outputs(
        config=config,
        artifact_context=artifact_context,
        output_dir=output_dir,
        performance_stats=performance_stats,
        date_context=date_context,
    )
    manifest["summary_csv_path"] = output_paths["summary_csv_path"]
    manifest["summary_json_path"] = output_paths["summary_json_path"]
    manifest["timeseries_path"] = output_paths["timeseries_path"]
    manifest["progress_path"] = output_paths["progress_path"]
    with (output_dir / "repo_stage2_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    performance_stats["output_dir"] = str(output_dir)
    performance_stats["summary_csv_path"] = output_paths["summary_csv_path"]
    performance_stats["summary_json_path"] = output_paths["summary_json_path"]
    performance_stats["timeseries_path"] = output_paths["timeseries_path"]
    performance_stats["progress_path"] = output_paths["progress_path"]
    performance_stats["status_path"] = output_paths["status_path"]
    performance_stats["effective_test_start_date"] = date_context["effective_test_start_date"]
    performance_stats["effective_test_end_date"] = date_context["effective_test_end_date"]

    return performance_stats
