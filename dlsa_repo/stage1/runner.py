"""
Native Stage 1 runner.

This module is the first place where the refactor stops being a shell around
the old project and becomes a truly standalone implementation. Its job is to:

1. load the Stage 1 config,
2. ensure the DLAP data has been preprocessed inside ``DLSA_repo``,
3. execute the requested native factor-model family,
4. collect the numerical outputs produced by that family, and
5. rewrite them into the standard artifact bundle consumed by Stage 2.

The numerical model classes still save their own family-specific filenames
internally because those names are already well tested. The runner therefore
plays an important translation role: it lets the native models keep their
validated output conventions while exposing one clean, stable contract to the
rest of the repo.
"""

from __future__ import annotations

import glob
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..shared.config import load_config
from ..shared.paths import make_repo_relative, resolve_from_repo
from .artifacts import Stage1ArtifactBundle, write_stage1_bundle
from .models import (
    CAResidualModelDLAP,
    FamaFrenchResidualModelDLAP,
    IPCAResidualModelDLAP,
    PCAResidualModelDLAP,
)
from .preprocess import ensure_ff8_factor_csv, ensure_preprocessed_dlap_data
from .schema import Stage1Config


def _normalize_family_name(family: str) -> str:
    """
    Normalize family names so the runner accepts a few natural spellings.

    This keeps the config surface friendlier without making the dispatch logic
    fuzzy. For example, ``fama_french`` and ``famafrench`` should clearly mean
    the same thing.
    """

    return str(family).lower().replace("-", "").replace("_", "")


def _maybe_enabled_chunking(chunking_cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Return ``None`` when chunking is disabled.

    The migrated CA/IPCA implementations expect either:

    - ``None``: do not use chunked comp-matrix output, or
    - a mapping with the chunking parameters.
    """

    if not chunking_cfg:
        return None
    if not bool(chunking_cfg.get("enabled", False)):
        return None
    return dict(chunking_cfg)


def _find_single(path_pattern: str) -> Path:
    """
    Resolve exactly one artifact path from a glob pattern.

    Failing loudly here is deliberate. If a native model unexpectedly emits
    multiple candidate files, the repo should stop rather than silently attach
    the wrong residuals or comp-matrix payload to the artifact bundle.
    """

    matches = sorted(glob.glob(path_pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one match for pattern '{path_pattern}', found {len(matches)}."
        )
    return Path(matches[0]).resolve()


def _save_contract_sidecars(
    raw_output_dir: Path,
    *,
    model: Any,
    cap_proportion: float,
) -> Dict[str, Path]:
    """
    Materialize bundle-required payloads that some legacy families never wrote.

    CA and IPCA already save ``mask``, ``super_mask`` and ``first-oos-date``.
    PCA and Fama-French historically did not, so the runner creates stable
    contract sidecars using the model state after estimation.
    """

    sidecar_dir = raw_output_dir / "_contract_sidecars"
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    # ``monthly_mask`` is the month-level tradability filter used to decide
    # which assets were even eligible for consideration at each re-estimation
    # step. Stage 2 does not consume it directly, but it is valuable audit
    # information and remains part of the Stage 1 bundle contract.
    mask_path = sidecar_dir / f"mask_{cap_proportion}_cap.npy"
    np.save(mask_path, np.asarray(model.monthly_mask))

    assets_to_consider = np.asarray(model.assets_to_consider, dtype=bool)
    assets_to_consider_path = sidecar_dir / "assets_to_consider.npy"
    np.save(assets_to_consider_path, assets_to_consider)

    # ``super_mask`` defines the broad asset universe over which Stage 1 wrote
    # comp_mtx rows/columns. When a family did not expose this explicitly, the
    # safest fallback is to use the surviving assets-to-consider universe.
    if hasattr(model, "first_oos_monthly_idx"):
        try:
            monthly_start = max(int(model.first_oos_monthly_idx) - 1, 0)
            monthly_mask = np.asarray(model.monthly_mask, dtype=bool)
            super_mask = np.count_nonzero(monthly_mask[monthly_start:], axis=0) >= 1
        except Exception:
            super_mask = assets_to_consider.copy()
    else:
        super_mask = assets_to_consider.copy()

    super_mask_path = sidecar_dir / f"super_mask_{cap_proportion}.npy"
    np.save(super_mask_path, np.asarray(super_mask, dtype=bool))

    first_oos_path = sidecar_dir / "first-oos-date.npy"
    first_oos_idx = int(model.first_oos_daily_idx)
    first_oos_date = int(model.daily_dates[first_oos_idx].strftime("%Y%m%d"))
    np.save(first_oos_path, np.array([first_oos_idx, first_oos_date], dtype=np.int64))

    return {
        "mask": mask_path,
        "super_mask": super_mask_path,
        "assets_to_consider": assets_to_consider_path,
        "first_oos_date": first_oos_path,
    }


def _run_native_stage1_family(
    config: Stage1Config,
    *,
    raw_output_dir: Path,
    preprocessed_paths: Dict[str, Path],
) -> Dict[str, Path]:
    """
    Execute the requested Stage 1 model family entirely within ``DLSA_repo``.

    Returns a dictionary of resolved file paths that can be passed directly to
    the standard artifact writer.
    """

    family = _normalize_family_name(config.model.family)
    k = int(config.model.num_factors)
    cap = float(config.model.cap_proportion)
    options = dict(config.model.options)
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    chunking_enabled = _maybe_enabled_chunking(config.model.chunking) is not None

    if family in {"pca", "famafrench"}:
        if bool(config.model.feature_analysis.get("enabled", False)):
            raise NotImplementedError(
                f"Stage 1 family '{config.model.family}' does not yet implement "
                "feature_analysis in the fully native repo."
            )
        if bool(config.model.feature_subset.get("enabled", False)):
            raise NotImplementedError(
                f"Stage 1 family '{config.model.family}' does not yet implement "
                "feature_subset selection in the fully native repo."
            )
        if bool(config.model.emit_comp_mtx) and chunking_enabled:
            raise NotImplementedError(
                f"Stage 1 family '{config.model.family}' does not yet implement "
                "chunked comp_mtx output in the fully native repo. Disable "
                "chunking or set emit_comp_mtx=false for now."
            )

    common_kwargs = {
        "output_dir": str(raw_output_dir),
        "monthly_data_returns_idx": config.model.monthly_data_returns_idx,
        "monthly_data_market_cap_idx": config.model.monthly_data_market_cap_idx,
        "debug": config.model.debug,
    }

    sidecars: Dict[str, Path]

    if family == "ipca":
        model = IPCAResidualModelDLAP(
            path_monthly_data=str(preprocessed_paths["monthly_data_npz"]),
            path_daily_data=str(preprocessed_paths["daily_returns_npz"]),
            path_monthly_data_unnormalized=str(
                preprocessed_paths["monthly_data_unnormalized_npz"]
            ),
            num_characteristics=config.model.num_characteristics,
            **common_kwargs,
        )
        model.estimate_daily_oos_residuals(
            save=True,
            weighted=False,
            cap_proportion=cap,
            num_factors_list=[k],
            initial_months=config.model.initial_months,
            size_window=config.model.size_window,
            reestimation_freq=config.model.reestimation_freq,
            max_iters=int(options.get("max_iters", 1500)),
            tol=float(options.get("tol", 1e-3)),
            log_freq=int(options.get("log_freq", 8)),
            compute_residuals=True,
            save_mask=True,
            save_beta=bool(options.get("save_beta", False)),
            save_gamma=bool(options.get("save_gamma", False)),
            save_rmonth=bool(options.get("save_rmonth", False)),
            save_sparse_weights_month=bool(
                options.get("save_sparse_weights_month", False)
            ),
            skip_oos=bool(options.get("skip_oos", False)),
            emit_comp_mtx=bool(config.model.emit_comp_mtx),
            comp_mtx_chunking=_maybe_enabled_chunking(config.model.chunking),
            feature_analysis=config.model.feature_analysis or None,
            feature_subset=config.model.feature_subset or None,
        )
        sidecars = _save_contract_sidecars(
            raw_output_dir, model=model, cap_proportion=cap
        )

        residuals = _find_single(
            str(
                raw_output_dir
                / f"IPCA_DailyOOSresiduals*_{k}_factors_*_{cap}_cap*.npy"
            )
        )
        idxs_selected = _find_single(
            str(
                raw_output_dir / f"IPCA_idxs-selected-all*_{k}_factors_*_{cap}_cap*.npy"
            )
        )
        comp_mtx = None
        if config.model.emit_comp_mtx:
            comp_matches = sorted(
                glob.glob(
                    str(
                        raw_output_dir
                        / f"*DailyMatrixOOSresiduals*_{k}_factors_*_{cap}_cap*"
                    )
                )
            )
            for match in comp_matches:
                candidate = Path(match).resolve()
                if candidate.is_dir() or candidate.suffix == ".npy":
                    comp_mtx = candidate
                    break

    elif family == "ca":
        model = CAResidualModelDLAP(
            path_monthly_data=str(preprocessed_paths["monthly_data_npz"]),
            path_daily_data=str(preprocessed_paths["daily_returns_npz"]),
            path_monthly_data_unnormalized=str(
                preprocessed_paths["monthly_data_unnormalized_npz"]
            ),
            num_characteristics=config.model.num_characteristics,
            **common_kwargs,
        )
        model.estimate_daily_oos_residuals(
            save=True,
            weighted=False,
            cap_proportion=cap,
            num_factors_list=[k],
            initial_months=config.model.initial_months,
            size_window=config.model.size_window,
            reestimation_freq=config.model.reestimation_freq,
            max_iters=int(options.get("max_iters", 0)),
            tol=float(options.get("tol", 0.0)),
            log_freq=int(options.get("log_freq", 8)),
            compute_residuals=True,
            save_mask=True,
            save_beta=bool(options.get("save_beta", False)),
            save_rmonth=bool(options.get("save_rmonth", False)),
            skip_oos=bool(options.get("skip_oos", False)),
            comp_mtx_chunking=_maybe_enabled_chunking(config.model.chunking),
            ca=options,
            feature_analysis=config.model.feature_analysis or None,
            feature_subset=config.model.feature_subset or None,
        )
        sidecars = _save_contract_sidecars(
            raw_output_dir, model=model, cap_proportion=cap
        )

        residuals = _find_single(
            str(raw_output_dir / f"CA_DailyOOSresiduals*_{k}_factors_*_{cap}_cap*.npy")
        )
        idxs_selected = _find_single(
            str(raw_output_dir / f"CA_idxs-selected-all*_{k}_factors_*_{cap}_cap*.npy")
        )
        comp_mtx = None
        emit_comp_mtx = bool(options.get("emit_comp_mtx", config.model.emit_comp_mtx))
        if emit_comp_mtx:
            comp_matches = sorted(
                glob.glob(
                    str(
                        raw_output_dir
                        / f"*DailyMatrixOOSresiduals*_{k}_factors_*_{cap}_cap*"
                    )
                )
            )
            for match in comp_matches:
                candidate = Path(match).resolve()
                if candidate.is_dir() or candidate.suffix == ".npy":
                    comp_mtx = candidate
                    break

    elif family == "pca":
        model = PCAResidualModelDLAP(
            path_daily_data=str(preprocessed_paths["daily_returns_npz"]),
            path_monthly_data_unnormalized=str(
                preprocessed_paths["monthly_data_unnormalized_npz"]
            ),
            path_monthly_data=str(preprocessed_paths["monthly_data_npz"]),
            **common_kwargs,
        )
        initial_oos_year = int(
            options.get("initial_oos_year", preprocessed_paths["begin_year"] + 35)
        )
        size_covariance_window = int(options.get("size_covariance_window", 252))
        model.estimate_daily_oos_residuals(
            save=True,
            initial_oos_year=initial_oos_year,
            size_window=config.model.size_window,
            size_covariance_window=size_covariance_window,
            cap_proportion=cap,
            num_factors_list=[k],
            save_comp_mtx=bool(config.model.emit_comp_mtx),
        )
        sidecars = _save_contract_sidecars(
            raw_output_dir, model=model, cap_proportion=cap
        )

        residuals = _find_single(
            str(raw_output_dir / f"AvPCA_OOSresiduals_{k}_factors_*_{cap}_Cap.npy")
        )
        idxs_selected = _find_single(
            str(raw_output_dir / f"AvPCA_idxs-selected-all_{k}_factors_*_{cap}_Cap.npy")
        )
        comp_mtx = None
        if config.model.emit_comp_mtx:
            comp_mtx = _find_single(
                str(
                    raw_output_dir
                    / f"AvPCA_OOSMatrixresiduals_{k}_factors_*_{cap}_Cap.npy"
                )
            )

    elif family == "famafrench":
        ff8_path = options.get(
            "daily_fama_french_8_factors_csv_path",
            str(preprocessed_paths["data_root"] / "FamaFrench8Daily.csv"),
        )
        ff8_path = ensure_ff8_factor_csv(ff8_path)
        model = FamaFrenchResidualModelDLAP(
            daily_returns_path=str(preprocessed_paths["daily_returns_npz"]),
            monthly_data_unnormalized_path=str(
                preprocessed_paths["monthly_data_unnormalized_npz"]
            ),
            monthly_data_path=str(preprocessed_paths["monthly_data_npz"]),
            daily_fama_french_8_factors_path=str(ff8_path),
            **common_kwargs,
        )
        initial_oos_year = int(
            options.get("initial_oos_year", preprocessed_paths["begin_year"] + 35)
        )
        model.estimate_daily_oos_residuals(
            save=True,
            initial_oos_year=initial_oos_year,
            size_window=int(options.get("window_size", config.model.size_window)),
            cap_proportion=cap,
            num_factors_list=[k],
            save_comp_mtx=bool(config.model.emit_comp_mtx),
        )
        sidecars = _save_contract_sidecars(
            raw_output_dir, model=model, cap_proportion=cap
        )

        residuals = _find_single(
            str(
                raw_output_dir
                / f"DailyFamaFrench_OOSresiduals_{k}_factors_*_{cap}_Cap.npy"
            )
        )
        idxs_selected = _find_single(
            str(
                raw_output_dir
                / f"DailyFamaFrench_idxs-selected-all_{k}_factors_*_{cap}_Cap.npy"
            )
        )
        comp_mtx = None
        if config.model.emit_comp_mtx:
            comp_mtx = _find_single(
                str(
                    raw_output_dir
                    / f"DailyFamaFrench_OOSMatrixresiduals_{k}_factors_*_{cap}_Cap.npy"
                )
            )
    else:
        raise NotImplementedError(
            f"Unsupported native Stage 1 family '{config.model.family}'."
        )

    return {
        "raw_output_dir": raw_output_dir,
        "residuals": residuals,
        "idxs_selected_all": idxs_selected,
        "first_oos_date": sidecars["first_oos_date"],
        "super_mask": sidecars["super_mask"],
        "assets_to_consider": sidecars["assets_to_consider"],
        "mask": sidecars["mask"],
        "comp_mtx": comp_mtx,
        "daily_returns_npz": preprocessed_paths["daily_returns_npz"],
        "monthly_data_npz": preprocessed_paths["monthly_data_npz"],
    }


def _write_stage1_summary(bundle: Stage1ArtifactBundle) -> Path:
    """
    Write a lightweight Stage 1 summary next to the artifact bundle metadata.

    ``metadata.json`` remains the authoritative contract document, but a small
    summary file makes it much easier for users to answer operational questions
    immediately after a run:

    - where is the artifact,
    - which family/factor count produced it,
    - whether a comp-matrix was emitted,
    - which key payload paths should be inspected first.
    """

    layer_a = bundle.metadata["layer_a"]
    layer_b = bundle.metadata["layer_b"]
    summary_payload = {
        "run_name": layer_b["run_name"],
        "stage1_model": layer_b["stage1_model"],
        "num_factors": int(layer_b["num_factors"]),
        "artifact_dir": str(bundle.artifact_dir),
        "metadata_path": str(bundle.metadata_path),
        "residuals_path": str(bundle.residuals_path),
        "idxs_selected_all_path": str(bundle.idxs_selected_all_path),
        "first_oos_date_path": str(bundle.first_oos_date_path),
        "comp_mtx_path": str(bundle.comp_mtx_path) if bundle.comp_mtx_path is not None else None,
        "has_comp_mtx": bool(layer_a["has_comp_mtx"]),
        "comp_mtx_kind": layer_a["comp_mtx_kind"],
        "residual_shape": layer_a["residual_shape"],
        "first_oos_date": layer_a["first_oos_date"],
    }
    summary_path = bundle.artifact_dir / "repo_stage1_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
    return summary_path


def run_stage1(config_path: str | Path) -> Stage1ArtifactBundle:
    """
    Execute Stage 1 natively and emit one standard artifact bundle.

    The returned bundle is the only object Stage 2 should depend on. Everything
    before that point is internal Stage 1 implementation detail.
    """

    raw_config = load_config(config_path, expected_kind="stage1")
    config = Stage1Config.from_dict(raw_config)
    if config.model.backend != "native":
        raise ValueError(
            "Fully native DLSA_repo expects stage1.model.backend='native'. "
            f"Got '{config.model.backend}'."
        )

    preprocessed_paths = ensure_preprocessed_dlap_data(config.dataset)
    preprocessed_paths["begin_year"] = config.dataset.begin_year
    preprocessed_paths["data_root"] = preprocessed_paths["data_root"]

    raw_output_dir = (
        resolve_from_repo(config.model.output_root) / config.model.run_name / "native_stage1"
    )
    artifact_dir = (
        resolve_from_repo(config.model.output_root) / config.model.run_name / "artifact"
    )

    # A rerun with the same ``run_name`` should be deterministic and should not
    # inherit partially written chunk metadata or stale artifact files from a
    # previous failed attempt. We therefore clear both the native raw-output
    # directory and the bundle directory before starting a fresh Stage 1 run.
    for stale_dir in (raw_output_dir, artifact_dir):
        if stale_dir.exists():
            logging.info("Removing stale Stage 1 output directory before rerun: %s", stale_dir)
            shutil.rmtree(stale_dir)

    backend_payloads = _run_native_stage1_family(
        config,
        raw_output_dir=raw_output_dir,
        preprocessed_paths=preprocessed_paths,
    )

    extra_layer_b = {
        "initial_months": config.model.initial_months,
        "size_window": config.model.size_window,
        "reestimation_freq": config.model.reestimation_freq,
        "num_characteristics": config.model.num_characteristics,
        "model_options": config.model.options,
        "feature_analysis": config.model.feature_analysis,
        "feature_subset": config.model.feature_subset,
        "chunking": config.model.chunking,
        "dataset": {
            "begin_year": config.dataset.begin_year,
            "end_year": config.dataset.end_year,
        },
        "raw_output_dir": make_repo_relative(backend_payloads["raw_output_dir"]),
        "monthly_data_path": make_repo_relative(backend_payloads["monthly_data_npz"]),
    }

    bundle = write_stage1_bundle(
        artifact_dir=artifact_dir,
        residuals_path=backend_payloads["residuals"],
        idxs_selected_all_path=backend_payloads["idxs_selected_all"],
        first_oos_date_path=backend_payloads["first_oos_date"],
        super_mask_path=backend_payloads["super_mask"],
        assets_to_consider_path=backend_payloads["assets_to_consider"],
        mask_path=backend_payloads["mask"],
        comp_mtx_path=backend_payloads["comp_mtx"],
        daily_returns_npz_path=backend_payloads["daily_returns_npz"],
        cap_proportion=config.model.cap_proportion,
        stage1_model=config.model.family,
        backend="native",
        run_name=config.model.run_name,
        num_factors=config.model.num_factors,
        config_path=config.config_path,
        extra_layer_b=extra_layer_b,
    )
    summary_path = _write_stage1_summary(bundle)
    logging.info("Stage 1 summary written to: %s", summary_path)
    return bundle
