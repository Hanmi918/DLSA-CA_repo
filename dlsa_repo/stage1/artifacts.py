"""
Stage 1 artifact contract and bundle creation helpers.

The refactor standardises Stage 1 outputs into one bundle per run. This module
is the centre of that contract.

The bundle format deliberately uses simple filenames:

- ``residuals.npy``
- ``idxs_selected_all.npy``
- ``first_oos_date.npy``
- ``super_mask.npy``
- ``assets_to_consider.npy``
- ``metadata.json``

Optional payloads:

- ``mask.npy``
- ``comp_mtx.npy`` or ``comp_mtx_chunks/``

By making the Stage 1 payload names stable, Stage 2 no longer needs to infer
filepaths from model family, factor count, window protocol, and naming
conventions.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..shared.paths import make_repo_relative
from .chunked_comp_mtx import ChunkedCompMtxReader


ARTIFACT_VERSION = 1


@dataclass
class Stage1ArtifactBundle:
    """Resolved file locations for one standardised Stage 1 artifact bundle."""

    artifact_dir: Path
    metadata_path: Path
    residuals_path: Path
    idxs_selected_all_path: Path
    first_oos_date_path: Path
    super_mask_path: Path
    assets_to_consider_path: Path
    mask_path: Optional[Path]
    comp_mtx_path: Optional[Path]
    metadata: Dict[str, Any]


def _copy_payload(source: Path, destination: Path) -> None:
    """
    Copy either a file or a directory into the artifact bundle.

    The comp-matrix payload is the reason this helper exists. A dense matrix is
    one file, while a chunked artifact is a directory tree. Treating both cases
    through a single helper keeps the bundle writer compact and easy to follow.
    """

    if source.is_dir():
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _extract_daily_returns_summary(daily_returns_npz_path: Path) -> Dict[str, Any]:
    """
    Read lightweight validation metadata from the preprocessed daily returns file.

    Claude suggested that Layer A should remain easy to audit and not jump
    directly to opaque hashes unless necessary. The fields produced here follow
    that principle:

    - number of days,
    - number of assets,
    - date range.
    """

    with np.load(daily_returns_npz_path, allow_pickle=True) as payload:
        if "data" in payload:
            returns = payload["data"]
        elif "daily_returns" in payload:
            returns = payload["daily_returns"]
        else:
            raise ValueError(
                f"Could not find returns array in '{daily_returns_npz_path}'. "
                "Expected one of the keys {'data', 'daily_returns'}."
            )

        if "daily_dates" in payload:
            dates = payload["daily_dates"]
        elif "date" in payload:
            dates = payload["date"]
        else:
            raise ValueError(
                f"Could not find daily date axis in '{daily_returns_npz_path}'. "
                "Expected one of the keys {'daily_dates', 'date'}."
            )

    return {
        "daily_returns_num_days": int(returns.shape[0]),
        "daily_returns_num_assets": int(returns.shape[1]),
        "daily_returns_date_range": [str(int(dates[0])), str(int(dates[-1]))],
    }


def _validate_stage1_payload_consistency(
    *,
    residuals_source: Path,
    idxs_source: Path,
    first_oos_source: Path,
    super_mask_source: Path,
    assets_source: Path,
    daily_returns_source: Path,
    comp_source: Optional[Path],
) -> Dict[str, Any]:
    """
    Validate that Stage 1 payloads agree on their basic dimensions.

    The bundle writer is the last place where family-specific raw outputs are
    still visible together. Performing consistency checks here lets the repo
    fail loudly if a backend emitted a malformed artifact, instead of allowing a
    mismatched bundle to reach Stage 2 and fail hours later.
    """

    residual_shape = tuple(np.load(residuals_source, mmap_mode="r").shape)
    idxs_shape = tuple(np.load(idxs_source, mmap_mode="r").shape)
    if residual_shape != idxs_shape:
        raise ValueError(
            "Stage 1 residuals and idxs_selected_all must have the same shape, "
            f"but got residuals={residual_shape} and idxs_selected_all={idxs_shape}."
        )

    first_oos_daily_info = np.load(first_oos_source, allow_pickle=True)
    if len(first_oos_daily_info) < 2:
        raise ValueError(
            f"first_oos_date payload '{first_oos_source}' must contain at least [index, date]."
        )
    first_oos_index = int(first_oos_daily_info[0])

    with np.load(daily_returns_source, allow_pickle=True) as payload:
        if "data" in payload:
            daily_returns = payload["data"]
        elif "daily_returns" in payload:
            daily_returns = payload["daily_returns"]
        else:
            raise ValueError(f"Could not find daily returns array in '{daily_returns_source}'.")

    if first_oos_index < 0 or first_oos_index + residual_shape[0] > daily_returns.shape[0]:
        raise ValueError(
            "Stage 1 residual panel does not fit inside the referenced daily returns file. "
            f"first_oos_index={first_oos_index}, residual_days={residual_shape[0]}, "
            f"daily_returns_days={daily_returns.shape[0]}."
        )

    # ``super_mask`` and ``assets_to_consider`` index the full Stage 1 asset
    # universe. They are not "counts of active assets"; they are 1-D selector
    # arrays whose *length* must be compatible with the residual panel's asset
    # dimension. Using ``sum()`` here would be wrong because a sparse mask can
    # still be perfectly valid for a full-universe residual panel.
    super_mask = np.load(super_mask_source, mmap_mode="r")
    assets_to_consider = np.load(assets_source, mmap_mode="r")
    if super_mask.ndim != 1 or assets_to_consider.ndim != 1:
        raise ValueError(
            "super_mask and assets_to_consider must both be 1-D arrays, "
            f"but got super_mask.ndim={super_mask.ndim} and "
            f"assets_to_consider.ndim={assets_to_consider.ndim}."
        )
    if super_mask.shape[0] < residual_shape[1]:
        raise ValueError(
            "super_mask is shorter than the residual panel asset dimension. "
            f"len(super_mask)={super_mask.shape[0]}, residual_assets={residual_shape[1]}."
        )
    if assets_to_consider.shape[0] < residual_shape[1]:
        raise ValueError(
            "assets_to_consider is shorter than the residual panel asset dimension. "
            f"len(assets_to_consider)={assets_to_consider.shape[0]}, "
            f"residual_assets={residual_shape[1]}."
        )

    if comp_source is not None:
        if comp_source.is_dir():
            comp_shape = tuple(ChunkedCompMtxReader(str(comp_source)).shape)
        else:
            comp_shape = tuple(np.load(comp_source, mmap_mode="r").shape)
        if comp_shape[0] != residual_shape[0]:
            raise ValueError(
                "Stage 1 composition matrix time dimension must match residual days, "
                f"but got comp_mtx_days={comp_shape[0]} and residual_days={residual_shape[0]}."
            )

    return {
        "residual_shape": list(residual_shape),
        "first_oos_index": first_oos_index,
        "first_oos_date": str(int(first_oos_daily_info[1])),
    }


def write_stage1_bundle(
    artifact_dir: str | Path,
    *,
    residuals_path: str | Path,
    idxs_selected_all_path: str | Path,
    first_oos_date_path: str | Path,
    super_mask_path: str | Path,
    assets_to_consider_path: str | Path,
    daily_returns_npz_path: str | Path,
    cap_proportion: float,
    stage1_model: str,
    backend: str,
    run_name: str,
    num_factors: int,
    config_path: str,
    extra_layer_b: Optional[Dict[str, Any]] = None,
    mask_path: Optional[str | Path] = None,
    comp_mtx_path: Optional[str | Path] = None,
) -> Stage1ArtifactBundle:
    """
    Create a standardised Stage 1 artifact bundle.

    Parameters
    ----------
    artifact_dir:
        Destination directory for the bundle.
    residuals_path, idxs_selected_all_path, ...
        Source payloads generated by the Stage 1 backend.
    daily_returns_npz_path:
        Preprocessed daily returns file used later by Stage 2. This path is
        recorded in Layer A because Stage 2 genuinely depends on it.

    Returns
    -------
    Stage1ArtifactBundle
        Resolved bundle description that downstream code can consume directly.
    """

    artifact_dir = Path(artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    residuals_source = Path(residuals_path).resolve()
    idxs_source = Path(idxs_selected_all_path).resolve()
    first_oos_source = Path(first_oos_date_path).resolve()
    super_mask_source = Path(super_mask_path).resolve()
    assets_source = Path(assets_to_consider_path).resolve()
    daily_returns_source = Path(daily_returns_npz_path).resolve()
    mask_source = Path(mask_path).resolve() if mask_path is not None else None
    comp_source = Path(comp_mtx_path).resolve() if comp_mtx_path is not None else None

    validation_summary = _validate_stage1_payload_consistency(
        residuals_source=residuals_source,
        idxs_source=idxs_source,
        first_oos_source=first_oos_source,
        super_mask_source=super_mask_source,
        assets_source=assets_source,
        daily_returns_source=daily_returns_source,
        comp_source=comp_source,
    )

    residuals_target = artifact_dir / "residuals.npy"
    idxs_target = artifact_dir / "idxs_selected_all.npy"
    first_oos_target = artifact_dir / "first_oos_date.npy"
    super_mask_target = artifact_dir / "super_mask.npy"
    assets_target = artifact_dir / "assets_to_consider.npy"

    _copy_payload(residuals_source, residuals_target)
    _copy_payload(idxs_source, idxs_target)
    _copy_payload(first_oos_source, first_oos_target)
    _copy_payload(super_mask_source, super_mask_target)
    _copy_payload(assets_source, assets_target)

    mask_target: Optional[Path] = None
    if mask_source is not None:
        mask_target = artifact_dir / "mask.npy"
        _copy_payload(mask_source, mask_target)

    comp_target: Optional[Path] = None
    comp_kind = "none"
    if comp_source is not None:
        comp_kind = "chunked" if comp_source.is_dir() else "dense"
        comp_target = artifact_dir / ("comp_mtx_chunks" if comp_source.is_dir() else "comp_mtx.npy")
        _copy_payload(comp_source, comp_target)

    layer_a = {
        "artifact_version": ARTIFACT_VERSION,
        "residual_shape": validation_summary["residual_shape"],
        "first_oos_date_index": validation_summary["first_oos_index"],
        "first_oos_date": validation_summary["first_oos_date"],
        "cap_proportion": float(cap_proportion),
        "has_comp_mtx": comp_source is not None,
        "comp_mtx_kind": comp_kind,
        "daily_returns_path": make_repo_relative(daily_returns_source),
    }
    layer_a.update(_extract_daily_returns_summary(daily_returns_source))

    layer_b = {
        "run_name": run_name,
        "stage1_model": stage1_model,
        "backend": backend,
        "num_factors": int(num_factors),
        "source_config_path": make_repo_relative(Path(config_path).resolve()),
        "source_payloads": {
            "residuals": make_repo_relative(residuals_source),
            "idxs_selected_all": make_repo_relative(idxs_source),
            "first_oos_date": make_repo_relative(first_oos_source),
            "super_mask": make_repo_relative(super_mask_source),
            "assets_to_consider": make_repo_relative(assets_source),
            "mask": make_repo_relative(mask_source) if mask_source else None,
            "comp_mtx": make_repo_relative(comp_source) if comp_source else None,
        },
    }
    if extra_layer_b:
        layer_b.update(extra_layer_b)

    metadata = {"layer_a": layer_a, "layer_b": layer_b}
    metadata_path = artifact_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return Stage1ArtifactBundle(
        artifact_dir=artifact_dir,
        metadata_path=metadata_path,
        residuals_path=residuals_target,
        idxs_selected_all_path=idxs_target,
        first_oos_date_path=first_oos_target,
        super_mask_path=super_mask_target,
        assets_to_consider_path=assets_target,
        mask_path=mask_target,
        comp_mtx_path=comp_target,
        metadata=metadata,
    )


def load_stage1_bundle(artifact_dir: str | Path) -> Stage1ArtifactBundle:
    """
    Load a previously written Stage 1 bundle.

    This helper does not load every large array into memory immediately. It
    resolves the paths and reads metadata first so that downstream code can make
    decisions lazily.
    """

    artifact_dir = Path(artifact_dir).resolve()
    metadata_path = artifact_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Stage 1 artifact bundle is incomplete: missing 'metadata.json' at "
            f"'{metadata_path}'. This usually means Stage 1 did not finish writing "
            "the bundle, or Stage 2 is pointing at a stale/incomplete artifact directory."
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    comp_path: Optional[Path]
    if bool(metadata["layer_a"]["has_comp_mtx"]):
        if metadata["layer_a"]["comp_mtx_kind"] == "chunked":
            comp_path = artifact_dir / "comp_mtx_chunks"
        else:
            comp_path = artifact_dir / "comp_mtx.npy"
    else:
        comp_path = None

    mask_path = artifact_dir / "mask.npy"
    if not mask_path.exists():
        mask_path = None

    required_paths = {
        "residuals": artifact_dir / "residuals.npy",
        "idxs_selected_all": artifact_dir / "idxs_selected_all.npy",
        "first_oos_date": artifact_dir / "first_oos_date.npy",
        "super_mask": artifact_dir / "super_mask.npy",
        "assets_to_consider": artifact_dir / "assets_to_consider.npy",
    }
    for label, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Stage 1 artifact bundle at '{artifact_dir}' is missing required payload '{label}': {path}"
            )
    if comp_path is not None and not comp_path.exists():
        raise FileNotFoundError(
            f"Stage 1 artifact bundle at '{artifact_dir}' declares a comp-mtx payload, but '{comp_path}' does not exist."
        )

    return Stage1ArtifactBundle(
        artifact_dir=artifact_dir,
        metadata_path=metadata_path,
        residuals_path=required_paths["residuals"],
        idxs_selected_all_path=required_paths["idxs_selected_all"],
        first_oos_date_path=required_paths["first_oos_date"],
        super_mask_path=required_paths["super_mask"],
        assets_to_consider_path=required_paths["assets_to_consider"],
        mask_path=mask_path,
        comp_mtx_path=comp_path,
        metadata=metadata,
    )
