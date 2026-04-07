"""
Stage 2 access to Stage 1 artifact bundles.

This module is intentionally narrow in scope:

- load the standard Stage 1 bundle,
- validate the daily-returns side information declared in Layer A,
- provide a comp-matrix reader abstraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..shared.paths import resolve_from_repo
from ..stage1.chunked_comp_mtx import ChunkedCompMtxReader
from ..stage1.artifacts import Stage1ArtifactBundle, load_stage1_bundle
from .interfaces import CompMatrixReader


class DenseCompMatrixReader(CompMatrixReader):
    """
    Reader for dense ``comp_mtx.npy`` artifacts.
    """

    def __init__(self, path: Optional[Path] = None, array: Optional[np.ndarray] = None):
        if path is None and array is None:
            raise ValueError("DenseCompMatrixReader requires either a path or an array.")
        self._path = Path(path).resolve() if path is not None else None
        self._array = np.load(self._path, mmap_mode="r") if path is not None else np.asarray(array)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self._array.shape)

    def get_slice(self, start_idx: int, end_idx: int) -> np.ndarray:
        return np.asarray(self._array[start_idx:end_idx])

    def filter_rows(self, indexer: np.ndarray) -> "DenseCompMatrixReader":
        filtered = np.asarray(self._array[:, indexer, :])
        return DenseCompMatrixReader(array=filtered)

    def filter_cols(self, indexer: np.ndarray) -> "DenseCompMatrixReader":
        filtered = np.asarray(self._array[:, :, indexer])
        return DenseCompMatrixReader(array=filtered)


@dataclass
class Stage2ArtifactContext:
    """Convenient Stage 2 view over a Stage 1 bundle."""

    bundle: Stage1ArtifactBundle
    daily_returns_path: Path
    comp_mtx_reader: Optional[CompMatrixReader]


def _validate_daily_returns_side_info(bundle: Stage1ArtifactBundle, daily_returns_path: Path) -> None:
    """
    Validate the daily returns file against the lightweight Layer A checks.
    """

    layer_a = bundle.metadata["layer_a"]
    with np.load(daily_returns_path, allow_pickle=True) as payload:
        if "data" in payload:
            returns = payload["data"]
        elif "daily_returns" in payload:
            returns = payload["daily_returns"]
        else:
            raise ValueError(f"Could not find a returns array in '{daily_returns_path}'.")

        if "daily_dates" in payload:
            dates = payload["daily_dates"]
        elif "date" in payload:
            dates = payload["date"]
        else:
            raise ValueError(f"Could not find a date axis in '{daily_returns_path}'.")

    expected_shape = (
        int(layer_a["daily_returns_num_days"]),
        int(layer_a["daily_returns_num_assets"]),
    )
    actual_shape = (int(returns.shape[0]), int(returns.shape[1]))
    if actual_shape != expected_shape:
        raise ValueError(
            "Daily returns shape mismatch between Stage 1 artifact metadata and "
            f"actual file contents: expected {expected_shape}, got {actual_shape}."
        )

    expected_date_range = tuple(layer_a["daily_returns_date_range"])
    actual_date_range = (str(int(dates[0])), str(int(dates[-1])))
    if actual_date_range != expected_date_range:
        raise ValueError(
            "Daily returns date range mismatch between Stage 1 artifact metadata "
            f"and actual file contents: expected {expected_date_range}, got {actual_date_range}."
        )


def load_stage2_artifact_context(artifact_path: str | Path) -> Stage2ArtifactContext:
    """
    Load and validate the Stage 1 artifact that Stage 2 will consume.
    """

    bundle = load_stage1_bundle(resolve_from_repo(artifact_path))
    daily_returns_ref = bundle.metadata["layer_a"]["daily_returns_path"]
    daily_returns_path = resolve_from_repo(daily_returns_ref)
    _validate_daily_returns_side_info(bundle, daily_returns_path)

    comp_mtx_reader: Optional[CompMatrixReader] = None
    if bundle.comp_mtx_path is not None:
        if bundle.metadata["layer_a"]["comp_mtx_kind"] == "chunked":
            comp_mtx_reader = ChunkedCompMtxReader(str(bundle.comp_mtx_path))
        else:
            comp_mtx_reader = DenseCompMatrixReader(bundle.comp_mtx_path)

    return Stage2ArtifactContext(
        bundle=bundle,
        daily_returns_path=daily_returns_path,
        comp_mtx_reader=comp_mtx_reader,
    )
