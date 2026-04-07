"""
Native cumulative-sum preprocessor.

This is the Stage 2 preprocessing path used by the default DLSA experiments.
The implementation is kept intentionally close to the original code so that the
native repo preserves the same window semantics and missing-data filtering.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch

from ..interfaces import Preprocessor
from ...stage1.utils import compute_nonmissing_indices


def preprocess_cumsum(
    data: np.ndarray,
    lookback: int,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Convert a ``T x N`` residual panel into cumulative-sum lookback windows.

    Parameters
    ----------
    data:
        Residual panel with time on the first axis and assets on the second.
        Missing observations are represented by zeros, matching the historical
        Stage 2 convention.
    lookback:
        Number of trailing days that form one model input window.
    config:
        Preprocessor configuration mapping. The current cumsum preprocessor does
        not require any extra options, but the argument is kept for a stable
        interface shared by all preprocessors.

    Returns
    -------
    tuple
        ``(windows, idxs_selected)``, where ``windows`` has shape
        ``(T-lookback, N, lookback)`` and ``idxs_selected`` is the boolean mask
        of valid asset series for each time window.
    """

    signal_length = int(lookback)
    num_days, num_assets = data.shape
    cumsums = np.cumsum(data, axis=0)

    windows = np.zeros((num_days - lookback, num_assets, signal_length), dtype=np.float32)
    idxs_selected = np.zeros((num_days - lookback, num_assets), dtype=bool)

    for t in range(lookback, num_days):
        # The filtering rule must match the historical code exactly: an asset is
        # usable at time ``t`` only if its entire lookback window is non-zero.
        idxs = compute_nonmissing_indices(idxs_selected, data, t, lookback)

        if t == lookback:
            windows[t - lookback, idxs, :] = cumsums[t - lookback : t, idxs].T
        else:
            # Subtract the cumulative sum from the day before the lookback
            # window so that each slice starts at its own first return rather
            # than inheriting history from the full-sample cumulative series.
            windows[t - lookback, idxs, :] = (
                cumsums[t - lookback : t, idxs].T
                - cumsums[t - lookback - 1, idxs].reshape(int(np.sum(idxs)), 1)
            )

    return windows, torch.as_tensor(idxs_selected)


class CumsumPreprocessor(Preprocessor):
    """Object-oriented wrapper around the default cumulative-sum transform."""

    def transform(self, data: np.ndarray, lookback: int, config: Dict[str, Any]):
        return preprocess_cumsum(data=data, lookback=lookback, config=config)
