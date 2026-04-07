"""
Abstract interfaces used by the native Stage 2 pipeline.

These interfaces define the architectural boundaries inside the repo-local
implementation. They keep model logic, preprocessing, portfolio mapping,
constraints, costs, and objectives separate so each piece can evolve without
silently changing another.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class BasePolicy(nn.Module, ABC):
    """
    Abstract base class for Stage 2 policies.

    The goal is to replace the older "soft probing" style where the training
    loop inspected ad-hoc attributes on arbitrary model classes.
    """

    is_trainable: bool = True
    is_frictions_model: bool = False

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map model inputs to residual-space weights or signals."""


class Preprocessor(ABC):
    """Abstract interface for preprocessing residual panels into model inputs."""

    @abstractmethod
    def transform(self, data: np.ndarray, lookback: int, config: dict):
        """Transform a ``T x N`` residual panel into model-ready windows."""


class CompMatrixReader(ABC):
    """
    Abstract interface for accessing dense or chunked comp-matrix artifacts.
    """

    @property
    @abstractmethod
    def shape(self) -> tuple[int, int, int]:
        """Return the logical ``(time, residual, asset)`` shape."""

    @abstractmethod
    def get_slice(self, start_idx: int, end_idx: int) -> np.ndarray:
        """Materialise one contiguous time slice."""

    @abstractmethod
    def filter_rows(self, indexer: np.ndarray) -> "CompMatrixReader":
        """Return a reader with a residual-dimension row filter applied."""

    @abstractmethod
    def filter_cols(self, indexer: np.ndarray) -> "CompMatrixReader":
        """Return a reader with an asset-dimension column filter applied."""


class WeightPolicy(ABC):
    """
    Transform residual-space outputs into asset-space weights.

    This abstraction is where comp-matrix mapping, smoothing, and normalisation
    belong. It deliberately does *not* own hard constraints or explicit cost
    models.
    """

    @abstractmethod
    def export_config(self) -> dict:
        """Export a compact configuration dictionary for the numerical engine."""


class Constraint(ABC):
    """Project weights into a feasible region or add a soft penalty."""

    @abstractmethod
    def project(self, asset_weights: Any) -> Any:
        """Apply a hard projection. The default implementation is identity."""

    @abstractmethod
    def penalty(self, asset_weights: Any) -> float:
        """Return a soft penalty term. The default implementation is zero."""


class CostModel(ABC):
    """Compute execution or holding costs."""

    @property
    @abstractmethod
    def apply_during_training(self) -> bool:
        """Whether the cost should enter the training objective."""

    @abstractmethod
    def export_costs(self) -> tuple[float, float]:
        """Return the transaction and holding cost rates used by the engine."""


class Objective(ABC):
    """Evaluation or training objective."""

    @abstractmethod
    def export_name(self) -> str:
        """Return the objective identifier used by the numerical engine."""
