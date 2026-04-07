"""
Default execution-layer components for Stage 2.

The refactor splits execution-time behaviour into four concepts:

- WeightPolicy
- Constraint
- CostModel
- Objective

This initial implementation provides the default classes that reproduce the
current experiments, plus a few low-risk extensions that the native engine can
already express directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from .interfaces import Constraint, CostModel, Objective, WeightPolicy


@dataclass
class NormalWeightPolicy(WeightPolicy):
    """
    Default weight policy that reproduces the original behaviour.
    """

    weight_type: str = "residuals"

    def export_config(self) -> dict:
        return {"type": self.weight_type, "name": "normal"}


@dataclass
class MovingAverageWeightPolicy(WeightPolicy):
    """
    Moving-average weight policy.
    """

    window: int
    weight_type: str = "residuals"
    normalize_leverage: bool = True

    def export_config(self) -> dict:
        return {
            "type": self.weight_type,
            "name": "moving_average",
            "window": int(self.window),
            "normalize_leverage": bool(self.normalize_leverage),
        }


class NoConstraint(Constraint):
    """Default no-op constraint used to reproduce the original experiments."""

    def project(self, asset_weights: Any) -> Any:
        return asset_weights

    def penalty(self, asset_weights: Any) -> float:
        return 0.0


@dataclass
class ZeroCostModel(CostModel):
    """Default cost model: no transaction cost and no holding cost."""

    training_enabled: bool = False

    @property
    def apply_during_training(self) -> bool:
        return self.training_enabled

    def export_costs(self) -> tuple[float, float]:
        return 0.0, 0.0


@dataclass
class LinearCostModel(CostModel):
    """Simple linear transaction + holding cost model."""

    trans_cost: float
    hold_cost: float
    training_enabled: bool = False

    @property
    def apply_during_training(self) -> bool:
        return self.training_enabled

    def export_costs(self) -> tuple[float, float]:
        return float(self.trans_cost), float(self.hold_cost)


class SharpeObjective(Objective):
    """Default objective that reproduces the original Stage 2 experiments."""

    def export_name(self) -> str:
        return "sharpe"


def build_weight_policy(config: Dict[str, Any]) -> WeightPolicy:
    """Build a ``WeightPolicy`` from a Stage 2 config mapping."""

    name = str(config.get("name", "normal")).lower()
    if name == "normal":
        return NormalWeightPolicy(weight_type=str(config.get("type", "residuals")))
    if name == "moving_average":
        return MovingAverageWeightPolicy(
            window=int(config["window"]),
            weight_type=str(config.get("type", "residuals")),
            normalize_leverage=bool(config.get("normalize_leverage", True)),
        )
    raise NotImplementedError(
        f"Unsupported weight policy '{name}'. Add a new WeightPolicy subclass "
        "and teach the runner how to apply it."
    )


def build_constraint(config: Dict[str, Any]) -> Constraint:
    """
    Build a ``Constraint`` from config.

    The first fully native implementation ships with a no-op constraint because
    explicit short, turnover, and exposure projections are not yet implemented.
    The abstraction still exists now so those features can be added without
    changing the Stage 2 runner contract.
    """

    name = str(config.get("name", "none")).lower()
    if name == "none":
        return NoConstraint()
    raise NotImplementedError(
        f"Constraint '{name}' is not implemented in the first repo version."
    )


def build_cost_model(config: Dict[str, Any]) -> CostModel:
    """Build a ``CostModel`` from config."""

    name = str(config.get("name", "zero")).lower()
    if name == "zero":
        return ZeroCostModel(training_enabled=bool(config.get("apply_during_training", False)))
    if name == "linear":
        return LinearCostModel(
            trans_cost=float(config.get("trans_cost", 0.0)),
            hold_cost=float(config.get("hold_cost", 0.0)),
            training_enabled=bool(config.get("apply_during_training", False)),
        )
    raise NotImplementedError(
        f"Cost model '{name}' is not implemented in the first repo version."
    )


def build_objective(config: Dict[str, Any]) -> Objective:
    """Build an ``Objective`` from config."""

    name = str(config.get("name", "sharpe")).lower()
    if name == "sharpe":
        return SharpeObjective()
    raise NotImplementedError(
        f"Objective '{name}' is not implemented in the first repo version."
    )
