"""
Typed parsing for Stage 1 configs.

The schema here is intentionally explicit because Stage 1 sits at the boundary
between raw data and the standardised artifact contract. If the Stage 1 schema
is ambiguous, every downstream component inherits that ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class Stage1DatasetConfig:
    """Configuration for Stage 1 data preprocessing and preprocessed file names."""

    data_root: str
    monthly_characteristics_csv_path: str
    daily_returns_csv_path: str
    risk_free_rate_csv_path: str
    monthly_data_filename: str
    daily_returns_filename: str
    permnos_filename: str
    begin_year: int
    end_year: int
    preprocess_data: bool = True
    characteristic_imputation: str = "none"
    characteristic_rank_transform: str = "legacy_centered_half"


@dataclass
class Stage1ModelConfig:
    """
Configuration for a Stage 1 factor model implementation.

    Notes
    -----
    - ``family`` describes the conceptual model (CA, IPCA, PCA, etc.).
    - ``backend`` is kept only as an explicit implementation label in metadata.
      The fully native repo expects ``backend='native'`` under normal use.
    - ``options`` stores model-family-specific parameters such as CA training
      hyperparameters or IPCA optimisation settings.
    """

    family: str
    run_name: str
    output_root: str
    num_factors: int
    cap_proportion: float
    initial_months: int
    size_window: int
    reestimation_freq: int
    num_characteristics: int
    monthly_data_returns_idx: int = 0
    monthly_data_market_cap_idx: int = 19
    debug: bool = False
    emit_comp_mtx: bool = True
    backend: str = "native"
    options: Dict[str, Any] = field(default_factory=dict)
    feature_analysis: Dict[str, Any] = field(default_factory=dict)
    feature_subset: Dict[str, Any] = field(default_factory=dict)
    chunking: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage1Config:
    """Top-level Stage 1 config."""

    config_path: str
    dataset: Stage1DatasetConfig
    model: Stage1ModelConfig

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Stage1Config":
        """Parse a raw config dictionary into a typed Stage 1 config."""

        stage1 = payload.get("stage1")
        if not isinstance(stage1, dict):
            raise ValueError("Stage 1 config must contain a top-level 'stage1' mapping.")

        dataset = stage1.get("dataset", {})
        model = stage1.get("model", {})
        if not isinstance(dataset, dict) or not isinstance(model, dict):
            raise ValueError("'stage1.dataset' and 'stage1.model' must both be mappings.")

        dataset_cfg = Stage1DatasetConfig(
            data_root=dataset["data_root"],
            monthly_characteristics_csv_path=dataset["monthly_characteristics_csv_path"],
            daily_returns_csv_path=dataset["daily_returns_csv_path"],
            risk_free_rate_csv_path=dataset["risk_free_rate_csv_path"],
            monthly_data_filename=dataset["monthly_data_filename"],
            daily_returns_filename=dataset["daily_returns_filename"],
            permnos_filename=dataset["permnos_filename"],
            begin_year=int(dataset["begin_year"]),
            end_year=int(dataset["end_year"]),
            preprocess_data=bool(dataset.get("preprocess_data", True)),
            characteristic_imputation=str(
                dataset.get("characteristic_imputation", "none")
            ).lower(),
            characteristic_rank_transform=str(
                dataset.get("characteristic_rank_transform", "legacy_centered_half")
            ).lower(),
        )

        model_cfg = Stage1ModelConfig(
            family=str(model["family"]).lower(),
            backend=str(model.get("backend", "native")).lower(),
            run_name=str(model["run_name"]),
            output_root=str(model["output_root"]),
            num_factors=int(model["num_factors"]),
            cap_proportion=float(model["cap_proportion"]),
            initial_months=int(model["initial_months"]),
            size_window=int(model["size_window"]),
            reestimation_freq=int(model["reestimation_freq"]),
            num_characteristics=int(model.get("num_characteristics", 46)),
            monthly_data_returns_idx=int(model.get("monthly_data_returns_idx", 0)),
            monthly_data_market_cap_idx=int(model.get("monthly_data_market_cap_idx", 19)),
            debug=bool(model.get("debug", False)),
            emit_comp_mtx=bool(model.get("emit_comp_mtx", True)),
            options=dict(model.get("options", {})),
            feature_analysis=dict(model.get("feature_analysis", {})),
            feature_subset=dict(model.get("feature_subset", {})),
            chunking=dict(model.get("chunking", {})),
        )

        return cls(
            config_path=str(payload.get("_config_path", "")),
            dataset=dataset_cfg,
            model=model_cfg,
        )
