"""
Typed parsing for Stage 2 configs.

The Stage 2 schema is deliberately split into logical blocks so that:

- runtime decisions,
- artifact selection,
- policy definition,
- preprocessing,
- training settings,
- execution/evaluation settings,
- and output layout

are all visible and auditable independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Stage2RuntimeConfig:
    """Runtime-only settings such as device placement and debug flags."""

    run_name: str
    output_root: str
    debug: bool = False
    device: str = "cuda"
    gpu_device_ids: Optional[list[int]] = None
    results_tag: str = ""
    backend: str = "native"


@dataclass
class Stage2ArtifactInputConfig:
    """How Stage 2 locates the Stage 1 artifact bundle it should consume."""

    artifact_path: str


@dataclass
class Stage2PolicyConfig:
    """Policy registry entry and parameter set."""

    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage2PreprocessorConfig:
    """Preprocessor registry entry and parameter set."""

    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage2TrainingConfig:
    """Model training settings."""

    num_epochs: int
    optimizer_name: str
    optimizer_opts: Dict[str, Any]
    batch_size: int
    stride: int
    rolling_retrain: bool
    length_training: int
    early_stopping: bool
    validation_freq: int
    save_plots: bool = False
    gpu_data: bool = False


@dataclass
class Stage2EvaluationConfig:
    """Evaluation, friction, and execution settings."""

    start_date: str
    end_date: str
    use_comp_mtx: bool
    holding_days: int
    initial_t: int
    disable_prefilter: bool
    filter_assets_in_comp_mtx: bool
    weight_policy: Dict[str, Any]
    constraint: Dict[str, Any]
    cost_model: Dict[str, Any]
    objective: Dict[str, Any]


@dataclass
class Stage2Config:
    """Top-level Stage 2 config."""

    config_path: str
    runtime: Stage2RuntimeConfig
    artifact: Stage2ArtifactInputConfig
    policy: Stage2PolicyConfig
    preprocessor: Stage2PreprocessorConfig
    training: Stage2TrainingConfig
    evaluation: Stage2EvaluationConfig

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Stage2Config":
        """Parse a raw config dictionary into a typed Stage 2 config."""

        stage2 = payload.get("stage2")
        if not isinstance(stage2, dict):
            raise ValueError("Stage 2 config must contain a top-level 'stage2' mapping.")

        runtime = dict(stage2.get("runtime", {}))
        artifact = dict(stage2.get("artifact", {}))
        policy = dict(stage2.get("policy", {}))
        preprocessor = dict(stage2.get("preprocessor", {}))
        training = dict(stage2.get("training", {}))
        evaluation = dict(stage2.get("evaluation", {}))

        return cls(
            config_path=str(payload.get("_config_path", "")),
            runtime=Stage2RuntimeConfig(
                run_name=str(runtime["run_name"]),
                output_root=str(runtime["output_root"]),
                debug=bool(runtime.get("debug", False)),
                device=str(runtime.get("device", "cuda")),
                gpu_device_ids=runtime.get("gpu_device_ids"),
                results_tag=str(runtime.get("results_tag", runtime["run_name"])),
                backend=str(runtime.get("backend", "native")).lower(),
            ),
            artifact=Stage2ArtifactInputConfig(
                artifact_path=str(artifact["artifact_path"]),
            ),
            policy=Stage2PolicyConfig(
                name=str(policy["name"]),
                params=dict(policy.get("params", {})),
            ),
            preprocessor=Stage2PreprocessorConfig(
                name=str(preprocessor["name"]),
                params=dict(preprocessor.get("params", {})),
            ),
            training=Stage2TrainingConfig(
                num_epochs=int(training["num_epochs"]),
                optimizer_name=str(training["optimizer_name"]),
                optimizer_opts=dict(training.get("optimizer_opts", {})),
                batch_size=int(training["batch_size"]),
                stride=int(training["stride"]),
                rolling_retrain=bool(training.get("rolling_retrain", True)),
                length_training=int(training["length_training"]),
                early_stopping=bool(training.get("early_stopping", False)),
                validation_freq=int(training.get("validation_freq", 10)),
                save_plots=bool(training.get("save_plots", False)),
                gpu_data=bool(training.get("gpu_data", False)),
            ),
            evaluation=Stage2EvaluationConfig(
                start_date=str(evaluation["start_date"]),
                end_date=str(evaluation["end_date"]),
                use_comp_mtx=bool(evaluation.get("use_comp_mtx", True)),
                holding_days=int(evaluation.get("holding_days", 1)),
                initial_t=int(evaluation.get("initial_t", 0)),
                disable_prefilter=bool(evaluation.get("disable_prefilter", True)),
                filter_assets_in_comp_mtx=bool(evaluation.get("filter_assets_in_comp_mtx", False)),
                weight_policy=dict(evaluation.get("weight_policy", {"name": "normal", "type": "residuals"})),
                constraint=dict(evaluation.get("constraint", {"name": "none"})),
                cost_model=dict(evaluation.get("cost_model", {"name": "zero"})),
                objective=dict(evaluation.get("objective", {"name": "sharpe"})),
            ),
        )
