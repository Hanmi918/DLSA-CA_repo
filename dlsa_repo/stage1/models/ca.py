import copy
import datetime
import logging
import os
import pprint
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..chunked_comp_mtx import ChunkedCompMtxWriter, compute_chunk_days
from ..feature_ranking import (
    resolve_feature_analysis_config,
    resolve_feature_names,
    resolve_feature_subset,
    save_feature_analysis_outputs,
)
from ..utils import compute_monthly_permno_filter


DEFAULT_CA_LEVEL_TO_HIDDEN_DIMS = {
    0: [],
    1: [32],
    2: [32, 16],
    3: [32, 16, 8],
}


def default_hidden_dims_for_ca_level(ca_level: int) -> List[int]:
    if ca_level not in DEFAULT_CA_LEVEL_TO_HIDDEN_DIMS:
        raise ValueError(
            f"Unsupported ca_level={ca_level}; expected one of "
            f"{sorted(DEFAULT_CA_LEVEL_TO_HIDDEN_DIMS)}"
        )
    return list(DEFAULT_CA_LEVEL_TO_HIDDEN_DIMS[ca_level])


def resolve_hidden_dims_beta(ca_config: Dict[str, Any]) -> Tuple[int, List[int]]:
    ca_level = int(ca_config.get("ca_level", 1))
    hidden_dims_beta = ca_config.get("hidden_dims_beta", None)
    if hidden_dims_beta is None:
        return ca_level, default_hidden_dims_for_ca_level(ca_level)
    hidden_dims_beta = [int(x) for x in hidden_dims_beta]
    return ca_level, hidden_dims_beta


def resolve_ca_variant_tag(ca_config: Dict[str, Any]) -> str:
    explicit_tag = str(ca_config.get("artifact_tag", "")).strip()
    if explicit_tag:
        return explicit_tag

    ca_level, hidden_dims_beta = resolve_hidden_dims_beta(ca_config)
    default_hidden_dims = default_hidden_dims_for_ca_level(ca_level)
    if hidden_dims_beta == default_hidden_dims:
        return f"ca{ca_level}"
    if len(hidden_dims_beta) == 0:
        return "custom-linear"
    return "custom-h" + "-".join(str(x) for x in hidden_dims_beta)


def default_ca_window_label(ca_params: Dict[str, Any], size_window: int) -> str:
    explicit_label = str(ca_params.get("artifact_window_label", "")).strip()
    if explicit_label:
        return explicit_label
    if str(ca_params.get("train_window_mode", "rolling")).lower() == "expanding":
        validation_months = int(ca_params.get("validation_months", 0))
        max_train_months = ca_params.get("max_train_months", None)
        if max_train_months is None:
            return f"expanding_val{validation_months}"
        return f"expanding_train{int(max_train_months)}_val{validation_months}"
    return f"{int(size_window)}_window"


def get_sharpe_tangency_portfolio(returns: np.ndarray) -> float:
    if returns.shape[1] == 1:
        return np.abs(np.mean(returns)) / np.std(returns)
    mean_ret = np.mean(returns, axis=0, keepdims=True)
    cov_ret = np.cov(returns.T)
    try:
        quad = mean_ret @ np.linalg.solve(cov_ret, mean_ret.T)
    except np.linalg.LinAlgError:
        quad = mean_ret @ np.linalg.pinv(cov_ret) @ mean_ret.T
    return float(np.sqrt(quad))


class CABetaNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        use_batch_norm: bool,
        output_bias: bool,
    ) -> None:
        super().__init__()
        dims = [int(input_dim)] + [int(x) for x in hidden_dims]
        layers: List[nn.Module] = []
        for idx in range(len(dims) - 1):
            layers.append(nn.Linear(dims[idx], dims[idx + 1], bias=True))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(dims[idx + 1]))
            layers.append(nn.ReLU())
        self.hidden = nn.Sequential(*layers)
        final_input_dim = dims[-1] if dims else int(input_dim)
        self.output = nn.Linear(final_input_dim, int(output_dim), bias=output_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.hidden) > 0:
            x = self.hidden(x)
        return self.output(x)


class ConditionalAutoencoder(nn.Module):
    def __init__(
        self,
        beta_input_dim: int,
        managed_input_dim: int,
        num_factors: int,
        hidden_dims_beta: Sequence[int],
        use_batch_norm: bool,
        beta_output_bias: bool,
        factor_output_bias: bool,
    ) -> None:
        super().__init__()
        self.beta_net = CABetaNetwork(
            input_dim=beta_input_dim,
            output_dim=num_factors,
            hidden_dims=hidden_dims_beta,
            use_batch_norm=use_batch_norm,
            output_bias=beta_output_bias,
        )
        self.factor_layer = nn.Linear(
            int(managed_input_dim), int(num_factors), bias=factor_output_bias
        )

    def forward(
        self, beta_features: torch.Tensor, managed_portfolio_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = self.beta_net(beta_features)
        factors = self.factor_layer(managed_portfolio_features)
        fitted = beta @ factors
        return fitted, beta, factors


class CAResidualModelDLAP:
    """
    First-version Conditional Autoencoder residual model for DLAP.
    """

    def __init__(
        self,
        output_dir: str,
        path_monthly_data: str,
        path_daily_data: str,
        path_monthly_data_unnormalized: str,
        num_characteristics: int,
        monthly_data_returns_idx: int,
        monthly_data_market_cap_idx: int,
        debug: bool,
    ):
        logging.info(
            "Initializing CA residual model; called with args \n%s",
            pprint.pformat(locals()),
        )

        self.num_characteristics = int(num_characteristics)
        self.output_dir = output_dir
        self.monthly_data_returns_idx = int(monthly_data_returns_idx)
        self.monthly_data_market_cap_idx = int(monthly_data_market_cap_idx)
        self.debug = bool(debug)

        os.makedirs(self.output_dir, exist_ok=True)

        logging.info("Loading data")
        monthly_data = np.load(path_monthly_data, allow_pickle=True)
        daily_data = np.load(path_daily_data, allow_pickle=True)
        monthly_data_unnormalized = np.load(
            path_monthly_data_unnormalized, allow_pickle=True
        )

        self.monthly_data = monthly_data["data"]
        self.monthly_variable = (
            list(monthly_data["variable"]) if "variable" in monthly_data.files else None
        )
        self.daily_data = daily_data["data"]
        self.monthly_data_unnormalized = monthly_data_unnormalized["data"]
        self.monthly_caps = np.nan_to_num(
            self.monthly_data_unnormalized[:, :, self.monthly_data_market_cap_idx]
        )

        self.daily_dates = pd.to_datetime(daily_data["date"], format="%Y%m%d")
        self.monthly_dates = pd.to_datetime(monthly_data["date"], format="%Y%m%d")
        self.monthly_mask = np.zeros(0, dtype=bool)
        self.assets_to_consider = np.zeros(0, dtype=bool)
        logging.info("Data loaded")

    def _resolve_ca_config(self, ca_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        ca_config = dict(ca_config or {})
        ca_level, hidden_dims_beta = resolve_hidden_dims_beta(ca_config)
        hidden_dims_beta_overridden = ca_config.get("hidden_dims_beta", None) is not None
        resolved = {
            "preset": str(ca_config.get("preset", "paper_ca1")),
            "ca_level": ca_level,
            "hidden_dims_beta": hidden_dims_beta,
            "hidden_dims_beta_overridden": hidden_dims_beta_overridden,
            "effective_beta_architecture": list(hidden_dims_beta),
            "artifact_tag": resolve_ca_variant_tag(ca_config),
            "train_window_mode": str(
                ca_config.get("train_window_mode", "rolling")
            ).lower(),
            "artifact_window_label": str(
                ca_config.get("artifact_window_label", "")
            ).strip(),
            "factor_side_type": str(ca_config.get("factor_side_type", "linear")).lower(),
            "use_constant_feature": bool(ca_config.get("use_constant_feature", True)),
            "use_market_managed_portfolio": bool(
                ca_config.get("use_market_managed_portfolio", True)
            ),
            "beta_output_bias": bool(ca_config.get("beta_output_bias", False)),
            "factor_output_bias": bool(ca_config.get("factor_output_bias", False)),
            "use_batch_norm": bool(ca_config.get("use_batch_norm", True)),
            "l1_lambda": float(ca_config.get("l1_lambda", 0.0)),
            "loss_aggregation": str(
                ca_config.get("loss_aggregation", "per_month_mean")
            ).lower(),
            "use_non_nan_chars_filter": bool(
                ca_config.get("use_non_nan_chars_filter", True)
            ),
            "feature_dropout_prob": float(ca_config.get("feature_dropout_prob", 0.0)),
            "feature_dropout_beta": bool(ca_config.get("feature_dropout_beta", True)),
            "feature_dropout_managed": bool(
                ca_config.get("feature_dropout_managed", True)
            ),
            "feature_dropout_shared_mask": bool(
                ca_config.get("feature_dropout_shared_mask", True)
            ),
            "concentration_penalty_lambda": float(
                ca_config.get("concentration_penalty_lambda", 0.0)
            ),
            "concentration_penalty_scope": str(
                ca_config.get("concentration_penalty_scope", "both")
            ).lower(),
            "optimizer_name": str(ca_config.get("optimizer_name", "Adam")),
            "learning_rate": float(ca_config.get("learning_rate", 1e-3)),
            "weight_decay": float(ca_config.get("weight_decay", 0.0)),
            "batch_size_months": int(ca_config.get("batch_size_months", 12)),
            "shuffle_train_months": bool(
                ca_config.get("shuffle_train_months", True)
            ),
            "max_epochs": int(ca_config.get("max_epochs", 200)),
            "early_stopping": bool(ca_config.get("early_stopping", True)),
            "early_stopping_patience": int(
                ca_config.get("early_stopping_patience", 10)
            ),
            "validation_months": int(ca_config.get("validation_months", 24)),
            "max_train_months": (
                None
                if ca_config.get("max_train_months", None) in (None, "")
                else int(ca_config.get("max_train_months"))
            ),
            "seed": int(ca_config.get("seed", 0)),
            "device": str(ca_config.get("device", "auto")).lower(),
            "emit_comp_mtx": bool(ca_config.get("emit_comp_mtx", True)),
            "comp_mtx_dtype": str(ca_config.get("comp_mtx_dtype", "float32")),
        }

        if resolved["train_window_mode"] not in {"rolling", "expanding"}:
            raise ValueError(
                "train_window_mode must be either 'rolling' or 'expanding'"
            )

        if resolved["factor_side_type"] != "linear":
            raise NotImplementedError(
                "First-version CAResidualModelDLAP only supports factor_side_type='linear'"
            )
        if (
            resolved["emit_comp_mtx"]
            and resolved["use_constant_feature"]
            != resolved["use_market_managed_portfolio"]
        ):
            raise ValueError(
                "emit_comp_mtx=True requires use_constant_feature and "
                "use_market_managed_portfolio to match. Asymmetric configuration "
                "would make the first-version IPCA-style comp_mtx mathematically invalid."
            )
        if (
            not resolved["emit_comp_mtx"]
            and resolved["use_constant_feature"]
            != resolved["use_market_managed_portfolio"]
        ):
            logging.warning(
                "CA config uses an asymmetric constant-feature / market-managed-portfolio "
                "setting (use_constant_feature=%s, use_market_managed_portfolio=%s). "
                "This is allowed only because emit_comp_mtx=False.",
                resolved["use_constant_feature"],
                resolved["use_market_managed_portfolio"],
            )
        if resolved["emit_comp_mtx"] and resolved["factor_output_bias"]:
            raise ValueError(
                "emit_comp_mtx=True is incompatible with factor_output_bias=True in the "
                "first CA version because the residual operator would contain an offset term."
            )
        if resolved["batch_size_months"] <= 0:
            raise ValueError("batch_size_months must be >= 1")
        if (
            resolved["max_train_months"] is not None
            and resolved["max_train_months"] <= 0
        ):
            raise ValueError("max_train_months must be >= 1 when provided")
        if not 0.0 <= resolved["feature_dropout_prob"] < 1.0:
            raise ValueError("feature_dropout_prob must satisfy 0 <= p < 1")
        if resolved["concentration_penalty_lambda"] < 0.0:
            raise ValueError("concentration_penalty_lambda must be >= 0")
        if resolved["concentration_penalty_scope"] not in {"beta", "managed", "both"}:
            raise ValueError(
                "concentration_penalty_scope must be one of 'beta', 'managed', or 'both'"
            )
        if resolved["loss_aggregation"] not in {
            "per_month_mean",
            "observation_weighted",
        }:
            raise ValueError(
                "loss_aggregation must be one of 'per_month_mean' or "
                f"'observation_weighted', got '{resolved['loss_aggregation']}'"
            )
        return resolved

    def _resolve_device(self, device_name: str) -> torch.device:
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            logging.warning(
                "Requested CUDA device '%s' but CUDA is unavailable; falling back to CPU",
                device_name,
            )
            device_name = "cpu"
        return torch.device(device_name)

    def _augment_with_constant(
        self, base_features: np.ndarray, use_constant: bool
    ) -> np.ndarray:
        base_features = np.asarray(base_features, dtype=np.float32)
        if not use_constant:
            return base_features
        constant = np.ones((base_features.shape[0], 1), dtype=np.float32)
        return np.concatenate([base_features, constant], axis=1)

    def _build_training_sample(
        self,
        target_month: int,
        monthly_returns: np.ndarray,
        characteristics: np.ndarray,
        monthly_mask: np.ndarray,
        use_constant_feature: bool,
        use_market_managed_portfolio: bool,
        device: torch.device,
    ) -> Optional[Dict[str, torch.Tensor]]:
        if target_month <= 0:
            return None

        prev_month = target_month - 1
        prev_selection = monthly_mask[prev_month]
        if not np.any(prev_selection):
            return None

        month_returns = monthly_returns[target_month, prev_selection]
        valid = ~np.isnan(month_returns)
        if np.count_nonzero(valid) == 0:
            return None

        base_features = characteristics[prev_month, prev_selection, :][valid]
        target_returns = month_returns[valid].astype(np.float32, copy=False)
        beta_features = self._augment_with_constant(
            base_features, use_constant_feature
        )
        managed_features = self._augment_with_constant(
            base_features, use_market_managed_portfolio
        )
        managed_summary = np.linalg.pinv(managed_features).dot(target_returns).astype(
            np.float32, copy=False
        )

        return {
            "beta_features": torch.tensor(beta_features, device=device),
            "managed_summary": torch.tensor(managed_summary, device=device),
            "returns": torch.tensor(target_returns, device=device),
            "num_observations": int(target_returns.shape[0]),
            "num_raw_features": int(base_features.shape[1]),
            "beta_has_constant": bool(use_constant_feature),
            "managed_has_constant": bool(use_market_managed_portfolio),
        }

    def _build_monthly_samples(
        self,
        monthly_returns: np.ndarray,
        characteristics: np.ndarray,
        monthly_mask: np.ndarray,
        month_indices: Sequence[int],
        use_constant_feature: bool,
        use_market_managed_portfolio: bool,
        device: torch.device,
    ) -> List[Dict[str, torch.Tensor]]:
        samples = []
        for month in month_indices:
            sample = self._build_training_sample(
                target_month=int(month),
                monthly_returns=monthly_returns,
                characteristics=characteristics,
                monthly_mask=monthly_mask,
                use_constant_feature=use_constant_feature,
                use_market_managed_portfolio=use_market_managed_portfolio,
                device=device,
            )
            if sample is not None:
                samples.append(sample)
        return samples

    def _apply_feature_dropout_to_sample(
        self,
        sample: Dict[str, Any],
        ca_params: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        beta_features = sample["beta_features"]
        managed_summary = sample["managed_summary"]
        dropout_prob = float(ca_params["feature_dropout_prob"])
        if dropout_prob <= 0.0:
            return beta_features, managed_summary

        num_raw_features = int(sample.get("num_raw_features", 0))
        if num_raw_features <= 0:
            return beta_features, managed_summary

        keep_prob = 1.0 - dropout_prob
        device = beta_features.device
        scale = 1.0 / keep_prob

        if bool(ca_params["feature_dropout_shared_mask"]):
            shared_mask = (
                torch.bernoulli(
                    torch.full((num_raw_features,), keep_prob, device=device)
                )
                * scale
            )
            beta_mask = shared_mask
            managed_mask = shared_mask
        else:
            beta_mask = (
                torch.bernoulli(
                    torch.full((num_raw_features,), keep_prob, device=device)
                )
                * scale
            )
            managed_mask = (
                torch.bernoulli(
                    torch.full((num_raw_features,), keep_prob, device=device)
                )
                * scale
            )

        beta_features_masked = beta_features
        managed_summary_masked = managed_summary

        if bool(ca_params["feature_dropout_beta"]):
            beta_features_masked = beta_features.clone()
            beta_features_masked[:, :num_raw_features] = (
                beta_features_masked[:, :num_raw_features] * beta_mask
            )

        if bool(ca_params["feature_dropout_managed"]):
            managed_summary_masked = managed_summary.clone()
            managed_summary_masked[:num_raw_features] = (
                managed_summary_masked[:num_raw_features] * managed_mask
            )

        return beta_features_masked, managed_summary_masked

    def _input_concentration_penalty_from_weight(
        self,
        weight: torch.Tensor,
        *,
        exclude_constant: bool,
    ) -> torch.Tensor:
        strengths = torch.sum(torch.abs(weight), dim=0)
        if exclude_constant and strengths.shape[0] > 1:
            strengths = strengths[:-1]
        if strengths.numel() <= 1:
            return torch.zeros((), device=weight.device, dtype=weight.dtype)
        strengths = strengths + 1e-12
        probs = strengths / torch.sum(strengths)
        return torch.sum(probs * probs) - (1.0 / strengths.numel())

    def _compute_concentration_penalty(
        self,
        model: ConditionalAutoencoder,
        ca_params: Dict[str, Any],
    ) -> torch.Tensor:
        scope = str(ca_params["concentration_penalty_scope"]).lower()
        penalties: List[torch.Tensor] = []

        if scope in {"beta", "both"}:
            beta_first_linear = None
            for module in model.beta_net.hidden:
                if isinstance(module, nn.Linear):
                    beta_first_linear = module
                    break
            if beta_first_linear is None:
                beta_first_linear = model.beta_net.output
            penalties.append(
                self._input_concentration_penalty_from_weight(
                    beta_first_linear.weight,
                    exclude_constant=bool(ca_params["use_constant_feature"]),
                )
            )

        if scope in {"managed", "both"}:
            penalties.append(
                self._input_concentration_penalty_from_weight(
                    model.factor_layer.weight,
                    exclude_constant=bool(ca_params["use_market_managed_portfolio"]),
                )
            )

        if len(penalties) == 0:
            return torch.zeros((), device=model.factor_layer.weight.device)
        return sum(penalties) / len(penalties)

    def _compute_dataset_loss(
        self,
        model: ConditionalAutoencoder,
        samples: Sequence[Dict[str, Any]],
        l1_lambda: float,
        include_regularization: bool,
        ca_params: Optional[Dict[str, Any]] = None,
        apply_feature_dropout: bool = False,
    ) -> torch.Tensor:
        if len(samples) == 0:
            raise ValueError("CA dataset loss requested with zero samples")
        aggregation = "per_month_mean"
        if ca_params is not None:
            aggregation = str(ca_params.get("loss_aggregation", aggregation)).lower()

        total_loss = None
        total_squared_error = None
        total_observations = 0
        for sample in samples:
            beta_features = sample["beta_features"]
            managed_summary = sample["managed_summary"]
            if apply_feature_dropout:
                if ca_params is None:
                    raise ValueError(
                        "ca_params must be provided when apply_feature_dropout=True"
                    )
                beta_features, managed_summary = self._apply_feature_dropout_to_sample(
                    sample, ca_params
                )
            fitted, _, _ = model(beta_features, managed_summary)
            squared_error = (fitted - sample["returns"]) ** 2
            if aggregation == "per_month_mean":
                sample_loss = torch.mean(squared_error)
                total_loss = (
                    sample_loss if total_loss is None else total_loss + sample_loss
                )
            else:
                sample_sse = torch.sum(squared_error)
                total_squared_error = (
                    sample_sse
                    if total_squared_error is None
                    else total_squared_error + sample_sse
                )
                total_observations += int(sample.get("num_observations", squared_error.numel()))

        if aggregation == "per_month_mean":
            total_loss = total_loss / len(samples)
        else:
            if total_observations <= 0:
                raise ValueError("CA observation-weighted loss has zero observations")
            total_loss = total_squared_error / total_observations
        if include_regularization and l1_lambda > 0:
            l1_penalty = sum(torch.sum(torch.abs(param)) for param in model.parameters())
            total_loss = total_loss + l1_lambda * l1_penalty
        if (
            include_regularization
            and ca_params is not None
            and float(ca_params["concentration_penalty_lambda"]) > 0.0
        ):
            concentration_penalty = self._compute_concentration_penalty(
                model, ca_params
            )
            total_loss = total_loss + (
                float(ca_params["concentration_penalty_lambda"])
                * concentration_penalty
            )
        return total_loss

    def _compute_dataset_r2(
        self,
        model: ConditionalAutoencoder,
        samples: Sequence[Dict[str, torch.Tensor]],
    ) -> float:
        if len(samples) == 0:
            raise ValueError("CA dataset R2 requested with zero samples")
        sse = 0.0
        sst = 0.0
        with torch.no_grad():
            for sample in samples:
                fitted, _, _ = model(sample["beta_features"], sample["managed_summary"])
                returns = sample["returns"]
                residual = returns - fitted
                sse += float(torch.sum(residual**2).item())
                sst += float(torch.sum(returns**2).item())
        if sst <= 0:
            return 0.0
        return 1.0 - (sse / sst)

    def _compute_zero_out_delta_r2(
        self,
        model: ConditionalAutoencoder,
        eval_samples: Sequence[Dict[str, torch.Tensor]],
        num_raw_features: int,
    ) -> np.ndarray:
        if len(eval_samples) == 0:
            raise ValueError("CA zero-out importance requested with zero eval samples")

        baseline_r2 = self._compute_dataset_r2(model, eval_samples)
        delta_r2 = np.zeros(num_raw_features, dtype=np.float32)
        with torch.no_grad():
            for feature_idx in range(num_raw_features):
                sse = 0.0
                sst = 0.0
                for sample in eval_samples:
                    beta_features = sample["beta_features"].clone()
                    beta_features[:, feature_idx] = 0.0
                    managed_summary = sample["managed_summary"].clone()
                    managed_summary[feature_idx] = 0.0
                    fitted, _, _ = model(beta_features, managed_summary)
                    returns = sample["returns"]
                    residual = returns - fitted
                    sse += float(torch.sum(residual**2).item())
                    sst += float(torch.sum(returns**2).item())
                perturbed_r2 = 0.0 if sst <= 0 else 1.0 - (sse / sst)
                delta_r2[feature_idx] = np.float32(baseline_r2 - perturbed_r2)
        return delta_r2

    def _iterate_sample_batches(
        self,
        samples: Sequence[Dict[str, torch.Tensor]],
        batch_size_months: int,
        shuffle: bool,
    ) -> Sequence[List[Dict[str, torch.Tensor]]]:
        if batch_size_months <= 0:
            raise ValueError("batch_size_months must be >= 1")
        if len(samples) == 0:
            return []
        if shuffle and len(samples) > 1:
            sample_indices = np.random.permutation(len(samples))
        else:
            sample_indices = np.arange(len(samples))
        batches = []
        for batch_start in range(0, len(sample_indices), batch_size_months):
            batch_idx = sample_indices[batch_start : batch_start + batch_size_months]
            batches.append([samples[int(i)] for i in batch_idx])
        return batches

    def _resolve_window_month_splits(
        self,
        window_end_month: int,
        initial_months: int,
        size_window: int,
        ca_params: Dict[str, Any],
    ) -> Tuple[List[int], List[int], Dict[str, Any]]:
        validation_months = int(ca_params["validation_months"])
        if validation_months < 0:
            raise ValueError("validation_months must be >= 0")

        train_window_mode = str(ca_params["train_window_mode"]).lower()
        if train_window_mode == "rolling":
            if initial_months < size_window:
                raise ValueError(
                    f"initial_months ({initial_months}) must be >= size_window ({size_window}) "
                    "when train_window_mode='rolling'"
                )
            window_start_month = window_end_month - size_window
            target_months = list(range(window_start_month, window_end_month))
            if validation_months >= len(target_months):
                raise ValueError(
                    f"validation_months={validation_months} is too large for "
                    f"size_window={size_window}; need at least one training month"
                )
            if validation_months == 0:
                train_target_months = target_months
                val_target_months = []
            else:
                train_target_months = target_months[: len(target_months) - validation_months]
                val_target_months = target_months[len(target_months) - validation_months :]
        else:
            if validation_months >= window_end_month:
                raise ValueError(
                    f"validation_months={validation_months} is too large for expanding "
                    f"window_end_month={window_end_month}; need at least one training month "
                    "before the validation block."
                )
            val_start_month = (
                window_end_month - validation_months
                if validation_months > 0
                else window_end_month
            )
            max_train_months = ca_params["max_train_months"]
            if max_train_months is None:
                train_start_month = 0
            else:
                train_start_month = max(0, val_start_month - int(max_train_months))
            train_target_months = list(range(train_start_month, val_start_month))
            val_target_months = list(range(val_start_month, window_end_month))
            if len(train_target_months) == 0:
                raise ValueError(
                    "Expanding CA window has zero training months. Check initial_months, "
                    f"validation_months={validation_months}, and max_train_months={max_train_months}."
                )
            window_start_month = train_start_month

        split_meta = {
            "train_window_mode": train_window_mode,
            "window_start_month": int(window_start_month),
            "window_end_month": int(window_end_month),
            "validation_months": int(validation_months),
            "train_start_month": int(train_target_months[0]),
            "train_end_month": int(train_target_months[-1]),
            "val_start_month": None
            if len(val_target_months) == 0
            else int(val_target_months[0]),
            "val_end_month": None
            if len(val_target_months) == 0
            else int(val_target_months[-1]),
        }
        return train_target_months, val_target_months, split_meta

    def _train_model_for_window(
        self,
        num_factors: int,
        train_samples: Sequence[Dict[str, torch.Tensor]],
        val_samples: Sequence[Dict[str, torch.Tensor]],
        beta_input_dim: int,
        managed_input_dim: int,
        ca_params: Dict[str, Any],
        window_idx: int,
    ) -> ConditionalAutoencoder:
        device = train_samples[0]["returns"].device
        seed = int(ca_params["seed"]) + 10_000 * int(num_factors) + int(window_idx)
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = ConditionalAutoencoder(
            beta_input_dim=beta_input_dim,
            managed_input_dim=managed_input_dim,
            num_factors=num_factors,
            hidden_dims_beta=ca_params["hidden_dims_beta"],
            use_batch_norm=ca_params["use_batch_norm"],
            beta_output_bias=ca_params["beta_output_bias"],
            factor_output_bias=ca_params["factor_output_bias"],
        ).to(device)

        optimizer_cls = getattr(torch.optim, ca_params["optimizer_name"])
        optimizer = optimizer_cls(
            model.parameters(),
            lr=ca_params["learning_rate"],
            weight_decay=ca_params["weight_decay"],
        )

        best_state = copy.deepcopy(model.state_dict())
        best_val_loss = np.inf
        bad_epochs = 0
        max_epochs = int(ca_params["max_epochs"])
        early_stopping = bool(ca_params["early_stopping"]) and len(val_samples) > 0
        patience = int(ca_params["early_stopping_patience"])
        log_every = max(1, max_epochs // 10)
        batch_size_months = min(
            int(ca_params["batch_size_months"]), len(train_samples)
        )
        shuffle_train_months = bool(ca_params["shuffle_train_months"])

        for epoch in range(max_epochs):
            model.train()
            sample_batches = self._iterate_sample_batches(
                train_samples,
                batch_size_months=batch_size_months,
                shuffle=shuffle_train_months,
            )
            for batch_samples in sample_batches:
                optimizer.zero_grad(set_to_none=True)
                batch_weight = len(batch_samples) / len(train_samples)
                batch_loss = self._compute_dataset_loss(
                    model,
                    batch_samples,
                    l1_lambda=float(ca_params["l1_lambda"]) * batch_weight,
                    include_regularization=True,
                    ca_params=ca_params,
                    apply_feature_dropout=(
                        float(ca_params["feature_dropout_prob"]) > 0.0
                    ),
                )
                batch_loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                train_loss = self._compute_dataset_loss(
                    model,
                    train_samples,
                    l1_lambda=0.0,
                    include_regularization=False,
                    ca_params=ca_params,
                    apply_feature_dropout=False,
                )
                if len(val_samples) > 0:
                    val_loss = self._compute_dataset_loss(
                        model,
                        val_samples,
                        l1_lambda=float(ca_params["l1_lambda"]),
                        include_regularization=False,
                        ca_params=ca_params,
                        apply_feature_dropout=False,
                    )
                    monitored_loss = float(val_loss.item())
                else:
                    monitored_loss = float(train_loss.item())

            if monitored_loss < best_val_loss - 1e-10:
                best_val_loss = monitored_loss
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            if epoch == 0 or (epoch + 1) % log_every == 0:
                logging.info(
                    "CA window=%s factors=%s epoch=%s/%s train_loss=%.6e val_loss=%.6e",
                    window_idx,
                    num_factors,
                    epoch + 1,
                    max_epochs,
                    float(train_loss.item()),
                    monitored_loss,
                )

            if early_stopping and bad_epochs >= patience:
                logging.info(
                    "CA early stopping at epoch %s (window=%s, factors=%s, best_val=%.6e)",
                    epoch + 1,
                    window_idx,
                    num_factors,
                    best_val_loss,
                )
                break

        model.load_state_dict(best_state)
        model.eval()
        return model

    def estimate_daily_oos_residuals(
        self,
        save: bool,
        weighted: bool,
        cap_proportion: float,
        num_factors_list: List[int],
        initial_months: int,
        size_window: int,
        reestimation_freq: int,
        max_iters: int = 0,
        tol: float = 0.0,
        log_freq: int = 8,
        compute_residuals: bool = True,
        save_beta: bool = False,
        save_gamma: bool = False,
        save_rmonth: bool = False,
        save_mask: bool = False,
        save_sparse_weights_month: bool = False,
        save_factors: bool = False,
        save_factors_month: bool = False,
        save_all_monthly_factors: bool = False,
        skip_oos: bool = False,
        comp_mtx_chunking: Optional[Dict[str, object]] = None,
        ca: Optional[Dict[str, Any]] = None,
        feature_analysis: Optional[Dict[str, Any]] = None,
        feature_subset: Optional[Dict[str, Any]] = None,
    ) -> None:
        del max_iters, tol, save_gamma, save_sparse_weights_month, save_all_monthly_factors

        logging.info(
            "Beginning CA daily OOS estimation. Called with args: \n%s",
            pprint.pformat(locals()),
        )
        if weighted:
            raise NotImplementedError("Weighted CA not implemented in first version")

        ca_params = self._resolve_ca_config(ca)
        device = self._resolve_device(ca_params["device"])
        window_label = default_ca_window_label(ca_params, size_window)
        logging.info("Resolved CA config: %s", pprint.pformat(ca_params))
        logging.info("Using CA device: %s", device)
        logging.info("Using CA artifact window label: %s", window_label)
        if ca_params["train_window_mode"] == "expanding":
            logging.info(
                "CA uses expanding training windows; size_window=%s is retained only as "
                "a compatibility field.",
                size_window,
            )

        monthly_returns = self.monthly_data[:, :, self.monthly_data_returns_idx]
        all_chars_selector = [
            idx
            for idx in range(self.monthly_data.shape[2])
            if idx != self.monthly_data_returns_idx
        ]
        all_feature_names = resolve_feature_names(
            monthly_variable=self.monthly_variable,
            returns_idx=self.monthly_data_returns_idx,
            num_characteristics=self.num_characteristics,
        )
        (
            selected_feature_indices,
            selected_feature_names,
            feature_subset_meta,
        ) = resolve_feature_subset(all_feature_names, feature_subset)
        chars_selector = [
            all_chars_selector[int(idx)] for idx in selected_feature_indices
        ]
        self.num_characteristics = len(chars_selector)
        feature_analysis_cfg = resolve_feature_analysis_config(
            feature_analysis,
            default_method="set_to_zero_delta_r2",
            default_eval_split="validation",
        )
        if feature_analysis_cfg["enabled"] and feature_analysis_cfg["method"] not in {
            "set_to_zero_delta_r2",
            "delta_r2",
        }:
            raise ValueError(
                "CA feature_analysis.method must be 'set_to_zero_delta_r2' or 'delta_r2'"
            )
        characteristics = self.monthly_data[:, :, chars_selector]

        monthly_mask = compute_monthly_permno_filter(
            self.monthly_data_unnormalized,
            monthly_returns,
            cap_proportion,
            self.monthly_data_market_cap_idx,
            use_non_nan_return_filter=True,
            use_market_cap_filter=True,
            use_non_nan_chars_filter=bool(ca_params["use_non_nan_chars_filter"]),
        )
        self.monthly_mask = monthly_mask
        if save_mask:
            np.save(
                os.path.join(self.output_dir, f"mask_{cap_proportion}_cap.npy"),
                monthly_mask,
            )

        n_windows = int((monthly_returns.shape[0] - initial_months) / reestimation_freq)
        first_oos_date = datetime.datetime(
            self.daily_dates.year[0], self.daily_dates.month[0], 1
        ) + pd.DateOffset(months=initial_months)
        self.first_oos_date = first_oos_date
        first_oos_daily_idx = np.argmax(self.daily_dates >= first_oos_date)
        self.first_oos_daily_idx = first_oos_daily_idx
        initial_oos_year = int(self.daily_dates[first_oos_daily_idx].year)
        self.initial_oos_year = initial_oos_year

        rets_daily = self.daily_data[first_oos_daily_idx:, :].copy()
        T, N = rets_daily.shape
        logging.info(
            "CA OOS starts at %s (daily idx=%s); daily returns shape T=%s N=%s; windows=%s",
            self.daily_dates[first_oos_daily_idx],
            first_oos_daily_idx,
            T,
            N,
            n_windows,
        )

        super_mask = np.count_nonzero(monthly_mask[initial_months - 1 :], axis=0) >= 1
        assets_to_consider = super_mask.copy()
        self.assets_to_consider = assets_to_consider
        N_tilde = int(np.sum(assets_to_consider))
        N_supertilde = int(np.sum(super_mask))
        assets_to_consider_idx = np.flatnonzero(assets_to_consider)
        super_mask_idx = np.flatnonzero(super_mask)
        assets_to_consider_pos = np.full(monthly_mask.shape[1], -1, dtype=np.int64)
        assets_to_consider_pos[assets_to_consider_idx] = np.arange(
            N_tilde, dtype=np.int64
        )
        super_mask_pos = np.full(monthly_mask.shape[1], -1, dtype=np.int64)
        super_mask_pos[super_mask_idx] = np.arange(N_supertilde, dtype=np.int64)

        if save:
            np.save(
                os.path.join(self.output_dir, f"super_mask_{cap_proportion}.npy"),
                super_mask,
            )

        comp_mtx_chunking = dict(comp_mtx_chunking or {})
        chunking_enabled = (
            bool(comp_mtx_chunking.get("enabled", False))
            and save
            and not skip_oos
            and ca_params["emit_comp_mtx"]
        )

        def _get_month_time_bounds(idxs_days_month: np.ndarray) -> Tuple[int, int]:
            day_indices = np.flatnonzero(idxs_days_month)
            if day_indices.size == 0:
                return -1, -1
            start_idx = int(day_indices[0])
            end_idx = int(day_indices[-1]) + 1
            if not np.array_equal(day_indices, np.arange(start_idx, end_idx)):
                raise ValueError(
                    "Expected month-level comp_mtx write indices to be contiguous, "
                    f"but got range {day_indices[:3]}...{day_indices[-3:]}"
                )
            return start_idx, end_idx

        for num_factors in num_factors_list:
            logging.info(
                "====> Estimating CA residuals for cap=%s factor=%s variant=%s",
                cap_proportion,
                num_factors,
                ca_params["artifact_tag"],
            )
            residuals_oos = np.zeros_like(rets_daily, dtype=float)
            factors_oos = np.zeros((T, max(num_factors, 1)), dtype=float)
            idxs_selected_all = np.zeros((T, N), dtype=bool)
            importance_matrix = None
            window_end_dates = None
            if feature_analysis_cfg["enabled"] and num_factors > 0:
                importance_matrix = np.full(
                    (n_windows, len(selected_feature_names)),
                    np.nan,
                    dtype=np.float32,
                )
                window_end_dates = np.full(n_windows, -1, dtype=np.int64)
                importance_used_train_fallback = False
            comp_mtx_writer = None
            comp_mtx_oos = None

            comp_mtx_filename = (
                f"CA_DailyMatrixOOSresiduals_{ca_params['artifact_tag']}_"
                f"{num_factors}_factors_{initial_months}_initialMonths_"
                f"{window_label}_{cap_proportion}_cap.npy"
            )
            comp_mtx_path = os.path.join(self.output_dir, comp_mtx_filename)
            if ca_params["emit_comp_mtx"]:
                if chunking_enabled:
                    chunk_days = compute_chunk_days(
                        full_shape=(T, N_tilde, N_supertilde),
                        stride=int(comp_mtx_chunking.get("stride", 125)),
                        target_chunk_mb=int(
                            comp_mtx_chunking.get("target_chunk_mb", 1024)
                        ),
                        min_chunk_days=int(
                            comp_mtx_chunking.get("min_chunk_days", 1)
                        ),
                        dtype=np.float32,
                    )
                    comp_mtx_writer = ChunkedCompMtxWriter(
                        base_npy_path=comp_mtx_path,
                        full_shape=(T, N_tilde, N_supertilde),
                        chunk_days=chunk_days,
                        dtype=np.float32,
                        metadata_extra={
                            "created_at": datetime.datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "factor_model": "CA",
                            "artifact_tag": ca_params["artifact_tag"],
                            "num_factors": int(num_factors),
                            "cap_proportion": float(cap_proportion),
                            "initial_months": int(initial_months),
                            "size_window": int(size_window),
                            "window_label": str(window_label),
                            "reestimation_freq": int(reestimation_freq),
                            "train_window_mode": str(ca_params["train_window_mode"]),
                            "validation_months": int(ca_params["validation_months"]),
                            "max_train_months": (
                                None
                                if ca_params["max_train_months"] is None
                                else int(ca_params["max_train_months"])
                            ),
                            "ca_level": int(ca_params["ca_level"]),
                            "hidden_dims_beta": list(ca_params["hidden_dims_beta"]),
                            "effective_beta_architecture": list(
                                ca_params["effective_beta_architecture"]
                            ),
                            "hidden_dims_beta_overridden": bool(
                                ca_params["hidden_dims_beta_overridden"]
                            ),
                            "stride": int(comp_mtx_chunking.get("stride", 125)),
                            "target_chunk_mb": int(
                                comp_mtx_chunking.get("target_chunk_mb", 1024)
                            ),
                            "min_chunk_days": int(
                                comp_mtx_chunking.get("min_chunk_days", 1)
                            ),
                        },
                    )
                else:
                    comp_mtx_oos = np.zeros((T, N_tilde, N_supertilde), dtype=np.float32)

            def write_comp_mtx_month(
                idxs_days_month: np.ndarray,
                month_selection: np.ndarray,
                matrix_reduced: np.ndarray,
                valid_rows: np.ndarray,
            ) -> None:
                if not ca_params["emit_comp_mtx"]:
                    return
                start_idx, end_idx = _get_month_time_bounds(idxs_days_month)
                if start_idx < 0:
                    return

                month_asset_idx = np.flatnonzero(month_selection)
                row_keep_local = np.flatnonzero(assets_to_consider[month_asset_idx])
                col_keep_local = np.flatnonzero(super_mask[month_asset_idx])
                if row_keep_local.size == 0 or col_keep_local.size == 0:
                    return

                row_indices = assets_to_consider_pos[month_asset_idx[row_keep_local]]
                col_indices = super_mask_pos[month_asset_idx[col_keep_local]]
                matrix_reduced_block = np.asarray(
                    matrix_reduced[np.ix_(row_keep_local, col_keep_local)],
                    dtype=np.float32,
                )
                comp_block = (
                    np.asarray(valid_rows[:, row_keep_local], dtype=np.float32)[
                        :, :, None
                    ]
                    * matrix_reduced_block[None, :, :]
                )

                if comp_mtx_writer is not None:
                    comp_mtx_writer.write_block_time_slice(
                        start_idx=start_idx,
                        row_indices=row_indices,
                        col_indices=col_indices,
                        values=comp_block,
                    )
                else:
                    time_indices = np.arange(start_idx, end_idx, dtype=np.int64)
                    comp_mtx_oos[np.ix_(time_indices, row_indices, col_indices)] = (
                        comp_block
                    )

            if num_factors == 0:
                for month in range(initial_months, monthly_returns.shape[0]):
                    idxs_days_month = (
                        self.daily_dates[first_oos_daily_idx:] > self.monthly_dates[month - 1]
                    ) & (
                        self.daily_dates[first_oos_daily_idx:] <= self.monthly_dates[month]
                    )
                    month_selection = monthly_mask[month - 1, :]
                    idxs_selected_all[idxs_days_month, :] = np.broadcast_to(
                        month_selection, (np.sum(idxs_days_month), N)
                    )
                    rets_month = rets_daily[:, month_selection][idxs_days_month, :]
                    residuals_month = rets_month.copy()
                    residuals_month[np.isnan(residuals_month)] = 0
                    temp = residuals_oos[:, month_selection].copy()
                    temp[idxs_days_month, :] = residuals_month
                    residuals_oos[:, month_selection] = temp
                    matrix_reduced = np.eye(rets_month.shape[1], dtype=np.float32)
                    valid_rows = ~np.isnan(rets_month)
                    write_comp_mtx_month(
                        idxs_days_month, month_selection, matrix_reduced, valid_rows
                    )
            else:
                for n_window in range(n_windows):
                    window_end_month = initial_months + n_window * reestimation_freq
                    (
                        train_target_months,
                        val_target_months,
                        split_meta,
                    ) = self._resolve_window_month_splits(
                        window_end_month=window_end_month,
                        initial_months=initial_months,
                        size_window=size_window,
                        ca_params=ca_params,
                    )

                    if (
                        n_window == 0
                        or n_window == n_windows - 1
                        or n_window % max(1, log_freq) == 0
                    ):
                        train_start_date = self.monthly_dates[
                            split_meta["train_start_month"]
                        ].strftime("%Y-%m")
                        train_end_date = self.monthly_dates[
                            split_meta["train_end_month"]
                        ].strftime("%Y-%m")
                        if split_meta["val_start_month"] is None:
                            val_range = "none"
                        else:
                            val_start_date = self.monthly_dates[
                                split_meta["val_start_month"]
                            ].strftime("%Y-%m")
                            val_end_date = self.monthly_dates[
                                split_meta["val_end_month"]
                            ].strftime("%Y-%m")
                            val_range = f"{val_start_date}->{val_end_date}"
                        logging.info(
                            "CA window=%s split mode=%s train=%s->%s (%s months) val=%s (%s months)",
                            n_window,
                            split_meta["train_window_mode"],
                            train_start_date,
                            train_end_date,
                            len(train_target_months),
                            val_range,
                            len(val_target_months),
                        )

                    train_samples = self._build_monthly_samples(
                        monthly_returns=monthly_returns,
                        characteristics=characteristics,
                        monthly_mask=monthly_mask,
                        month_indices=train_target_months,
                        use_constant_feature=ca_params["use_constant_feature"],
                        use_market_managed_portfolio=ca_params["use_market_managed_portfolio"],
                        device=device,
                    )
                    val_samples = self._build_monthly_samples(
                        monthly_returns=monthly_returns,
                        characteristics=characteristics,
                        monthly_mask=monthly_mask,
                        month_indices=val_target_months,
                        use_constant_feature=ca_params["use_constant_feature"],
                        use_market_managed_portfolio=ca_params["use_market_managed_portfolio"],
                        device=device,
                    )
                    if len(train_samples) == 0:
                        raise ValueError(
                            f"No CA training samples available for window {n_window}; "
                            f"months={train_target_months[:3]}...{train_target_months[-3:]}"
                        )

                    beta_input_dim = int(train_samples[0]["beta_features"].shape[1])
                    managed_input_dim = int(train_samples[0]["managed_summary"].shape[0])
                    model = self._train_model_for_window(
                        num_factors=num_factors,
                        train_samples=train_samples,
                        val_samples=val_samples,
                        beta_input_dim=beta_input_dim,
                        managed_input_dim=managed_input_dim,
                        ca_params=ca_params,
                        window_idx=n_window,
                    )
                    factor_weight_matrix = (
                        model.factor_layer.weight.detach().cpu().numpy().astype(np.float32)
                    )

                    if importance_matrix is not None:
                        eval_split_requested = feature_analysis_cfg["eval_split"]
                        if eval_split_requested == "validation":
                            eval_samples = val_samples
                            eval_split_used = "validation"
                            if len(eval_samples) == 0:
                                logging.warning(
                                    "CA feature importance requested validation split, but "
                                    "window %s has zero validation samples; falling back to train",
                                    n_window,
                                )
                                eval_samples = train_samples
                                eval_split_used = "train_fallback"
                                importance_used_train_fallback = True
                        elif eval_split_requested == "train":
                            eval_samples = train_samples
                            eval_split_used = "train"
                        else:
                            raise ValueError(
                                "CA feature_analysis.eval_split must be 'validation' or 'train'"
                            )
                        importance_matrix[n_window, :] = self._compute_zero_out_delta_r2(
                            model=model,
                            eval_samples=eval_samples,
                            num_raw_features=len(selected_feature_names),
                        )
                        window_end_dates[n_window] = int(
                            self.monthly_dates[window_end_month - 1].strftime("%Y%m%d")
                        )

                    if save_beta:
                        beta_aux_dir = os.path.join(self.output_dir, "betas")
                        os.makedirs(beta_aux_dir, exist_ok=True)
                    if save_factors_month:
                        factors_aux_dir = os.path.join(self.output_dir, "factors")
                        os.makedirs(factors_aux_dir, exist_ok=True)
                    if save_rmonth:
                        rmonth_aux_dir = os.path.join(self.output_dir, "rmonth")
                        os.makedirs(rmonth_aux_dir, exist_ok=True)

                    if not skip_oos:
                        model.eval()
                        with torch.no_grad():
                            for month in range(
                                window_end_month,
                                min(
                                    window_end_month + reestimation_freq,
                                    monthly_returns.shape[0],
                                ),
                            ):
                                if month % max(1, log_freq) == 0:
                                    logging.info(
                                        "CA window=%s month=%s/%s factors=%s",
                                        n_window,
                                        month,
                                        monthly_returns.shape[0] - 1,
                                        num_factors,
                                    )

                                month_selection = monthly_mask[month - 1, :]
                                idxs_days_month = (
                                    self.daily_dates[first_oos_daily_idx:]
                                    > self.monthly_dates[month - 1]
                                ) & (
                                    self.daily_dates[first_oos_daily_idx:]
                                    <= self.monthly_dates[month]
                                )
                                idxs_selected_all[idxs_days_month, :] = np.broadcast_to(
                                    month_selection, (np.sum(idxs_days_month), N)
                                )
                                if not np.any(month_selection):
                                    continue

                                base_features_month = characteristics[month - 1, month_selection, :]
                                beta_features_month = self._augment_with_constant(
                                    base_features_month,
                                    ca_params["use_constant_feature"],
                                )
                                managed_features_month = self._augment_with_constant(
                                    base_features_month,
                                    ca_params["use_market_managed_portfolio"],
                                )
                                beta_month = (
                                    model.beta_net(
                                        torch.tensor(
                                            beta_features_month,
                                            device=device,
                                            dtype=torch.float32,
                                        )
                                    )
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .astype(np.float32)
                                )
                                managed_projection = np.linalg.pinv(
                                    managed_features_month
                                ).astype(np.float32, copy=False)

                                rets_month = rets_daily[:, month_selection][idxs_days_month, :]
                                rets_month_clean = rets_month.copy()
                                rets_month_clean[np.isnan(rets_month_clean)] = 0

                                if save_rmonth:
                                    rmonth_filename = (
                                        f"rmonth_{month}_month_"
                                        f"{ca_params['artifact_tag']}_{num_factors}_factors_"
                                        f"{initial_months}_initialMonths_{window_label}_"
                                        f"{cap_proportion}_cap.npy"
                                    )
                                    np.save(
                                        os.path.join(rmonth_aux_dir, rmonth_filename),
                                        rets_month_clean,
                                    )

                                factors_month = (
                                    factor_weight_matrix @ managed_projection @ rets_month_clean.T
                                ).astype(np.float32, copy=False)
                                factors_oos[idxs_days_month, :num_factors] = factors_month.T

                                if save_factors_month:
                                    factors_month_filename = (
                                        f"factors_{month}_month_"
                                        f"{ca_params['artifact_tag']}_{num_factors}_factors_"
                                        f"{initial_months}_initialMonths_{window_label}_"
                                        f"{cap_proportion}_cap.npy"
                                    )
                                    np.save(
                                        os.path.join(factors_aux_dir, factors_month_filename),
                                        factors_month,
                                    )

                                if save_beta:
                                    beta_filename = (
                                        f"beta_{month}_month_"
                                        f"{ca_params['artifact_tag']}_{num_factors}_factors_"
                                        f"{initial_months}_initialMonths_{window_label}_"
                                        f"{cap_proportion}_cap.npy"
                                    )
                                    np.save(
                                        os.path.join(beta_aux_dir, beta_filename),
                                        beta_month,
                                    )

                                if compute_residuals:
                                    fitted_month = (beta_month @ factors_month).T.astype(
                                        np.float32, copy=False
                                    )
                                    residuals_month = rets_month - fitted_month
                                    residuals_month[np.isnan(residuals_month)] = 0
                                    temp = residuals_oos[:, month_selection].copy()
                                    temp[idxs_days_month, :] = residuals_month
                                    residuals_oos[:, month_selection] = temp

                                    if ca_params["emit_comp_mtx"]:
                                        matrix_reduced = (
                                            np.eye(beta_month.shape[0], dtype=np.float32)
                                            - beta_month @ factor_weight_matrix @ managed_projection
                                        ).astype(np.float32, copy=False)
                                        valid_rows = ~np.isnan(rets_month)
                                        write_comp_mtx_month(
                                            idxs_days_month,
                                            month_selection,
                                            matrix_reduced,
                                            valid_rows,
                                        )

                factors_oos = np.nan_to_num(factors_oos[:, :num_factors])
                factor_sharpe = get_sharpe_tangency_portfolio(factors_oos)
                logging.info(
                    "CA tangency Sharpe estimate for %s factors (%s): %.4f",
                    num_factors,
                    ca_params["artifact_tag"],
                    factor_sharpe,
                )

            if importance_matrix is not None:
                artifact_stem = (
                    f"{ca_params['artifact_tag']}_{num_factors}f_{initial_months}m_"
                    f"{window_label}_{cap_proportion}_cap"
                )
                feature_metadata = {
                    "model": "ca",
                    "artifact_tag": ca_params["artifact_tag"],
                    "ca_level": int(ca_params["ca_level"]),
                    "method": feature_analysis_cfg["method"],
                    "eval_split_requested": feature_analysis_cfg["eval_split"],
                    "validation_fallback_used": bool(importance_used_train_fallback),
                    "zero_scope": "beta_inputs_and_managed_summary",
                    "constant_excluded": True,
                    "num_factors": int(num_factors),
                    "initial_months": int(initial_months),
                    "size_window": int(size_window),
                    "window_label": str(window_label),
                    "train_window_mode": str(ca_params["train_window_mode"]),
                    "validation_months": int(ca_params["validation_months"]),
                    "max_train_months": (
                        None
                        if ca_params["max_train_months"] is None
                        else int(ca_params["max_train_months"])
                    ),
                    "cap_proportion": float(cap_proportion),
                    "feature_names_source": (
                        "monthly_npz.variable"
                        if self.monthly_variable is not None
                        else "generated_fallback_names"
                    ),
                    "feature_subset": feature_subset_meta,
                    "plot_title": (
                        f"CA feature ranking ({ca_params['artifact_tag'].upper()}, "
                        f"K={num_factors})"
                    ),
                }
                artifacts = save_feature_analysis_outputs(
                    output_dir=self.output_dir,
                    artifact_stem=artifact_stem,
                    feature_names=selected_feature_names,
                    importance_matrix=importance_matrix,
                    window_end_dates=window_end_dates,
                    metadata=feature_metadata,
                    feature_analysis_cfg=feature_analysis_cfg,
                )
                logging.info(
                    "Saved CA feature-importance artifacts for %s K=%s to %s",
                    ca_params["artifact_tag"],
                    num_factors,
                    artifacts["feature_dir"],
                )

            if save and not skip_oos:
                assets_to_consider_filename = (
                    f"assets-to-consider_{initial_oos_year}_initialOOSYear_"
                    f"{cap_proportion}_cap.npy"
                )
                np.save(
                    os.path.join(self.output_dir, assets_to_consider_filename),
                    assets_to_consider,
                )

                idxs_selected_all_filename = (
                    f"CA_idxs-selected-all_{ca_params['artifact_tag']}_"
                    f"{num_factors}_factors_{initial_months}_initialMonths_"
                    f"{window_label}_{cap_proportion}_cap.npy"
                )
                np.save(
                    os.path.join(self.output_dir, idxs_selected_all_filename),
                    idxs_selected_all,
                )

                residuals_filename = (
                    f"CA_DailyOOSresiduals_{ca_params['artifact_tag']}_"
                    f"{num_factors}_factors_{initial_months}_initialMonths_"
                    f"{window_label}_{cap_proportion}_cap.npy"
                )
                np.save(
                    os.path.join(self.output_dir, residuals_filename), residuals_oos
                )

                if save_factors:
                    factors_dir = os.path.join(self.output_dir, "factors")
                    os.makedirs(factors_dir, exist_ok=True)
                    factors_filename = (
                        f"CA_factors_{ca_params['artifact_tag']}_{num_factors}_factors_"
                        f"{initial_months}_initialMonths_{window_label}_"
                        f"{cap_proportion}_cap.npy"
                    )
                    np.save(os.path.join(factors_dir, factors_filename), factors_oos)

                if ca_params["emit_comp_mtx"]:
                    if comp_mtx_writer is not None:
                        comp_mtx_writer.finalize()
                    else:
                        np.save(comp_mtx_path, comp_mtx_oos)

                first_oos_date_filename = (
                    f"first-oos-date_{initial_months}_initialMonths_{window_label}.npy"
                )
                first_oos_date_info = np.array(
                    [
                        first_oos_daily_idx,
                        int(self.daily_dates[first_oos_daily_idx].strftime("%Y%m%d")),
                    ],
                    dtype=np.int64,
                )
                np.save(
                    os.path.join(self.output_dir, first_oos_date_filename),
                    first_oos_date_info,
                )
                logging.info("CA results saved for %s factors", num_factors)
