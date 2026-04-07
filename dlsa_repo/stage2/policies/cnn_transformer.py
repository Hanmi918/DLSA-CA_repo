"""
Native CNN-Transformer policy family.

This module is a behavior-preserving rewrite of the original DLSA
``CNNTransformer`` model with two explicit goals:

1. **Paper-compatible defaults**
   The default constructor still matches the architecture used in the original
   project:
   - one residual CNN block when ``filter_numbers=[1, 8]``,
   - one transformer encoder layer,
   - no explicit positional encoding,
   - last-time-step summary,
   - linear output head.

2. **Config-first structural flexibility**
   Users can now vary the number of CNN blocks, transformer encoder layers,
   summary strategy, positional encoding, and head depth through constructor
   parameters rather than by editing model source code.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from ..interfaces import BasePolicy


def _build_activation(name: str) -> nn.Module:
    """Create the requested activation module."""

    key = str(name).lower()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation '{name}'.")


class CNNBlock(nn.Module):
    """
    Residual 1D CNN block used by the DLSA policy.

    The implementation intentionally mirrors the original architecture:

    - left zero padding before each convolution,
    - two convolutions per block,
    - activation after each convolution,
    - optional instance normalization,
    - residual add with channel repetition when the output width expands.

    Preserving these details matters because the user's default requirement is
    numerical compatibility with the historical experiments.
    """

    def __init__(
        self,
        in_filters: int,
        out_filters: int,
        *,
        normalization: bool = True,
        filter_size: int = 2,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.is_trainable = True
        self.is_frictions_model = False

        self.in_filters = int(in_filters)
        self.out_filters = int(out_filters)
        self.normalization = bool(normalization)
        self.left_zero_padding = nn.ConstantPad1d((int(filter_size) - 1, 0), 0)

        self.conv1 = nn.Conv1d(
            in_channels=self.in_filters,
            out_channels=self.out_filters,
            kernel_size=int(filter_size),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=True,
            padding_mode="zeros",
        )
        self.conv2 = nn.Conv1d(
            in_channels=self.out_filters,
            out_channels=self.out_filters,
            kernel_size=int(filter_size),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=True,
            padding_mode="zeros",
        )

        self.normalization1 = nn.InstanceNorm1d(self.in_filters)
        self.normalization2 = nn.InstanceNorm1d(self.out_filters)
        self.activation = _build_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the residual CNN block.

        Parameters
        ----------
        x:
            Tensor of shape ``(batch, channels, lookback)``.

        Returns
        -------
        torch.Tensor
            Tensor with the same temporal length and ``out_filters`` channels.
        """

        residual = x
        if self.normalization:
            x = self.normalization1(x)

        x = self.left_zero_padding(x)
        x = self.conv1(x)
        x = self.activation(x)

        if self.normalization:
            x = self.normalization2(x)

        x = self.left_zero_padding(x)
        x = self.conv2(x)
        x = self.activation(x)

        # The original code widened the residual path by simple channel
        # repetition rather than with a separate 1x1 projection. We preserve
        # that exact behavior by default so that the legacy architecture can be
        # reproduced without silent structural drift.
        x = x + residual.repeat(1, int(self.out_filters / self.in_filters), 1)
        return x


class LearnablePositionalEncoding(nn.Module):
    """Simple learnable positional encoding for optional structure experiments."""

    def __init__(self, max_length: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(max_length, 1, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.embedding[: x.shape[0]]


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic sinusoidal positional encoding."""

    def __init__(self, max_length: int, d_model: int) -> None:
        super().__init__()
        position = torch.arange(max_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe = torch.zeros(max_length, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.shape[0]]


class OutputHead(nn.Module):
    """
    Output head mapping the sequence summary vector to one portfolio weight.

    Default behavior is exactly ``Linear(d_model, 1)``. Extra hidden layers can
    be added through ``head_hidden_dims`` for future experiments.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        head_hidden_dims: Optional[Sequence[int]] = None,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        dims: List[int] = [int(input_dim)] + [int(x) for x in (head_hidden_dims or [])]
        layers: List[nn.Module] = []
        for idx in range(len(dims) - 1):
            layers.append(nn.Linear(dims[idx], dims[idx + 1]))
            layers.append(_build_activation(activation))
        layers.append(nn.Linear(dims[-1], 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CNNTransformer(BasePolicy):
    """
    Hybrid CNN + Transformer policy for residual-series trading.

    Default configuration matches the original DLSA implementation. Structural
    flexibility is provided through constructor arguments rather than by editing
    source code.
    """

    is_trainable: bool = True
    is_frictions_model: bool = False

    def __init__(
        self,
        random_seed: int = 0,
        lookback: int = 30,
        device: str = "cpu",
        normalization_conv: bool = True,
        filter_numbers: Optional[Sequence[int]] = None,
        attention_heads: int = 4,
        use_convolution: bool = True,
        hidden_units: Optional[int] = None,
        hidden_units_factor: Optional[int] = 2,
        dropout: float = 0.25,
        filter_size: int = 2,
        use_transformer: bool = True,
        num_encoder_layers: int = 1,
        summary_strategy: str = "last",
        positional_encoding: str = "none",
        head_hidden_dims: Optional[Sequence[int]] = None,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        filter_numbers = list(filter_numbers or [1, 8])
        if len(filter_numbers) == 0:
            raise ValueError("filter_numbers must contain at least one channel size.")
        if filter_numbers[0] != 1:
            raise ValueError(
                "The first entry of filter_numbers must be 1 because Stage 2 "
                "feeds one residual time series per asset into the policy."
            )

        if hidden_units is not None and hidden_units_factor is not None:
            expected_hidden_units = hidden_units_factor * filter_numbers[-1]
            if int(hidden_units) != int(expected_hidden_units):
                raise ValueError(
                    "`hidden_units` conflicts with `hidden_units_factor`; provide "
                    "only one explicit feedforward-size specification."
                )

        if hidden_units is None:
            hidden_units = int(hidden_units_factor or 2) * filter_numbers[-1]

        self.random_seed = int(random_seed)
        torch.manual_seed(self.random_seed)
        self.device = torch.device(device)
        self.lookback = int(lookback)
        self.filter_numbers = filter_numbers
        self.use_convolution = bool(use_convolution) and len(filter_numbers) > 1
        self.use_transformer = bool(use_transformer)
        self.summary_strategy = str(summary_strategy).lower()
        self.positional_encoding_name = str(positional_encoding).lower()

        self.conv_blocks = nn.ModuleList()
        for idx in range(len(filter_numbers) - 1):
            self.conv_blocks.append(
                CNNBlock(
                    filter_numbers[idx],
                    filter_numbers[idx + 1],
                    normalization=normalization_conv,
                    filter_size=filter_size,
                    activation=activation,
                )
            )

        d_model = filter_numbers[-1]

        if self.use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=int(attention_heads),
                dim_feedforward=int(hidden_units),
                dropout=float(dropout),
            )
            if int(num_encoder_layers) == 1:
                # The original implementation used a single
                # ``TransformerEncoderLayer`` directly. We preserve that exact
                # path for the default case to minimize any chance of numerical
                # drift.
                self.encoder: nn.Module = encoder_layer
            elif int(num_encoder_layers) > 1:
                self.encoder = nn.TransformerEncoder(
                    encoder_layer,
                    num_layers=int(num_encoder_layers),
                )
            else:
                raise ValueError("num_encoder_layers must be >= 1 when transformer is enabled.")
        else:
            self.encoder = nn.Identity()

        if self.positional_encoding_name == "none":
            self.positional_encoding = nn.Identity()
        elif self.positional_encoding_name == "sinusoidal":
            self.positional_encoding = SinusoidalPositionalEncoding(self.lookback, d_model)
        elif self.positional_encoding_name == "learnable":
            self.positional_encoding = LearnablePositionalEncoding(self.lookback, d_model)
        else:
            raise ValueError(
                "positional_encoding must be one of 'none', 'sinusoidal', or 'learnable'."
            )

        if self.summary_strategy not in {"last", "mean"}:
            raise ValueError("summary_strategy must be either 'last' or 'mean'.")

        self.head = OutputHead(
            input_dim=d_model,
            head_hidden_dims=head_hidden_dims,
            activation=activation,
        )

    def _summarize_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Convert the encoded sequence into one vector per sample."""

        if self.summary_strategy == "last":
            return x[-1, :, :]
        return x.mean(dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map one residual-history window per asset into one residual-space weight.

        Parameters
        ----------
        x:
            Tensor of shape ``(batch, lookback)``.

        Returns
        -------
        torch.Tensor
            Weight predictions of shape ``(batch,)``.
        """

        batch_size, time_steps = x.shape
        x = x.reshape((batch_size, 1, time_steps))

        if self.use_convolution:
            for block in self.conv_blocks:
                x = block(x)

        # The transformer in PyTorch's default API expects ``(sequence, batch,
        # embedding)``. The original DLSA implementation used this convention
        # directly, so the native rewrite keeps it.
        x = x.permute(2, 0, 1)
        x = self.positional_encoding(x)

        if self.use_transformer:
            x = self.encoder(x)

        x = self._summarize_sequence(x)
        # The model should always return a 1-D tensor of shape ``(batch,)``.
        # ``squeeze(-1)`` preserves the batch dimension when ``batch == 1``,
        # while a bare ``squeeze()`` would collapse it into a scalar and rely
        # on implicit broadcasting downstream.
        return self.head(x).squeeze(-1)
