"""
Friction-aware CNN-Transformer policy.

This is the native counterpart of the original
``CNNTransformerFrictions`` implementation. The default settings preserve the
legacy behavior, while the code is reorganized so later experiments can adjust
structural parameters more cleanly.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from ..interfaces import BasePolicy
from .cnn_transformer import CNNBlock, OutputHead, _build_activation


class WeightsTransformerLayer(nn.Module):
    """
    One transformer-style layer that also conditions on previous weights.

    The original friction-aware model injected the previous portfolio weight
    only after self-attention on the current residual-history sequence. We
    preserve that order because it changes the learned representation.
    """

    def __init__(
        self,
        *,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model + 1, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model + 1)
        self.norm1 = nn.LayerNorm(d_model + 1)
        self.norm2 = nn.LayerNorm(d_model + 1)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _build_activation(activation)

    def forward(self, src: torch.Tensor, old_weights: torch.Tensor) -> torch.Tensor:
        """
        Apply self-attention over the sequence, then fuse in previous weights.
        """

        src2 = self.self_attn(src, src, src)[0][-1]
        batch_size, d_model = src2.shape
        src = src[-1] + self.dropout1(src2)
        old_weights = old_weights.reshape((batch_size, 1))
        src = torch.cat((src, old_weights), dim=1)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class CNNTransformerFrictions(BasePolicy):
    """
    Friction-aware version of the CNN-Transformer policy.
    """

    is_trainable: bool = True
    is_frictions_model: bool = True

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
        head_hidden_dims: Optional[Sequence[int]] = None,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        filter_numbers = list(filter_numbers or [1, 8])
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
        self.use_convolution = bool(use_convolution) and len(filter_numbers) > 1
        self.use_transformer = bool(use_transformer)
        self.filter_numbers = filter_numbers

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

        self.encoder_layers = nn.ModuleList()
        if self.use_transformer:
            if int(num_encoder_layers) < 1:
                raise ValueError("num_encoder_layers must be >= 1 when transformer is enabled.")
            for _ in range(int(num_encoder_layers)):
                self.encoder_layers.append(
                    WeightsTransformerLayer(
                        d_model=filter_numbers[-1],
                        nhead=int(attention_heads),
                        dim_feedforward=int(hidden_units),
                        dropout=float(dropout),
                        activation=activation,
                    )
                )

        self.head = OutputHead(
            input_dim=filter_numbers[-1] + 1,
            head_hidden_dims=head_hidden_dims,
            activation=activation,
        )

    def forward(self, x: torch.Tensor, old_weights: torch.Tensor) -> torch.Tensor:
        """
        Produce one residual-space weight per asset while conditioning on old weights.
        """

        batch_size, time_steps = x.shape
        x = x.reshape((batch_size, 1, time_steps))

        if self.use_convolution:
            for block in self.conv_blocks:
                x = block(x)

        x = x.permute(2, 0, 1)
        if self.use_transformer:
            encoded = None
            for layer in self.encoder_layers:
                encoded = layer(x, old_weights)
                # Subsequent layers should continue to see a sequence input.
                # We therefore broadcast the most recent fused representation
                # back across the lookback dimension. This mirrors the original
                # one-layer design when ``num_encoder_layers=1`` and provides a
                # reasonable extension path for deeper experiments.
                x = encoded.unsqueeze(0).repeat(x.shape[0], 1, 1)[:, :, :-1]
            x = encoded
        else:
            x = torch.cat((x[-1], old_weights.reshape((batch_size, 1))), dim=1)

        # Keep the residual-weight output 1-D even when the filtered asset set
        # contains a single item. This mirrors the non-frictions policy path
        # and avoids scalar outputs when ``batch_size == 1``.
        return self.head(x).squeeze(-1)
