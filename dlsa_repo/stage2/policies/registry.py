"""Policy registry for native Stage 2 policy classes."""

from __future__ import annotations

from typing import Dict, Type

from ..interfaces import BasePolicy
from .cnn_transformer import CNNTransformer
from .cnn_transformer_frictions import CNNTransformerFrictions


POLICY_REGISTRY: Dict[str, Type[BasePolicy]] = {
    "cnn_transformer": CNNTransformer,
    "cnn_transformer_frictions": CNNTransformerFrictions,
}


def get_policy_class(name: str) -> Type[BasePolicy]:
    """Return the policy class registered under ``name``."""

    key = str(name).lower()
    if key not in POLICY_REGISTRY:
        raise KeyError(
            f"Unknown policy '{name}'. Known policies: {sorted(POLICY_REGISTRY)}"
        )
    return POLICY_REGISTRY[key]
