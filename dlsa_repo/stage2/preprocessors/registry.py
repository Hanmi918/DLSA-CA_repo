"""Preprocessor registry for native Stage 2 preprocessors."""

from __future__ import annotations

from typing import Dict

from .cumsum import CumsumPreprocessor


PREPROCESSOR_REGISTRY: Dict[str, CumsumPreprocessor] = {
    "cumsum": CumsumPreprocessor(),
}


def get_preprocessor(name: str) -> CumsumPreprocessor:
    """Return the registered preprocessor wrapper."""

    key = str(name).lower()
    if key not in PREPROCESSOR_REGISTRY:
        raise KeyError(
            f"Unknown preprocessor '{name}'. Known preprocessors: {sorted(PREPROCESSOR_REGISTRY)}"
        )
    return PREPROCESSOR_REGISTRY[key]
