"""
Configuration loading, inheritance, and deep-merge utilities.

Design goals:

1. Every config in the new repo is plain YAML so that experiments remain easy to
   audit and version control.
2. ``inherits`` is supported because the experiment matrix is naturally large
   (different factor counts, windows, policies, friction assumptions, etc.).
3. Merge rules are intentionally simple and explicit:
   - dictionaries are merged recursively,
   - lists/scalars replace the inherited value entirely.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .paths import resolve_from_config


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two dictionaries and return a new dictionary.

    Merge rules:

    - If both values are dictionaries, merge them recursively.
    - Otherwise, the override value replaces the base value.

    This behaviour is deliberate. For experiment configs it is usually safer
    for a list such as ``filter_numbers`` or ``num_factors`` to be replaced
    entirely instead of being concatenated implicitly.
    """

    result = deepcopy(base)
    for key, override_value in override.items():
        base_value = result.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            result[key] = deep_merge(base_value, override_value)
        else:
            result[key] = deepcopy(override_value)
    return result


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load one YAML file and ensure the top-level object is a mapping."""

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config at '{path}' must be a YAML mapping.")
    return payload


def load_config(path: str | Path, expected_kind: Optional[str] = None) -> Dict[str, Any]:
    """
    Load a YAML config file with recursive ``inherits`` support.

    Parameters
    ----------
    path:
        Path to the YAML file to load.
    expected_kind:
        Optional top-level ``kind`` field that the loaded config must match.

    Returns
    -------
    dict
        Fully merged configuration dictionary.
    """

    config_path = Path(path).resolve()
    payload = _load_yaml(config_path)

    inherited_paths = payload.pop("inherits", None)
    if inherited_paths is None:
        merged = {}
    else:
        if isinstance(inherited_paths, (str, Path)):
            inherited_paths = [inherited_paths]
        if not isinstance(inherited_paths, list):
            raise ValueError("'inherits' must be a string or a list of strings.")

        merged = {}
        for inherited_path in inherited_paths:
            resolved_parent = resolve_from_config(inherited_path, config_path)
            parent_payload = load_config(resolved_parent)
            merged = deep_merge(merged, parent_payload)

    merged = deep_merge(merged, payload)
    merged["_config_path"] = str(config_path)

    if expected_kind is not None:
        actual_kind = merged.get("kind")
        if actual_kind != expected_kind:
            raise ValueError(
                f"Expected config kind '{expected_kind}', but '{config_path}' "
                f"declares kind '{actual_kind}'."
            )

    return merged


def dump_yaml(path: str | Path, payload: Dict[str, Any]) -> None:
    """
    Write a YAML mapping to disk.
    """

    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
