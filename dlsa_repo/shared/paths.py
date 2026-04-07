"""
Path utilities for the refactored DLSA repository.

This module centralises path handling for three reasons:

1. The new repo lives inside ``DLSA_repo`` and must be portable across
   machines.
2. The refactor uses config files heavily, so relative-path resolution must be
   predictable and easy to explain.
3. We want the code to be educational. Putting the path rules in one place
   makes the rest of the project much easier to read.
"""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """
    Return the root directory of the new refactored repository.

    File layout reminder:

    - ``.../DSLA_main/DLSA_repo``           -> new repo root
    - ``.../DSLA_main/DLSA_repo/dlsa_repo`` -> Python package

    Because this file lives in ``dlsa_repo/shared/paths.py``, the repository
    root is exactly two parents above this file.
    """

    return Path(__file__).resolve().parents[2]


def project_root() -> Path:
    """
    Return the parent directory that contains ``DLSA_repo``.
    """

    return repo_root().parent


def resolve_from_repo(path_value: str | Path) -> Path:
    """
    Resolve a path relative to the new repository root.

    Absolute paths are preserved unchanged. Relative paths are interpreted as
    repo-relative because all new configs are intended to live inside
    ``DLSA_repo``.
    """

    path_obj = Path(path_value)
    if path_obj.is_absolute():
        return path_obj
    return (repo_root() / path_obj).resolve()


def resolve_from_config(path_value: str | Path, config_path: str | Path) -> Path:
    """
    Resolve a path relative to a specific config file.

    This is used by the config loader when handling ``inherits`` chains or
    config-local paths such as ``artifact_path`` and ``output_root``.
    """

    path_obj = Path(path_value)
    if path_obj.is_absolute():
        return path_obj
    return (Path(config_path).resolve().parent / path_obj).resolve()


def make_repo_relative(path_value: str | Path) -> str:
    """
    Convert an absolute path into a repo-relative string when possible.

    Portable artifact metadata should not hard-code a device-specific absolute
    path unless the target truly lives outside the repository. This helper keeps
    Layer A metadata stable when the entire repo folder is copied to another
    machine.
    """

    path_obj = Path(path_value).resolve()
    try:
        relative = path_obj.relative_to(repo_root())
        return relative.as_posix()
    except ValueError:
        return str(path_obj)
