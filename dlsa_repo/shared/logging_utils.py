"""
Logging helpers for the standalone repo CLIs.

Why this module exists
----------------------
The native repo is expected to run long Stage 1 / Stage 2 jobs on its own.
For that workflow, "silent until the end" is a poor user experience: the
operator should be able to tell which stage is active, which config is being
used, and whether the process is still making progress.

The historical numerical cores already emit many ``logging.info(...)`` calls,
but Python only shows those messages once logging is configured explicitly.
This helper centralises that configuration so every CLI exposes the same
timestamped progress stream.
"""

from __future__ import annotations

import logging


def configure_logging(debug: bool = False) -> None:
    """
    Configure repo-wide console logging for interactive experiment runs.

    Parameters
    ----------
    debug:
        When ``True``, enable DEBUG-level output. Otherwise use INFO, which is
        the normal level for long-running experiment progress.

    Notes
    -----
    ``basicConfig(..., force=True)`` is intentional. In notebook sessions or
    repeated CLI invocations the root logger may already have handlers attached.
    For experiment scripts we prefer deterministic, repo-controlled logging
    output over inheriting whatever logging state the parent process happened to
    create.
    """

    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
