"""
Stage 2 utility helpers.

Why this module exists
----------------------
The historical DLSA project accumulated a handful of small helper functions in
general-purpose utility modules. For the fully native repo we keep only the
helpers that are genuinely required by the Stage 2 training/evaluation path and
place them next to the Stage 2 code they support.

The design goal here is intentionally conservative:

- preserve behaviour that affects numerical results,
- remove unrelated utilities such as logging integrations or external service
  hooks,
- keep the dependency footprint small so the repo remains portable.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Iterable, List, Optional, Tuple

import torch


def import_string(dotted_path: str) -> Any:
    """
    Import one attribute from a dotted module path.

    This helper mirrors the behaviour of the legacy project. It is used by the
    training loop to instantiate optimizers from config strings such as
    ``"torch.optim.Adam"``.
    """

    try:
        module_path, attr_name = dotted_path.rsplit(".", 1)
    except ValueError as exc:
        raise ImportError(f"'{dotted_path}' is not a valid dotted import path.") from exc

    module = import_module(module_path)
    try:
        return getattr(module, attr_name)
    except AttributeError as exc:
        raise ImportError(
            f"Module '{module_path}' does not define attribute '{attr_name}'."
        ) from exc


def moving_average_pytorch(
    values: torch.Tensor,
    window: int,
    axis: int = 1,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Compute a simple moving average along one tensor axis.

    The implementation is copied behaviour-for-behaviour from the validated
    legacy code because it sits inside the portfolio weight transformation path,
    which can influence both training and evaluation results.
    """

    ret = torch.cumsum(values, dim=axis)
    length = values.shape[axis]

    if axis == 0:
        ret[window:] = ret[window:] - ret[:-window]
        try:
            ret[: window - 1] = ret[: window - 1] / torch.linspace(
                1,
                min(window - 1, length),
                min(window - 1, length),
                device=device,
            )
        except Exception:
            ret[: window - 1] = ret[: window - 1] / torch.linspace(
                1,
                min(window - 1, length),
                min(window - 1, length),
                device=device,
            ).reshape((min(window - 1, length), 1))
        ret[window - 1 :] = ret[window - 1 :] / window
        return ret

    if axis == 1:
        ret[:, window:] = ret[:, window:] - ret[:, :-window]
        ret[:, : window - 1] = ret[:, : window - 1] / torch.linspace(
            1,
            min(window - 1, length),
            min(window - 1, length),
            device=device,
        ).reshape((min(window - 1, length), 1))
        ret[:, window - 1 :] = ret[:, window - 1 :] / window
        return ret

    raise ValueError(f"Unsupported axis '{axis}' for moving average.")


def get_model_attr(model: Any, attr: str) -> bool:
    """
    Retrieve boolean-like model flags in a DataParallel-safe way.

    The old Stage 2 code relied on boolean capability flags such as
    ``is_frictions_model`` and ``is_trainable``. We keep the exact truthiness
    semantics so that migrated models behave the same whether they are wrapped
    in ``torch.nn.DataParallel`` or not.
    """

    if hasattr(model, "module") and hasattr(model.module, attr) and getattr(model.module, attr):
        return True
    if (not hasattr(model, "module")) and hasattr(model, attr) and getattr(model, attr):
        return True
    return False


def choose_device_configuration(
    requested_device: str,
    gpu_device_ids: Optional[Iterable[int]],
) -> Tuple[List[int], str]:
    """
    Choose a Stage 2 execution device in a portable, repo-local way.

    The legacy project tried to auto-discover the "best" GPUs on a shared
    server. That behaviour is not appropriate for a portable repo because it
    introduced an extra dependency on environment-specific GPU inspection.

    The native repo therefore follows a simpler and more predictable rule set:

    - if ``requested_device`` is ``"cpu"``, always run on CPU;
    - if CUDA is unavailable, fall back to CPU;
    - if CUDA is available and explicit ``gpu_device_ids`` are provided, use
      them in the given order;
    - otherwise default to GPU ``0``.
    """

    device_key = str(requested_device).lower().strip()
    if device_key == "cpu":
        return [], "cpu"

    if not torch.cuda.is_available():
        return [], "cpu"

    if gpu_device_ids is None:
        return [0], "cuda:0"

    device_ids = [int(x) for x in gpu_device_ids]
    if len(device_ids) == 0:
        return [], "cpu"
    return device_ids, f"cuda:{device_ids[0]}"
