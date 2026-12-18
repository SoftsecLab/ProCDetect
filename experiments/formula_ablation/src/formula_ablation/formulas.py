"""Pure formula definitions for the isolated Formula experiment."""

from __future__ import annotations

import math
from typing import Any

NORMALIZATION_MODE = "none"

UNIQUE_VARIANTS = (
    "baseline",
    "n_only_log",
    "d_only_log",
    "sum_log",
    "max_log",
    "product_log",
    "product_linear",
    "product_sqrt",
)

NEW_VARIANTS = ("sum_log", "max_log", "product_linear", "product_sqrt")

COMBINATION_TABLE_VARIANTS = (
    "baseline",
    "n_only_log",
    "d_only_log",
    "sum_log",
    "max_log",
    "product_log",
)

TRANSFORM_TABLE_VARIANTS = (
    "baseline",
    "product_linear",
    "product_sqrt",
    "product_log",
)


def _is_torch(value: Any) -> bool:
    return type(value).__module__.split(".", 1)[0] == "torch"


def _is_numpy(value: Any) -> bool:
    return type(value).__module__.split(".", 1)[0] == "numpy"


def _validate_nonnegative(delta_n: Any, delta_d: Any) -> None:
    if _is_torch(delta_n):
        import torch

        if bool(torch.any(delta_n < 0).item()) or bool(torch.any(delta_d < 0).item()):
            raise ValueError("delta_n and delta_d must be nonnegative")
        return
    if _is_numpy(delta_n):
        import numpy as np

        if bool(np.any(delta_n < 0)) or bool(np.any(delta_d < 0)):
            raise ValueError("delta_n and delta_d must be nonnegative")
        return
    if delta_n < 0 or delta_d < 0:
        raise ValueError("delta_n and delta_d must be nonnegative")


def _log1p(value: Any) -> Any:
    if _is_torch(value):
        import torch

        return torch.log1p(value)
    if _is_numpy(value):
        import numpy as np

        return np.log1p(value)
    return math.log1p(value)


def _sqrt(value: Any) -> Any:
    if _is_torch(value):
        import torch

        return torch.sqrt(value)
    if _is_numpy(value):
        import numpy as np

        return np.sqrt(value)
    return math.sqrt(value)


def _maximum(left: Any, right: Any) -> Any:
    if _is_torch(left):
        import torch

        return torch.maximum(left, right)
    if _is_numpy(left):
        import numpy as np

        return np.maximum(left, right)
    return max(left, right)


def correction_alpha(delta_n: Any, delta_d: Any, variant: str) -> Any:
    """Return one correction coefficient using raw, unnormalised deltas."""

    if variant not in UNIQUE_VARIANTS:
        raise ValueError(f"unsupported Formula formula variant: {variant}")
    _validate_nonnegative(delta_n, delta_d)
    one = delta_n * 0 + 1
    product = delta_n * delta_d

    if variant == "baseline":
        return one
    if variant == "n_only_log":
        return one + _log1p(delta_n)
    if variant == "d_only_log":
        return one + _log1p(delta_d)
    if variant == "sum_log":
        return one + _log1p(delta_n + delta_d)
    if variant == "max_log":
        return one + _log1p(_maximum(delta_n, delta_d))
    if variant == "product_log":
        return one + _log1p(product)
    if variant == "product_linear":
        return one + product
    if variant == "product_sqrt":
        return _sqrt(one + product)
    raise AssertionError(f"unhandled formula variant: {variant}")
