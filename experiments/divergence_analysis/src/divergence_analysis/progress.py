"""Compatibility wrapper for the shared experiment progress display."""

from __future__ import annotations

from alive_progress import alive_bar
from shared_utils import runtime


class DivergenceProgress(runtime.RuntimeProgress):
    """Divergence compatible name for the shared progress implementation."""

    def __init__(self, total: int, title: str, unit: str = "sample", *, enabled: bool | None = True, mode: str | None = None):
        selected_mode = mode if mode is not None else "on" if enabled is True else "off" if enabled is False else "auto"
        original_alive_bar = runtime.alive_bar
        runtime.alive_bar = alive_bar
        try:
            super().__init__(total, title, unit, mode=selected_mode)
        finally:
            runtime.alive_bar = original_alive_bar
