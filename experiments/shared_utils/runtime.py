"""Shared runtime controls for paper-revision experiment runners."""

from __future__ import annotations

import os
import sys
from typing import Callable

from alive_progress import alive_bar


ProgressMode = str


def resolve_device(cli_device: str | None = None, config_device: str | None = None) -> str:
    """Resolve a device with CLI > environment > config > default precedence."""

    return str(cli_device or os.environ.get("DEVICE") or config_device or "cuda:0")


def resolve_progress_mode(mode: ProgressMode | None = None) -> str:
    """Normalize progress mode and resolve auto from the output stream."""

    value = str(mode or "auto").lower()
    if value not in {"auto", "on", "off"}:
        raise ValueError("progress mode must be one of: auto, on, off")
    if value == "auto":
        return "on" if sys.stderr.isatty() else "off"
    return value


def validate_device(device: str) -> None:
    """Fail early with a clear message when a requested CUDA device is unavailable."""

    if not str(device).lower().startswith("cuda"):
        return
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"Requested device {device!r}, but PyTorch is not available in this environment."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device {device!r}, but CUDA is unavailable in the current Python environment. "
            "Check the GPU driver/container or use --device cpu."
        )
    requested = str(device).split(":", 1)
    if len(requested) == 2 and requested[1].isdigit() and int(requested[1]) >= torch.cuda.device_count():
        raise RuntimeError(
            f"Requested device {device!r}, but only {torch.cuda.device_count()} CUDA device(s) are visible."
        )


class RuntimeProgress:
    """Small progress wrapper with context and success/failure/skip counts."""

    def __init__(
        self,
        total: int,
        title: str,
        unit: str = "item",
        *,
        mode: ProgressMode = "auto",
        enabled: bool | None = None,
    ) -> None:
        if total < 0:
            raise ValueError("progress total cannot be negative")
        self.total = total
        self.title = title
        self.unit = unit
        self.mode = "on" if enabled is True else "off" if enabled is False else resolve_progress_mode(mode)
        self.completed = 0
        self.failures = 0
        self.skipped = 0
        self.cell: str | None = None
        self._closed = False
        self._context = None
        self._bar = None
        if self.mode == "on" and total > 0:
            self._context = alive_bar(
                total,
                title=title,
                unit=unit,
                enrich_print=False,
                receipt=True,
            )
            self._bar = self._context.__enter__()
            self._refresh_text()

    @property
    def enabled(self) -> bool:
        return self.mode == "on"

    def _refresh_text(self) -> None:
        if not self._bar:
            return
        cell = f" | {self.cell}" if self.cell else ""
        succeeded = self.completed - self.failures - self.skipped
        self._bar.text(
            f"{self.title}{cell} | {self.completed}/{self.total} processed"
            f" | succeeded={succeeded} | failed={self.failures} | skipped={self.skipped}"
        )

    def set_cell(self, dataset: str, generator: str) -> None:
        self.cell = f"{dataset}/{generator}"
        self._refresh_text()

    def set_detail(self, detail: str) -> None:
        self.cell = str(detail)
        self._refresh_text()

    def update(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("progress increment cannot be negative")
        if self.completed + count > self.total:
            raise ValueError("progress increment exceeds configured total")
        self.completed += count
        if self._bar and count:
            self._bar(count)
        self._refresh_text()

    def fail(self) -> None:
        if self.completed >= self.total:
            raise ValueError("failure count exceeds configured progress total")
        self.failures += 1
        self.completed += 1
        if self._bar:
            self._bar()
        self._refresh_text()

    def skip(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("skip increment cannot be negative")
        if self.completed + count > self.total:
            raise ValueError("skip count exceeds configured progress total")
        self.skipped += count
        self.completed += count
        if self._bar and count:
            self._bar(count)
        self._refresh_text()

    def close(self, exc_type=None, exc=None, traceback=None) -> None:
        if self._closed:
            return
        self._closed = True
        if self._context is not None:
            self._context.__exit__(exc_type, exc, traceback)

    def __enter__(self) -> "RuntimeProgress":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close(exc_type, exc, traceback)


def callback_for(progress: RuntimeProgress) -> Callable[[str | None], None]:
    """Create a callback suitable for protocol functions."""

    def update(detail: str | None = None) -> None:
        if detail is not None:
            progress.set_detail(detail)
        progress.update()

    return update
