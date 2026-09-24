"""Lightweight, step-numbered progress logging for the pipeline."""

from __future__ import annotations

import time
from contextlib import contextmanager


class Progress:
    """Minimal progress reporter.

    Prints ``[i/n] message`` lines and, for timed blocks, an indented
    ``done in Xs`` line. Silent when ``enabled`` is False.
    """

    def __init__(self, total_steps: int, enabled: bool = True) -> None:
        self.total = total_steps
        self.enabled = enabled
        self.i = 0

    def step(self, message: str) -> None:
        self.i += 1
        if self.enabled:
            print(f"[{self.i}/{self.total}] {message}", flush=True)

    def info(self, message: str) -> None:
        if self.enabled:
            print(f"      {message}", flush=True)

    @contextmanager
    def timed(self, message: str):
        """Context manager that prints a step, runs the block, then the elapsed time."""
        self.step(message)
        t0 = time.time()
        try:
            yield self
        finally:
            if self.enabled:
                print(f"      done in {time.time() - t0:.1f}s", flush=True)
