"""Experiment tracking, optional and never fatal.

A run that dies because its logging backend is not installed, or because a
network call to a metrics service timed out, has lost hours of GPU time to
something that was never the point. Everything here degrades to printing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

__all__ = ["Tracker"]


@dataclass
class Tracker:
    """Weights & Biases when asked for and importable, otherwise a no-op.

    Deliberately not a hard dependency. The trainer has to run on a fresh
    Colab with nothing installed beyond what the model needs, and a missing
    ``wandb`` should cost a warning rather than the run.
    """

    project: Optional[str] = None
    name: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = False
    _run: Any = None

    def start(self) -> "Tracker":
        if not self.project:
            return self
        try:
            import wandb
        except ImportError:
            print("wandb not installed; logging to stdout only "
                  "(pip install wandb)", flush=True)
            return self
        try:
            self._run = wandb.init(project=self.project, name=self.name,
                                   config=self.config, resume="allow")
            self.enabled = True
            print(f"wandb: {self._run.url}", flush=True)
        except Exception as exc:
            # Offline, no API key, a service outage: none of these are
            # reasons to stop training.
            print(f"wandb unavailable ({exc}); logging to stdout only",
                  flush=True)
        return self

    def log(self, values: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled:
            return
        try:
            self._run.log(values, step=step)
        except Exception:
            # One failed log must not become an exception inside the training
            # loop, where it would take the run down a thousand steps later
            # for a reason nobody will reconstruct.
            self.enabled = False
            print("wandb logging failed; continuing without it", flush=True)

    def summary(self, values: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            self._run.summary.update(values)
        except Exception:
            pass

    def finish(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:
                pass
