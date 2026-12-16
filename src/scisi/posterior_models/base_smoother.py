"""Base interface for pre-sampling (ancestor) smoothers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import torch


class BaseSmoother(ABC):
    """Interface for pre-sampling smoothers attached to a :class:`BasePosterior`.

    Pass a smoother to a posterior model as ``ancestor_smoothing=...`` (or
    configure it under ``posterior_model.ancestor_smoothing`` in Hydra YAML
    and instantiate with ``hydra.utils.instantiate``). It is invoked by
    :meth:`BasePosterior._pre_sample` at the start of every assimilated
    ``sample`` call, before Stage 2 guided generation runs.

    To introduce a new smoother, subclass :class:`BaseSmoother` and implement
    :meth:`apply`. Override :meth:`reset` to clear per-trajectory state and
    :meth:`check_supported` to reject incompatible posteriors.
    """

    enabled: bool = True
    current_phys_idx: Optional[int] = None

    def reset(self) -> None:
        """Reset per-trajectory state at the start of ``sample_trajectory``."""
        self.current_phys_idx = None

    def check_supported(self, posterior: Any) -> None:
        """Raise if ``posterior`` is incompatible with this smoother."""

    @abstractmethod
    def apply(
        self,
        posterior: Any,
        field_history: torch.Tensor,
        observations: torch.Tensor,
        num_steps: int,
        stepper: Callable,
        field_cond: Optional[torch.Tensor] = None,
        pars_cond: Optional[torch.Tensor] = None,
        batch_size: int = 128,
    ) -> torch.Tensor:
        """Return the smoothed ``field_history`` before Stage 2 sampling.

        Implementations should return a new tensor without mutating
        ``field_history`` in place.
        """


__all__ = ["BaseSmoother"]
