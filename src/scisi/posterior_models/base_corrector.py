"""Base interface for post-sampling posterior correctors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import torch


class BaseCorrector(ABC):
    """Interface for post-sampling correctors attached to a :class:`BasePosterior`.

    Pass a corrector to a posterior model as ``forecast_correction=...`` (or
    configure it under ``posterior_model.forecast_correction`` in Hydra YAML
    and instantiate with ``hydra.utils.instantiate``). It is invoked by
    :meth:`BasePosterior._post_sample` at the end of every assimilated
    ``sample`` call, before the new state is appended to ``field_history``.

    To introduce a new corrector, subclass :class:`BaseCorrector` and implement
    :meth:`apply`. Override :meth:`reset` to clear per-trajectory state and
    :meth:`check_supported` to reject incompatible posteriors.
    """

    enabled: bool = True
    current_phys_idx: Optional[int] = None

    def reset(self) -> None:
        """Reset per-trajectory state at the start of ``sample_trajectory``."""
        self.current_phys_idx = None

    def check_supported(self, posterior: Any) -> None:
        """Raise if ``posterior`` is incompatible with this corrector."""

    @abstractmethod
    def apply(
        self,
        posterior: Any,
        base: torch.Tensor,
        prev_history: torch.Tensor,
        observations: torch.Tensor,
        num_steps: int,
        stepper: Callable,
        field_cond: Optional[torch.Tensor] = None,
        pars_cond: Optional[torch.Tensor] = None,
        batch_size: int = 128,
    ) -> torch.Tensor:
        """Return the corrected ensemble ``base`` before it enters ``field_history``."""


__all__ = ["BaseCorrector"]
