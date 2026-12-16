import logging
import pdb
from abc import abstractmethod
from functools import partial
from re import L
from typing import Callable, Optional

import torch
import torch.nn as nn
import tqdm

from scisi.posterior_models.base_corrector import BaseCorrector
from scisi.posterior_models.base_smoother import BaseSmoother
from scisi.sampling.sde_solvers import euler_maruyama_step, heun_step

logger = logging.getLogger(__name__)

MIN_TIME = 1e-4
MAX_BATCH_SIZE = 128


class BasePosterior(nn.Module):
    """Base posterior."""

    #: Whether an enabled ``forecast_correction`` is accepted. Subclasses whose
    #: ``sample`` permutes members (SMC resampling) set False.
    supports_forecast_correction: bool = True
    #: Optional post-sampling corrector applied inside :meth:`_post_sample`
    #: (a :class:`BaseCorrector` or ``None``). ``None`` (default) or a disabled
    #: corrector is a bit-for-bit no-op.
    forecast_correction: Optional[BaseCorrector] = None
    #: Whether an enabled ``ancestor_smoothing`` is accepted. Subclasses whose
    #: ``sample`` permutes members (SMC resampling) set False.
    supports_ancestor_smoothing: bool = True
    #: Optional pre-sampling smoother applied inside :meth:`_pre_sample`
    #: (a :class:`BaseSmoother` or ``None``). ``None`` (default) or a disabled
    #: smoother is a bit-for-bit no-op.
    ancestor_smoothing: Optional[BaseSmoother] = None

    def __init__(
        self,
        model: nn.Module,
        likelihood_model: nn.Module,
        diffusion_term: Optional[Callable] = None,
        gaussian_base: bool = False,
        drift_time_shift: float = 0.0,
        forecast_correction: Optional[BaseCorrector] = None,
        ancestor_smoothing: Optional[BaseSmoother] = None,
    ) -> None:
        """
        Initialize base posterior.

        Args:
            model: Model.
            likelihood_model: Likelihood model.
            diffusion_term: Diffusion term.
            gaussian_base: Whether to sample the base from a Gaussian distribution.
            drift_time_shift: Fraction of ``dt`` by which the per-step drift/guidance
                is evaluated ahead of the left node. ``0.0`` (default) is the
                left-endpoint Euler scheme (unchanged); ``1.0`` evaluates at the
                right endpoint ``tau=(i+1)dt`` (the bespoke analytical FM/DM
                convention); ``0.5`` is the interval midpoint. The step size ``dt``
                and the node grid are unchanged -- only the drift-evaluation
                pseudo-time is offset (the likelihood clamps ``tau`` away from the
                endpoints, so the terminal ``tau=1`` evaluation is guarded).
            forecast_correction: Optional :class:`BaseCorrector` (e.g.
                :class:`ForecastCorrection`) applied in :meth:`_post_sample` after
                each assimilated step. Defaults to ``None`` (no correction).
            ancestor_smoothing: Optional :class:`BaseSmoother` (e.g.
                :class:`AncestorSmoothing`) applied in :meth:`_pre_sample` before
                each assimilated step. Defaults to ``None`` (no smoothing).
                Mutually exclusive with an enabled ``forecast_correction``.
        """
        super(BasePosterior, self).__init__()

        self.model = model
        self.likelihood_model = likelihood_model
        self.drift_time_shift = float(drift_time_shift)

        if diffusion_term is None:
            self.default_diffusion_term = True
            try:
                self.diffusion_term = self.model.interpolation.gamma
            except:
                self.diffusion_term = self.model.diffusion_term
        else:
            self.diffusion_term = diffusion_term
            self.default_diffusion_term = False

        self.gaussian_base = gaussian_base
        self.forecast_correction = forecast_correction
        self.ancestor_smoothing = ancestor_smoothing
        self._correction_calls = 0
        self._smoother_calls = 0
        self._active_forecast_correction()
        self._active_ancestor_smoothing()

    @property
    def device(self) -> str:
        """Get the device of the model."""
        return next(self.parameters()).device  # type: ignore[no-any-return]

    def _pre_step(
        self,
        base: torch.Tensor,
        observations: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Actions to be taken before the step."""
        return base

    def _post_step(
        self,
        base: torch.Tensor,
        observations: torch.Tensor,
        t: torch.Tensor,
        field_history: torch.Tensor,
        dt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions to be taken after the step."""
        return base, field_history

    def _pre_sample(
        self,
        base: torch.Tensor,
        observations: torch.Tensor,
        field_history: torch.Tensor,
        num_steps: int = 1,
        stepper: Callable = euler_maruyama_step,
        field_cond: torch.Tensor | None = None,
        pars_cond: torch.Tensor | None = None,
        batch_size: int = MAX_BATCH_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions to be taken before sampling (Stage 1 ancestor smoothing).

        Applies ``self.ancestor_smoothing`` when set and enabled (bit-for-bit
        no-op when ``None`` or disabled). For non-Gaussian-base posteriors (SI),
        syncs ``base`` to the shifted latest slot ``field_history[..., -1]`` so
        Stage 2 starts from the smoothed ancestor.
        """
        smoother = self._active_ancestor_smoothing()
        if smoother is not None:
            field_history = smoother.apply(
                self,
                field_history=field_history,
                observations=observations,
                num_steps=num_steps,
                stepper=stepper,
                field_cond=field_cond,
                pars_cond=pars_cond,
                batch_size=batch_size,
            )
            if not self.gaussian_base:
                base = field_history[..., -1].clone()
            self._smoother_calls += 1
        return base, field_history

    def _post_sample(
        self,
        base: torch.Tensor,
        observations: torch.Tensor,
        field_history: torch.Tensor,
        num_steps: int = 1,
        stepper: Callable = euler_maruyama_step,
        field_cond: torch.Tensor | None = None,
        pars_cond: torch.Tensor | None = None,
        batch_size: int = MAX_BATCH_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions to be taken after sampling, before updating ``field_history``.

        Applies ``self.forecast_correction`` when set and enabled (identity when
        ``None`` or disabled). Subclasses overriding ``_post_sample`` should
        call ``super()._post_sample(...)`` if they support correctors, and
        subclasses overriding ``sample`` must call ``self._post_sample(...)``
        before appending the new state to ``field_history``.
        """
        correction = self._active_forecast_correction()
        if correction is not None:
            base = correction.apply(
                self,
                base=base,
                prev_history=field_history,
                observations=observations,
                num_steps=num_steps,
                stepper=stepper,
                field_cond=field_cond,
                pars_cond=pars_cond,
                batch_size=batch_size,
            )
            self._correction_calls += 1
        return base, field_history

    @abstractmethod
    def _one_step(
        self,
        base: torch.Tensor,
        t: torch.Tensor,
        field_history: torch.Tensor,
        field_cond: torch.Tensor,
        pars_cond: torch.Tensor,
        observations: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        """One step of the posterior."""
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        pass

    def _active_forecast_correction(self) -> Optional[BaseCorrector]:
        """The enabled ``BaseCorrector`` on ``self`` (support checked), or ``None``."""
        value = self.forecast_correction
        if value is None:
            return None
        if not isinstance(value, BaseCorrector):
            raise TypeError(
                "forecast_correction must be a BaseCorrector or None, got "
                f"{type(value).__name__}"
            )
        if not value.enabled:
            return None
        value.check_supported(self)
        if (
            self.ancestor_smoothing is not None
            and isinstance(self.ancestor_smoothing, BaseSmoother)
            and self.ancestor_smoothing.enabled
        ):
            raise ValueError(
                "forecast_correction and ancestor_smoothing must not both be "
                "enabled; they restore the same predictive likelihood factor "
                "and would double-count the observation."
            )
        return value

    def _active_ancestor_smoothing(self) -> Optional[BaseSmoother]:
        """The enabled ``BaseSmoother`` on ``self`` (support checked), or ``None``."""
        value = self.ancestor_smoothing
        if value is None:
            return None
        if not isinstance(value, BaseSmoother):
            raise TypeError(
                "ancestor_smoothing must be a BaseSmoother or None, got "
                f"{type(value).__name__}"
            )
        if not value.enabled:
            return None
        value.check_supported(self)
        if (
            self.forecast_correction is not None
            and isinstance(self.forecast_correction, BaseCorrector)
            and self.forecast_correction.enabled
        ):
            raise ValueError(
                "forecast_correction and ancestor_smoothing must not both be "
                "enabled; they restore the same predictive likelihood factor "
                "and would double-count the observation."
            )
        return value

    def sample(
        self,
        base: torch.Tensor,
        batch_size: int,
        num_steps: int,
        field_history: torch.Tensor,
        observations: torch.Tensor,
        field_cond: torch.Tensor | None = None,
        pars_cond: torch.Tensor | None = None,
        stepper: Callable = euler_maruyama_step,
        return_field_history: bool = False,
    ) -> torch.Tensor:
        """Sample from the posterior."""

        ensemble_size = field_history.shape[0]
        device = self.device
        observations = observations.to(device)

        # Prepare the batch
        if (batch_size > 1) and (field_history.shape[0] == 1):
            base, field_history, field_cond, pars_cond = self.model._prepare_batch(
                batch_size=batch_size,
                base=base,
                field_history=field_history,
                field_cond=field_cond,
                pars_cond=pars_cond,
            )
            ensemble_size = field_history.shape[0]

        # Prepare the time
        t_vec = torch.linspace(0, 1, num_steps+1, device=device).unsqueeze(0)
        dt = t_vec[0,  1] - t_vec[0,  0]

        # Sample init state from Gaussian distribution
        if self.gaussian_base:
            # FM samplers initialise from N(0, I), which is exact for the
            # marginal construction (Phi_0^obs is constant), so no reweighting.
            # Drawn BEFORE the device move below so the draw comes from the same
            # generator (CPU vs CUDA) as before, keeping seeded runs unchanged.
            base = torch.randn_like(field_history[..., 0]) if base is None else base
        else:
            # SI sampler: the source is the point mass delta_{x0}, so the loop
            # must initialise at x = x0 = field_history[..., -1].
            assert base is not None, (
                "SI posterior requires a point-mass init base = x0; got None."
            )
            # The SI source is the point mass delta_{x0}, so the loop must start
            # at x0 = field_history[..., -1]. We only enforce this when the state
            # is FINITE: a numerically diverging sampler (e.g. an unstable baseline)
            # produces non-finite states, and `allclose(nan, nan)` is False -- the
            # hard assert would then crash the WHOLE run (all methods/cells) on one
            # diverging cell. Skipping it for non-finite states lets the divergence
            # surface as NaN metrics for that cell instead, without blocking others.
            base_dev = base.to(field_history.device)
            if torch.isfinite(base_dev).all():
                assert torch.allclose(
                    base_dev, field_history[..., -1], atol=1e-5
                ), "SI posterior init must equal x0 (field_history[..., -1])."

        # Device residency. The state and the per-window conditioning are moved
        # to the model device ONCE here (and back once at the end), instead of
        # the previous per-step / per-batch ``.to(device)`` + ``.cpu()`` round
        # trips, which re-uploaded the (large) field history on EVERY pseudo-time
        # step and forced a stream sync per step on the download. Batches are
        # taken as contiguous slices (views), so the inner loop does no host
        # transfers at all. Same tensors, same compute -- identical outputs.
        out_device = base.device
        fh_out_device = field_history.device
        base = base.to(device)
        field_history = field_history.to(device)
        field_cond = field_cond.to(device) if field_cond is not None else None
        pars_cond = pars_cond.to(device) if pars_cond is not None else None

        # Pre-sampling hook (runs ``self.ancestor_smoothing`` if enabled),
        # before Stage 2 so the prior conditioning ``field_history`` and, for
        # non-Gaussian-base (SI) posteriors, ``base`` reflect the smoothed
        # ancestor. Bit-for-bit no-op when ``None`` or disabled.
        base, field_history = self._pre_sample(
            base=base,
            observations=observations,
            field_history=field_history,
            num_steps=num_steps,
            stepper=stepper,
            field_cond=field_cond,
            pars_cond=pars_cond,
            batch_size=batch_size,
        )

        fixed_input = lambda sl: {
            "field_history": field_history[sl] if field_history is not None else None,
            "field_cond": field_cond[sl] if field_cond is not None else None,
            "pars_cond": pars_cond[sl] if pars_cond is not None else None,
        }

        # Sample first step
        start_time = 0
        if hasattr(self.model, "_compute_first_step"):
            with torch.no_grad():
                for batch_idx in range(0, ensemble_size, batch_size):
                    sl = slice(batch_idx, min(batch_idx + batch_size, ensemble_size))

                    base[sl] = self.model._compute_first_step(
                        base=base[sl],
                        t=t_vec[:, 0],
                        stepper=stepper,
                        dt=dt,
                        **fixed_input(sl),
                    )

                start_time = 1

        # Sample remaining steps.
        #
        # ``t_vec`` has ``num_steps + 1`` nodes (indices 0..num_steps) and hence
        # ``num_steps`` intervals; the loop must cover every interval up to the
        # terminal node, so it runs ``i = start_time .. num_steps - 1`` (i.e.
        # ``range(start_time, num_steps)``). The previous bound
        # ``range(..., num_steps - 1)`` dropped the final integration step.
        #
        # The loop runs under ``no_grad``: every step detaches its result and the
        # likelihoods re-enable grad locally on their own leaves, so no graph from
        # the prior drift is ever consumed here -- but without this guard a caller
        # that forgets ``torch.no_grad()`` pays for building (and freeing) a full
        # UNet graph per prior forward on every step.
        with torch.no_grad():
            for i in range(start_time, num_steps):
                t = t_vec[:, i : i + 1]
                dt = t_vec[0, i + 1] - t_vec[0, i]
                # Drift/guidance evaluation pseudo-time: left node (shift=0,
                # default, bitwise-unchanged), right endpoint (shift=1) or midpoint
                # (shift=0.5). ``dt`` and the node grid are untouched.
                t_eval = t + self.drift_time_shift * dt

                base = self._pre_step(base=base, observations=observations, t=t)

                for batch_idx in range(0, ensemble_size, batch_size):
                    sl = slice(batch_idx, min(batch_idx + batch_size, ensemble_size))

                    # Sample one step
                    base[sl] = self._one_step(
                        base=base[sl],
                        observations=observations,
                        t=t_eval,
                        dt=dt,
                        **fixed_input(sl),
                    )

                base, field_history = self._post_step(
                    base=base,
                    observations=observations,
                    t=t,
                    field_history=field_history,
                    dt=dt
                )

            # Post-sampling hook (runs ``self.forecast_correction`` if enabled),
            # before the new state is appended so ``field_history[..., -1]`` is
            # still each member's previous state x^k_i.
            base, field_history = self._post_sample(
                base=base,
                observations=observations,
                field_history=field_history,
                num_steps=num_steps,
                stepper=stepper,
                field_cond=field_cond,
                pars_cond=pars_cond,
                batch_size=batch_size,
            )

        # Restore the caller-visible devices (no-ops when nothing was moved).
        base = base.to(out_device)
        field_history = field_history.to(fh_out_device)

        # Add the new base to the field history
        if return_field_history:
            field_history = torch.cat(
                [field_history[:, :, :, :, 1:], base.unsqueeze(-1)], dim=-1
            )
            return base, field_history

        return base

    def sample_trajectory(
        self,
        base: torch.Tensor,
        field_history: torch.Tensor,
        observations: torch.Tensor,
        ensemble_size: int = 1,
        batch_size: int = MAX_BATCH_SIZE,
        num_steps: int = 100,
        num_physical_steps: int = 10,
        field_cond: torch.Tensor | None = None,
        pars_cond: torch.Tensor | None = None,
        stepper: Callable = euler_maruyama_step,
        step_callback: Callable[[int, torch.Tensor], bool] | None = None,
        assimilate_every: int = 1,
        assimilate_from: int | None = None,
        forecast_correction=None,
        ancestor_smoothing: Optional[BaseSmoother] = None,
    ) -> torch.Tensor:
        """Sample a trajectory from the diffusion model with posterior drift.

        ``step_callback`` (optional) is invoked after each assimilated physical
        step with ``(absolute_physical_index, ensemble_state)``; returning
        ``True`` aborts the rollout early (e.g. an ensemble-divergence guard).
        The remaining physical steps are then padded with NaN so the returned
        trajectory keeps its full ``num_physical_steps`` length and the diverged
        cell surfaces as NaN metrics instead of burning further compute. ``None``
        (default) leaves the rollout unchanged.

        SPARSE ASSIMILATION (``assimilate_every`` / ``assimilate_from``). By
        default (``assimilate_every=1``, ``assimilate_from=None``) EVERY generated
        physical step is a posterior step -- the historical behaviour, bit-for-bit.
        With ``assimilate_every=k`` only the physical steps
        ``assimilate_from, assimilate_from + k, assimilate_from + 2k, ...`` are
        assimilated; every step in between is advanced by the PRIOR sampler
        ``self.model.sample`` -- plain unconditional generation, no observation, no
        likelihood -- over the SAME ``num_steps`` pseudo-time grid with the SAME
        stepper and the same source convention (``self.gaussian_base``). The
        trajectory still records EVERY physical step, so the free-running steps are
        scored against the truth like any other. ``assimilate_from`` is an ABSOLUTE
        physical index (it counts the seeded history prefix), so with a 5-step
        history ``assimilate_from=10, assimilate_every=10`` assimilates at physical
        steps 10, 20, 30, ... and free-runs 5..9, 11..19, ...  ``None`` starts at
        the first generated step (``len_field_history``).

        FORECAST CORRECTION (``forecast_correction``). The corrector lives on
        the posterior (passed to ``__init__`` as ``forecast_correction`` and run
        in ``_post_sample``); this argument optionally overrides it for the
        duration of this call only (the previous value is restored after).
        ``None`` (default) keeps ``self.forecast_correction``; a disabled
        corrector is bit-for-bit unchanged. When enabled, every ASSIMILATED step
        is corrected inside ``_post_sample`` and the corrected state enters both
        ``base`` and ``field_history``; free-running steps call the prior
        directly and are untouched. Diagnostics are reset at the start and
        tagged with the physical index; the corrector is kept as
        ``self.last_forecast_correction``.

        ANCESTOR SMOOTHING (``ancestor_smoothing``). The smoother lives on the
        posterior (passed to ``__init__`` as ``ancestor_smoothing`` and run in
        ``_pre_sample``); this argument optionally overrides it for the duration
        of this call only (the previous value is restored after). ``None``
        (default) keeps ``self.ancestor_smoothing``; a disabled smoother is
        bit-for-bit unchanged. When enabled, every ASSIMILATED step smooths
        ``field_history`` (and syncs ``base`` for SI) inside ``_pre_sample``
        before Stage 2 sampling; free-running steps call the prior directly and
        are untouched. Diagnostics are reset at the start and tagged with the
        physical index; the smoother is kept as ``self.last_ancestor_smoothing``.
        """
        swap_correction = forecast_correction is not None
        if swap_correction:
            previous_correction, self.forecast_correction = (
                self.forecast_correction,
                forecast_correction,
            )
        swap_smoother = ancestor_smoothing is not None
        if swap_smoother:
            previous_smoother, self.ancestor_smoothing = (
                self.ancestor_smoothing,
                ancestor_smoothing,
            )
        try:
            assimilate_every = int(assimilate_every)
            if assimilate_every < 1:
                raise ValueError(
                    f"assimilate_every must be >= 1, got {assimilate_every}"
                )

            len_field_history = field_history.shape[-1]

            correction = self._active_forecast_correction()
            if correction is not None:
                correction.reset()
                self.last_forecast_correction = correction

            smoother = self._active_ancestor_smoothing()
            if smoother is not None:
                smoother.reset()
                self.last_ancestor_smoothing = smoother

            if (ensemble_size > 1) and (field_history.shape[0] == 1):
                base, field_history, field_cond, pars_cond = self.model._prepare_batch(
                    batch_size=ensemble_size,
                    base=base,
                    field_history=field_history,
                    field_cond=field_cond,
                    pars_cond=pars_cond,
                )

            trajectory = [
                field_history[..., i].cpu().clone()
                for i in range(field_history.shape[-1])
            ]

            fixed_input = {
                "num_steps": num_steps,
                "batch_size": batch_size,
                "return_field_history": True,
                "stepper": stepper,
            }

            cond_input = lambda t_idx: {
                "field_cond": (
                    field_cond[:, :, :, :, t_idx] if field_cond is not None else None
                ),
                "pars_cond": (
                    pars_cond[:, t_idx : t_idx + 1] if pars_cond is not None else None
                ),
                "observations": observations[:, :, t_idx],
            }
            # Prior-only (free-running) steps reuse the posterior's own SDE/ODE
            # settings: same pseudo-time grid (num_steps), same stepper, same source
            # convention, and the same diffusion schedule when one was supplied
            # explicitly. ``self.default_diffusion_term`` means the schedule already IS
            # the model's own, so the prior sampler resolves it itself.
            free_run_extra: dict = (
                {} if getattr(self, "default_diffusion_term", True)
                else {"diffusion_term": self.diffusion_term}
            )

            assim_start = (
                len_field_history if assimilate_from is None else int(assimilate_from)
            )

            def _is_assim_step(phys_idx: int) -> bool:
                if phys_idx < assim_start:
                    return False
                return (phys_idx - assim_start) % assimilate_every == 0

            pbar = tqdm.tqdm(range(0, num_physical_steps - len_field_history))

            for t_idx in pbar:
                phys_idx = len_field_history + t_idx
                if _is_assim_step(phys_idx):
                    if correction is not None:
                        correction.current_phys_idx = phys_idx
                        calls_before = self._correction_calls
                    if smoother is not None:
                        smoother.current_phys_idx = phys_idx
                        smoother_calls_before = self._smoother_calls
                    base, field_history = self.sample(
                        base=None if self.gaussian_base else base,
                        field_history=field_history,
                        **cond_input(t_idx),
                        **fixed_input,  # type: ignore[arg-type]
                    )
                    if correction is not None and self._correction_calls == calls_before:
                        raise NotImplementedError(
                            f"{type(self).__name__}.sample does not call "
                            "BasePosterior._post_sample; the corrector would "
                            "be silently skipped."
                        )
                    if (
                        smoother is not None
                        and self._smoother_calls == smoother_calls_before
                    ):
                        raise NotImplementedError(
                            f"{type(self).__name__}.sample does not call "
                            "BasePosterior._pre_sample; the smoother would "
                            "be silently skipped."
                        )
                else:
                    # Free-running forecast: the trained PRIOR only. The observation at
                    # this physical step is deliberately not read.
                    cond = cond_input(t_idx)
                    with torch.no_grad():
                        base, field_history = self.model.sample(
                            base=None if self.gaussian_base else base,
                            field_history=field_history,
                            field_cond=cond["field_cond"],
                            pars_cond=cond["pars_cond"],
                            num_steps=num_steps,
                            batch_size=batch_size,
                            return_field_history=True,
                            stepper=stepper,
                            **free_run_extra,
                        )
                trajectory.append(base.cpu().clone())

                if step_callback is not None and step_callback(
                    len_field_history + t_idx, base
                ):
                    # Divergence guard tripped: stop this cell and pad the remaining
                    # physical steps with NaN so the trajectory keeps its full length
                    # (metrics mark the cell diverged) without integrating further.
                    remaining = (num_physical_steps - len_field_history) - (t_idx + 1)
                    nan_frame = torch.full_like(base.cpu(), float("nan"))
                    trajectory.extend(nan_frame.clone() for _ in range(remaining))
                    break

            return torch.stack(trajectory, dim=-1)
        finally:
            if swap_correction:
                self.forecast_correction = previous_correction
            if swap_smoother:
                self.ancestor_smoothing = previous_smoother
