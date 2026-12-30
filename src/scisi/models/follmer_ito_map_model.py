"""Conditional Föllmer maps with shared additive-noise Brownian paths."""

import torch

from scisi.models.base_map_model import BaseMapModel, batch_time
from scisi.sampling.brownian_path import (
    KarhunenLoeveBrownianPath,
    ShiftedLegendreBrownianPath,
    WeightedBrownianPath,
)

BROWNIAN_FEATURES = ("local", "karhunen_loeve", "shifted_legendre")


class FollmerItoMapModel(BaseMapModel):
    """Learn average SDE drift while retaining exact martingale increments.

    The current implementation uses the repository's affine diffusion schedule
    ``gamma(t)=gamma_multiplier*(1-t)``. Local path features approximate the
    drift's Brownian dependence; the explicit martingale increment is exact.

    ``brownian_features`` selects the path representation fed to the network:
    ``"local"`` (increments over equal subdivisions of [s,t]),
    ``"karhunen_loeve"`` (the first ``num_path_features`` global KL
    coefficients of W on [0,1], the same for every interval of a path), or
    ``"shifted_legendre"`` (the first ``num_path_features`` shifted Legendre
    stochastic integrals on [s,t] in the variance clock).

    ``horizon_steps`` enables Unified Horizon when ``> 1``: normalized time
    ``[0, 1]`` is partitioned into ``horizon_steps`` equal lead cells sharing
    a single cumulative variance clock ``Q(t)`` and piecewise Föllmer bridge.
    With ``horizon_steps=1`` (the default), behavior matches the single-lead
    formulation identically.
    """

    def __init__(
        self,
        interpolation,
        map_model,
        num_path_features=4,
        mask_path=None,
        brownian_features="local",
        horizon_steps=1,
    ):
        super().__init__(interpolation, map_model, mask_path)
        if (
            isinstance(num_path_features, bool)
            or not isinstance(num_path_features, int)
            or num_path_features < 1
        ):
            raise ValueError("num_path_features must be a positive integer.")
        if (
            isinstance(horizon_steps, bool)
            or not isinstance(horizon_steps, int)
            or horizon_steps < 1
        ):
            raise ValueError("horizon_steps must be a positive integer.")
        if brownian_features not in BROWNIAN_FEATURES:
            raise ValueError(f"brownian_features must be one of {BROWNIAN_FEATURES}.")
        if horizon_steps > 1 and brownian_features == "karhunen_loeve":
            raise ValueError(
                "Unified Horizon (horizon_steps > 1) does not support "
                "brownian_features='karhunen_loeve'; use 'shifted_legendre' or 'local'."
            )
        self.brownian_features = brownian_features
        self.horizon_steps = horizon_steps
        if not torch.allclose(
            interpolation.transform_noise(torch.ones(1), torch.tensor([0.25])),
            torch.tensor([0.5]),
        ):
            raise ValueError("Föllmer Itô maps require wiener_process=True.")
        self.num_path_features = num_path_features
        self.gamma_multiplier = float(interpolation.gamma_multiplier)
        probe = torch.tensor([0.0, 0.25, 0.75, 1.0])
        if not torch.allclose(
            interpolation.gamma(probe), self.gamma_multiplier * (1 - probe)
        ):
            raise ValueError(
                "WeightedBrownianPath requires gamma(t)=gamma_multiplier*(1-t)."
            )

    def make_brownian_path(self, x, generator=None):
        if self.brownian_features == "karhunen_loeve":
            return KarhunenLoeveBrownianPath.sample_like(
                x,
                self.gamma_multiplier,
                generator=generator,
                num_modes=self.num_path_features,
            )
        if self.brownian_features == "shifted_legendre":
            return ShiftedLegendreBrownianPath.sample_like(
                x,
                self.gamma_multiplier,
                generator=generator,
                num_modes=self.num_path_features,
                num_leads=self.horizon_steps,
            )
        return WeightedBrownianPath.sample_like(
            x,
            self.gamma_multiplier,
            generator=generator,
            num_leads=self.horizon_steps,
        )

    def average_velocity(
        self,
        x,
        s,
        t,
        field_history=None,
        field_cond=None,
        pars_cond=None,
        brownian_path=None,
        path_features=None,
    ):
        s, t = batch_time(s, x), batch_time(t, x)
        if torch.any(t < s):
            raise ValueError("An Itô map requires s <= t.")
        if path_features is not None:
            if brownian_path is not None:
                raise ValueError(
                    "Pass either brownian_path or path_features, not both."
                )
            expected_shape = (
                x.shape[0],
                self.num_path_features * x.shape[1],
                *x.shape[2:],
            )
            if path_features.shape != expected_shape:
                raise ValueError(
                    f"path_features must have shape {expected_shape}, got {tuple(path_features.shape)}."
                )
            features = path_features
        elif brownian_path is None:
            if torch.any(t != s):
                raise ValueError(
                    "Off-diagonal Itô maps require a shared brownian_path."
                )
            features = x.new_zeros(
                x.shape[0], self.num_path_features * x.shape[1], *x.shape[2:]
            )
        else:
            features = brownian_path.features(s, t, self.num_path_features)
        return self.map_model(
            x=x,
            cond=torch.cat([s, t], -1),
            field_history=field_history,
            field_cond=field_cond,
            pars_cond=pars_cond,
            path_features=features,
        )

    def noise_increment(self, x, s, t, brownian_path=None):
        if brownian_path is None:
            if torch.any(t != s):
                raise ValueError(
                    "Off-diagonal Itô maps require a shared brownian_path."
                )
            return torch.zeros_like(x)
        return brownian_path.increment(s, t)

    def training_pair(self, base, target, t, noise):
        """Return an interpolant state and its diagonal drift regression target.

        When ``horizon_steps == 1``, ``target`` has shape ``[B, C, ...]``.
        When ``horizon_steps == L > 1`` (Unified Horizon), ``target`` is a
        multi-lead future window of shape ``[B, C, ..., L]`` (time-last,
        matching ``field_history``). Normalized time ``t`` in ``[0, 1]``
        selects the lead cell ``l`` and local phase ``u = L*t - (l - 1)``,
        scaling ``forward_diff`` by ``L``.
        """
        if self.horizon_steps == 1:
            return (
                self.interpolation(base=base, target=target, t=t, noise=noise),
                self.interpolation.forward_diff(
                    base=base, target=target, t=t, noise=noise
                ),
            )
        horizon = self.horizon_steps
        expected_shape = (*base.shape, horizon)
        if target.shape != expected_shape:
            raise ValueError(
                f"Unified Horizon (horizon_steps={horizon}) expects target with shape "
                f"{expected_shape}, got {tuple(target.shape)}."
            )
        targets = target.movedim(-1, 1)
        t = batch_time(t, base)
        scaled = horizon * t
        cell = torch.floor(scaled).to(torch.long).clamp(0, horizon - 1)
        u = (scaled - cell.to(t.dtype)).clamp(0.0, 1.0)
        states = torch.cat([base.unsqueeze(1), targets], dim=1)
        batch_idx = torch.arange(base.shape[0], device=base.device)
        cell_idx = cell[:, 0]
        y_prev = states[batch_idx, cell_idx]
        y_next = states[batch_idx, cell_idx + 1]
        return (
            self.interpolation(base=y_prev, target=y_next, t=u, noise=noise),
            horizon
            * self.interpolation.forward_diff(
                base=y_prev, target=y_next, t=u, noise=noise
            ),
        )
