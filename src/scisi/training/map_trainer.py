"""Training for conditional deterministic and stochastic finite-time maps.

The objective is the diagonal regression plus an off-diagonal self-distillation
loss (Boffi et al., arXiv:2505.18825; Pan et al., arXiv:2606.11156), with an
EMA copy of the student providing the targets:

* ``progressive_self_distillation``: the map over [s, t] matches two composed
  EMA maps over [s, u] and [u, t] (semigroup property).
* ``lagrangian_self_distillation``: the time derivative of the map's drift
  displacement matches the EMA drift at the mapped state.
* ``wong_zakai``: Eulerian start-time derivative of the map along the smooth
  Wong–Zakai random ODE (exact for deterministic maps and shifted-Legendre
  stochastic Itô maps).
* ``wong_zakai_imf``: Improved MeanFlow (iMF) variant of ``wong_zakai`` with a
  stop-gradient on the JVP term.
"""

from contextlib import contextmanager
import copy
import logging

import torch
import torch.autograd.forward_ad as fwAD

from scisi.models.base_map_model import spatial_time
from scisi.training.trainer import Trainer

logger = logging.getLogger(__name__)


@contextmanager
def _eval_mode(model):
    """Temporarily disable training-only layers (e.g. dropout) during JVPs."""
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def progressive_self_distillation_loss(
    model, ema_model, loss_fn, x, s, u, t, path, conditions
):
    """X_{s,t} = X_{u,t} o X_{s,u}, written for average velocities.

    Two EMA half-steps define the target average velocity over [s, t], sharing
    one Brownian path.
    """
    with torch.no_grad():
        g1 = ema_model.average_velocity(x, s, u, brownian_path=path, **conditions)
        mid = x + spatial_time(u - s, x) * g1
        if path is not None:
            mid = mid + path.increment(s, u)
        g2 = ema_model.average_velocity(mid, u, t, brownian_path=path, **conditions)
        fraction = spatial_time((u - s) / (t - s), x)
        target = fraction * g1 + (1 - fraction) * g2
    prediction = model.average_velocity(x, s, t, brownian_path=path, **conditions)
    return loss_fn(prediction, target)


def lagrangian_self_distillation_loss(
    model, ema_model, loss_fn, x, s, u, t, path, conditions
):
    """d/dt D_{s,t}(x) = b_t(X_{s,t}(x)), with D_{s,t} = (t - s) v_{s,t}.

    D is the drift part of the map (the martingale increment is added
    separately), so d/dt D = v_{s,t} + (t - s) d/dt v_{s,t} is matched to the
    EMA diagonal drift b_t = v_{t,t} at the stop-gradient mapped state
    X_{s,t} = x + D + (M_t - M_s) (Pan et al., Alg. 1). The derivative is one
    forward-mode JVP in t, which stays differentiable for the parameter update.

    The derivative is taken with the Brownian features held fixed: path queries
    detach their times, so the tangent only flows through the explicit time
    input. With Karhunen-Loeve features, which do not depend on (s, t), this is
    the exact derivative. Interval-dependent features (``local`` and
    ``shifted_legendre``) depend on ``[s, t]`` and are held fixed in ``t``, so
    for them this is a frozen-feature approximation of the Lagrangian condition
    (use ``wong_zakai`` or ``wong_zakai_imf`` for exact ``shifted_legendre``
    derivatives). As for the diagonal loss, the target diagonal drift receives
    zero path features. ``u`` is unused.

    Dropout is disabled in this pass (as in Boffi et al.'s reference code):
    dropout noise in a differentiated forward makes the time derivative and
    its gradient noisy and, in bf16, unstable.
    """
    with _eval_mode(model), fwAD.dual_level():
        time = fwAD.make_dual(t, torch.ones_like(t))
        velocity = model.average_velocity(
            x, s, time, brownian_path=path, **conditions
        )
        displacement, prediction = fwAD.unpack_dual(
            spatial_time(time - s, x) * velocity
        )
    with torch.no_grad():
        mapped = x + displacement
        if path is not None:
            mapped = mapped + path.increment(s, t)
        target = ema_model.average_velocity(mapped, t, t, **conditions)
    return loss_fn(prediction, target)


def _wong_zakai_loss(
    model, ema_model, loss_fn, x, s, u, t, path, conditions, *, stopgrad_jvp: bool
):
    """Eulerian start-time identity G_{s,t} - (t - s) D_s G_{s,t} = b_s(x).

    Along the smooth Wong–Zakai random ODE dX/dr = b_r(X) + dM_r/dr, the
    condition D_s Phi_{s,t} = 0 cancels the explicit martingale increment and
    reduces to matching G - (t - s) D_s G against the EMA diagonal drift b_s,
    where D_s G = d_s G + d_s I . grad_I G + (b_s + dM_s/ds) . grad_x G is
    computed in one forward-mode JVP. ``u`` is unused.

    When ``stopgrad_jvp=False`` (full-JVP Eulerian), parameter gradients flow
    through both ``velocity`` and ``d_velocity``. When ``stopgrad_jvp=True``
    (Improved MeanFlow / iMF), ``d_velocity`` is detached to avoid second-order
    derivatives through the JVP while still computing primal and tangent in one
    forward pass.

    Dropout is disabled via ``_eval_mode`` for both ``ema_model`` and ``model``
    so the target drift and differentiated JVP are deterministic and free of
    dropout noise.
    """
    with torch.no_grad(), _eval_mode(ema_model):
        b_s = ema_model.average_velocity(x, s, s, **conditions).to(dtype=x.dtype)
        if path is not None:
            if not hasattr(path, "wong_zakai_start_tangents"):
                raise ValueError(
                    "Wong-Zakai loss requires shifted_legendre Brownian features."
                )
            features, d_features_ds, dm_ds = path.wong_zakai_start_tangents(
                s, t, model.num_path_features
            )
            v_s = b_s + dm_ds
        else:
            v_s = b_s
    with _eval_mode(model), fwAD.dual_level():
        s_dual = fwAD.make_dual(s, torch.ones_like(s))
        x_dual = fwAD.make_dual(x, v_s)
        if path is not None:
            out = model.average_velocity(
                x_dual,
                s_dual,
                t,
                path_features=fwAD.make_dual(features, d_features_ds),
                **conditions,
            )
        else:
            out = model.average_velocity(x_dual, s_dual, t, **conditions)
        velocity, d_velocity = fwAD.unpack_dual(out)
    if d_velocity is None:
        d_velocity = torch.zeros_like(velocity)
    if stopgrad_jvp:
        d_velocity = d_velocity.detach()
    prediction = velocity - spatial_time(t - s, x) * d_velocity
    return loss_fn(prediction, b_s)


def wong_zakai_loss(model, ema_model, loss_fn, x, s, u, t, path, conditions):
    """Wong–Zakai Eulerian self-distillation loss."""
    return _wong_zakai_loss(
        model, ema_model, loss_fn, x, s, u, t, path, conditions, stopgrad_jvp=False
    )


def wong_zakai_imf_loss(model, ema_model, loss_fn, x, s, u, t, path, conditions):
    """Improved MeanFlow (iMF) Wong–Zakai loss with stop-gradient on the JVP."""
    return _wong_zakai_loss(
        model, ema_model, loss_fn, x, s, u, t, path, conditions, stopgrad_jvp=True
    )


OFF_DIAGONAL_LOSSES = {
    "progressive_self_distillation": progressive_self_distillation_loss,
    "lagrangian_self_distillation": lagrangian_self_distillation_loss,
    "wong_zakai": wong_zakai_loss,
    "wong_zakai_imf": wong_zakai_imf_loss,
}


class MapTrainer(Trainer):
    """Self-distillation of a map model with an EMA teacher.

    ``off_diagonal`` selects the off-diagonal loss (see OFF_DIAGONAL_LOSSES).

    Besides the base checkpoints, saves ``ema.pth`` (EMA weights of the best
    epoch) and includes the EMA model in ``last.pth``.
    """

    def __init__(
        self,
        *args,
        off_diagonal="progressive_self_distillation",
        off_diagonal_weight=1.0,
        diagonal_epochs=0,
        warmup_epochs=0,
        endpoint_probability=0.25,
        ema_decay=0.99,
        **kwargs,
    ):
        # Validate config before Trainer.__init__ creates checkpoint_dir.
        model = kwargs.get("model", args[1] if len(args) > 1 else None)
        mask = getattr(model, "mask", None)
        if mask is not None and not torch.all(torch.as_tensor(mask) == 1):
            raise ValueError("MapTrainer requires an identically-one mask")
        if off_diagonal not in OFF_DIAGONAL_LOSSES:
            raise ValueError(
                f"Unknown off_diagonal loss {off_diagonal!r}; "
                f"choose from {sorted(OFF_DIAGONAL_LOSSES)}"
            )
        brownian_features = getattr(model, "brownian_features", None)
        horizon_steps = getattr(model, "horizon_steps", 1)
        if (
            horizon_steps > 1
            and brownian_features not in (None, "local", "shifted_legendre")
        ):
            raise ValueError(
                f"Unified Horizon (horizon_steps={horizon_steps}) does not support "
                f"model.brownian_features={brownian_features!r}; "
                "use 'shifted_legendre' or 'local'."
            )
        if (
            off_diagonal in ("wong_zakai", "wong_zakai_imf")
            and brownian_features not in (None, "shifted_legendre")
        ):
            raise ValueError(
                "Wong-Zakai off-diagonal loss requires "
                "model.brownian_features='shifted_legendre' for stochastic Itô maps."
            )
        super().__init__(*args, **kwargs)
        self.off_diagonal_weight = float(off_diagonal_weight)
        self.diagonal_epochs = int(diagonal_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.endpoint_probability = float(endpoint_probability)
        self.ema_decay = float(ema_decay)
        self.ema_model = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.validating = False
        self.off_diagonal_loss = OFF_DIAGONAL_LOSSES[off_diagonal]
        if (
            off_diagonal == "lagrangian_self_distillation"
            and brownian_features not in (None, "karhunen_loeve")
        ):
            logger.warning(
                "Lagrangian self-distillation with %r Brownian features holds "
                "the [s, t]-dependent features fixed in t, an approximation; "
                "use Karhunen-Loeve ('karhunen_loeve') for exact Lagrangian "
                "derivatives, or 'wong_zakai' / 'wong_zakai_imf' for "
                "'shifted_legendre'.",
                brownian_features,
            )

    def _intervals(self, batch_size):
        """Sample s < u < t, with an atom at the full interval [0, 1]."""
        length = 0.01 + 0.99 * torch.rand(batch_size, 1, device=self.device)
        s = torch.rand_like(length) * (1 - length)
        t = s + length
        endpoint = torch.rand_like(length) < self.endpoint_probability
        s = torch.where(endpoint, torch.zeros_like(s), s)
        t = torch.where(endpoint, torch.ones_like(t), t)
        u = s + (t - s) * (0.25 + 0.5 * torch.rand_like(s))
        return s, u, t

    def _current_off_diagonal_weight(self):
        """Zero for the first `diagonal_epochs`, then a linear warmup in epochs."""
        if self.validating:
            return self.off_diagonal_weight
        epoch = self.epoch - self.diagonal_epochs
        if epoch < 0:
            return 0.0
        if self.warmup_epochs == 0:
            return self.off_diagonal_weight
        return self.off_diagonal_weight * min(1.0, (epoch + 1) / self.warmup_epochs)

    def _compute_loss(self, batch):
        conditions = {
            k: batch[k]
            for k in ("field_history", "field_cond", "pars_cond")
            if k in batch
        }

        # Diagonal: the instantaneous velocity matches the interpolant drift.
        x_diag, target_diag = self.model.training_pair(
            batch["base"], batch["target"], batch["t"], batch["noise"]
        )
        diagonal = self.loss_fn(
            self.model.average_velocity(x_diag, batch["t"], batch["t"], **conditions),
            target_diag,
        )

        weight = self._current_off_diagonal_weight()
        if weight == 0:  # diagonal-only phase
            self.components = {"diagonal_loss": diagonal.item(), "off_diagonal_loss": 0.0}
            return diagonal

        # Off-diagonal: self-distillation over random intervals s < u < t.
        s, u, t = self._intervals(batch["base"].shape[0])
        x, _ = self.model.training_pair(
            batch["base"], batch["target"], s, torch.randn_like(batch["base"])
        )
        path = self.model.make_brownian_path(x)
        off_diagonal = self.off_diagonal_loss(
            self.model, self.ema_model, self.loss_fn, x, s, u, t, path, conditions
        )

        self.components = {
            "diagonal_loss": diagonal.item(),
            "off_diagonal_loss": off_diagonal.item(),
        }
        return diagonal + weight * off_diagonal

    def _after_step(self):
        with torch.no_grad():
            for average, current in zip(
                self.ema_model.parameters(), self.model.parameters()
            ):
                average.lerp_(current, 1 - self.ema_decay)
            for average, current in zip(self.ema_model.buffers(), self.model.buffers()):
                average.copy_(current)

    def _check_early_stopping(self, val_loss):
        """Hold early stopping until the off-diagonal weight is fully ramped up.

        Validation always uses the full off-diagonal weight, so before the ramp
        ends the validation loss includes a term training does not yet
        optimize, and it typically grows. Until then the latest model is saved
        and the early-stopping state is reset, so the best-model selection and
        patience start at the first full-weight epoch.
        """
        if self.epoch + 1 < self.diagonal_epochs + self.warmup_epochs:
            self.early_stopping.best_loss = float("inf")
            self.early_stopping.counter = 0
            self.early_stopping.early_stop = False
            self.early_stopping.save_checkpoint = True
            return False
        return super()._check_early_stopping(val_loss)

    def _validate(self):
        self.validating = True
        try:
            return super()._validate()
        finally:
            self.validating = False

    def checkpoint_state(self):
        return {**super().checkpoint_state(), "ema_model": self.ema_model.state_dict()}

    def load_checkpoint_state(self, state):
        super().load_checkpoint_state(state)
        self.ema_model.load_state_dict(state["ema_model"])

    def save_checkpoint(self):
        super().save_checkpoint()
        if self.early_stopping.save_checkpoint:
            torch.save(self.ema_model.state_dict(), self.checkpoint_path / "ema.pth")
