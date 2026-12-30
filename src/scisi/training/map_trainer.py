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
import math
from pathlib import Path

import torch
import torch.autograd.forward_ad as fwAD
from torch.utils.checkpoint import checkpoint

from scisi.models.base_map_model import spatial_time
from scisi.training.loss_functions import cross_pair_energy_score
from scisi.training.trainer import Trainer

logger = logging.getLogger(__name__)


def load_init_weights(checkpoint_dir, model, ema_model=None, device="cpu"):
    """Load model (and optional EMA) weights from a checkpoint directory.

    Used to warm-start fine-tuning (e.g. Stage-2 unrolled training from a
    Stage-1 unified-horizon checkpoint) without restoring epoch counters,
    optimizer/scheduler state, or early-stopping baselines.
    """
    directory = Path(checkpoint_dir)
    model_path = directory / "model.pth"
    if not model_path.is_file():
        raise FileNotFoundError(f"Expected model checkpoint at {model_path}")
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
        strict=True,
    )
    if ema_model is not None:
        ema_path = directory / "ema.pth"
        if ema_path.is_file():
            ema_model.load_state_dict(
                torch.load(ema_path, map_location=device, weights_only=True),
                strict=True,
            )
        else:
            ema_model.load_state_dict(model.state_dict(), strict=True)
        ema_model.eval().requires_grad_(False)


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
    Setting ``unroll_steps > 0`` enables Unrolled Training: differentiable
    antithetic ensemble rollouts over ``unroll_steps`` blocks combining
    pushforward diagonal/off-diagonal anchoring (Pathway A) with the cross-pair
    unbiased Energy Score across all unrolled leads (Pathway B).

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
        unroll_steps=0,
        unroll_ensemble_size=4,
        unroll_nfe=1,
        unroll_score_weight=1.0,
        unroll_gt_prob=0.5,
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
        if (
            isinstance(unroll_steps, bool)
            or not isinstance(unroll_steps, int)
            or unroll_steps < 0
        ):
            raise ValueError("unroll_steps must be a non-negative integer.")
        if (
            isinstance(unroll_ensemble_size, bool)
            or not isinstance(unroll_ensemble_size, int)
            or unroll_ensemble_size < 4
            or unroll_ensemble_size % 2 != 0
        ):
            raise ValueError(
                "unroll_ensemble_size must be an even integer >= 4."
            )
        if (
            isinstance(unroll_nfe, bool)
            or not isinstance(unroll_nfe, int)
            or unroll_nfe < 1
        ):
            raise ValueError("unroll_nfe must be a positive integer.")
        score_weight = float(unroll_score_weight)
        if not math.isfinite(score_weight) or score_weight < 0.0:
            raise ValueError("unroll_score_weight must be finite and non-negative.")
        gt_prob = float(unroll_gt_prob)
        if not math.isfinite(gt_prob) or not (0.0 <= gt_prob <= 1.0):
            raise ValueError("unroll_gt_prob must lie in [0, 1].")
        if unroll_steps > 0 and brownian_features != "shifted_legendre":
            raise ValueError(
                "Unrolled training requires a FollmerItoMapModel with "
                "model.brownian_features='shifted_legendre'."
            )
        super().__init__(*args, **kwargs)
        self.off_diagonal_weight = float(off_diagonal_weight)
        self.diagonal_epochs = int(diagonal_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.endpoint_probability = float(endpoint_probability)
        self.ema_decay = float(ema_decay)
        self.unroll_steps = unroll_steps
        self.unroll_ensemble_size = unroll_ensemble_size
        self.unroll_nfe = unroll_nfe
        self.unroll_score_weight = score_weight
        self.unroll_gt_prob = gt_prob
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

    @staticmethod
    def _slice_block_target(targets_all, block_idx, horizon_steps):
        if horizon_steps == 1:
            return targets_all[..., block_idx]
        start = block_idx * horizon_steps
        return targets_all[..., start : start + horizon_steps]

    def _make_antithetic_path(self, x_members, batch_size, ensemble_size, interior_times):
        """Sample P = M // 2 paths, pre-refine at query times, and interleave exact twins."""
        half = ensemble_size // 2
        parent = self.model.make_brownian_path(x_members[: batch_size * half])
        for t_pt in interior_times:
            parent.value(t_pt)
        return parent.interleave_antithetic()

    def _rollout_block(self, x, history, extra_conds, path, times):
        """Advance one unroll block (1-lead multi-NFE or Unified Horizon parallel knots)."""
        horizon_steps = getattr(self.model, "horizon_steps", 1)
        if horizon_steps == 1:
            state = x
            for s_t, e_t in zip(times[:-1], times[1:]):
                state = self.model.map(
                    state,
                    s_t,
                    e_t,
                    field_history=history,
                    brownian_path=path,
                    **extra_conds,
                )
            block_preds = state.unsqueeze(-1)
        else:
            t0 = times[0]
            preds = [
                self.model.map(
                    x,
                    t0,
                    times[ell],
                    field_history=history,
                    brownian_path=path,
                    **extra_conds,
                )
                for ell in range(1, horizon_steps + 1)
            ]
            block_preds = torch.stack(preds, dim=-1)

        next_x = block_preds[..., -1]
        if history is None:
            return next_x, None, block_preds
        hist_len = history.shape[-1]
        if horizon_steps >= hist_len:
            next_history = block_preds[..., -hist_len:]
        else:
            next_history = torch.cat(
                [history[..., horizon_steps:], block_preds], dim=-1
            )
        return next_x, next_history, block_preds

    def _diagonal_and_off_diagonal(
        self, base, target, t_diag, noise_diag, conditions, weight
    ):
        # Diagonal: the instantaneous velocity matches the interpolant drift.
        x_diag, target_diag = self.model.training_pair(
            base, target, t_diag, noise_diag
        )
        diagonal = self.loss_fn(
            self.model.average_velocity(x_diag, t_diag, t_diag, **conditions),
            target_diag,
        )
        if weight == 0:
            return diagonal, None

        # Off-diagonal: self-distillation over random intervals s < u < t.
        s, u, t = self._intervals(base.shape[0])
        x, _ = self.model.training_pair(base, target, s, torch.randn_like(base))
        path = self.model.make_brownian_path(x)
        off_diagonal = self.off_diagonal_loss(
            self.model, self.ema_model, self.loss_fn, x, s, u, t, path, conditions
        )
        return diagonal, off_diagonal

    def _compute_unrolled_loss(self, batch, conditions):
        base = batch["base"]
        target = batch["target"]
        batch_size = base.shape[0]
        horizon_steps = getattr(self.model, "horizon_steps", 1)
        num_blocks = self.unroll_steps
        ensemble_size = self.unroll_ensemble_size
        total_leads = num_blocks * horizon_steps

        if total_leads == 1 and target.shape == base.shape:
            targets_all = target.unsqueeze(-1)
        else:
            expected_shape = (*base.shape, total_leads)
            if target.shape != expected_shape:
                raise ValueError(
                    f"Unrolled training (unroll_steps={num_blocks}, "
                    f"horizon_steps={horizon_steps}) expects target with shape "
                    f"{expected_shape}, got {tuple(target.shape)}."
                )
            targets_all = target

        weight = self._current_off_diagonal_weight()
        if weight == 0:  # diagonal-only phase
            diag_target = self._slice_block_target(targets_all, 0, horizon_steps)
            diagonal, _ = self._diagonal_and_off_diagonal(
                base, diag_target, batch["t"], batch["noise"], conditions, weight=0.0
            )
            self.components = {
                "diagonal_loss": diagonal.item(),
                "off_diagonal_loss": 0.0,
                "score_loss": 0.0,
            }
            return diagonal

        # Differentiable M-member antithetic rollout over R = unroll_steps blocks.
        x = base.repeat_interleave(ensemble_size, dim=0)
        history = (
            conditions["field_history"].repeat_interleave(ensemble_size, dim=0)
            if "field_history" in conditions
            else None
        )
        extra_conds = {
            k: v.repeat_interleave(ensemble_size, dim=0)
            for k, v in conditions.items()
            if k != "field_history"
        }

        all_preds = []
        boundary_states = []
        boundary_histories = []
        n_grid = self.unroll_nfe if horizon_steps == 1 else horizon_steps

        for r in range(num_blocks):
            times = torch.linspace(
                0.0, 1.0, n_grid + 1, device=x.device, dtype=x.dtype
            )
            path = self._make_antithetic_path(
                x, batch_size, ensemble_size, times[1:-1]
            )

            def run_block(cur_x, cur_hist=None, _path=path, _times=times):
                next_x, next_hist, preds = self._rollout_block(
                    cur_x, cur_hist, extra_conds, _path, _times
                )
                return (
                    (next_x, preds)
                    if next_hist is None
                    else (next_x, next_hist, preds)
                )

            block_args = (x,) if history is None else (x, history)
            result = (
                checkpoint(run_block, *block_args, use_reentrant=False)
                if torch.is_grad_enabled()
                else run_block(*block_args)
            )
            if history is None:
                x, block_preds = result
            else:
                x, history, block_preds = result

            all_preds.append(block_preds)
            if r < num_blocks - 1:
                boundary_states.append(
                    x.detach().reshape(batch_size, ensemble_size, *base.shape[1:])
                )
                if history is not None:
                    boundary_histories.append(
                        history.detach().reshape(
                            batch_size,
                            ensemble_size,
                            *conditions["field_history"].shape[1:],
                        )
                    )

        # Pathway A: diagonal + off-diagonal anchor on clean or detached rollout history.
        use_gt = (num_blocks == 1) or (
            torch.rand(()).item() < self.unroll_gt_prob
        )
        if use_gt:
            pa_base = base
            pa_conditions = conditions
            pa_target = self._slice_block_target(targets_all, 0, horizon_steps)
        else:
            r_idx = int(torch.randint(1, num_blocks, ()).item())
            m_idx = int(torch.randint(0, ensemble_size, ()).item())
            if boundary_histories:
                pa_hist = boundary_histories[r_idx - 1][:, m_idx]
                pa_base = pa_hist[..., -1]
                pa_conditions = {**conditions, "field_history": pa_hist}
            else:
                pa_base = boundary_states[r_idx - 1][:, m_idx]
                pa_conditions = conditions
            pa_target = self._slice_block_target(targets_all, r_idx, horizon_steps)

        diagonal, off_diagonal = self._diagonal_and_off_diagonal(
            pa_base, pa_target, batch["t"], batch["noise"], pa_conditions, weight
        )

        # Pathway B: Cross-pair unbiased Energy Score averaged uniformly across all leads.
        preds_all = torch.cat(all_preds, dim=-1).reshape(
            batch_size, ensemble_size, *base.shape[1:], total_leads
        )
        score_loss = (
            sum(
                cross_pair_energy_score(preds_all[..., lead], targets_all[..., lead])
                for lead in range(total_leads)
            )
            / total_leads
        )

        self.components = {
            "diagonal_loss": diagonal.item(),
            "off_diagonal_loss": off_diagonal.item(),
            "score_loss": score_loss.item(),
        }
        return (
            diagonal
            + weight * off_diagonal
            + weight * self.unroll_score_weight * score_loss
        )

    def _compute_loss(self, batch):
        conditions = {
            k: batch[k]
            for k in ("field_history", "field_cond", "pars_cond")
            if k in batch
        }
        if self.unroll_steps > 0:
            return self._compute_unrolled_loss(batch, conditions)

        weight = self._current_off_diagonal_weight()
        diagonal, off_diagonal = self._diagonal_and_off_diagonal(
            batch["base"],
            batch["target"],
            batch["t"],
            batch["noise"],
            conditions,
            weight,
        )
        if weight == 0:  # diagonal-only phase
            self.components = {"diagonal_loss": diagonal.item(), "off_diagonal_loss": 0.0}
            return diagonal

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
