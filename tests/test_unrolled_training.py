"""Mathematically rigorous tests for Multi-Lead Unrolled Training."""

import math
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from scisi.architectures.map_conditioning import MapConditionedNetwork
from scisi.architectures.u_net import UNet
from scisi.data.datasets import StochasticNavierStokesDataset
from scisi.models.flow_map_model import FlowMapModel
from scisi.models.follmer_ito_map_model import FollmerItoMapModel
from scisi.models.interpolations import (
    LinearDeterministicInterpolation,
    QuadraticStochasticInterpolation,
)
from scisi.preprocessing.preprocessor import Preprocesser
from scisi.sampling.brownian_path import ShiftedLegendreBrownianPath
from scisi.training.loss_functions import cross_pair_energy_score
from scisi.training.map_trainer import MapTrainer
from scisi.training.trainer import EarlyStopping


def _small_unet(len_field_history: int = 2, dropout_rate: float = 0.0) -> UNet:
    return UNet(
        in_channels=1,
        out_channels=1,
        hidden_channels=[4, 8],
        cond_dim=1,
        cond_embedding_dim=8,
        len_field_history=len_field_history,
        multiplier=1,
        num_blocks=1,
        dropout_rate=dropout_rate,
        padding="torch.nn.CircularPad2d",
        attention_in_layers=[False, False],
        attention={"target": "torch.nn.Identity"},
    )


def _make_ito_model(
    *,
    horizon_steps: int = 1,
    len_field_history: int = 2,
    gamma: float = 0.4,
    brownian_features: str = "shifted_legendre",
    num_path_features: int = 4,
    dropout_rate: float = 0.0,
    network: nn.Module | None = None,
) -> FollmerItoMapModel:
    if network is None:
        network = MapConditionedNetwork(
            _small_unet(
                len_field_history=len_field_history, dropout_rate=dropout_rate
            ),
            path_channels=num_path_features,
        )
    return FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=gamma, wiener_process=True),
        network,
        num_path_features=num_path_features,
        brownian_features=brownian_features,
        horizon_steps=horizon_steps,
    )


class HistoryAwareAffineNetwork(nn.Module):
    """Simple differentiable map depending on x, time gap, history, and path modes."""

    def __init__(self, num_modes: int = 4):
        super().__init__()
        self.w_x = nn.Parameter(torch.tensor(0.25))
        self.w_h = nn.Parameter(torch.tensor(0.15))
        self.w_t = nn.Parameter(torch.tensor(0.1))
        self.w_p = nn.Parameter(torch.linspace(0.05, 0.2, num_modes))
        self.num_modes = num_modes

    def forward(
        self,
        x,
        cond,
        field_history=None,
        field_cond=None,
        pars_cond=None,
        path_features=None,
    ):
        gap = (cond[:, 1:] - cond[:, :1]).reshape(-1, *([1] * (x.ndim - 1)))
        out = (self.w_x + self.w_t * gap) * x
        if field_history is not None:
            out = out + self.w_h * field_history.mean(dim=-1)
        if path_features is not None:
            modes = path_features.reshape(x.shape[0], self.num_modes, *x.shape[1:])
            out = out + torch.einsum("m,bm...->b...", self.w_p, modes)
        return out


# ---------------------------------------------- 1. unroll_steps=0 exact parity
@pytest.mark.parametrize("horizon_steps", [1, 4])
def test_dataset_unroll_steps_zero_parity_and_window_shapes(tmp_path, horizon_steps):
    raw = np.arange(2 * 20 * 4 * 4, dtype=np.float32).reshape(2, 20, 4, 4)
    np.savez(tmp_path / "data.npz", state=raw)
    prep = Preprocesser(
        base={"mean": [10.0], "std": [2.0]},
        target={"mean": [10.0], "std": [2.0]},
    )

    ds_default = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=3,
        preprocesser=prep,
        horizon_steps=horizon_steps,
    )
    ds_zero = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=3,
        preprocesser=prep,
        horizon_steps=horizon_steps,
        unroll_steps=0,
    )
    assert len(ds_default) == len(ds_zero)
    s_default, s_zero = ds_default[0], ds_zero[0]
    for key in ("field_history", "base", "target"):
        torch.testing.assert_close(s_default[key], s_zero[key], rtol=0, atol=0)

    # With unroll_steps=3, total_future = horizon_steps * 3.
    unroll_steps = 3
    ds_unroll = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=3,
        preprocesser=prep,
        horizon_steps=horizon_steps,
        unroll_steps=unroll_steps,
    )
    total_future = horizon_steps * unroll_steps
    assert ds_unroll.total_future == total_future
    assert len(ds_unroll) == 2 * (20 - 3 - total_future)
    sample = ds_unroll[0]
    assert sample["field_history"].shape == (1, 4, 4, 3)
    assert sample["base"].shape == (1, 4, 4)
    assert sample["target"].shape == (1, 4, 4, total_future)

    expected_base = torch.from_numpy((raw[0, 2] - 10.0) / 2.0).unsqueeze(0)
    expected_target = torch.stack(
        [
            torch.from_numpy((raw[0, k] - 10.0) / 2.0).unsqueeze(0)
            for k in range(3, 3 + total_future)
        ],
        dim=-1,
    )
    torch.testing.assert_close(sample["base"], expected_base)
    torch.testing.assert_close(sample["target"], expected_target)

    # Validation rejects negative, bool, or non-int unroll_steps.
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="unroll_steps"):
            StochasticNavierStokesDataset(
                paths=[str(tmp_path)],
                files=["data.npz"],
                len_field_history=3,
                unroll_steps=bad,
            )


@pytest.mark.parametrize("horizon_steps", [1, 4])
def test_map_trainer_unroll_steps_zero_exact_parity(tmp_path, horizon_steps):
    torch.manual_seed(17)
    base = torch.randn(2, 1, 8, 8)
    history = torch.randn(2, 1, 8, 8, 2)
    history[..., -1] = base
    target = (
        torch.randn(2, 1, 8, 8)
        if horizon_steps == 1
        else torch.randn(2, 1, 8, 8, horizon_steps)
    )
    batch = {"base": base, "target": target, "field_history": history}

    def run_once(explicit_zero: bool, subdir: str):
        torch.manual_seed(99)
        model = _make_ito_model(horizon_steps=horizon_steps, len_field_history=2)
        kwargs = {"unroll_steps": 0} if explicit_zero else {}
        trainer = MapTrainer(
            num_epochs=1,
            model=model,
            train_dataloader=[batch],
            val_dataloader=[batch],
            optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
            early_stopping=EarlyStopping(patience=3),
            device="cpu",
            checkpoint_dir=str(tmp_path / subdir),
            off_diagonal="wong_zakai_imf",
            diagonal_epochs=0,
            warmup_epochs=0,
            **kwargs,
        )
        torch.manual_seed(123)
        prepared = trainer._prepare_batch(batch)
        loss = trainer._train_step(prepared)
        return loss.detach(), dict(trainer.components), [
            p.detach().clone() for p in model.parameters()
        ]

    loss_def, comp_def, params_def = run_once(False, "default")
    loss_zero, comp_zero, params_zero = run_once(True, "zero")

    torch.testing.assert_close(loss_def, loss_zero, rtol=0, atol=0)
    assert comp_def == comp_zero
    assert set(comp_zero) == {"diagonal_loss", "off_diagonal_loss"}
    for p_a, p_b in zip(params_def, params_zero):
        torch.testing.assert_close(p_a, p_b, rtol=0, atol=0)


# ------------------------------------ 2. ShiftedLegendreBrownianPath.negate()
@pytest.mark.parametrize("num_leads", [1, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shifted_legendre_negate_exact_antithetic_twins(num_leads, dtype):
    num_modes = 4
    x = torch.zeros(3, 2, 3, 3, dtype=dtype)
    parent = ShiftedLegendreBrownianPath.sample_like(
        x,
        gamma_multiplier=0.75,
        generator=torch.Generator().manual_seed(42),
        num_modes=num_modes,
        num_leads=num_leads,
    )
    # Include non-binary-exact grid points (e.g. 1/3, 2/3) in x.dtype to guard
    # against float32/float64 cache-miss bugs.
    n_grid = 3 if num_leads == 1 else num_leads
    grid = torch.linspace(0.0, 1.0, n_grid + 1, dtype=dtype)
    for t_pt in grid[1:-1]:
        parent.value(t_pt)

    cached_len_before = [len(ts) for ts in parent._times]
    twin = parent.negate(generator=torch.Generator().manual_seed(999))

    # Every elementary step AND multi-step Chen composition must negate exactly
    # without inserting any new conditional bridge draws.
    for i in range(len(grid)):
        for j in range(i, len(grid)):
            s_t, e_t = grid[i], grid[j]
            f_p = parent.features(s_t, e_t, num_modes)
            f_n = twin.features(s_t, e_t, num_modes)
            torch.testing.assert_close(f_n, -f_p, rtol=0, atol=0)

            inc_p = parent.increment(s_t, e_t)
            inc_n = twin.increment(s_t, e_t)
            torch.testing.assert_close(inc_n, -inc_p, rtol=0, atol=0)

            w_p = parent.wong_zakai_start_tangents(s_t, e_t, num_modes)
            w_n = twin.wong_zakai_start_tangents(s_t, e_t, num_modes)
            for a, b in zip(w_p, w_n):
                torch.testing.assert_close(b, -a, rtol=0, atol=0)

    assert [len(ts) for ts in parent._times] == cached_len_before
    assert [len(ts) for ts in twin._times] == cached_len_before

    # Refining twin at a fresh uncached point must NOT mutate parent.
    fresh = torch.tensor(0.19, dtype=dtype)
    parent_before = parent.features(0.0, 1.0, num_modes).clone()
    twin.value(fresh)
    assert [len(ts) for ts in parent._times] == cached_len_before
    torch.testing.assert_close(
        parent.features(0.0, 1.0, num_modes), parent_before, rtol=0, atol=0
    )


def test_antithetic_path_batch_interleaving_and_pair_independence(tmp_path):
    torch.manual_seed(7)
    model = _make_ito_model(horizon_steps=4, len_field_history=2)
    dummy = {
        "base": torch.zeros(1, 1, 4, 4),
        "target": torch.zeros(1, 1, 4, 4, 4),
        "field_history": torch.zeros(1, 1, 4, 4, 2),
    }
    trainer = MapTrainer(
        num_epochs=1,
        model=model,
        train_dataloader=[dummy],
        val_dataloader=[dummy],
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-2),
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpt"),
        off_diagonal="wong_zakai_imf",
        unroll_steps=1,
        unroll_ensemble_size=6,
    )
    batch_size = 50
    ensemble_size = 6
    x_members = torch.zeros(batch_size * ensemble_size, 1, 4, 4)
    knots = torch.linspace(0.0, 1.0, 5)
    path = trainer._make_antithetic_path(x_members, batch_size, ensemble_size, knots[1:-1])

    feats = path.features(knots[0], knots[2], model.num_path_features).reshape(
        batch_size, ensemble_size, -1
    )
    # Within-pair members (2p, 2p+1) are exact negatives.
    for p in range(ensemble_size // 2):
        torch.testing.assert_close(
            feats[:, 2 * p + 1], -feats[:, 2 * p], rtol=0, atol=0
        )
    # Cross-pair members (e.g. pair 0 vs pair 1) are independent (uncorrelated).
    a = feats[:, 0].flatten()
    b = feats[:, 2].flatten()
    corr = (a * b).mean() / (a.std() * b.std())
    assert corr.abs().item() < 0.08


# ------------------------------------------------ 3. cross_pair_energy_score
@pytest.mark.parametrize("ensemble_size", [4, 6])
def test_cross_pair_energy_score_unbiased_vs_biased_twin_inclusive(ensemble_size):
    """Cross-pair ES is exactly unbiased for antithetic pairs; twin-inclusive is biased."""
    torch.manual_seed(2026)
    dim = 12
    sigma_p = 1.3
    sigma_q = 1.0
    mu_shift = 0.5
    n_mc = 12000

    # High-accuracy i.i.d. reference for E[||Y - X||/sqrt(D)] - 0.5 E[||Y - Y'||/sqrt(D)]
    # where Y, Y' ~ N(mu_shift, sigma_p^2 I_D), X ~ N(0, sigma_q^2 I_D).
    # For isotropic Gaussians, ||U||_2 / sqrt(D) has exact analytic mean:
    # E[||Z||_2] = sqrt(2) * Gamma((D+1)/2) / Gamma(D/2).
    chi_mean = math.sqrt(2.0) * math.exp(
        math.lgamma(0.5 * (dim + 1)) - math.lgamma(0.5 * dim)
    )
    # E[||Y - Y'||_2 / sqrt(D)] = sqrt(2) * sigma_p * chi_mean / sqrt(D)
    true_spread_half = 0.5 * math.sqrt(2.0) * sigma_p * chi_mean / math.sqrt(dim)

    # Monte Carlo reference for E[||Y - X||_2 / sqrt(D)] using 200k i.i.d. draws.
    n_ref = 200000
    diff_ref = (
        mu_shift
        + math.sqrt(sigma_p**2 + sigma_q**2)
        * torch.randn(n_ref, dim, dtype=torch.float64)
    )
    true_err = diff_ref.pow(2).mean(dim=-1).sqrt().mean().item()
    true_es = true_err - true_spread_half

    # Antithetic ensemble draws: P = M // 2 pairs (mu + sigma Z_p, mu - sigma Z_p).
    half = ensemble_size // 2
    z = torch.randn(n_mc, half, dim, dtype=torch.float64)
    ens_pairs = torch.stack([mu_shift + sigma_p * z, mu_shift - sigma_p * z], dim=2)
    ens = ens_pairs.reshape(n_mc, ensemble_size, dim)
    tgt = sigma_q * torch.randn(n_mc, dim, dtype=torch.float64)

    # Compute per-sample cross-pair ES and twin-inclusive ES.
    cross_es = cross_pair_energy_score(ens, tgt, eps=0.0).item()

    # Estimate standard error across chunks.
    chunks = [
        cross_pair_energy_score(ens[k : k + 1000], tgt[k : k + 1000], eps=0.0).item()
        for k in range(0, n_mc, 1000)
    ]
    se_cross = float(np.std(chunks, ddof=1) / math.sqrt(len(chunks)))
    assert abs(cross_es - true_es) < 3.5 * se_cross

    # Twin-inclusive spread includes (2p, 2p+1) where ||y^(2p) - y^(2p+1)|| = 2 sigma ||Z||,
    # inflating spread by a factor of sqrt(2) on twin pairs and biasing ES downward!
    err_term = (ens - tgt.unsqueeze(1)).pow(2).mean(dim=-1).sqrt().mean(dim=1)
    idx_i, idx_j = torch.triu_indices(ensemble_size, ensemble_size, offset=1)
    all_pair_spread = (
        (ens[:, idx_i] - ens[:, idx_j]).pow(2).mean(dim=-1).sqrt().mean(dim=1)
    )
    twin_inclusive_es = (err_term - 0.5 * all_pair_spread).mean().item()
    # Exact analytical bias of twin-inclusive spread:
    # P out of M(M-1)/2 pairs have distance 2*sigma*||Z|| = sqrt(2) * (sqrt(2)*sigma*||Z||),
    # so bias = -0.5 * (P / (M(M-1)/2)) * (sqrt(2) - 1) * (2 * true_spread_half).
    expected_bias = (
        -(half / (ensemble_size * (ensemble_size - 1) / 2))
        * (math.sqrt(2.0) - 1.0)
        * true_spread_half
    )
    assert (twin_inclusive_es - true_es) == pytest.approx(expected_bias, rel=0.08)
    assert abs(twin_inclusive_es - true_es) > 10.0 * se_cross


def test_cross_pair_energy_score_strict_propriety():
    """Expected cross-pair Energy Score is strictly minimized when P == Q."""
    torch.manual_seed(314)
    n_mc = 15000
    dim = 8
    m = 4
    half = m // 2
    tgt = torch.randn(n_mc, dim, dtype=torch.float64)
    z = torch.randn(n_mc, half, dim, dtype=torch.float64)

    def eval_es(mu: float, sigma: float) -> float:
        ens = torch.stack([mu + sigma * z, mu - sigma * z], dim=2).reshape(n_mc, m, dim)
        return cross_pair_energy_score(ens, tgt, eps=1e-12).item()

    es_true = eval_es(0.0, 1.0)
    assert eval_es(0.0, 0.5) > es_true + 1e-2  # under-dispersed
    assert eval_es(0.0, 1.8) > es_true + 1e-2  # over-dispersed
    assert eval_es(0.5, 1.0) > es_true + 1e-2  # biased mean


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_cross_pair_energy_score_finite_gradients_at_zero_distance(dtype):
    target = torch.randn(2, 1, 4, 4, dtype=dtype)
    # Case A: all ensemble members identical to each other AND equal to target.
    ens_zero = target.unsqueeze(1).repeat(1, 4, 1, 1, 1).detach().clone().requires_grad_(True)
    loss_zero = cross_pair_energy_score(ens_zero, target)
    assert torch.isfinite(loss_zero)
    loss_zero.backward()
    assert ens_zero.grad is not None and torch.isfinite(ens_zero.grad).all()

    # Case B: all ensemble members identical to each other, distinct from target.
    ens_collapse = (
        (target + 1.0).unsqueeze(1).repeat(1, 4, 1, 1, 1).detach().clone().requires_grad_(True)
    )
    loss_collapse = cross_pair_energy_score(ens_collapse, target)
    assert torch.isfinite(loss_collapse)
    loss_collapse.backward()
    assert ens_collapse.grad is not None and torch.isfinite(ens_collapse.grad).all()
    assert ens_collapse.grad.abs().sum() > 0


def test_cross_pair_energy_score_validation():
    ens = torch.randn(2, 4, 1, 4, 4)
    tgt = torch.randn(2, 1, 4, 4)
    with pytest.raises(ValueError, match="even integer >= 4"):
        cross_pair_energy_score(torch.randn(2, 2, 1, 4, 4), tgt)
    with pytest.raises(ValueError, match="even integer >= 4"):
        cross_pair_energy_score(torch.randn(2, 5, 1, 4, 4), tgt)
    with pytest.raises(ValueError, match="target must have shape"):
        cross_pair_energy_score(ens, torch.randn(2, 2, 4, 4))
    with pytest.raises(ValueError, match="eps"):
        cross_pair_energy_score(ens, tgt, eps=-1e-6)


# ------------------------------------ 4. End-to-end MapTrainer unrolled tests
@pytest.mark.parametrize(
    "horizon_steps,unroll_nfe",
    [
        (1, 1),
        (1, 2),
        (4, 1),
    ],
)
def test_map_trainer_unrolled_end_to_end_and_validation(
    tmp_path, horizon_steps, unroll_nfe
):
    torch.manual_seed(21)
    unroll_steps = 3
    len_history = 2
    total_future = horizon_steps * unroll_steps
    raw = np.random.default_rng(21).standard_normal(
        (2, len_history + total_future + 4, 8, 8)
    ).astype(np.float32)
    np.savez(tmp_path / "data.npz", state=raw)
    dataset = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=len_history,
        horizon_steps=horizon_steps,
        unroll_steps=unroll_steps,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    model = _make_ito_model(
        horizon_steps=horizon_steps,
        len_field_history=len_history,
        gamma=0.4,
        dropout_rate=0.1,
    )
    before = [p.detach().clone() for p in model.parameters()]
    ema_before = [p.detach().clone() for p in model.parameters()]

    trainer = MapTrainer(
        num_epochs=1,
        model=model,
        train_dataloader=loader,
        val_dataloader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        early_stopping=EarlyStopping(patience=3),
        device="cpu",
        checkpoint_dir=str(tmp_path / f"ckpt_L{horizon_steps}_nfe{unroll_nfe}"),
        off_diagonal="wong_zakai_imf",
        diagonal_epochs=0,
        warmup_epochs=0,
        unroll_steps=unroll_steps,
        unroll_ensemble_size=4,
        unroll_nfe=unroll_nfe,
        unroll_score_weight=1.0,
        unroll_gt_prob=0.5,
        max_train_batches=2,
        max_val_batches=1,
    )
    history = trainer.train()
    assert len(history) == 1
    row = history[0]
    for key in (
        "train_loss",
        "train_diagonal_loss",
        "train_off_diagonal_loss",
        "train_score_loss",
        "val_loss",
        "val_diagonal_loss",
        "val_off_diagonal_loss",
        "val_score_loss",
    ):
        assert key in row and math.isfinite(row[key])
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert any(
        not torch.equal(a, b)
        for a, b in zip(ema_before, trainer.ema_model.parameters())
    )

    # Validation under torch.no_grad() skips checkpoint cleanly, is deterministic,
    # and leaves the global RNG untouched.
    rng = torch.random.get_rng_state().clone()
    val_a = trainer._validate()
    val_b = trainer._validate()
    assert val_a == val_b
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("horizon_steps", [1, 4])
def test_unrolled_multi_block_gradients_and_pushforward_history_tapping(
    tmp_path, horizon_steps
):
    """Verify BPTT flows across checkpointed blocks AND Pathway A taps detached rollout histories."""
    torch.manual_seed(55)
    unroll_steps = 3
    len_history = 2
    total_future = horizon_steps * unroll_steps

    base = torch.randn(2, 1, 4, 4)
    history = torch.randn(2, 1, 4, 4, len_history)
    history[..., -1] = base
    target = torch.randn(2, 1, 4, 4, total_future)
    batch = {"base": base, "target": target, "field_history": history}

    # 1. Verify nonzero finite gradients flow through the multi-block checkpointed unroll.
    net = HistoryAwareAffineNetwork(num_modes=4)
    model = _make_ito_model(
        horizon_steps=horizon_steps,
        len_field_history=len_history,
        gamma=0.5,
        network=net,
    )
    trainer = MapTrainer(
        num_epochs=1,
        model=model,
        train_dataloader=[batch],
        val_dataloader=[batch],
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-2),
        device="cpu",
        checkpoint_dir=str(tmp_path / f"grad_L{horizon_steps}"),
        off_diagonal="wong_zakai_imf",
        off_diagonal_weight=1.0,
        diagonal_epochs=0,
        warmup_epochs=0,
        unroll_steps=unroll_steps,
        unroll_ensemble_size=4,
        unroll_score_weight=1.0,
        unroll_gt_prob=0.0,  # Force Pathway A to tap detached rollout history
    )

    # Spy on _diagonal_and_off_diagonal to verify Pathway A receives detached rollout
    # history (not clean h_0) with pa_base == pa_history[..., -1].
    captured = {}
    orig_pa = trainer._diagonal_and_off_diagonal

    def spy_pa(pa_base, pa_target, t_diag, noise_diag, pa_conditions, weight):
        captured["base"] = pa_base
        captured["target"] = pa_target
        captured["history"] = pa_conditions["field_history"]
        return orig_pa(pa_base, pa_target, t_diag, noise_diag, pa_conditions, weight)

    trainer._diagonal_and_off_diagonal = spy_pa

    prepared = trainer._prepare_batch(batch)
    loss = trainer._compute_loss(prepared)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in net.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0, f"Zero gradient for {name}"

    # Pathway A checks: history is detached, differs from clean h_0, and base == history[..., -1].
    assert not captured["history"].requires_grad
    assert not captured["base"].requires_grad
    torch.testing.assert_close(captured["base"], captured["history"][..., -1], rtol=0, atol=0)
    assert not torch.allclose(captured["history"], history)
    expected_pa_target_shape = (
        base.shape if horizon_steps == 1 else (*base.shape, horizon_steps)
    )
    assert captured["target"].shape == expected_pa_target_shape

    # 2. Verify unroll_gt_prob=1.0 always anchors Pathway A on clean (h_0, y_{0:L}),
    #    and verify Pathway B (checkpointed unroll) contributes distinct nonzero gradients.
    trainer.unroll_gt_prob = 1.0
    trainer.unroll_score_weight = 0.0
    model.zero_grad(set_to_none=True)
    torch.manual_seed(777)
    loss_pa_only = trainer._compute_loss(trainer._prepare_batch(batch))
    loss_pa_only.backward()
    grads_pa_only = {n: p.grad.detach().clone() for n, p in net.named_parameters()}
    torch.testing.assert_close(captured["history"], history, rtol=0, atol=0)
    torch.testing.assert_close(captured["base"], base, rtol=0, atol=0)
    expected_first = target[..., 0] if horizon_steps == 1 else target[..., :horizon_steps]
    torch.testing.assert_close(captured["target"], expected_first, rtol=0, atol=0)

    trainer.unroll_score_weight = 1.0
    model.zero_grad(set_to_none=True)
    torch.manual_seed(777)
    loss_with_score = trainer._compute_loss(trainer._prepare_batch(batch))
    loss_with_score.backward()
    grads_with_score = {n: p.grad.detach().clone() for n, p in net.named_parameters()}
    for name in grads_pa_only:
        diff = (grads_with_score[name] - grads_pa_only[name]).abs().max().item()
        assert diff > 1e-6, f"Pathway B Energy Score did not contribute gradient to {name}"


def test_unrolled_diagonal_warmup_and_bf16_autocast(tmp_path):
    torch.manual_seed(88)
    horizon_steps = 2
    unroll_steps = 2
    len_history = 2
    base = torch.randn(2, 1, 8, 8)
    history = torch.randn(2, 1, 8, 8, len_history)
    history[..., -1] = base
    target = torch.randn(2, 1, 8, 8, horizon_steps * unroll_steps)
    batch = {"base": base, "target": target, "field_history": history}

    model = _make_ito_model(horizon_steps=horizon_steps, len_field_history=len_history)
    trainer = MapTrainer(
        num_epochs=2,
        model=model,
        train_dataloader=[batch],
        val_dataloader=[batch],
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        device="cpu",
        checkpoint_dir=str(tmp_path / "warmup_ckpt"),
        off_diagonal="wong_zakai_imf",
        diagonal_epochs=1,
        warmup_epochs=0,
        unroll_steps=unroll_steps,
        unroll_ensemble_size=4,
    )
    hist = trainer.train()
    assert len(hist) == 2
    # Epoch 0 is diagonal-only warmup: off_diagonal_loss == 0 and score_loss == 0.
    assert hist[0]["train_off_diagonal_loss"] == 0.0
    assert hist[0]["train_score_loss"] == 0.0
    # Epoch 1 activates off-diagonal + unrolled Energy Score.
    assert hist[1]["train_score_loss"] != 0.0

    # Verify CPU bf16 autocast works cleanly with checkpointed unroll + WZ-iMF JVP.
    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = trainer._compute_loss(trainer._prepare_batch(batch))
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_map_trainer_unrolled_validation_errors_before_checkpoint_dir(tmp_path):
    dummy = {
        "base": torch.zeros(2, 1, 4, 4),
        "target": torch.zeros(2, 1, 4, 4),
        "field_history": torch.zeros(2, 1, 4, 4, 2),
    }

    def try_init(subdir, *, brownian_features="shifted_legendre", **kwargs):
        ckpt = tmp_path / subdir
        model = _make_ito_model(
            horizon_steps=1,
            len_field_history=2,
            brownian_features=brownian_features,
        )
        return ckpt, lambda: MapTrainer(
            num_epochs=1,
            model=model,
            train_dataloader=[dummy],
            val_dataloader=[dummy],
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-2),
            device="cpu",
            checkpoint_dir=str(ckpt),
            **kwargs,
        )

    cases = [
        ("neg_steps", {}, {"unroll_steps": -1}, "unroll_steps"),
        ("bool_steps", {}, {"unroll_steps": True}, "unroll_steps"),
        ("odd_ens", {}, {"unroll_steps": 2, "unroll_ensemble_size": 5}, "unroll_ensemble_size"),
        ("small_ens", {}, {"unroll_steps": 2, "unroll_ensemble_size": 2}, "unroll_ensemble_size"),
        ("bad_nfe", {}, {"unroll_steps": 2, "unroll_nfe": 0}, "unroll_nfe"),
        ("neg_weight", {}, {"unroll_steps": 2, "unroll_score_weight": -0.1}, "unroll_score_weight"),
        ("bad_gt_prob", {}, {"unroll_steps": 2, "unroll_gt_prob": 1.5}, "unroll_gt_prob"),
        ("local_bf", {"brownian_features": "local"}, {"unroll_steps": 2}, "shifted_legendre"),
        ("kl_bf", {"brownian_features": "karhunen_loeve"}, {"unroll_steps": 2}, "shifted_legendre"),
    ]
    for name, m_kw, t_kw, pattern in cases:
        ckpt, fn = try_init(name, **m_kw, **t_kw)
        with pytest.raises(ValueError, match=pattern):
            fn()
        assert not ckpt.exists()

    # Deterministic FlowMapModel (brownian_features=None) must also be rejected
    # when unroll_steps > 0, before creating checkpoint_dir.
    flow_ckpt = tmp_path / "flow_map_unroll"
    flow_model = FlowMapModel(
        LinearDeterministicInterpolation(),
        MapConditionedNetwork(_small_unet(len_field_history=2), path_channels=0),
    )
    with pytest.raises(ValueError, match="shifted_legendre"):
        MapTrainer(
            num_epochs=1,
            model=flow_model,
            train_dataloader=[dummy],
            val_dataloader=[dummy],
            optimizer=torch.optim.SGD(flow_model.parameters(), lr=1e-2),
            device="cpu",
            checkpoint_dir=str(flow_ckpt),
            unroll_steps=2,
        )
    assert not flow_ckpt.exists()


def test_hydra_config_toggle_unroll_steps(tmp_path):
    config_dir = str(Path(__file__).resolve().parents[1] / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_off = compose(
            config_name="stochastic_navier_stokes",
            overrides=[
                "models=ito_map",
                "backbone.hidden_channels=[4,8]",
                "backbone.cond_embedding_dim=8",
                "backbone.num_blocks=1",
                "backbone.attention_in_layers=[false,false]",
            ],
        )
        cfg_on = compose(
            config_name="stochastic_navier_stokes",
            overrides=[
                "models=ito_map",
                "model.brownian_features=shifted_legendre",
                "trainer.off_diagonal=wong_zakai_imf",
                "horizon_steps=4",
                "unroll_steps=3",
                "trainer.unroll_ensemble_size=6",
                "trainer.unroll_score_weight=0.5",
                "trainer.unroll_gt_prob=0.25",
                "backbone.hidden_channels=[4,8]",
                "backbone.cond_embedding_dim=8",
                "backbone.num_blocks=1",
                "backbone.attention_in_layers=[false,false]",
            ],
        )

    assert cfg_off.unroll_steps == 0
    assert cfg_off.train_data.dataset.unroll_steps == 0
    assert cfg_off.val_data.dataset.unroll_steps == 0
    assert cfg_off.trainer.unroll_steps == 0
    assert cfg_off.trainer.unroll_ensemble_size == 4
    assert cfg_off.trainer.unroll_nfe == 1
    assert cfg_off.trainer.unroll_score_weight == 1.0
    assert cfg_off.trainer.unroll_gt_prob == 0.5

    assert cfg_on.horizon_steps == 4
    assert cfg_on.unroll_steps == 3
    assert cfg_on.train_data.dataset.unroll_steps == 3
    assert cfg_on.val_data.dataset.unroll_steps == 3
    assert cfg_on.trainer.unroll_steps == 3
    assert cfg_on.trainer.unroll_ensemble_size == 6
    assert cfg_on.trainer.unroll_score_weight == 0.5
    assert cfg_on.trainer.unroll_gt_prob == 0.25

    model = instantiate(cfg_on.model)
    dummy = {
        "base": torch.zeros(1, 1, 8, 8),
        "target": torch.zeros(1, 1, 8, 8, 12),
        "field_history": torch.zeros(1, 1, 8, 8, 5),
    }
    trainer = instantiate(
        cfg_on.trainer,
        model=model,
        train_dataloader=[dummy],
        val_dataloader=[dummy],
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-2),
        device="cpu",
        checkpoint_dir=str(tmp_path / "hydra_ckpt"),
    )
    assert isinstance(trainer, MapTrainer)
    assert trainer.unroll_steps == 3
    assert trainer.unroll_ensemble_size == 6
    assert trainer.unroll_score_weight == 0.5
    assert trainer.unroll_gt_prob == 0.25


def test_load_init_weights_loads_model_and_ema_and_falls_back(tmp_path):
    """load_init_weights loads model.pth + ema.pth, or copies model.pth when ema.pth is absent."""
    from scisi.training.map_trainer import load_init_weights

    torch.manual_seed(10)
    src_model = _make_ito_model(horizon_steps=2)
    torch.manual_seed(20)
    src_ema = _make_ito_model(horizon_steps=2)
    ckpt_with_ema = tmp_path / "stage1_with_ema"
    ckpt_with_ema.mkdir()
    torch.save(src_model.state_dict(), ckpt_with_ema / "model.pth")
    torch.save(src_ema.state_dict(), ckpt_with_ema / "ema.pth")

    torch.manual_seed(30)
    dst_model = _make_ito_model(horizon_steps=2)
    torch.manual_seed(40)
    dst_ema = _make_ito_model(horizon_steps=2)
    load_init_weights(ckpt_with_ema, dst_model, ema_model=dst_ema, device="cpu")

    for p_src, p_dst in zip(src_model.parameters(), dst_model.parameters()):
        assert torch.equal(p_src, p_dst)
    for p_src, p_dst in zip(src_ema.parameters(), dst_ema.parameters()):
        assert torch.equal(p_src, p_dst)
        assert not p_dst.requires_grad
    assert not dst_ema.training

    # Fallback when ema.pth is absent: ema_model copies model.pth.
    ckpt_no_ema = tmp_path / "stage1_no_ema"
    ckpt_no_ema.mkdir()
    torch.save(src_model.state_dict(), ckpt_no_ema / "model.pth")

    torch.manual_seed(50)
    dst_model2 = _make_ito_model(horizon_steps=2)
    torch.manual_seed(60)
    dst_ema2 = _make_ito_model(horizon_steps=2)
    load_init_weights(ckpt_no_ema, dst_model2, ema_model=dst_ema2, device="cpu")
    for p_src, p_dst in zip(src_model.parameters(), dst_ema2.parameters()):
        assert torch.equal(p_src, p_dst)
        assert not p_dst.requires_grad

    with pytest.raises(FileNotFoundError, match="model.pth"):
        load_init_weights(tmp_path / "missing", dst_model2, device="cpu")


def test_init_checkpoint_dir_hydra_and_stage2_fine_tuning(tmp_path):
    """Hydra exposes init_checkpoint_dir and Stage-2 fine-tuning starts with fresh epoch/early-stopping."""
    from scisi.bin.main_map_model_train import run_training
    from scisi.training.map_trainer import load_init_weights

    # Stage 1: train 1 epoch of Unified Horizon (horizon_steps=2, unroll_steps=0).
    stage1_dir = tmp_path / "stage1"
    torch.manual_seed(1)
    model1 = _make_ito_model(horizon_steps=2)
    stage1_batch = {
        "base": torch.randn(2, 1, 8, 8),
        "target": torch.randn(2, 1, 8, 8, 2),
        "field_history": torch.randn(2, 1, 8, 8, 2),
        "t": torch.rand(2, 1),
        "noise": torch.randn(2, 1, 8, 8),
    }
    trainer1 = MapTrainer(
        model=model1,
        train_dataloader=[stage1_batch],
        val_dataloader=[stage1_batch],
        optimizer=torch.optim.AdamW(model1.parameters(), lr=1e-3),
        device="cpu",
        checkpoint_dir=str(stage1_dir),
        num_epochs=1,
        diagonal_epochs=0,
        warmup_epochs=0,
        off_diagonal="wong_zakai_imf",
        unroll_steps=0,
    )
    trainer1.train()
    assert (stage1_dir / "model.pth").is_file()
    assert (stage1_dir / "ema.pth").is_file()

    # Stage 2: warm-start Unrolled Training from Stage 1 into a new directory.
    stage2_dir = tmp_path / "stage2"
    torch.manual_seed(99)
    model2 = _make_ito_model(horizon_steps=2)
    stage2_batch = {
        "base": torch.randn(2, 1, 8, 8),
        "target": torch.randn(2, 1, 8, 8, 4),
        "field_history": torch.randn(2, 1, 8, 8, 2),
        "t": torch.rand(2, 1),
        "noise": torch.randn(2, 1, 8, 8),
    }
    trainer2 = MapTrainer(
        model=model2,
        train_dataloader=[stage2_batch],
        val_dataloader=[stage2_batch],
        optimizer=torch.optim.AdamW(model2.parameters(), lr=5e-4),
        device="cpu",
        checkpoint_dir=str(stage2_dir),
        num_epochs=1,
        diagonal_epochs=0,
        warmup_epochs=0,
        off_diagonal="wong_zakai_imf",
        unroll_steps=2,
        unroll_ensemble_size=4,
    )
    load_init_weights(stage1_dir, model2, ema_model=trainer2.ema_model, device="cpu")
    assert trainer2.epoch == 0
    assert trainer2.early_stopping.best_loss == float("inf")
    trainer2.train()
    assert (stage2_dir / "model.pth").is_file()
    assert (stage2_dir / "ema.pth").is_file()

    # Hydra config defaults init_checkpoint_dir to null and accepts overrides.
    config_dir = str(Path(__file__).resolve().parents[1] / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_default = compose(
            config_name="stochastic_navier_stokes",
            overrides=["models=ito_map"],
        )
        cfg_conflict_teacher = compose(
            config_name="stochastic_navier_stokes",
            overrides=[
                "models=ito_map",
                f"init_checkpoint_dir={stage1_dir}",
                f"teacher_checkpoint_dir={stage1_dir}",
                "trainer.device=cpu",
                f"trainer.checkpoint_dir={tmp_path / 'unused1'}",
            ],
        )
        cfg_conflict_resume = compose(
            config_name="stochastic_navier_stokes",
            overrides=[
                "models=ito_map",
                f"init_checkpoint_dir={stage1_dir}",
                f"trainer.resume_from={stage1_dir / 'last.pth'}",
                "trainer.device=cpu",
                f"trainer.checkpoint_dir={tmp_path / 'unused2'}",
            ],
        )
    assert cfg_default.init_checkpoint_dir is None
    with pytest.raises(ValueError, match="teacher_checkpoint_dir"):
        run_training(cfg_conflict_teacher)
    with pytest.raises(ValueError, match="resume_from"):
        run_training(cfg_conflict_resume)
