"""Mathematically rigorous tests for Unified Horizon Itô maps."""

import math
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
from numpy.polynomial.legendre import leggauss, legval
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from scisi.architectures.map_conditioning import MapConditionedNetwork
from scisi.architectures.u_net import UNet
from scisi.data.datasets import StochasticNavierStokesDataset
from scisi.models.follmer_ito_map_model import FollmerItoMapModel
from scisi.models.interpolations import QuadraticStochasticInterpolation
from scisi.preprocessing.preprocessor import Preprocesser
from scisi.sampling.brownian_path import (
    KarhunenLoeveBrownianPath,
    ShiftedLegendreBrownianPath,
    WeightedBrownianPath,
    _legendre_chen_matrices,
)
from scisi.training.map_trainer import (
    MapTrainer,
    wong_zakai_imf_loss,
    wong_zakai_loss,
)
from scisi.training.trainer import EarlyStopping


# --------------------------------------------------------- independent oracles
def oracle_cell_phase(t: float, num_leads: int) -> tuple[int, float]:
    scaled = num_leads * t
    cell = min(int(math.floor(scaled)), num_leads - 1)
    u = min(max(scaled - cell, 0.0), 1.0)
    return cell, u


def oracle_q(t: float, amplitude: float, num_leads: int) -> float:
    cell, u = oracle_cell_phase(t, num_leads)
    return amplitude**2 * (cell + (1.0 - (1.0 - u) ** 3)) / 3.0


def oracle_q_prime(t: float, amplitude: float, num_leads: int) -> float:
    _, u = oracle_cell_phase(t, num_leads)
    return num_leads * amplitude**2 * (1.0 - u) ** 2


def shifted_legendre_np(z, n: int):
    coeff = [0.0] * n + [1.0]
    return legval(2.0 * z - 1.0, coeff)


class ConstantVelocity(nn.Module):
    def __init__(self, value: float = 0.5):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(float(value)))

    def forward(
        self,
        x,
        cond,
        field_history=None,
        field_cond=None,
        pars_cond=None,
        path_features=None,
    ):
        return self.value.expand_as(x)


def small_unet(len_field_history: int = 2) -> UNet:
    return UNet(
        in_channels=1,
        out_channels=1,
        hidden_channels=[4, 8],
        cond_dim=1,
        cond_embedding_dim=8,
        len_field_history=len_field_history,
        multiplier=1,
        num_blocks=1,
        dropout_rate=0.0,
        padding="torch.nn.CircularPad2d",
        attention_in_layers=[False, False],
        attention={"target": "torch.nn.Identity"},
    )


def make_ito_model(
    *,
    horizon_steps: int = 1,
    gamma: float = 0.7,
    brownian_features: str = "shifted_legendre",
    num_path_features: int = 4,
    network: nn.Module | None = None,
) -> FollmerItoMapModel:
    if network is None:
        network = ConstantVelocity(0.5)
    return FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=gamma, wiener_process=True),
        network,
        num_path_features=num_path_features,
        brownian_features=brownian_features,
        horizon_steps=horizon_steps,
    )


# ---------------------------------------------- 1. horizon_steps=1 exact parity
@pytest.mark.parametrize("path_cls", [WeightedBrownianPath, ShiftedLegendreBrownianPath])
def test_num_leads_one_bit_for_bit_parity_with_default(path_cls):
    x = torch.zeros(3, 2, 4, 4, dtype=torch.float64)
    kwargs = {"num_modes": 4} if path_cls is ShiftedLegendreBrownianPath else {}
    p_default = path_cls.sample_like(
        x, 0.8, generator=torch.Generator().manual_seed(42), **kwargs
    )
    p_explicit = path_cls.sample_like(
        x, 0.8, generator=torch.Generator().manual_seed(42), num_leads=1, **kwargs
    )
    assert p_default.num_leads == 1
    assert p_explicit.num_leads == 1

    s = torch.tensor([0.0, 0.17, 0.63], dtype=torch.float64)
    t = torch.tensor([0.45, 0.82, 1.0], dtype=torch.float64)
    torch.testing.assert_close(p_default.variance(s, t), p_explicit.variance(s, t), rtol=0, atol=0)
    torch.testing.assert_close(p_default.value(t), p_explicit.value(t), rtol=0, atol=0)
    torch.testing.assert_close(p_default.increment(s, t), p_explicit.increment(s, t), rtol=0, atol=0)
    torch.testing.assert_close(
        p_default.features(s, t, 4), p_explicit.features(s, t, 4), rtol=0, atol=0
    )
    if path_cls is ShiftedLegendreBrownianPath:
        for a, b in zip(
            p_default.wong_zakai_start_tangents(s, t, 4),
            p_explicit.wong_zakai_start_tangents(s, t, 4),
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_horizon_steps_one_model_parity():
    m_default = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.6),
        ConstantVelocity(0.4),
        num_path_features=4,
        brownian_features="shifted_legendre",
    )
    m_one = make_ito_model(horizon_steps=1, gamma=0.6, network=ConstantVelocity(0.4))
    assert m_default.horizon_steps == 1

    base = torch.randn(3, 1, 4, 4)
    target = torch.randn(3, 1, 4, 4)
    noise = torch.randn(3, 1, 4, 4)
    t = torch.tensor([[0.15], [0.5], [0.9]])
    x1, d1 = m_default.training_pair(base, target, t, noise)
    x2, d2 = m_one.training_pair(base, target, t, noise)
    torch.testing.assert_close(x1, x2, rtol=0, atol=0)
    torch.testing.assert_close(d1, d2, rtol=0, atol=0)

    history = torch.randn(2, 1, 4, 4, 3)
    s1 = m_default.sample(
        history, num_steps=3, generator=torch.Generator().manual_seed(7)
    )
    s2 = m_one.sample(history, num_steps=3, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(s1, s2, rtol=0, atol=0)

    tr1 = m_default.sample_trajectory(
        history, num_steps=2, num_physical_steps=6, generator=torch.Generator().manual_seed(9)
    )
    tr2 = m_one.sample_trajectory(
        history, num_steps=2, num_physical_steps=6, generator=torch.Generator().manual_seed(9)
    )
    torch.testing.assert_close(tr1, tr2, rtol=0, atol=0)


# ----------------------- 2. variance clock, cross-lead Chen, Hoffman-Ribak, FD
@pytest.mark.parametrize("num_leads", [1, 2, 3, 4])
def test_multi_lead_variance_clock_exact_and_cancellation_free(num_leads):
    amp = 0.75
    path = ShiftedLegendreBrownianPath.sample_like(
        torch.zeros(1, 1, dtype=torch.float64),
        amp,
        generator=torch.Generator().manual_seed(3),
        num_modes=4,
        num_leads=num_leads,
    )
    # Total variance on [0, 1] is L * a^2 / 3.
    torch.testing.assert_close(
        path.variance(0.0, 1.0),
        torch.tensor([[num_leads * amp**2 / 3.0]], dtype=torch.float64),
        rtol=1e-14,
        atol=0.0,
    )
    # Every individual lead cell has variance a^2 / 3.
    for ell in range(num_leads):
        torch.testing.assert_close(
            path.variance(ell / num_leads, (ell + 1) / num_leads),
            torch.tensor([[amp**2 / 3.0]], dtype=torch.float64),
            rtol=1e-14,
            atol=0.0,
        )
    # Pairwise oracle match and additivity across intra-lead and cross-lead splits.
    grid = sorted(
        set(
            [0.0, 1.0]
            + [k / num_leads for k in range(1, num_leads)]
            + [0.07, 0.31, 0.52, 0.79, 0.96]
        )
    )
    for i in range(len(grid)):
        for j in range(i, len(grid)):
            s, t = grid[i], grid[j]
            expected = oracle_q(t, amp, num_leads) - oracle_q(s, amp, num_leads)
            actual = path.variance(s, t).item()
            assert actual == pytest.approx(expected, rel=1e-13, abs=1e-15)
            for k in range(i, j + 1):
                m = grid[k]
                assert path.variance(s, m).item() + path.variance(m, t).item() == pytest.approx(
                    actual, rel=1e-13, abs=1e-15
                )

    # Cancellation-free precision just below an interior knot (or t=1).
    eps = 1e-5
    knot = 1.0 / num_leads
    s_near = knot - eps / num_leads
    expected_near = amp**2 * (eps**3) / 3.0
    assert path.variance(s_near, knot).item() == pytest.approx(expected_near, rel=1e-9, abs=0.0)


@pytest.mark.parametrize("num_leads", [2, 3, 4])
def test_cross_lead_chen_composition_and_hoffman_ribak_splitting(num_leads):
    num_modes = 4
    amp = 0.85
    path = ShiftedLegendreBrownianPath.sample_like(
        torch.zeros(2, 2, 3, 3, dtype=torch.float64),
        amp,
        generator=torch.Generator().manual_seed(101),
        num_modes=num_modes,
        num_leads=num_leads,
    )
    # Cross-lead query BEFORE splitting at knots or arbitrary points.
    s, t = 0.1 / num_leads, (num_leads - 0.15) / num_leads
    f_before = path.features(s, t, num_modes)
    inc_before = path.increment(s, t)
    torch.testing.assert_close(f_before[:, :2], inc_before, rtol=1e-13, atol=1e-13)

    # Split at all interior lead knots AND non-knot interior points.
    knots = [k / num_leads for k in range(1, num_leads)]
    midpoints = [(k + 0.37) / num_leads for k in range(num_leads)]
    for pt in knots + midpoints:
        path.value(pt)

    # Cached cross-lead features & increments must remain invariant after refinement.
    f_after = path.features(s, t, num_modes)
    torch.testing.assert_close(f_after, f_before, rtol=1e-13, atol=1e-13)

    # Telescoping sum of per-lead increments equals total [0, 1] increment.
    lead_incs = [
        path.increment(k / num_leads, (k + 1) / num_leads) for k in range(num_leads)
    ]
    torch.testing.assert_close(
        sum(lead_incs), path.increment(0.0, 1.0), rtol=1e-13, atol=1e-13
    )

    # Explicit Chen composition across every split point m in (s, t).
    for m in knots + [0.43]:
        if not (s < m < t):
            continue
        f_left = path.features(s, m, num_modes).reshape(2, num_modes, 2, 3, 3)
        f_right = path.features(m, t, num_modes).reshape(2, num_modes, 2, 3, 3)
        v_left = path.variance(s, m)[0].item()
        v_tot = path.variance(s, t)[0].item()
        lam = v_left / v_tot
        a_mat, b_mat = _legendre_chen_matrices(lam, num_modes)
        composed = (
            torch.einsum("nm,bm...->bn...", a_mat, f_left)
            + torch.einsum("nm,bm...->bn...", b_mat, f_right)
        ).reshape_as(f_before)
        torch.testing.assert_close(composed, f_before, rtol=1e-13, atol=1e-13)

    # Fork preserves num_leads, keeps observed knot values, refines independently.
    child_a = path.fork(generator=torch.Generator().manual_seed(201))
    child_b = path.fork(generator=torch.Generator().manual_seed(202))
    assert child_a.num_leads == num_leads
    torch.testing.assert_close(child_a.value(knots[0]), path.value(knots[0]), rtol=0, atol=0)
    new_t = (0.61) / num_leads
    assert not torch.allclose(child_a.value(new_t), child_b.value(new_t))


def test_multi_lead_empirical_covariance_matches_global_clock():
    num_leads = 4
    num_modes = 3
    amp = 0.7
    n_samples = 20000
    path = ShiftedLegendreBrownianPath.sample_like(
        torch.zeros(1, n_samples, dtype=torch.float64),
        amp,
        generator=torch.Generator().manual_seed(55),
        num_modes=num_modes,
        num_leads=num_leads,
    )
    # Cross-lead intervals and knot increments.
    f_cross = path.features(0.1, 0.85, num_modes).reshape(num_modes, n_samples)
    inc_cell0 = path.increment(0.0, 0.25)[0]
    inc_cell2 = path.increment(0.5, 0.75)[0]

    # Modes of I_{0.1, 0.85} must be uncorrelated with variance (Q(0.85)-Q(0.1))/(2n+1).
    dq_cross = oracle_q(0.85, amp, num_leads) - oracle_q(0.1, amp, num_leads)
    emp_cov = (f_cross @ f_cross.T) / n_samples
    expected_cov = torch.diag(
        torch.tensor([dq_cross / (2 * n + 1) for n in range(num_modes)], dtype=torch.float64)
    )
    se = torch.sqrt(
        (expected_cov.diagonal()[:, None] * expected_cov.diagonal()[None, :] + expected_cov**2)
        / n_samples
    )
    assert torch.all((emp_cov - expected_cov).abs() < 5.0 * se)

    # Disjoint cells must have zero covariance and each variance a^2 / 3.
    expected_cell_var = amp**2 / 3.0
    assert (inc_cell0.var().item()) == pytest.approx(expected_cell_var, rel=0.05)
    assert (inc_cell2.var().item()) == pytest.approx(expected_cell_var, rel=0.05)
    cov_02 = float((inc_cell0 * inc_cell2).mean().item())
    se_02 = expected_cell_var / math.sqrt(n_samples)
    assert abs(cov_02) < 5.0 * se_02


def _smooth_wz_projected_features(
    feats_ref: torch.Tensor,
    s_ref: float,
    t_ref: float,
    s_eval: float,
    t_eval: float,
    amp: float,
    num_leads: int,
    num_modes: int,
) -> torch.Tensor:
    """Exact projection of the smooth degree-N Wong-Zakai path on [s_ref, t_ref] onto [s_eval, t_eval]."""
    q_s_ref = oracle_q(s_ref, amp, num_leads)
    dq_ref = oracle_q(t_ref, amp, num_leads) - q_s_ref
    q_s_eval = oracle_q(s_eval, amp, num_leads)
    dq_eval = oracle_q(t_eval, amp, num_leads) - q_s_eval

    # Integrate in the clock coordinate xi in [Q(s_eval), Q(t_eval)], where the
    # smooth WZ integrand is a polynomial of degree <= 2(N-1).
    nodes, weights = leggauss(num_modes + 2)
    xi = 0.5 * (q_s_eval + (q_s_eval + dq_eval)) + 0.5 * dq_eval * nodes
    w = 0.5 * dq_eval * weights
    z_ref = (xi - q_s_ref) / dq_ref
    z_eval = (xi - q_s_eval) / dq_eval
    p_ref = np.stack([shifted_legendre_np(z_ref, m) for m in range(num_modes)], axis=0)
    p_eval = np.stack([shifted_legendre_np(z_eval, n) for n in range(num_modes)], axis=0)
    mode_w = (2.0 * np.arange(num_modes) + 1.0)[:, None]
    # Matrix M_{n,m} = (2m+1)/dq_ref * int P~_n(z_eval) P~_m(z_ref) dxi
    mat = torch.from_numpy((p_eval * w[None, :]) @ (p_ref * mode_w).T / dq_ref)
    return torch.einsum("nm,m...->n...", mat, feats_ref)


@pytest.mark.parametrize("num_leads", [2, 3, 4])
def test_multi_lead_wong_zakai_start_tangents_match_finite_differences(num_leads):
    num_modes = 4
    amp = 0.8
    path = ShiftedLegendreBrownianPath.sample_like(
        torch.zeros(4, 2, 2, 2, dtype=torch.float64),
        amp,
        generator=torch.Generator().manual_seed(77),
        num_modes=num_modes,
        num_leads=num_leads,
    )
    # Mix of intra-lead, cross-lead (1 knot), cross-lead (multi-knot), and degenerate s==t.
    s_list = [0.05 / num_leads, 0.35 / num_leads, 1.4 / num_leads, 0.6]
    t_list = [0.85 / num_leads, 1.7 / num_leads, (num_leads - 0.1) / num_leads, 0.6]
    s = torch.tensor(s_list, dtype=torch.float64)
    t = torch.tensor(t_list, dtype=torch.float64)
    feats, d_feats_ds, dm_ds = path.wong_zakai_start_tangents(s, t, num_modes)

    # Degenerate s == t gives exact zeros.
    assert torch.count_nonzero(feats[3]) == 0
    assert torch.count_nonzero(d_feats_ds[3]) == 0
    assert torch.count_nonzero(dm_ds[3]) == 0

    eps = 1e-6
    for b in range(3):
        sb, tb = s_list[b], t_list[b]
        f_b = feats[b].reshape(num_modes, 2, 2, 2)
        f_plus = _smooth_wz_projected_features(
            f_b, sb, tb, sb + eps, tb, amp, num_leads, num_modes
        )
        f_minus = _smooth_wz_projected_features(
            f_b, sb, tb, sb - eps, tb, amp, num_leads, num_modes
        )
        fd = ((f_plus - f_minus) / (2.0 * eps)).reshape_as(d_feats_ds[b])
        torch.testing.assert_close(d_feats_ds[b], fd, rtol=1e-6, atol=1e-8)

        # Direct check of dm_ds = dM^{(N)}/dr |_{r=s}:
        # At z = 0, P~_n(0) = (-1)^n.
        dq_b = oracle_q(tb, amp, num_leads) - oracle_q(sb, amp, num_leads)
        qp_b = oracle_q_prime(sb, amp, num_leads)
        weights = torch.tensor(
            [(2 * n + 1) * ((-1.0) ** n) for n in range(num_modes)], dtype=torch.float64
        )
        expected_dm_ds = (qp_b / dq_b) * torch.einsum("n,n...->...", weights, f_b)
        torch.testing.assert_close(dm_ds[b], expected_dm_ds, rtol=1e-12, atol=1e-12)

    # At an interior knot s = 1/L < t, tangents match the 2nd-order right-sided FD.
    knot = 1.0 / num_leads
    t_end = (num_leads - 0.1) / num_leads
    f_k, df_k, _ = path.wong_zakai_start_tangents(
        torch.full((4,), knot, dtype=torch.float64),
        torch.full((4,), t_end, dtype=torch.float64),
        num_modes,
    )
    f_k0 = f_k[0].reshape(num_modes, 2, 2, 2)
    f_k1 = _smooth_wz_projected_features(
        f_k0, knot, t_end, knot + eps, t_end, amp, num_leads, num_modes
    )
    f_k2 = _smooth_wz_projected_features(
        f_k0, knot, t_end, knot + 2.0 * eps, t_end, amp, num_leads, num_modes
    )
    fd_right = ((-3.0 * f_k0 + 4.0 * f_k1 - f_k2) / (2.0 * eps)).reshape_as(df_k[0])
    torch.testing.assert_close(df_k[0], fd_right, rtol=1e-6, atol=1e-8)

    # Zero-amplitude edge case produces finite zeros (no 0/0 NaN).
    zero_path = ShiftedLegendreBrownianPath.sample_like(
        torch.zeros(2, 1, 2, 2, dtype=torch.float64),
        0.0,
        generator=torch.Generator().manual_seed(1),
        num_modes=num_modes,
        num_leads=num_leads,
    )
    zf, zdf, zdm = zero_path.wong_zakai_start_tangents(0.1, 0.9, num_modes)
    assert torch.isfinite(zf).all() and torch.isfinite(zdf).all() and torch.isfinite(zdm).all()
    assert torch.count_nonzero(zdf) == 0 and torch.count_nonzero(zdm) == 0


# ----------- 3. exact zero WZ / WZ-iMF loss across interior knots + piecewise bridge
class ExactMultiLeadLinearWongZakaiNetwork(nn.Module):
    """Exact average drift of dX/dr = a X + dM^{(N)}/dr on [s, t] under multi-lead Q(r).

    Integrates piecewise over smooth sub-intervals split at interior lead knots
    l/L so Gauss-Legendre quadrature is exact across jump discontinuities of Q'.
    """

    def __init__(
        self,
        a: float = 0.7,
        num_modes: int = 3,
        num_leads: int = 4,
        active_modes: int | None = None,
        quad_order: int = 16,
    ):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a)))
        self.num_modes = num_modes
        self.num_leads = num_leads
        self.active_modes = num_modes if active_modes is None else active_modes
        nodes, weights = leggauss(quad_order)
        self.register_buffer("u", torch.tensor(0.5 * (nodes + 1.0), dtype=torch.float64))
        self.register_buffer("w", torch.tensor(0.5 * weights, dtype=torch.float64))

    def _unit_q(self, tau: torch.Tensor) -> torch.Tensor:
        L = self.num_leads
        scaled = L * tau
        cell = torch.floor(scaled).clamp(0, L - 1)
        u = (scaled - cell).clamp(0.0, 1.0)
        return (cell + (1.0 - (1.0 - u) ** 3)) / 3.0

    def _unit_q_prime_on_cell(self, tau: torch.Tensor, cell_idx: int) -> torch.Tensor:
        L = self.num_leads
        u = L * tau - cell_idx
        return L * (1.0 - u) ** 2

    def forward(self, x, cond, path_features=None, **kwargs):
        s = cond[:, :1]
        t = cond[:, 1:]
        gap = t - s
        safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))
        ratio = torch.where(gap > 0, torch.expm1(self.a * safe_gap) / safe_gap, self.a)
        drift = ratio.reshape(-1, *([1] * (x.ndim - 1))) * x
        if path_features is None or self.active_modes == 0:
            return drift

        u_q = self.u.to(device=x.device, dtype=x.dtype)
        w_q = self.w.to(device=x.device, dtype=x.dtype)
        q_s = self._unit_q(s)
        q_t = self._unit_q(t)
        dq = q_t - q_s
        safe_dq = torch.where(dq > 0, dq, torch.ones_like(dq))
        mode_weights = 2.0 * torch.arange(
            self.active_modes, device=x.device, dtype=x.dtype
        ) + 1.0

        L = self.num_leads
        kernel = torch.zeros((x.shape[0], self.active_modes), device=x.device, dtype=x.dtype)
        for c in range(L):
            lo_knot = c / L
            hi_knot = (c + 1) / L
            sub_a = torch.clamp(s, min=lo_knot, max=hi_knot)
            sub_b = torch.clamp(t, min=lo_knot, max=hi_knot)
            sub_len = (sub_b - sub_a).clamp_min(0.0)
            r = sub_a + sub_len * u_q[None, :]
            q_r = (c + (1.0 - (1.0 - (L * r - c)) ** 3)) / 3.0
            z = (q_r - q_s) / safe_dq

            xi = 2.0 * z - 1.0
            polys = [torch.ones_like(xi)]
            if self.active_modes > 1:
                polys.append(xi)
            for n in range(1, self.active_modes - 1):
                polys.append(((2 * n + 1) * xi * polys[-1] - n * polys[-2]) / (n + 1))
            p_stack = torch.stack(polys, dim=1)

            qp_r = self._unit_q_prime_on_cell(r, c)
            exp_ratio = torch.where(
                gap > 0,
                torch.expm1(self.a * (t - r)) / safe_gap,
                torch.zeros_like(r),
            )
            integrand = exp_ratio * (qp_r / safe_dq) * sub_len * w_q[None, :]
            integrand = torch.where((dq > 0) & (sub_len > 0), integrand, torch.zeros_like(integrand))
            kernel = kernel + torch.einsum("bq,bmq,m->bm", integrand, p_stack, mode_weights)

        modes = path_features.reshape(x.shape[0], self.num_modes, *x.shape[1:])
        integral = torch.einsum("bm,bm...->b...", kernel, modes[:, : self.active_modes])
        return drift + integral


@pytest.mark.parametrize("loss", [wong_zakai_loss, wong_zakai_imf_loss])
@pytest.mark.parametrize("active_modes", [3, 2, 1])
def test_multi_lead_wong_zakai_losses_vanish_exactly_across_interior_knots(
    loss, active_modes
):
    torch.manual_seed(31)
    num_modes = 3
    num_leads = 4
    model = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.8),
        ExactMultiLeadLinearWongZakaiNetwork(
            a=0.7,
            num_modes=num_modes,
            num_leads=num_leads,
            active_modes=active_modes,
        ),
        num_path_features=num_modes,
        brownian_features="shifted_legendre",
        horizon_steps=num_leads,
    ).double()
    x = torch.randn(5, 1, 2, 2, dtype=torch.float64)
    # Full horizon, intra-lead, 1-knot cross-lead, 2-knot cross-lead, late cross-lead.
    s = torch.tensor([[0.0], [0.05], [0.12], [0.28], [0.62]], dtype=torch.float64)
    t = torch.tensor([[1.0], [0.22], [0.41], [0.83], [0.95]], dtype=torch.float64)
    path = model.make_brownian_path(x, generator=torch.Generator().manual_seed(37))
    assert path.num_leads == num_leads

    value = loss(model, model, nn.MSELoss(), x, s, None, t, path, {})
    if active_modes == num_modes:
        assert value.item() < 1e-10
    else:
        assert value.item() > 1e-4


def test_piecewise_training_pair_cells_continuity_and_validation():
    L = 4
    model = make_ito_model(horizon_steps=L, gamma=0.5)
    B = 4
    base = torch.randn(B, 1, 3, 3)
    targets = torch.randn(B, 1, 3, 3, L)
    noise = torch.randn(B, 1, 3, 3)

    # One time in each of the 4 cells.
    u_local = torch.tensor([[0.2], [0.4], [0.6], [0.8]])
    cells = torch.tensor([[0], [1], [2], [3]])
    t = (cells.float() + u_local) / L

    x_out, drift_out = model.training_pair(base, targets, t, noise)

    states = torch.cat([base.unsqueeze(-1), targets], dim=-1)
    for b in range(B):
        y_prev = states[b : b + 1, ..., b]
        y_next = states[b : b + 1, ..., b + 1]
        u_b = u_local[b : b + 1]
        exp_x = model.interpolation(base=y_prev, target=y_next, t=u_b, noise=noise[b : b + 1])
        exp_d = L * model.interpolation.forward_diff(
            base=y_prev, target=y_next, t=u_b, noise=noise[b : b + 1]
        )
        torch.testing.assert_close(x_out[b : b + 1], exp_x)
        torch.testing.assert_close(drift_out[b : b + 1], exp_d)

    # Exact continuity at every knot k / L (k = 0..L).
    for k in range(L + 1):
        xk, _ = model.training_pair(base, targets, k / L, noise)
        torch.testing.assert_close(xk, states[..., k])

    # Clear validation errors (single-lead shape and lead-first [B, L, C, ...] rejected).
    with pytest.raises(ValueError, match="expects target with shape"):
        model.training_pair(base, torch.randn(B, 1, 3, 3), t, noise)
    with pytest.raises(ValueError, match="expects target with shape"):
        model.training_pair(base, targets.movedim(-1, 1), t, noise)
    with pytest.raises(ValueError, match="horizon_steps"):
        make_ito_model(horizon_steps=0)
    with pytest.raises(ValueError, match="karhunen_loeve"):
        make_ito_model(horizon_steps=4, brownian_features="karhunen_loeve")
    with pytest.raises(ValueError, match="num_leads=1"):
        KarhunenLoeveBrownianPath.sample_like(base, 0.5, num_modes=4, num_leads=4)


# ------------------ 4. Hydra toggle, Dataset, MapTrainer, sample/sample_trajectory
def test_hydra_config_toggle_horizon_steps():
    config_dir = str(Path(__file__).resolve().parents[1] / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_1 = compose(
            config_name="stochastic_navier_stokes",
            overrides=["models=ito_map"],
        )
        cfg_4 = compose(
            config_name="stochastic_navier_stokes",
            overrides=[
                "models=ito_map",
                "model.brownian_features=shifted_legendre",
                "trainer.off_diagonal=wong_zakai_imf",
                "horizon_steps=4",
            ],
        )
        cfg_legacy = compose(
            config_name="stochastic_navier_stokes",
            overrides=["models=ito_map", "~model.horizon_steps"],
        )

    assert cfg_1.horizon_steps == 1
    assert cfg_1.train_data.dataset.horizon_steps == 1
    assert cfg_1.val_data.dataset.horizon_steps == 1
    model_1 = instantiate(cfg_1.model)
    assert model_1.horizon_steps == 1
    assert model_1.make_brownian_path(torch.zeros(1, 1, 4, 4)).num_leads == 1

    assert cfg_4.horizon_steps == 4
    assert cfg_4.train_data.dataset.horizon_steps == 4
    assert cfg_4.val_data.dataset.horizon_steps == 4
    model_4 = instantiate(cfg_4.model)
    assert model_4.horizon_steps == 4
    assert model_4.brownian_features == "shifted_legendre"
    path_4 = model_4.make_brownian_path(torch.zeros(1, 1, 4, 4))
    assert isinstance(path_4, ShiftedLegendreBrownianPath)
    assert path_4.num_leads == 4

    model_legacy = instantiate(cfg_legacy.model)
    assert model_legacy.horizon_steps == 1


def test_stochastic_navier_stokes_dataset_multi_lead_and_preprocesser(tmp_path):
    # Synthetic trajectories: [num_trajs=2, num_steps=10, H=4, W=4].
    raw = np.arange(2 * 10 * 4 * 4, dtype=np.float32).reshape(2, 10, 4, 4)
    np.savez(tmp_path / "data.npz", state=raw)
    prep = Preprocesser(
        base={"mean": [10.0], "std": [2.0]},
        target={"mean": [10.0], "std": [2.0]},
    )

    ds1 = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=3,
        preprocesser=prep,
        horizon_steps=1,
    )
    ds4 = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=3,
        preprocesser=prep,
        horizon_steps=4,
    )
    assert len(ds1) == 2 * (10 - 3 - 1)
    assert len(ds4) == 2 * (10 - 3 - 4)

    s1 = ds1[0]
    assert s1["field_history"].shape == (1, 4, 4, 3)
    assert s1["base"].shape == (1, 4, 4)
    assert s1["target"].shape == (1, 4, 4)

    s4 = ds4[0]
    assert s4["field_history"].shape == (1, 4, 4, 3)
    assert s4["base"].shape == (1, 4, 4)
    assert s4["target"].shape == (1, 4, 4, 4)
    # Check exact normalized values for window starting at trajectory 0, step 0:
    # history steps [0,1,2], base=step 2, target=steps [3,4,5,6].
    expected_base = torch.from_numpy((raw[0, 2] - 10.0) / 2.0).unsqueeze(0)
    expected_target = torch.stack(
        [torch.from_numpy((raw[0, k] - 10.0) / 2.0).unsqueeze(0) for k in range(3, 7)],
        dim=-1,
    )
    torch.testing.assert_close(s4["base"], expected_base)
    torch.testing.assert_close(s4["target"], expected_target)
    torch.testing.assert_close(s4["field_history"][..., -1], expected_base)


@pytest.mark.parametrize(
    "off_diagonal,brownian_features",
    [
        ("wong_zakai", "shifted_legendre"),
        ("wong_zakai_imf", "shifted_legendre"),
        ("progressive_self_distillation", "shifted_legendre"),
        ("progressive_self_distillation", "local"),
    ],
)
def test_map_trainer_end_to_end_unified_horizon(tmp_path, off_diagonal, brownian_features):
    torch.manual_seed(12)
    horizon_steps = 4
    len_history = 2
    raw = np.random.default_rng(12).standard_normal((2, 10, 8, 8)).astype(np.float32)
    np.savez(tmp_path / "data.npz", state=raw)
    dataset = StochasticNavierStokesDataset(
        paths=[str(tmp_path)],
        files=["data.npz"],
        len_field_history=len_history,
        horizon_steps=horizon_steps,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    net = MapConditionedNetwork(small_unet(len_field_history=len_history), path_channels=4)
    model = make_ito_model(
        horizon_steps=horizon_steps,
        gamma=0.4,
        brownian_features=brownian_features,
        num_path_features=4,
        network=net,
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
        checkpoint_dir=str(tmp_path / f"ckpt_{off_diagonal}_{brownian_features}"),
        off_diagonal=off_diagonal,
        diagonal_epochs=0,
        warmup_epochs=0,
        max_train_batches=2,
        max_val_batches=1,
    )
    history = trainer.train()
    assert len(history) == 1
    row = history[0]
    assert math.isfinite(row["train_loss"])
    assert math.isfinite(row["train_diagonal_loss"])
    assert math.isfinite(row["train_off_diagonal_loss"])
    assert math.isfinite(row["val_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert any(
        not torch.equal(a, b) for a, b in zip(ema_before, trainer.ema_model.parameters())
    )


def test_sample_and_sample_trajectory_unified_horizon_shapes_and_shared_path():
    L = 4
    # 1. Deterministic constant velocity: G = 0.8 (normalized time velocity),
    #    so each lead cell [k/4, (k+1)/4] adds 0.8 / 4 = 0.2, full horizon adds 0.8.
    det_model = make_ito_model(
        horizon_steps=L,
        gamma=0.0,
        brownian_features="shifted_legendre",
        network=ConstantVelocity(0.8),
    )
    history = torch.stack([torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)], dim=-1)
    jump = det_model.sample(history, batch_size=2, num_steps=1)
    assert jump.shape == (2, 1, 4, 4)
    torch.testing.assert_close(jump, torch.full((2, 1, 4, 4), 1.8))

    # Macro-block rollout across 1 full block (4 leads) + 1 partial block (2 leads) = 8 total.
    traj = det_model.sample_trajectory(
        history, batch_size=2, num_steps=1, num_physical_steps=8
    )
    assert traj.shape == (2, 1, 4, 4, 8)
    expected_steps = torch.tensor([0.0, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]).expand_as(traj)
    torch.testing.assert_close(traj, expected_steps)

    # 2. Stochastic shared-path consistency: 1-NFE jump vs L-step vs 2L-step on one shared path.
    stoch_model = make_ito_model(
        horizon_steps=L,
        gamma=0.6,
        brownian_features="shifted_legendre",
        network=ConstantVelocity(0.8),
    )
    x0 = history[..., -1].expand(2, 1, 4, 4)
    shared_path = stoch_model.make_brownian_path(x0, generator=torch.Generator().manual_seed(13))
    out_1 = stoch_model.sample(history, batch_size=2, num_steps=1, brownian_path=shared_path)
    out_4 = stoch_model.sample(history, batch_size=2, num_steps=4, brownian_path=shared_path)
    out_8 = stoch_model.sample(history, batch_size=2, num_steps=8, brownian_path=shared_path)
    torch.testing.assert_close(out_1, out_4, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_1, out_8, rtol=1e-5, atol=1e-5)

    # 3. Verify sample_trajectory creates exactly ONE shared path per macro-block
    #    and emits knot states consistent with that path.
    created_paths = []
    orig_make = stoch_model.make_brownian_path

    def spy_make(x, generator=None):
        p = orig_make(x, generator)
        created_paths.append(p)
        return p

    stoch_model.make_brownian_path = spy_make
    traj_stoch = stoch_model.sample_trajectory(
        history,
        batch_size=2,
        num_steps=2,
        num_physical_steps=8,
        generator=torch.Generator().manual_seed(29),
    )
    assert traj_stoch.shape == (2, 1, 4, 4, 8)
    assert len(created_paths) == 2  # 4 leads in block 1 + 2 leads in block 2.
    assert all(p.num_leads == L for p in created_paths)

    # Block 1 knot states k=1..4 must match y_0 + (k/L)*v + M(k/L) on created_paths[0].
    p0 = created_paths[0]
    y0 = traj_stoch[..., 1]
    for k in range(1, L + 1):
        expected_k = y0 + (k / L) * 0.8 + p0.value(k / L)
        torch.testing.assert_close(traj_stoch[..., 1 + k], expected_k, rtol=1e-5, atol=1e-5)

    # Block 2 knot states k=1..2 must match y_4 + (k/L)*v + M(k/L) on created_paths[1].
    p1 = created_paths[1]
    y4 = traj_stoch[..., 1 + L]
    for k in range(1, 3):
        expected_k = y4 + (k / L) * 0.8 + p1.value(k / L)
        torch.testing.assert_close(traj_stoch[..., 1 + L + k], expected_k, rtol=1e-5, atol=1e-5)


def test_sample_return_field_history_rejected_for_unified_horizon_only():
    history = torch.randn(2, 1, 4, 4, 3)
    single_lead = make_ito_model(horizon_steps=1, gamma=0.0)
    out, next_hist = single_lead.sample(history, return_field_history=True)
    assert out.shape == (2, 1, 4, 4)
    assert next_hist.shape == history.shape

    multi_lead = make_ito_model(horizon_steps=4, gamma=0.0)
    with pytest.raises(ValueError, match="return_field_history"):
        multi_lead.sample(history, return_field_history=True)


def test_evaluate_model_unified_horizon_macro_blocks_and_lead_alignment():
    from scisi.bin.main_map_model_test import evaluate_model

    class _TinyEvalDataset:
        len_field_history = 2

        def __init__(self, future_base=100.0):
            # History [0, 1], then 6 future leads [100, 200, 300, 400, 500, 600].
            self.values = torch.tensor(
                [0.0, 1.0] + [future_base * k for k in range(1, 7)]
            )

        def __len__(self):
            return 1

        def __getitem__(self, _index):
            return {"x": self.values.expand(1, 4, 4, -1).clone()}

    # Velocity = 4.0 over normalized [0, 1] with horizon_steps = 4 => +1.0 per physical lead.
    model = make_ito_model(
        horizon_steps=4,
        gamma=0.0,
        brownian_features="shifted_legendre",
        network=ConstantVelocity(4.0),
    )
    created_paths = []
    orig_make = model.make_brownian_path

    def spy_make(x, generator=None):
        p = orig_make(x, generator)
        created_paths.append(p)
        return p

    model.make_brownian_path = spy_make

    result = evaluate_model(
        model,
        _TinyEvalDataset(),
        None,
        num_steps=[1, 2],
        ensemble_size=2,
        origins=[2],
        forecast_horizon=6,
        device="cpu",
    )
    assert len(result["rows"]) == 12
    # Warmup (1 path) + 2 budgets * 2 macro-blocks per budget (4 leads + 2 leads) = 5 paths.
    assert len(created_paths) == 5
    for row in result["rows"]:
        lead = row["lead"]
        assert row["nfe"] == row["num_steps"]
        # Forecast at lead k is 1.0 + k; truth is 100.0 * k => exact RMSE = 100*k - (1 + k).
        assert row["rmse"] == pytest.approx(100.0 * lead - (1.0 + lead), abs=1e-5)
    assert not model.model._forward_hooks

