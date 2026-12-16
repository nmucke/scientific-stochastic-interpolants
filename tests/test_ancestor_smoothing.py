"""Ancestor smoothing tests (scisi.posterior_models.ancestor_smoothing & BaseSmoother).

Covers:
- Part 1: Section 7 acceptance benchmarks ported to PyTorch (invariants, readouts,
  multistep linear-Gaussian, square-root form, multi-lag history, correlated Q,
  high-dim localised LETKS vs perturbed, bimodal double well / Hybrid EnKPF,
  Lorenz 96 linear + arctan online s_q).
- Part 2: BaseSmoother, _pre_sample wiring, constructor validation & mutual
  exclusion, end-to-end SI/FM/DFlow posterior integration, and Hydra / YAML checks.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import scisi.posterior_models.ancestor_smoothing as asm
from scisi.likelihood_models.gaussian_likelihood import InterpolantGaussianLikelihood
from scisi.likelihood_models.observation_operators import (
    LinearObservationOperator,
    PointwiseObservationOperator,
)
from scisi.models.diffusion_model import DenoiseDiffusionModel
from scisi.models.flow_matching_model import FlowMatchingModel
from scisi.models.follmer_stochastic_interpolant import FollmerStochasticInterpolant
from scisi.models.interpolations import (
    LinearDeterministicInterpolation,
    LinearStochasticInterpolation,
    QuadraticStochasticInterpolation,
)
from scisi.posterior_models.ancestor_smoothing import (
    AncestorSmoothing,
    gaspari_cohn,
    grid_localisation,
    model_noise_obs_cov,
    model_noise_obs_var,
    periodic_chordal_dist,
    readout_dm,
    readout_fm,
    readout_si,
    shift_hybrid_enkpf,
    shift_letks,
    shift_perturbed,
    shift_sqrt,
    sqrt_transform,
    stationary_obs_cov_1d,
    stationary_obs_cov_2d,
)
from scisi.posterior_models.base_posterior import BasePosterior
from scisi.posterior_models.base_smoother import BaseSmoother
from scisi.posterior_models.dflow_posterior import DFlowPosterior
from scisi.posterior_models.diffusion_posterior import DiffusionPosterior
from scisi.posterior_models.flow_matching_posterior import (
    FlowMatchingPosterior,
    endpoint_vanishing_diffusion,
)
from scisi.posterior_models.forecast_correction import ForecastCorrection
from scisi.posterior_models.stochastic_interpolant_posterior import (
    StochasticInterpolantPosterior,
)
from scisi.posterior_models.surge_posterior import (
    SurgeFlowMatchingPosterior,
    SurgeStochasticInterpolantPosterior,
)
from scisi.posterior_models.tmpd_posterior import TMPDPosterior
from scisi.sampling.ode_solvers import euler_step
from scisi.sampling.sde_solvers import euler_maruyama_step

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def _cap_torch_threads():
    """Limit intra-op CPU threads during this module and restore on teardown."""
    prev = torch.get_num_threads()
    torch.set_num_threads(min(3, prev))
    try:
        yield
    finally:
        torch.set_num_threads(prev)


# --------------------------------------------------------------------------- #
# Part 1 helpers: float64 linear-Gaussian & Kalman reference in PyTorch
# --------------------------------------------------------------------------- #


def _gaussian_kl(mq: torch.Tensor, Sq: torch.Tensor, X: torch.Tensor) -> float:
    """KL( N(mq, Sq) || Gaussian fit of the ensemble X )."""
    mp = X.mean(dim=0)
    Sp = torch.cov(X.T)
    if Sp.ndim == 0:
        Sp = Sp.reshape(1, 1)
    Lp = torch.linalg.cholesky(Sp)
    Lq = torch.linalg.cholesky(Sq)
    diff = torch.linalg.solve_triangular(
        Lp, (mp - mq).unsqueeze(1), upper=False
    ).squeeze(1)
    tr_term = torch.sum(torch.linalg.solve_triangular(Lp, Lq, upper=False) ** 2)
    logdet_diff = 2.0 * (
        torch.log(torch.diagonal(Lp)).sum() - torch.log(torch.diagonal(Lq)).sum()
    )
    return float(0.5 * (tr_term + torch.dot(diff, diff) - mq.numel() + logdet_diff))


def _kalman_step(
    m: torch.Tensor,
    P: torch.Tensor,
    y: torch.Tensor,
    M: torch.Tensor,
    H: torch.Tensor,
    Q: torch.Tensor,
    R: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mf = M @ m
    Pf = M @ P @ M.T + Q
    S = H @ Pf @ H.T + R
    K = torch.linalg.solve(S, H @ Pf).T
    eye = torch.eye(m.shape[0], dtype=m.dtype)
    return mf + K @ (y - H @ mf), (eye - K @ H) @ Pf


class _LinearGaussian:
    """u^n = M u^{n-1} + xi, y = H u + eta; exact one-step posterior p(u^n | y, u^{n-1})."""

    def __init__(
        self,
        M: torch.Tensor,
        H: torch.Tensor,
        Q: torch.Tensor,
        R: torch.Tensor,
    ) -> None:
        self.M, self.H, self.Q, self.R = M, H, Q, R
        self.S = H @ Q @ H.T + R
        self.KQ = Q @ H.T @ torch.linalg.inv(self.S)
        eye = torch.eye(Q.shape[0], dtype=torch.float64)
        self.Lp = torch.linalg.cholesky((eye - self.KQ @ H) @ Q + 1e-14 * eye)
        self.LQ = torch.linalg.cholesky(Q)
        self.LR = torch.linalg.cholesky(R)

    def post(
        self, mu: torch.Tensor, y: torch.Tensor, gen: torch.Generator
    ) -> torch.Tensor:
        z = torch.randn(mu.shape, dtype=torch.float64, generator=gen)
        return mu + (y - mu @ self.H.T) @ self.KQ.T + z @ self.Lp.T


# --------------------------------------------------------------------------- #
# Part 1: Section 7 acceptance benchmarks
# --------------------------------------------------------------------------- #


def test_invariants():
    gen = torch.Generator().manual_seed(0)
    E, L, N, Ny = 32, 3, 12, 5
    H = torch.randn(Ny, N, dtype=torch.float64, generator=gen)
    hist = torch.randn(E, L, N, dtype=torch.float64, generator=gen)
    y = torch.randn(Ny, dtype=torch.float64, generator=gen)
    s = torch.full((Ny,), 0.7, dtype=torch.float64)
    S_full = torch.diag(s)
    pred = lambda h: h[:, -1] @ H.T  # noqa: E731
    yhat = pred(hist)

    # (a) Identical ancestors -> exact no-op across all shift forms
    same = hist[:1].repeat(E, 1, 1)
    torch.testing.assert_close(shift_sqrt(same, y, pred, s), same)
    torch.testing.assert_close(
        shift_perturbed(same, pred(same), y, s, generator=gen)[0], same
    )
    torch.testing.assert_close(shift_letks(same, pred(same), y, s)[0], same)

    # (b) S -> infinity recovers hist
    huge_s = torch.full((Ny,), 1e12, dtype=torch.float64)
    torch.testing.assert_close(
        shift_sqrt(hist, y, pred, huge_s), hist, rtol=0.0, atol=1e-6
    )

    # (c) sqrt_transform gives W = W.T and W @ 1 = 1
    T = sqrt_transform(yhat - yhat.mean(dim=0), s, y - yhat.mean(dim=0))
    wbar = T.mean(dim=1) - 1.0 / E
    W = T - wbar[:, None]
    torch.testing.assert_close(W, W.T, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        W.sum(dim=1), torch.ones(E, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )

    # (d) 1D vs 2D diagonal S agree across shift_sqrt, shift_letks, shift_perturbed
    a_1d = shift_sqrt(hist, y, pred, s)
    a_2d = shift_sqrt(hist, y, pred, S_full)
    l_1d, _ = shift_letks(hist, yhat, y, s, rho_xy=None)
    l_2d, _ = shift_letks(hist, yhat, y, S_full, rho_xy=None)
    p_1d, _ = shift_perturbed(
        hist, yhat, y, s, generator=torch.Generator().manual_seed(11)
    )
    p_2d, _ = shift_perturbed(
        hist, yhat, y, S_full, generator=torch.Generator().manual_seed(11)
    )
    torch.testing.assert_close(a_1d, a_2d)
    torch.testing.assert_close(a_1d, l_1d)
    torch.testing.assert_close(a_1d, l_2d)
    torch.testing.assert_close(p_1d, p_2d)

    # (e) Centered shift_perturbed matches shift_sqrt ensemble mean on a single draw
    #     and shift reduces ensemble variance
    p1, _ = shift_perturbed(
        hist, yhat, y, S_full, generator=torch.Generator().manual_seed(1)
    )
    torch.testing.assert_close(
        a_1d[:, -1].mean(dim=0), p1[:, -1].mean(dim=0), rtol=0.0, atol=1e-12
    )
    assert a_1d[:, -1].var(dim=0, unbiased=True).sum() < hist[:, -1].var(
        dim=0, unbiased=True
    ).sum()

    # (f) Tempering temper=0.5 matches 2 * S with temper=1.0
    t_half, _ = shift_letks(hist, yhat, y, s, temper=0.5)
    s_double, _ = shift_letks(hist, yhat, y, 2.0 * s, temper=1.0)
    torch.testing.assert_close(t_half, s_double)
    torch.testing.assert_close(
        shift_sqrt(hist, y, pred, s, temper=0.5),
        shift_sqrt(hist, y, pred, 2.0 * s, temper=1.0),
    )

    # (g) readout_fm handles (E, L, N) history + mask, returns (E, N) matching m_true
    mask = torch.ones(N, dtype=torch.float64)
    mask[:3] = 0.0
    m_true = hist[:, -1] * 0.5
    v0 = lambda x, h: (h[:, -1] * 0.5) - x  # noqa: E731
    mu_fm = readout_fm(v0, hist, antithetic=True, mask=mask, generator=gen)
    assert mu_fm.shape == (E, N)
    torch.testing.assert_close(mu_fm, m_true, rtol=1e-12, atol=1e-12)

    # (h) readout_si handles interpolation=None (quadratic), QuadraticStochasticInterpolation,
    #     and LinearStochasticInterpolation
    q_val = 0.1
    m_si = 0.5 * hist[:, -1]

    def b_quad(x: torch.Tensor, h: torch.Tensor, tau: float) -> torch.Tensor:
        u_prev = h[:, -1]
        al, be, ga = 1.0 - tau, tau**2, 1.0 - tau
        V = be**2 * q_val + tau * ga**2
        return (
            -u_prev
            + 2.0 * tau * m_si
            + (be * 2.0 * tau * q_val - tau * ga) / V * (x - (al * u_prev + be * m_si))
        )

    mu_quad_none = readout_si(
        b_quad,
        hist,
        tau0=0.2,
        antithetic=True,
        interpolation=None,
        generator=torch.Generator().manual_seed(7),
    )
    mu_quad_cls = readout_si(
        b_quad,
        hist,
        tau0=0.2,
        antithetic=True,
        interpolation=QuadraticStochasticInterpolation(gamma_multiplier=1.0),
        generator=torch.Generator().manual_seed(7),
    )
    assert mu_quad_none.shape == (E, N)
    torch.testing.assert_close(mu_quad_none, mu_quad_cls, rtol=1e-12, atol=1e-12)

    # LinearStochasticInterpolation with zero-noise exact drift recovers m_si exactly
    lin_interp = LinearStochasticInterpolation(gamma_multiplier=1.0)

    def b_lin_det(x: torch.Tensor, h: torch.Tensor, tau: float) -> torch.Tensor:
        u_prev = h[:, -1]
        # For q = 0: X_t = (1-t) u_prev + t m_si + (1-t) sqrt(t) Z,
        # so E[sqrt(t) Z | X_t = x] = (x - (1-t) u_prev - t m_si) / (1 - t),
        # and b = m_si - u_prev - (x - (1-t) u_prev - t m_si) / (1 - t).
        return (m_si - u_prev) - (x - (1.0 - tau) * u_prev - tau * m_si) / (1.0 - tau)

    mu_lin = readout_si(
        b_lin_det,
        hist,
        tau0=0.25,
        antithetic=True,
        interpolation=lin_interp,
        generator=torch.Generator().manual_seed(7),
    )
    torch.testing.assert_close(mu_lin, m_si, rtol=1e-12, atol=1e-12)

    # (i) Gaspari-Cohn endpoints, periodic chordal taper PSD, & 1D |a - b| > period non-negativity
    assert abs(float(gaspari_cohn(torch.tensor([0.0]), 3.0)[0]) - 1.0) < 1e-12
    assert float(gaspari_cohn(torch.tensor([6.0]), 3.0)[0]) == 0.0
    pts = torch.arange(32, dtype=torch.float64)
    rho = gaspari_cohn(periodic_chordal_dist(pts, pts, 32.0), 12.0)
    assert float(torch.linalg.eigvalsh(rho).min()) >= -1e-12

    period = 10.0
    a_wrap = torch.tensor([0.0, 2.5, -13.0], dtype=torch.float64)
    b_wrap = torch.tensor([13.0, 27.5, 35.0], dtype=torch.float64)
    d_wrap = periodic_chordal_dist(a_wrap, b_wrap, period)
    assert (d_wrap >= 0.0).all()
    torch.testing.assert_close(
        d_wrap,
        periodic_chordal_dist(a_wrap % period, b_wrap % period, period),
        rtol=1e-12,
        atol=1e-12,
    )

    # (i2) Vectorized 1D vs 2D diagonal S agreement in localised shift_letks,
    #      including a site with zero active sensors and a non-binary mask
    rho_loc = gaspari_cohn(
        periodic_chordal_dist(
            torch.arange(N, dtype=torch.float64),
            torch.linspace(0.0, float(N - 1), Ny, dtype=torch.float64),
            float(N),
        ),
        3.0,
    )
    rho_loc = rho_loc.clone()
    rho_loc[0, :] = 0.0  # site 0 has zero active sensors
    nonbinary_mask = torch.linspace(0.0, 1.0, N, dtype=torch.float64)
    nonbinary_mask[1] = 0.0
    nonbinary_mask[2] = 0.5
    nonbinary_mask[3] = 1.0
    loc_1d, _ = shift_letks(
        hist, yhat, y, s, rho_xy=rho_loc, mask=nonbinary_mask, lag_weights=[0.5, 0.0, 1.0]
    )
    loc_2d, _ = shift_letks(
        hist,
        yhat,
        y,
        S_full,
        rho_xy=rho_loc,
        mask=nonbinary_mask,
        lag_weights=[0.5, 0.0, 1.0],
    )
    torch.testing.assert_close(loc_1d, loc_2d, rtol=1e-12, atol=1e-12)
    # Zero-sensor site (0) and zero-masked site (1) are untouched
    assert torch.equal(loc_1d[:, :, 0], hist[:, :, 0])
    assert torch.equal(loc_1d[:, :, 1], hist[:, :, 1])
    # Non-binary mask scales increment linearly: site 2 (mask=0.5) moves half of unmasked
    loc_unmasked, _ = shift_letks(
        hist, yhat, y, s, rho_xy=rho_loc, mask=None, lag_weights=[0.5, 0.0, 1.0]
    )
    torch.testing.assert_close(
        loc_1d[:, :, 2] - hist[:, :, 2],
        0.5 * (loc_unmasked[:, :, 2] - hist[:, :, 2]),
        rtol=1e-12,
        atol=1e-12,
    )

    # (j) model_noise_obs_cov shrinkage, tapering, and EMA
    g_cov = torch.Generator().manual_seed(6)
    hfa = torch.randn(12, Ny, dtype=torch.float64, generator=g_cov)
    hfb = torch.randn(12, Ny, dtype=torch.float64, generator=g_cov)
    cq_raw = model_noise_obs_cov(hfa, hfb)
    cq_diag = model_noise_obs_cov(hfa, hfb, shrinkage=1.0)
    torch.testing.assert_close(cq_diag, torch.diag(cq_raw.diagonal()))
    rho_small = torch.eye(Ny, dtype=torch.float64)
    torch.testing.assert_close(
        model_noise_obs_cov(hfa, hfb, rho_yy=rho_small),
        torch.diag(cq_raw.diagonal()),
    )
    prev = torch.eye(Ny, dtype=torch.float64)
    torch.testing.assert_close(
        model_noise_obs_cov(hfa, hfb, ema_prev=prev, ema_beta=0.25),
        0.25 * prev + 0.75 * cq_raw,
    )

    # (k) stationary_obs_cov_2d is symmetric, PSD, and matches explicit 2D circular-shift average
    hy, wy = 4, 5
    ny2 = hy * wy
    g2 = torch.Generator().manual_seed(5)
    hf1 = torch.randn(10, ny2, dtype=torch.float64, generator=g2)
    hf2 = torch.randn(10, ny2, dtype=torch.float64, generator=g2)
    cov2d = stationary_obs_cov_2d(hf1, hf2, (hy, wy))
    assert cov2d.shape == (ny2, ny2)
    torch.testing.assert_close(cov2d, cov2d.T, rtol=1e-12, atol=1e-12)
    assert float(torch.linalg.eigvalsh(cov2d).min()) >= -1e-12

    # Explicit circular-shift pooling reference
    diff_2d = (hf1 - hf2).reshape(10, hy, wy)
    ref = torch.zeros((ny2, ny2), dtype=torch.float64)
    for si in range(hy):
        for sj in range(wy):
            rolled = torch.roll(diff_2d, shifts=(si, sj), dims=(1, 2)).reshape(10, ny2)
            ref += 0.5 * (rolled.T @ rolled) / 10
    ref /= ny2
    torch.testing.assert_close(cov2d, ref, rtol=1e-12, atol=1e-12)


def test_readouts():
    E = 100_000
    gen = torch.Generator().manual_seed(0)
    q = 0.1
    x0 = torch.randn(E, 1, dtype=torch.float64, generator=gen)
    m = 2.0 * torch.tanh(2.0 * x0)
    v0 = lambda x, h: m - x  # noqa: E731

    def b(x: torch.Tensor, h: torch.Tensor, tau: float) -> torch.Tensor:
        u_prev = h[:, -1] if h.ndim == 3 else h
        al, be, ga = 1.0 - tau, tau**2, 1.0 - tau
        V = be**2 * q + tau * ga**2
        return (
            -u_prev
            + 2.0 * tau * m
            + (be * 2.0 * tau * q - tau * ga) / V * (x - (al * u_prev + be * m))
        )

    def b_noisy(x: torch.Tensor, h: torch.Tensor, tau: float) -> torch.Tensor:
        u_prev = h[:, -1] if h.ndim == 3 else h
        return b(x, h, tau) + 0.05 * torch.sin(3.0 * x + 1.7 * u_prev)

    fm_err = float((readout_fm(v0, x0, antithetic=True, generator=gen) - m).abs().max())
    assert fm_err < 1e-12

    metrics = {}
    for label, kw in (
        (
            "single",
            dict(tau0=0.2, antithetic=False, shared_noise=False, tau_refine=None),
        ),
        (
            "antithetic",
            dict(tau0=0.2, antithetic=True, shared_noise=False, tau_refine=None),
        ),
        (
            "refine",
            dict(tau0=0.2, antithetic=True, shared_noise=False, tau_refine=0.5),
        ),
    ):
        err = readout_si(b, x0, generator=gen, **kw) - m
        inc = m - x0
        slope = float((err * inc).sum() / (inc**2).sum())
        nstd = float((err - slope * inc).std())
        noisy_rmse = float(
            torch.sqrt(((readout_si(b_noisy, x0, generator=gen, **kw) - m) ** 2).mean())
        )
        metrics[label] = {"noise_std": nstd, "noisy_rmse": noisy_rmse}

    assert metrics["antithetic"]["noise_std"] < 1e-12
    assert metrics["refine"]["noisy_rmse"] < 0.35 * metrics["single"]["noisy_rmse"]


def test_multistep_linear_gaussian():
    d, E, cycles, seeds = 2, 10_000, 20, 3
    eye = torch.eye(d, dtype=torch.float64)
    lg = _LinearGaussian(eye, eye, eye, eye)
    s_diag = torch.diagonal(lg.S).clone()

    res: dict[str, list[float]] = {
        "no shift": [],
        "shift (perturbed)": [],
        "iid Kalman draws": [],
    }
    for sd in range(seeds):
        r = torch.Generator().manual_seed(sd)
        u = torch.zeros(d, dtype=torch.float64)
        m = torch.zeros(d, dtype=torch.float64)
        P = torch.zeros((d, d), dtype=torch.float64)
        ys: list[torch.Tensor] = []
        ref: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(cycles):
            u = u + lg.LQ @ torch.randn(d, dtype=torch.float64, generator=r)
            y = u + torch.randn(d, dtype=torch.float64, generator=r)
            m, P = _kalman_step(m, P, y, eye, eye, lg.Q, lg.R)
            ys.append(y)
            ref.append((m, P))

        for name in res:
            g = torch.Generator().manual_seed(100 + sd)
            X = torch.zeros((E, d), dtype=torch.float64)
            ks: list[float] = []
            for n, y in enumerate(ys):
                if name == "iid Kalman draws":
                    Lref = torch.linalg.cholesky(ref[n][1])
                    X = (
                        ref[n][0]
                        + torch.randn((E, d), dtype=torch.float64, generator=g) @ Lref.T
                    )
                elif name == "no shift":
                    X = lg.post(X, y, g)
                else:
                    hist, _ = shift_perturbed(X[:, None, :], X, y, s_diag, generator=g)
                    X = lg.post(hist[:, -1], y, g)
                ks.append(_gaussian_kl(*ref[n], X))
            res[name].append(sum(ks) / len(ks))

    means = {k: sum(v) / len(v) for k, v in res.items()}
    assert means["shift (perturbed)"] < 4.0 * means["iid Kalman draws"]
    assert means["no shift"] > 3e-2


def test_sqrt_form():
    d, E, cycles = 2, 1000, 10
    eye = torch.eye(d, dtype=torch.float64)
    lg = _LinearGaussian(eye, eye, 0.05 * eye, eye)
    s_diag = torch.diagonal(lg.S).clone()

    r = torch.Generator().manual_seed(0)
    u = torch.randn(d, dtype=torch.float64, generator=r)
    m = torch.zeros(d, dtype=torch.float64)
    P = eye.clone()
    ys: list[torch.Tensor] = []
    ref: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(cycles):
        u = u + lg.LQ @ torch.randn(d, dtype=torch.float64, generator=r)
        y = u + torch.randn(d, dtype=torch.float64, generator=r)
        m, P = _kalman_step(m, P, y, eye, eye, lg.Q, lg.R)
        ys.append(y)
        ref.append((m, P))

    out: dict[str, float] = {}
    for name, ns in (("no shift", 0), ("N_s = 1", 1), ("N_s = 4", 4)):
        g = torch.Generator().manual_seed(1)
        X = torch.randn((E, d), dtype=torch.float64, generator=g)
        for y in ys:
            if ns:
                X = shift_sqrt(
                    X[:, None, :], y, lambda h: h[:, -1], s_diag, n_pseudo=ns
                )[:, -1]
            X = lg.post(X, y, g)
        out[name] = _gaussian_kl(*ref[-1], X)

    assert out["N_s = 1"] < 1e-2
    assert abs(out["N_s = 1"] - out["N_s = 4"]) < 1e-6
    assert out["no shift"] > 0.3


def test_history():
    d, E, cycles = 2, 15_000, 15
    th = 0.4
    A1 = 0.6 * torch.tensor(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]],
        dtype=torch.float64,
    )
    A2 = 0.3 * torch.eye(d, dtype=torch.float64)
    Q = 0.05 * torch.eye(d, dtype=torch.float64)
    H = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    R = 0.25 * torch.eye(1, dtype=torch.float64)

    zeros = torch.zeros((d, d), dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64)
    F = torch.cat([torch.cat([zeros, eye], dim=1), torch.cat([A2, A1], dim=1)], dim=0)
    Qz = torch.cat([torch.cat([zeros, zeros], dim=1), torch.cat([zeros, Q], dim=1)], dim=0)
    Hz = torch.cat([torch.zeros((1, d), dtype=torch.float64), H], dim=1)
    S = H @ Q @ H.T + R
    s_diag = torch.diagonal(S).clone()
    KQ = Q @ H.T @ torch.linalg.inv(S)
    Lp = torch.linalg.cholesky((eye - KQ @ H) @ Q)
    LQ = torch.linalg.cholesky(Q)

    r = torch.Generator().manual_seed(0)
    z = torch.randn(2 * d, dtype=torch.float64, generator=r)
    m = torch.zeros(2 * d, dtype=torch.float64)
    P = torch.eye(2 * d, dtype=torch.float64)
    ys: list[torch.Tensor] = []
    ref: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(cycles):
        proc = torch.cat(
            [
                torch.zeros(d, dtype=torch.float64),
                LQ @ torch.randn(d, dtype=torch.float64, generator=r),
            ]
        )
        z = F @ z + proc
        y = Hz @ z + 0.5 * torch.randn(1, dtype=torch.float64, generator=r)
        m, P = _kalman_step(m, P, y, F, Hz, Qz, R)
        ys.append(y)
        ref.append((m, P))

    mu_of = lambda h: h[:, 1] @ A1.T + h[:, 0] @ A2.T  # noqa: E731
    out: dict[str, float] = {}
    for mode, lw in (("none", None), ("last", [0.0, 1.0]), ("all", [1.0, 1.0])):
        g = torch.Generator().manual_seed(1)
        hist = torch.randn((E, 2, d), dtype=torch.float64, generator=g)
        kls: list[float] = []
        for n, y in enumerate(ys):
            if mode != "none":
                hist, _ = shift_perturbed(
                    hist, mu_of(hist) @ H.T, y, s_diag, lag_weights=lw, generator=g
                )
            mu = mu_of(hist)
            x1 = (
                mu
                + (y - mu @ H.T) @ KQ.T
                + torch.randn(mu.shape, dtype=torch.float64, generator=g) @ Lp.T
            )
            hist = torch.stack([hist[:, 1], x1], dim=1)
            if n >= 4:
                kls.append(_gaussian_kl(*ref[n], hist.reshape(E, 2 * d)))
        out[mode] = sum(kls) / len(kls)

    assert out["all"] < 2e-3
    assert out["all"] < out["last"] < out["none"]


def test_correlated_q():
    d, stride, E, cycles, burn = 32, 2, 2000, 20, 5
    obs = torch.arange(0, d, stride)
    Ny = obs.numel()
    H = torch.zeros((Ny, d), dtype=torch.float64)
    H[torch.arange(Ny), obs] = 1.0
    eye = torch.eye(d, dtype=torch.float64)
    Sh = torch.roll(eye, shifts=1, dims=0)
    M = 0.98 * (0.7 * eye + 0.3 * Sh)
    xgrid = 2.0 * math.pi * torch.arange(d, dtype=torch.float64) / d
    modes = [fn(k * xgrid) for k in (1, 2, 3) for fn in (torch.cos, torch.sin)]
    B = torch.stack(modes, dim=1) / math.sqrt(len(modes))
    Q = 0.5 * (B @ B.T) + 0.02 * eye
    R = 0.01 * torch.eye(Ny, dtype=torch.float64)
    lg = _LinearGaussian(M, H, Q, R)
    s_diag = torch.diagonal(lg.S).clone()
    r_diag = torch.diagonal(R).clone()

    r = torch.Generator().manual_seed(7)
    u = torch.randn(d, dtype=torch.float64, generator=r)
    m = torch.zeros(d, dtype=torch.float64)
    P = eye.clone()
    ys: list[torch.Tensor] = []
    ref: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(cycles):
        u = M @ u + lg.LQ @ torch.randn(d, dtype=torch.float64, generator=r)
        y = H @ u + lg.LR @ torch.randn(Ny, dtype=torch.float64, generator=r)
        m, P = _kalman_step(m, P, y, M, H, Q, R)
        ys.append(y)
        ref.append((m, P))

    HM = H @ M
    out: dict[str, float] = {}
    for name in ("diag S", "online diag m=8", "full S", "online stationary m=8"):
        g = torch.Generator().manual_seed(42)
        X = torch.randn((E, d), dtype=torch.float64, generator=g)
        kls: list[float] = []
        for n, y in enumerate(ys):
            yhat = X @ HM.T
            if name == "diag S":
                X = shift_perturbed(X[:, None, :], yhat, y, s_diag, generator=g)[0][
                    :, -1
                ]
            elif name == "online diag m=8":
                z1 = torch.randn((8, d), dtype=torch.float64, generator=g)
                z2 = torch.randn((8, d), dtype=torch.float64, generator=g)
                hf1 = (X[:8] @ M.T + z1 @ lg.LQ.T) @ H.T
                hf2 = (X[:8] @ M.T + z2 @ lg.LQ.T) @ H.T
                X = shift_perturbed(
                    X[:, None, :],
                    yhat,
                    y,
                    r_diag + model_noise_obs_var(hf1, hf2),
                    generator=g,
                )[0][:, -1]
            elif name == "full S":
                X = shift_perturbed(X[:, None, :], yhat, y, lg.S, generator=g)[0][:, -1]
            else:
                z1 = torch.randn((8, d), dtype=torch.float64, generator=g)
                z2 = torch.randn((8, d), dtype=torch.float64, generator=g)
                hf1 = (X[:8] @ M.T + z1 @ lg.LQ.T) @ H.T
                hf2 = (X[:8] @ M.T + z2 @ lg.LQ.T) @ H.T
                X = shift_perturbed(
                    X[:, None, :],
                    yhat,
                    y,
                    R + stationary_obs_cov_1d(hf1, hf2),
                    generator=g,
                )[0][:, -1]
            X = lg.post(X @ M.T, y, g)
            if n >= burn:
                kls.append(_gaussian_kl(*ref[n], X))
        out[name] = sum(kls) / len(kls)

    assert out["full S"] < 0.35 * out["diag S"]
    assert out["online stationary m=8"] < 0.4 * out["online diag m=8"]


def test_high_dim_localised():
    d, stride, E, cycles, burn, seeds, c_loc = 400, 4, 64, 30, 10, 2, 10.0
    eye = torch.eye(d, dtype=torch.float64)
    Sh = torch.roll(eye, shifts=1, dims=0)
    M = 0.98 * (0.6 * eye + 0.4 * Sh)
    obs = torch.arange(0, d, stride)
    Ny = obs.numel()
    H = torch.zeros((Ny, d), dtype=torch.float64)
    H[torch.arange(Ny), obs] = 1.0
    lg = _LinearGaussian(M, H, 0.05 * eye, 0.25 * torch.eye(Ny, dtype=torch.float64))
    s_diag = torch.diagonal(lg.S).clone()

    idx = torch.arange(d, dtype=torch.float64)
    obs_f = obs.to(torch.float64)
    rho_xy = gaspari_cohn(periodic_chordal_dist(idx, obs_f, float(d)), c_loc)
    rho_yy = gaspari_cohn(periodic_chordal_dist(obs_f, obs_f, float(d)), c_loc)

    HM = H @ M
    acc: dict[str, list[float]] = {
        "no shift": [],
        "perturbed, localised": [],
        "LETKS, localised": [],
    }
    for sd in range(seeds):
        r = torch.Generator().manual_seed(100 + sd)
        u = torch.randn(d, dtype=torch.float64, generator=r)
        m = torch.zeros(d, dtype=torch.float64)
        P = eye.clone()
        ys, ref, us = [], [], []
        for _ in range(cycles):
            u = M @ u + lg.LQ @ torch.randn(d, dtype=torch.float64, generator=r)
            y = H @ u + lg.LR @ torch.randn(Ny, dtype=torch.float64, generator=r)
            m, P = _kalman_step(m, P, y, M, H, lg.Q, lg.R)
            ys.append(y)
            ref.append(m)
            us.append(u.clone())

        for name in acc:
            g = torch.Generator().manual_seed(1000 + sd)
            X = torch.randn((E, d), dtype=torch.float64, generator=g)
            for n, y in enumerate(ys):
                if name == "perturbed, localised":
                    X = shift_perturbed(
                        X[:, None, :],
                        X @ HM.T,
                        y,
                        s_diag,
                        rho_xy=rho_xy,
                        rho_yy=rho_yy,
                        generator=g,
                    )[0][:, -1]
                elif name == "LETKS, localised":
                    X = shift_letks(X[:, None, :], X @ HM.T, y, s_diag, rho_xy=rho_xy)[
                        0
                    ][:, -1]
                X = lg.post(X @ M.T, y, g)
                if n >= burn:
                    rmse_ens = torch.sqrt(((X.mean(dim=0) - us[n]) ** 2).mean())
                    rmse_kf = torch.sqrt(((ref[n] - us[n]) ** 2).mean())
                    acc[name].append(float(rmse_ens / rmse_kf))

    out = {k: sum(v) / len(v) for k, v in acc.items()}
    assert out["perturbed, localised"] < 1.08
    assert out["LETKS, localised"] < 1.08
    assert out["LETKS, localised"] < out["no shift"] - 0.08


def test_double_well():
    E, seeds = 1000, 3
    q, r_obs = 0.1, 4.0
    f = lambda u: 2.0 * torch.tanh(2.0 * u)  # noqa: E731
    S_val = q + r_obs
    S_t = torch.tensor([S_val], dtype=torch.float64)
    ys = (0.4, 0.8, 0.6)
    KQ, C1 = q / S_val, q * r_obs / S_val

    grid = torch.linspace(-7.0, 7.0, 2801, dtype=torch.float64)
    dg = float(grid[1] - grid[0])
    Tm = torch.exp(-0.5 * (grid[:, None] - f(grid)[None, :]) ** 2 / q) / math.sqrt(
        2.0 * math.pi * q
    )
    p = torch.exp(-0.5 * grid**2) / math.sqrt(2.0 * math.pi)
    exact: list[torch.Tensor] = []
    for y in ys:
        p = (Tm @ p * dg) * torch.exp(-0.5 * (y - grid) ** 2 / r_obs)
        p = p / (p.sum() * dg)
        exact.append(p)
    sd = [
        float(torch.sqrt((grid**2 * pe).sum() * dg - ((grid * pe).sum() * dg) ** 2))
        for pe in exact
    ]
    exact_mass = [float(pe[grid > 0].sum() * dg) for pe in exact]

    def _w1(X: torch.Tensor, pe: torch.Tensor) -> float:
        cdf = torch.cumsum(pe, dim=0) * dg
        cdf = cdf / cdf[-1]
        qu = (torch.arange(X.numel(), dtype=torch.float64) + 0.5) / X.numel()
        hi = torch.searchsorted(cdf, qu).clamp(1, grid.numel() - 1)
        lo = hi - 1
        frac = ((qu - cdf[lo]) / (cdf[hi] - cdf[lo]).clamp_min(1e-300)).clamp(0.0, 1.0)
        q_exact = grid[lo] + frac * (grid[hi] - grid[lo])
        return float((torch.sort(X).values - q_exact).abs().mean())

    def _post(x0: torch.Tensor, y: float, gen: torch.Generator) -> torch.Tensor:
        z = torch.randn(x0.shape, dtype=torch.float64, generator=gen)
        return f(x0) + KQ * (y - f(x0)) + math.sqrt(C1) * z

    out: dict[str, dict[str, list[float]]] = {}
    for name in ("no shift", "EnKS (N_s = 4)", "Hybrid EnKPF (OT)"):
        W = torch.zeros((seeds, 3), dtype=torch.float64)
        Pm = torch.zeros((seeds, 3), dtype=torch.float64)
        for s_idx in range(seeds):
            g = torch.Generator().manual_seed(10 + s_idx)
            X = torch.randn(E, dtype=torch.float64, generator=g)
            for n, y in enumerate(ys):
                y_t = torch.tensor([y], dtype=torch.float64)
                if name == "EnKS (N_s = 4)":
                    X = shift_sqrt(
                        X[:, None, None], y_t, lambda h: f(h[:, -1]), S_t, n_pseudo=4
                    )[:, -1, 0]
                elif name == "Hybrid EnKPF (OT)":
                    X = shift_hybrid_enkpf(
                        X[:, None, None],
                        y_t,
                        lambda h: f(h[:, -1]),
                        S_t,
                        ess_frac=0.5,
                        generator=g,
                    )[0][:, -1, 0]
                X = _post(X, y, g)
                W[s_idx, n] = _w1(X, exact[n]) / sd[n]
                Pm[s_idx, n] = float((X > 0).to(torch.float64).mean())
        out[name] = {
            "W1/sigma": W.mean(dim=0).tolist(),
            "mass": Pm.mean(dim=0).tolist(),
        }

    assert out["EnKS (N_s = 4)"]["W1/sigma"][2] < 0.5 < out["no shift"]["W1/sigma"][2]
    assert out["Hybrid EnKPF (OT)"]["W1/sigma"][2] < 0.08
    assert abs(out["Hybrid EnKPF (OT)"]["mass"][2] - exact_mass[2]) < 0.03


def test_lorenz96():
    Nu, Fc = 16, 8.0
    n_seq, cycles, n_pf, E, e_seeds = 2, 35, 5000, 64, 2
    obs = torch.arange(0, Nu, 4)
    Ny = obs.numel()
    H = torch.zeros((Ny, Nu), dtype=torch.float64)
    H[torch.arange(Ny), obs] = 1.0
    eye = torch.eye(Nu, dtype=torch.float64)
    lg = _LinearGaussian(eye, H, eye, 4.0 * torch.eye(Ny, dtype=torch.float64))
    Sinv = torch.linalg.inv(lg.S)
    s_diag = torch.diagonal(lg.S).clone()

    def rhs(x: torch.Tensor) -> torch.Tensor:
        return (
            (torch.roll(x, -1, dims=-1) - torch.roll(x, 2, dims=-1))
            * torch.roll(x, 1, dims=-1)
            - x
            + Fc
        )

    def Phi(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        for _ in range(20):
            k1 = rhs(x)
            k2 = rhs(x + 0.005 * k1)
            k3 = rhs(x + 0.005 * k2)
            k4 = rhs(x + 0.01 * k3)
            x = x + (0.01 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x

    th_gen = torch.Generator().manual_seed(999)
    th = torch.randn((128, Nu), dtype=torch.float64, generator=th_gen)
    th = th / torch.linalg.vector_norm(th, dim=1, keepdim=True)
    lev = (torch.arange(E, dtype=torch.float64) + 0.5) / E

    def sw2(X: torch.Tensor, Rs: torch.Tensor) -> float:
        p_x = torch.sort(X @ th.T, dim=0).values
        p_r = torch.quantile(Rs @ th.T, lev, dim=0)
        return float(torch.sqrt(((p_x - p_r) ** 2).mean()))

    rho_xy = gaspari_cohn(
        periodic_chordal_dist(
            torch.arange(Nu, dtype=torch.float64), obs.to(torch.float64), float(Nu)
        ),
        4.0,
    )

    steps = {
        "no shift": lambda X, y, g: lg.post(Phi(X), y, g),
        "EnKS sqrt": lambda X, y, g: lg.post(
            Phi(
                shift_sqrt(
                    X[:, None, :], y, lambda h: Phi(h[:, -1]) @ H.T, s_diag, n_pseudo=1
                )[:, -1]
            ),
            y,
            g,
        ),
        "LETKS (c=4)": lambda X, y, g: lg.post(
            Phi(shift_letks(X[:, None, :], Phi(X) @ H.T, y, s_diag, rho_xy=rho_xy)[0][:, -1]),
            y,
            g,
        ),
    }

    acc: dict[str, list[float]] = {k: [] for k in steps}
    spin_gen = torch.Generator().manual_seed(5)
    spin = torch.randn(Nu, dtype=torch.float64, generator=spin_gen) + Fc
    for _ in range(50):
        spin = Phi(spin)

    for sq in range(n_seq):
        r = torch.Generator().manual_seed(1000 + sq)
        ubar = spin.clone()
        for _ in range(5 * (sq + 1)):
            ubar = Phi(ubar)
        u = ubar + torch.randn(Nu, dtype=torch.float64, generator=r)
        ys: list[torch.Tensor] = []
        for _ in range(cycles):
            u = Phi(u) + torch.randn(Nu, dtype=torch.float64, generator=r)
            ys.append(H @ u + 2.0 * torch.randn(Ny, dtype=torch.float64, generator=r))

        g = torch.Generator().manual_seed(2000 + sq)
        X_pf = ubar + torch.randn((n_pf, Nu), dtype=torch.float64, generator=g)
        ref: list[torch.Tensor] = []
        for y in ys:
            mu = Phi(X_pf)
            res = y - mu @ H.T
            lw = -0.5 * torch.einsum("ij,ij->i", res @ Sinv, res)
            w = torch.exp(lw - lw.max())
            w = w / w.sum()
            u0 = float(torch.rand((), dtype=torch.float64, generator=g).item())
            pos = (u0 + torch.arange(n_pf, dtype=torch.float64)) / n_pf
            idx = torch.searchsorted(torch.cumsum(w, dim=0), pos).clamp(max=n_pf - 1)
            X_pf = lg.post(mu[idx], y, g)
            perm = torch.randperm(n_pf, generator=g)[:2000]
            ref.append(X_pf[perm].clone())

        for name, fn in steps.items():
            for es in range(e_seeds):
                g = torch.Generator().manual_seed(3000 + 10 * sq + es)
                X = ubar + torch.randn((E, Nu), dtype=torch.float64, generator=g)
                vals = []
                for n, y in enumerate(ys):
                    X = fn(X, y, g)
                    vals.append(sw2(X, ref[n]))
                acc[name].append(sum(vals) / len(vals))

    out_lin = {k: sum(v) / len(v) for k, v in acc.items()}
    assert out_lin["LETKS (c=4)"] < out_lin["EnKS sqrt"] < out_lin["no shift"]

    # Arctan observation online model_noise_obs_var check (strictly < 0.75 due to compression)
    c_arc = 1.0 / 3.99
    h_arc = lambda x: torch.atan(c_arc * (x @ H.T)) / c_arc  # noqa: E731
    g_arc = torch.Generator().manual_seed(7)
    X0 = spin + torch.randn((E, Nu), dtype=torch.float64, generator=g_arc)
    mu0 = Phi(X0)
    hf1 = h_arc(mu0 + torch.randn(mu0.shape, dtype=torch.float64, generator=g_arc))
    hf2 = h_arc(mu0 + torch.randn(mu0.shape, dtype=torch.float64, generator=g_arc))
    sq_arc = model_noise_obs_var(hf1, hf2)
    assert float(sq_arc.mean()) < 0.75


# --------------------------------------------------------------------------- #
# Part 2 helpers: linear-Gaussian SI / FM / DFlow posteriors & fixtures
# --------------------------------------------------------------------------- #


def _system(d: int = 8, stride: int = 4):
    i = torch.arange(d)
    gap = (i[:, None] - i).abs()
    dist = torch.minimum(gap, d - gap).double()
    A = 0.95 * torch.roll(torch.eye(d, dtype=torch.float64), 1, dims=1)
    Q = 0.5 * torch.exp(-((dist / 1.5) ** 2)) + 1e-9 * torch.eye(d, dtype=torch.float64)
    rows = torch.arange(0, d, stride)
    return A, Q, rows, 0.25


def _selection_operator(
    d: int, rows: torch.Tensor, data_size: tuple[int, int, int] | None = None
) -> LinearObservationOperator:
    shape = (1, 1, d) if data_size is None else data_size
    op = LinearObservationOperator(
        type="random", data_size=shape, percent_obs=1.0, seed=0
    )
    op.obs_matrix = torch.eye(d)[rows]
    op.obs_indices = rows.clone()
    op.num_obs = rows.numel()
    return op


class _LikelihoodStub(nn.Module):
    def __init__(self, operator, variance: float) -> None:
        super().__init__()
        self.obs_operator = operator
        self.original_variance = float(variance)


class _SIDrift(nn.Module):
    """Closed-form SI drift for x1 | x0 ~ N(A x0, Q)."""

    def __init__(self, A: torch.Tensor, Q: torch.Tensor, g0: float = 1.0) -> None:
        super().__init__()
        q, U = torch.linalg.eigh(Q)
        self.register_buffer("A", A.float())
        self.register_buffer("q", q.float())
        self.register_buffer("U", U.float())
        self.g0 = g0
        self._device_param = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, t, field_history=None, field_cond=None, pars_cond=None):
        t4 = torch.clamp(t, 1e-4, 1 - 1e-4).reshape(t.shape[0], 1, 1, 1)
        x0 = field_history[..., -1]
        shape = x0.shape
        x0_flat = x0.reshape(shape[0], -1)
        x_flat = x.reshape(shape[0], -1)
        mu = x0_flat @ self.A.T
        t2 = t4.reshape(t.shape[0], 1)
        gamma = self.g0 * (1 - t2)
        coef = (t2 * self.q - t2 * gamma * self.g0) / (t2**2 * self.q + t2 * gamma**2)
        v = x_flat - ((1 - t2) * x0_flat + t2 * mu)
        out = (mu - x0_flat) + (coef * (v @ self.U)) @ self.U.T
        return out.reshape(shape)


class _FMVelocity(_SIDrift):
    def forward(self, x, t, field_history=None, field_cond=None, pars_cond=None):
        t4 = torch.clamp(t, 1e-4, 1 - 1e-4).reshape(t.shape[0], 1)
        x0 = field_history[..., -1]
        shape = x0.shape
        mu = x0.reshape(shape[0], -1) @ self.A.T
        x_flat = x.reshape(shape[0], -1)
        alpha = 1 - t4
        cov = alpha**2 + t4**2 * self.q
        out = (
            mu
            + (((t4 * self.q - alpha) / cov) * ((x_flat - t4 * mu) @ self.U)) @ self.U.T
        )
        return out.reshape(shape)


def _real_posterior(
    kind: str,
    A: torch.Tensor,
    Q: torch.Tensor,
    op: LinearObservationOperator,
    r: float = 0.25,
    ancestor_smoothing: BaseSmoother | None = None,
    forecast_correction=None,
):
    if kind == "si":
        model = FollmerStochasticInterpolant(
            interpolation=LinearStochasticInterpolation(gamma_multiplier=1.0),
            drift_model=_SIDrift(A, Q),
        )
        lik = InterpolantGaussianLikelihood(
            model=model,
            obs_operator=op,
            variance=r,
            likelihood_mode="inflated",
            model_class="si",
        )
        post = StochasticInterpolantPosterior(
            model=model,
            likelihood_model=lik,
            forecast_correction=forecast_correction,
            ancestor_smoothing=ancestor_smoothing,
        )
        return post, euler_maruyama_step

    model = FlowMatchingModel(
        interpolation=LinearDeterministicInterpolation(),
        drift_model=_FMVelocity(A, Q),
    )
    lik = InterpolantGaussianLikelihood(
        model=model,
        obs_operator=op,
        variance=r,
        likelihood_mode="inflated",
        model_class="fm",
    )
    if kind == "fm_ode":
        post = FlowMatchingPosterior(
            model=model,
            likelihood_model=lik,
            forecast_correction=forecast_correction,
            ancestor_smoothing=ancestor_smoothing,
        )
        return post, euler_step

    g = endpoint_vanishing_diffusion(model.interpolation)
    post = FlowMatchingPosterior(
        model=model,
        likelihood_model=lik,
        diffusion_term=g,
        forecast_correction=forecast_correction,
        ancestor_smoothing=ancestor_smoothing,
    )
    return post, euler_maruyama_step


def _trajectory(
    post: BasePosterior,
    stepper,
    d: int,
    *,
    members: int = 6,
    steps: int = 5,
    n_lags: int = 1,
    every: int = 1,
    smoother="omit",
    correction="omit",
    seed: int = 0,
    shape_hw: tuple[int, int] | None = None,
):
    torch.manual_seed(seed)
    h_dim, w_dim = (1, d) if shape_hw is None else shape_hw
    fh = torch.randn(members, 1, h_dim, w_dim, n_lags)
    base = fh[..., -1].clone()
    m = post.likelihood_model.obs_operator.num_obs
    y = torch.randn(1, m, steps)
    kw: dict = {}
    if smoother != "omit":
        kw["ancestor_smoothing"] = smoother
    if correction != "omit":
        kw["forecast_correction"] = correction
    return post.sample_trajectory(
        base=base,
        field_history=fh,
        observations=y,
        ensemble_size=members,
        batch_size=members,
        num_steps=6,
        num_physical_steps=steps,
        stepper=stepper,
        assimilate_every=every,
        **kw,
    )


@pytest.fixture(scope="module")
def lg():
    A, Q, rows, r = _system()
    return A, Q, rows, r, _selection_operator(A.shape[0], rows)


class _ShiftSmoother(BaseSmoother):
    """Minimal custom BaseSmoother shifting field_history by a constant."""

    def __init__(self, shift: float = 0.0, enabled: bool = True) -> None:
        self.shift = float(shift)
        self.enabled = bool(enabled)
        self.seen_phys_idx: list[int | None] = []
        self.seen_hist: list[torch.Tensor] = []

    def reset(self) -> None:
        super().reset()
        self.seen_phys_idx.clear()
        self.seen_hist.clear()

    def apply(
        self,
        posterior,
        field_history: torch.Tensor,
        observations: torch.Tensor,
        num_steps: int,
        stepper,
        field_cond=None,
        pars_cond=None,
        batch_size: int = 128,
    ) -> torch.Tensor:
        self.seen_phys_idx.append(self.current_phys_idx)
        self.seen_hist.append(field_history.clone())
        return field_history + self.shift


# --------------------------------------------------------------------------- #
# Part 2: BaseSmoother, _pre_sample, validation, end-to-end & Hydra tests
# --------------------------------------------------------------------------- #


def test_custom_base_smoother_in_pre_sample_and_hydra(lg):
    import hydra
    from omegaconf import OmegaConf

    A, Q, rows, r, op = lg
    d = A.shape[0]

    # --- 1. SI posterior: _pre_sample runs BEFORE Stage 2, updates field_history AND
    #        syncs base = field_history[..., -1] across all 3 Step E locations:
    #        (i) model._compute_first_step, (ii) model.drift, (iii) likelihood_model.score ---
    si_plain, si_stepper = _real_posterior("si", A, Q, op)
    shift_val = 1.75
    custom_si = _ShiftSmoother(shift=shift_val)
    si_smooth = StochasticInterpolantPosterior(
        model=si_plain.model,
        likelihood_model=si_plain.likelihood_model,
        ancestor_smoothing=custom_si,
    )

    torch.manual_seed(3)
    fh = torch.randn(4, 1, 1, d, 2)  # L = 2 slots to verify shifted history retention
    y = torch.randn(1, rows.numel())
    expected_shifted_fh = fh + shift_val

    seen_first_step: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen_drift_fh: list[torch.Tensor] = []
    seen_lik_fh: list[torch.Tensor] = []

    orig_first = si_smooth.model._compute_first_step
    orig_drift = si_smooth.model.drift
    orig_score = si_smooth.likelihood_model.score

    def spy_first(*a, **kw):
        seen_first_step.append((kw["base"].clone(), kw["field_history"].clone()))
        return orig_first(*a, **kw)

    def spy_drift(x, t, field_history=None, *a, **kw):
        seen_drift_fh.append(field_history.clone())
        return orig_drift(x, t, field_history, *a, **kw)

    def spy_score(*a, **kw):
        seen_lik_fh.append(kw["field_history"].clone())
        return orig_score(*a, **kw)

    si_smooth.model._compute_first_step = spy_first
    si_smooth.model.drift = spy_drift
    si_smooth.likelihood_model.score = spy_score
    try:
        torch.manual_seed(0)
        out_smooth, new_fh = si_smooth.sample(
            base=fh[..., -1].clone(),
            batch_size=4,
            num_steps=4,
            field_history=fh.clone(),
            observations=y,
            stepper=si_stepper,
            return_field_history=True,
        )
    finally:
        si_smooth.model._compute_first_step = orig_first
        si_smooth.model.drift = orig_drift
        si_smooth.likelihood_model.score = orig_score

    # Location 1: _compute_first_step saw shifted base == shifted_fh[..., -1] and shifted_fh
    assert len(seen_first_step) == 1
    torch.testing.assert_close(seen_first_step[0][0], expected_shifted_fh[..., -1])
    torch.testing.assert_close(seen_first_step[0][1], expected_shifted_fh)
    # Location 2: model.drift saw shifted_fh on every step (including inside likelihood)
    assert len(seen_drift_fh) >= 4
    for fh_seen in seen_drift_fh:
        torch.testing.assert_close(fh_seen, expected_shifted_fh)
    # Location 3: likelihood_model.score saw shifted_fh on every guided step
    assert len(seen_lik_fh) == 3
    for fh_seen in seen_lik_fh:
        torch.testing.assert_close(fh_seen, expected_shifted_fh)
    # Returned field_history retains the shifted earlier slot(s) and appends out_smooth
    torch.testing.assert_close(new_fh[..., 0], expected_shifted_fh[..., 1])
    assert torch.equal(new_fh[..., 1], out_smooth)

    # Identical to manually pre-shifting before calling plain SI sample
    torch.manual_seed(0)
    out_manual = si_plain.sample(
        base=expected_shifted_fh[..., -1].clone(),
        batch_size=4,
        num_steps=4,
        field_history=expected_shifted_fh.clone(),
        observations=y,
        stepper=si_stepper,
    )
    torch.testing.assert_close(out_smooth, out_manual)

    # --- 2. FM posterior: leaves base as N(0, I) while shifting field_history ---
    fm_plain, fm_stepper = _real_posterior("fm_ode", A, Q, op)
    custom_fm = _ShiftSmoother(shift=shift_val)
    fm_smooth = FlowMatchingPosterior(
        model=fm_plain.model,
        likelihood_model=fm_plain.likelihood_model,
        ancestor_smoothing=custom_fm,
    )
    fm_init_plain: list[torch.Tensor] = []
    fm_init_smooth: list[tuple[torch.Tensor, torch.Tensor]] = []

    orig_fm_drift = fm_plain.model.drift

    def record_plain(x, t, field_history=None, *a, **kw):
        if not fm_init_plain:
            fm_init_plain.append(x.clone())
        return orig_fm_drift(x, t, field_history, *a, **kw)

    def record_smooth(x, t, field_history=None, *a, **kw):
        if not fm_init_smooth:
            fm_init_smooth.append((x.clone(), field_history.clone()))
        return orig_fm_drift(x, t, field_history, *a, **kw)

    fm_plain.model.drift = record_plain
    try:
        torch.manual_seed(5)
        plain_fm_out = fm_plain.sample(
            base=None,
            batch_size=4,
            num_steps=4,
            field_history=fh.clone(),
            observations=y,
            stepper=fm_stepper,
        )
    finally:
        fm_plain.model.drift = orig_fm_drift

    fm_smooth.model.drift = record_smooth
    try:
        torch.manual_seed(5)
        smooth_fm_out, smooth_fm_fh = fm_smooth.sample(
            base=None,
            batch_size=4,
            num_steps=4,
            field_history=fh.clone(),
            observations=y,
            stepper=fm_stepper,
            return_field_history=True,
        )
    finally:
        fm_smooth.model.drift = orig_fm_drift

    # FM base at tau=0 is the exact same N(0, I) draw (NOT overwritten by field_history)
    assert torch.equal(fm_init_smooth[0][0], fm_init_plain[0])
    torch.testing.assert_close(fm_init_smooth[0][1], expected_shifted_fh)
    assert not torch.equal(smooth_fm_out, plain_fm_out)
    torch.testing.assert_close(smooth_fm_fh[..., 0], expected_shifted_fh[..., 1])

    # --- 3. sample_trajectory records unshifted filtering estimate BEFORE shifting for next step ---
    custom_traj = _ShiftSmoother(shift=shift_val)
    si_traj = StochasticInterpolantPosterior(
        model=si_plain.model,
        likelihood_model=si_plain.likelihood_model,
        ancestor_smoothing=custom_traj,
    )
    traj = _trajectory(si_traj, si_stepper, d, members=4, steps=4, n_lags=1, seed=2)
    assert custom_traj.seen_phys_idx == [1, 2, 3]
    # At step k (k=1,2,3), smoother received the unshifted filtering state traj[..., k - 1],
    # and traj[..., k - 1] was NOT retroactively overwritten by the shift for step k.
    for k in range(3):
        torch.testing.assert_close(custom_traj.seen_hist[k][..., -1], traj[..., k])
    # And the seed state traj[..., 0] is unshifted, whereas step 1 started from traj[..., 0] + shift
    assert not torch.allclose(custom_traj.seen_hist[1][..., -1], traj[..., 0] + shift_val)

    # --- 4. Disabled custom smoother is a bit-for-bit no-op ---
    disabled = _ShiftSmoother(shift=shift_val, enabled=False)
    si_off = StochasticInterpolantPosterior(
        model=si_plain.model,
        likelihood_model=si_plain.likelihood_model,
        ancestor_smoothing=disabled,
    )
    torch.manual_seed(0)
    plain_ref = si_plain.sample(
        base=fh[..., -1].clone(),
        batch_size=4,
        num_steps=4,
        field_history=fh.clone(),
        observations=y,
        stepper=si_stepper,
    )
    rng_after_ref = torch.rand(3)
    torch.manual_seed(0)
    off_out = si_off.sample(
        base=fh[..., -1].clone(),
        batch_size=4,
        num_steps=4,
        field_history=fh.clone(),
        observations=y,
        stepper=si_stepper,
    )
    assert torch.equal(off_out, plain_ref)
    assert torch.equal(torch.rand(3), rng_after_ref)
    assert not disabled.seen_hist

    # --- 5. Hydra instantiation of custom BaseSmoother ---
    cfg = OmegaConf.create(
        {
            "_target_": "scisi.posterior_models.stochastic_interpolant_posterior.StochasticInterpolantPosterior",
            "ancestor_smoothing": {
                "_target_": f"{_ShiftSmoother.__module__}.{_ShiftSmoother.__qualname__}",
                "shift": shift_val,
            },
        }
    )
    post_hydra = hydra.utils.instantiate(
        cfg, model=si_plain.model, likelihood_model=si_plain.likelihood_model
    )
    assert isinstance(post_hydra.ancestor_smoothing, _ShiftSmoother)
    torch.manual_seed(0)
    hydra_out = post_hydra.sample(
        base=fh[..., -1].clone(),
        batch_size=4,
        num_steps=4,
        field_history=fh.clone(),
        observations=y,
        stepper=si_stepper,
    )
    torch.testing.assert_close(hydra_out, out_manual)


def test_constructor_validation_and_mutual_exclusion(lg):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    si_post, si_stepper = _real_posterior("si", A, Q, op)
    fm_post, fm_stepper = _real_posterior("fm_ode", A, Q, op)
    diff_post = DiffusionPosterior(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        diffusion_term=lambda t: torch.zeros_like(t),
    )
    dflow_post = DFlowPosterior(
        model=fm_post.model,
        likelihood_model=_LikelihoodStub(op, r),
        num_optim_steps=1,
        ode_steps=2,
        burn=0,
    )

    class _StubTMPDLik(nn.Module):
        def guided_terms(self, **kw):  # pragma: no cover - signature check only
            return {}

    tmpd_post = TMPDPosterior(
        model=fm_post.model,
        likelihood_model=_StubTMPDLik(),
        diffusion_term=lambda t: torch.ones_like(t),
    )

    # Default ancestor_smoothing is None across SI, FM, Diffusion, DFlow, TMPD
    for p in (si_post, fm_post, diff_post, dflow_post, tmpd_post):
        assert p.ancestor_smoothing is None

    sm = AncestorSmoothing(
        enabled=True, shift_form="letks", s_model="online_diag", forecast_num_steps=2, seed=0
    )
    corr = ForecastCorrection(enabled=True, forecast_num_steps=2, forecast_seed=0)

    # All 5 supported posteriors accept ancestor_smoothing in __init__
    for p in (
        StochasticInterpolantPosterior(
            model=si_post.model, likelihood_model=si_post.likelihood_model, ancestor_smoothing=sm
        ),
        FlowMatchingPosterior(
            model=fm_post.model, likelihood_model=fm_post.likelihood_model, ancestor_smoothing=sm
        ),
        DiffusionPosterior(
            model=fm_post.model,
            likelihood_model=fm_post.likelihood_model,
            diffusion_term=lambda t: torch.zeros_like(t),
            ancestor_smoothing=sm,
        ),
        DFlowPosterior(
            model=fm_post.model,
            likelihood_model=_LikelihoodStub(op, r),
            num_optim_steps=1,
            ode_steps=2,
            burn=0,
            ancestor_smoothing=sm,
        ),
        TMPDPosterior(
            model=fm_post.model,
            likelihood_model=_StubTMPDLik(),
            diffusion_term=lambda t: torch.ones_like(t),
            ancestor_smoothing=sm,
        ),
    ):
        assert p.ancestor_smoothing is sm

    # Fail-fast NotImplementedError on resample=True and SURGE posteriors
    with pytest.raises(NotImplementedError):
        StochasticInterpolantPosterior(
            model=si_post.model,
            likelihood_model=si_post.likelihood_model,
            resample=True,
            ancestor_smoothing=sm,
        )
    with pytest.raises(NotImplementedError):
        SurgeStochasticInterpolantPosterior(
            model=si_post.model,
            obs_operator=op,
            variance=r,
            likelihood_model=si_post.likelihood_model,
            ancestor_smoothing=sm,
        )
    with pytest.raises(NotImplementedError):
        SurgeFlowMatchingPosterior(
            model=fm_post.model,
            obs_operator=op,
            variance=r,
            likelihood_model=fm_post.likelihood_model,
            diffusion_term=lambda t: torch.ones_like(t),
            ancestor_smoothing=sm,
        )

    # Fail-fast TypeError for non-BaseSmoother object
    for bad in ("not_a_smoother", {"enabled": True}, corr):
        with pytest.raises(TypeError):
            FlowMatchingPosterior(
                model=fm_post.model,
                likelihood_model=fm_post.likelihood_model,
                ancestor_smoothing=bad,  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError):
        _trajectory(fm_post, fm_stepper, d, steps=2, smoother="bad")  # type: ignore[arg-type]

    # Validation of AncestorSmoothing parameters & incompatible combinations
    loc = grid_localisation((1, 1, d), radius=2.0, periodic=True)
    with pytest.raises(ValueError):
        AncestorSmoothing(shift_form="unknown")
    with pytest.raises(ValueError):
        AncestorSmoothing(s_model="unknown")
    with pytest.raises(ValueError):
        AncestorSmoothing(temper=0.0)
    with pytest.raises(ValueError, match="localisation"):
        AncestorSmoothing(shift_form="sqrt", localisation=loc)
    with pytest.raises(ValueError, match="n_pseudo"):
        AncestorSmoothing(shift_form="letks", n_pseudo=2)
    with pytest.raises(ValueError, match="n_pseudo"):
        AncestorSmoothing(shift_form="perturbed", n_pseudo=2)
    with pytest.raises(ValueError, match="gain"):
        AncestorSmoothing(shift_form="letks", gain=0.5)
    with pytest.raises(ValueError, match="gain"):
        AncestorSmoothing(shift_form="sqrt", gain=0.5)
    with pytest.raises(ValueError, match="sq_known"):
        StochasticInterpolantPosterior(
            model=si_post.model,
            likelihood_model=si_post.likelihood_model,
            ancestor_smoothing=AncestorSmoothing(s_model="known", sq_known=None),
        )

    # Validation in standalone shift functions (temper <= 0, n_pseudo < 1)
    h_small = torch.randn(4, 1, 3, dtype=torch.float64)
    yh_small = h_small[:, -1, :2]
    y_small = torch.zeros(2, dtype=torch.float64)
    s_small = torch.ones(2, dtype=torch.float64)
    for bad_temper in (0.0, -0.5):
        with pytest.raises(ValueError, match="temper"):
            shift_perturbed(h_small, yh_small, y_small, s_small, temper=bad_temper)
        with pytest.raises(ValueError, match="temper"):
            shift_letks(h_small, yh_small, y_small, s_small, temper=bad_temper)
        with pytest.raises(ValueError, match="temper"):
            shift_sqrt(
                h_small, y_small, lambda h: h[:, -1, :2], s_small, temper=bad_temper
            )
    with pytest.raises(ValueError, match="n_pseudo"):
        shift_sqrt(h_small, y_small, lambda h: h[:, -1, :2], s_small, n_pseudo=0)

    # Custom BasePosterior overriding _post_step without a resample attribute is rejected
    class _CustomPostStep(BasePosterior):
        def _one_step(self, *a, **k):  # pragma: no cover
            raise NotImplementedError

        def _post_step(self, base, observations, t, field_history, dt):
            return base, field_history

    with pytest.raises(NotImplementedError):
        _CustomPostStep(
            model=fm_post.model,
            likelihood_model=fm_post.likelihood_model,
            diffusion_term=lambda t: torch.zeros_like(t),
            gaussian_base=True,
            ancestor_smoothing=sm,
        )
    custom_post_step = _CustomPostStep(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        diffusion_term=lambda t: torch.zeros_like(t),
        gaussian_base=True,
    )
    with pytest.raises(NotImplementedError):
        sm.check_supported(custom_post_step)

    # Mutual exclusion: BOTH enabled raises ValueError
    # (a) in __init__
    with pytest.raises(ValueError, match="must not both be enabled"):
        FlowMatchingPosterior(
            model=fm_post.model,
            likelihood_model=fm_post.likelihood_model,
            forecast_correction=corr,
            ancestor_smoothing=sm,
        )

    # (b) via attribute mutation before sample()
    fm_mut, fm_step = _real_posterior("fm_ode", A, Q, op)
    fm_mut.forecast_correction = corr
    fm_mut.ancestor_smoothing = sm
    fh = torch.randn(4, 1, 1, d, 1)
    y = torch.randn(1, rows.numel())
    with pytest.raises(ValueError, match="must not both be enabled"):
        fm_mut.sample(
            base=None,
            batch_size=4,
            num_steps=2,
            field_history=fh,
            observations=y,
            stepper=fm_step,
        )

    # (c) via sample_trajectory(..., ancestor_smoothing=sm) override, restoring previous attr
    fm_with_fc = FlowMatchingPosterior(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        forecast_correction=corr,
    )
    assert fm_with_fc.ancestor_smoothing is None
    with pytest.raises(ValueError, match="must not both be enabled"):
        _trajectory(fm_with_fc, fm_stepper, d, steps=2, smoother=sm)
    assert fm_with_fc.ancestor_smoothing is None
    assert fm_with_fc.forecast_correction is corr

    # Symmetric: sample_trajectory(..., forecast_correction=corr) when smoother is active
    fm_with_sm = FlowMatchingPosterior(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        ancestor_smoothing=sm,
    )
    with pytest.raises(ValueError, match="must not both be enabled"):
        _trajectory(fm_with_sm, fm_stepper, d, steps=2, correction=corr)
    assert fm_with_sm.forecast_correction is None
    assert fm_with_sm.ancestor_smoothing is sm

    # Allowed when one is enabled=False and the other is enabled=True
    sm_off = AncestorSmoothing(enabled=False)
    fc_off = ForecastCorrection(enabled=False)
    p1 = FlowMatchingPosterior(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        forecast_correction=corr,
        ancestor_smoothing=sm_off,
    )
    p2 = FlowMatchingPosterior(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        forecast_correction=fc_off,
        ancestor_smoothing=sm,
    )
    assert torch.isfinite(_trajectory(p1, fm_stepper, d, steps=2)).all()
    assert torch.isfinite(_trajectory(p2, fm_stepper, d, steps=2)).all()

    # Subclass overriding sample() without calling _pre_sample raises in sample_trajectory
    class _NoPreSample(BasePosterior):
        def _one_step(self, *a, **k):  # pragma: no cover
            raise NotImplementedError

        def sample(
            self,
            base,
            batch_size,
            num_steps,
            field_history,
            observations,
            field_cond=None,
            pars_cond=None,
            stepper=None,
            return_field_history=False,
        ):
            x = field_history[..., -1].clone()
            if return_field_history:
                return x, torch.cat([field_history[..., 1:], x.unsqueeze(-1)], dim=-1)
            return x

    no_hook = _NoPreSample(
        model=fm_post.model,
        likelihood_model=fm_post.likelihood_model,
        diffusion_term=lambda t: torch.zeros_like(t),
        gaussian_base=True,
    )
    with pytest.raises(NotImplementedError, match="_pre_sample"):
        _trajectory(no_hook, fm_stepper, d, steps=2, smoother=sm)


@pytest.mark.parametrize("kind", ["si", "fm_ode", "dm_sde"])
@pytest.mark.parametrize("every", [1, 2])
def test_ancestor_smoothing_off_is_bit_for_bit_noop(lg, kind, every):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    post, stepper = _real_posterior(kind, A, Q, op)
    ref = _trajectory(post, stepper, d, steps=5, every=every)
    rng_after_ref = torch.rand(3)
    for off in (None, AncestorSmoothing(enabled=False)):
        out = _trajectory(post, stepper, d, steps=5, every=every, smoother=off)
        assert torch.equal(out, ref)
        assert torch.equal(torch.rand(3), rng_after_ref)


@pytest.mark.parametrize("kind", ["si", "fm_ode", "dm_sde"])
@pytest.mark.parametrize("shift_form", ["letks", "perturbed", "sqrt"])
def test_ancestor_smoothing_shift_forms_and_diagnostics(lg, kind, shift_form):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    post, stepper = _real_posterior(kind, A, Q, op)
    loc = grid_localisation((1, 1, d), radius=2.5, periodic=True)
    mask = torch.ones(1, 1, d)
    mask[..., 0] = 0.0
    sm = AncestorSmoothing(
        enabled=True,
        shift_form=shift_form,
        s_model="online_cov",
        n_noise_members=4,
        n_pseudo=2 if shift_form == "sqrt" else 1,
        readout_tau_refine=0.5 if kind == "si" else None,
        localisation=None if shift_form == "sqrt" else loc,
        mask=mask,
        lag_weights=[0.5, 1.0],
        forecast_num_steps=2,
        seed=7,
    )
    # steps=5, n_lags=2, every=2 -> assimilated phys_idx: [2, 4]; phys_idx=3 is free-running
    traj = _trajectory(post, stepper, d, members=6, steps=5, n_lags=2, every=2, smoother=sm)
    assert traj.shape == (6, 1, 1, d, 5)
    assert torch.isfinite(traj).all()
    assert post.last_ancestor_smoothing is sm
    assert [rec["phys_idx"] for rec in sm.diagnostics.records] == [2, 4]
    diag_dict = sm.diagnostics.as_dict()
    assert set(diag_dict.keys()) == {
        "phys_idx",
        "innovation_chi2",
        "shift_over_spread",
        "spread_ratio",
    }
    assert all(len(v) == 2 for v in diag_dict.values())
    assert all(math.isfinite(v) for v in diag_dict["innovation_chi2"])
    assert all(v >= 0.0 for v in diag_dict["shift_over_spread"])
    assert all(v >= 0.0 for v in diag_dict["spread_ratio"])

    # Verify masked entry was untouched by Stage 1 apply directly
    fh = torch.randn(6, 1, 1, d, 2)
    y = torch.randn(1, rows.numel())
    shifted = sm.apply(post, fh, y, num_steps=2, stepper=stepper)
    assert torch.equal(shifted[:, :, :, 0, :], fh[:, :, :, 0, :])
    assert not torch.equal(shifted[:, :, :, 1:, :], fh[:, :, :, 1:, :])


@pytest.mark.parametrize(
    "s_model,extra_kw",
    [
        ("known", {"sq_known": torch.tensor([0.3, 0.3])}),
        ("constant", {"sq_known": 0.4}),
        ("online_diag", {"n_noise_members": 4}),
        ("online_cov", {"n_noise_members": 4, "s_shrinkage": 0.2, "s_ema_beta": 0.5}),
        ("stationary", {"n_noise_members": 4}),
    ],
)
def test_ancestor_smoothing_s_models_and_2d_stationary(lg, s_model, extra_kw):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    post, stepper = _real_posterior("si", A, Q, op)
    sm = AncestorSmoothing(
        enabled=True,
        shift_form="letks",
        s_model=s_model,
        forecast_num_steps=2,
        seed=3,
        **extra_kw,
    )
    traj = _trajectory(post, stepper, d, members=6, steps=4, every=1, smoother=sm)
    assert torch.isfinite(traj).all()
    assert [rec["phys_idx"] for rec in sm.diagnostics.records] == [1, 2, 3]

    # Also verify 2D stationary_grid_shape=(2, 2) on a 2x2 observed grid
    if s_model == "stationary":
        A4, Q4, _, r4 = _system(d=4, stride=1)
        op4 = _selection_operator(4, torch.arange(4), data_size=(1, 2, 2))
        post4, step4 = _real_posterior("fm_ode", A4, Q4, op4, r=r4)
        sm2d = AncestorSmoothing(
            enabled=True,
            shift_form="letks",
            s_model="stationary",
            stationary_grid_shape=(2, 2),
            n_noise_members=4,
            forecast_num_steps=2,
            seed=5,
        )
        traj2d = _trajectory(
            post4, step4, 4, members=6, steps=3, shape_hw=(2, 2), smoother=sm2d
        )
        assert traj2d.shape == (6, 1, 2, 2, 3) and torch.isfinite(traj2d).all()
        assert len(sm2d.diagnostics.records) == 2


def test_ancestor_smoothing_sparse_skips_free_running_and_dflow(lg):
    A, Q, rows, r, op = lg
    d = A.shape[0]

    # Sparse assimilation on SI: Stage 1 skipped on free-running steps
    post, stepper = _real_posterior("si", A, Q, op)
    sm = AncestorSmoothing(
        enabled=True,
        shift_form="letks",
        s_model="online_diag",
        n_noise_members=4,
        forecast_num_steps=2,
        seed=1,
    )
    traj = _trajectory(post, stepper, d, members=6, steps=6, every=2, smoother=sm)
    assert traj.shape == (6, 1, 1, d, 6) and torch.isfinite(traj).all()
    # Initial history length 1 -> generated phys_idx 1, 2, 3, 4, 5 -> assimilated: 1, 3, 5
    assert [rec["phys_idx"] for rec in sm.diagnostics.records] == [1, 3, 5]
    assert post._smoother_calls == 3

    # DFlowPosterior end-to-end with AncestorSmoothing
    fm, _ = _real_posterior("fm_ode", A, Q, op)
    dflow = DFlowPosterior(
        model=fm.model,
        likelihood_model=_LikelihoodStub(op, r),
        num_optim_steps=2,
        ode_steps=2,
        burn=0,
    )
    sm_dflow = AncestorSmoothing(
        enabled=True,
        shift_form="letks",
        s_model="online_diag",
        n_noise_members=4,
        seed=2,
    )
    ref_dflow = _trajectory(dflow, euler_step, d, members=6, steps=3, seed=4)
    out_dflow = _trajectory(
        dflow, euler_step, d, members=6, steps=3, seed=4, smoother=sm_dflow
    )
    assert torch.isfinite(out_dflow).all()
    assert not torch.equal(out_dflow, ref_dflow)
    assert [rec["phys_idx"] for rec in sm_dflow.diagnostics.records] == [1, 2]
    assert dflow.ancestor_smoothing is None  # restored after per-call override


def test_hydra_instantiate_and_config_yaml(lg):
    import hydra
    from omegaconf import OmegaConf

    A, Q, rows, r, op = lg
    d = A.shape[0]
    fm_post, fm_stepper = _real_posterior("fm_ode", A, Q, op)
    si_post, si_stepper = _real_posterior("si", A, Q, op)

    # 1. FlowMatchingPosterior with nested AncestorSmoothing + grid_localisation
    cfg_fm_none = OmegaConf.create(
        {
            "_target_": "scisi.posterior_models.flow_matching_posterior.FlowMatchingPosterior",
            "ancestor_smoothing": None,
        }
    )
    post_fm_none = hydra.utils.instantiate(
        cfg_fm_none, model=fm_post.model, likelihood_model=fm_post.likelihood_model
    )
    assert post_fm_none.ancestor_smoothing is None

    cfg_fm_sm = OmegaConf.create(
        {
            "_target_": "scisi.posterior_models.flow_matching_posterior.FlowMatchingPosterior",
            "ancestor_smoothing": {
                "_target_": "scisi.posterior_models.ancestor_smoothing.AncestorSmoothing",
                "shift_form": "letks",
                "s_model": "online_cov",
                "n_noise_members": 4,
                "forecast_num_steps": 2,
                "seed": 11,
                "localisation": {
                    "_target_": "scisi.posterior_models.forecast_correction.grid_localisation",
                    "shape": [1, 1, d],
                    "radius": 2.0,
                    "periodic": True,
                },
            },
        }
    )
    post_fm_sm = hydra.utils.instantiate(
        cfg_fm_sm, model=fm_post.model, likelihood_model=fm_post.likelihood_model
    )
    assert isinstance(post_fm_sm.ancestor_smoothing, AncestorSmoothing)
    assert post_fm_sm.ancestor_smoothing.enabled
    assert post_fm_sm.ancestor_smoothing.localisation is not None

    ref_fm = _trajectory(post_fm_none, fm_stepper, d, steps=3)
    out_fm = _trajectory(post_fm_sm, fm_stepper, d, steps=3)
    assert torch.isfinite(out_fm).all() and not torch.equal(out_fm, ref_fm)
    assert len(post_fm_sm.ancestor_smoothing.diagnostics.records) == 2

    # 2. StochasticInterpolantPosterior with nested AncestorSmoothing + grid_localisation
    cfg_si_sm = OmegaConf.create(
        {
            "_target_": "scisi.posterior_models.stochastic_interpolant_posterior.StochasticInterpolantPosterior",
            "resample": False,
            "ancestor_smoothing": {
                "_target_": "scisi.posterior_models.ancestor_smoothing.AncestorSmoothing",
                "shift_form": "perturbed",
                "s_model": "online_diag",
                "n_noise_members": 4,
                "forecast_num_steps": 2,
                "seed": 13,
                "localisation": {
                    "_target_": "scisi.posterior_models.ancestor_smoothing.grid_localisation",
                    "shape": [1, 1, d],
                    "radius": 2.5,
                    "periodic": True,
                },
            },
        }
    )
    post_si_sm = hydra.utils.instantiate(
        cfg_si_sm, model=si_post.model, likelihood_model=si_post.likelihood_model
    )
    assert isinstance(post_si_sm.ancestor_smoothing, AncestorSmoothing)
    assert post_si_sm.ancestor_smoothing.shift_form == "perturbed"
    out_si = _trajectory(post_si_sm, si_stepper, d, steps=3)
    assert torch.isfinite(out_si).all()
    assert len(post_si_sm.ancestor_smoothing.diagnostics.records) == 2

    # 3. Hydra instantiate WITHOUT _convert_="all" passes OmegaConf ListConfig for
    #    sq_known (1D and 2D) and mask, and executes cleanly end-to-end
    from omegaconf import ListConfig

    mask_list = [0.0] + [1.0] * (d - 1)
    for sq_val in ([0.2, 0.3], [[0.3, 0.05], [0.05, 0.3]]):
        cfg_list = OmegaConf.create(
            {
                "_target_": "scisi.posterior_models.flow_matching_posterior.FlowMatchingPosterior",
                "ancestor_smoothing": {
                    "_target_": "scisi.posterior_models.ancestor_smoothing.AncestorSmoothing",
                    "shift_form": "letks",
                    "s_model": "known",
                    "sq_known": sq_val,
                    "mask": mask_list,
                    "seed": 17,
                },
            }
        )
        post_lc = hydra.utils.instantiate(
            cfg_list, model=fm_post.model, likelihood_model=fm_post.likelihood_model
        )
        assert isinstance(post_lc.ancestor_smoothing, AncestorSmoothing)
        assert isinstance(post_lc.ancestor_smoothing.sq_known, ListConfig)
        assert isinstance(post_lc.ancestor_smoothing.mask, ListConfig)
        out_lc = _trajectory(post_lc, fm_stepper, d, steps=3)
        assert torch.isfinite(out_lc).all()
        assert len(post_lc.ancestor_smoothing.diagnostics.records) == 2

    # 4. Config YAMLs parse cleanly, declare posterior_model.ancestor_smoothing, and
    #    any enabled preset instantiates cleanly into an AncestorSmoothing instance
    for rel in (
        "config/posterior/stochastic_navier_stokes_posterior.yaml",
        "config/posterior/flow_matching_stochastic_navier_stokes_posterior.yaml",
        "config/posterior/udales_posterior.yaml",
    ):
        cfg = OmegaConf.load(REPO_ROOT / rel)
        assert "posterior_model" in cfg
        assert "ancestor_smoothing" in cfg.posterior_model
        if cfg.posterior_model.ancestor_smoothing is not None:
            sm_inst = hydra.utils.instantiate(cfg.posterior_model.ancestor_smoothing)
            assert isinstance(sm_inst, AncestorSmoothing)


# --------------------------------------------------------------------------- #
# Part 3: Focused unit tests for DM readouts, masks, multichannel, nonlinear,
#         first-cycle broadcast, RNG/files/reset, batched 2D LETKS, non-5D, bf16
# --------------------------------------------------------------------------- #


class _DenoiseNet(nn.Module):
    """Exact Gaussian denoiser E[eps | x_t] for x_t = (1-t) eps + t x1, x1 ~ N(A x0, Q)."""

    def __init__(self, A: torch.Tensor, Q: torch.Tensor) -> None:
        super().__init__()
        q, U = torch.linalg.eigh(Q)
        self.register_buffer("A", A.float())
        self.register_buffer("q", q.float())
        self.register_buffer("U", U.float())
        self._device_param = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, t, field_history=None, field_cond=None, pars_cond=None):
        t2 = torch.clamp(t, 1e-4, 1 - 1e-4).reshape(t.shape[0], 1)
        x0 = field_history[..., -1]
        shape = x0.shape
        mu = x0.reshape(shape[0], -1) @ self.A.T
        x_flat = x.reshape(shape[0], -1)
        al = 1.0 - t2
        be = t2
        v_eig = al**2 + (be**2) * self.q
        eps_hat = ((al / v_eig) * ((x_flat - be * mu) @ self.U)) @ self.U.T
        return eps_hat.reshape(shape)


class _SimpleDiffLikelihood(nn.Module):
    """Minimal likelihood with score() + obs_operator + original_variance for DiffusionPosterior."""

    def __init__(self, op, variance: float) -> None:
        super().__init__()
        self.obs_operator = op
        self.original_variance = float(variance)

    def score(
        self,
        observations,
        x,
        t,
        field_history=None,
        field_cond=None,
        pars_cond=None,
        dt=None,
    ):
        return torch.zeros_like(x), torch.zeros(x.shape[0], device=x.device)


def test_denoise_diffusion_model_readouts_both_modes(lg):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    interp = LinearDeterministicInterpolation()

    # Exact zero-noise denoiser check via readout_dm directly
    Q_zero = torch.zeros_like(Q)
    denoise_det = _DenoiseNet(A, Q_zero)
    torch.manual_seed(0)
    fh = torch.randn(6, 1, 1, d, 2)
    mu_exact = (fh[..., -1].reshape(6, d) @ A.float().T).reshape(6, 1, 1, d)
    mu_dm = readout_dm(
        lambda x, h, tau: denoise_det(x, torch.full((x.shape[0], 1), tau), h),
        fh,
        interp,
        u_prev=fh[..., -1],
        tau0=0.25,
        antithetic=True,
        generator=torch.Generator().manual_seed(1),
    )
    torch.testing.assert_close(mu_dm, mu_exact, rtol=1e-5, atol=1e-5)

    # Mode 1: DenoiseDiffusionModel.from_flow_matching (velocity_model)
    fm_model = FlowMatchingModel(interpolation=interp, drift_model=_FMVelocity(A, Q))
    dm_vel = DenoiseDiffusionModel.from_flow_matching(
        fm_model, diffusion_term=endpoint_vanishing_diffusion(interp)
    )
    # Mode 2: DenoiseDiffusionModel with denoise_model
    dm_denoise = DenoiseDiffusionModel(
        interpolation=interp,
        denoise_model=_DenoiseNet(A, Q),
        diffusion_term=endpoint_vanishing_diffusion(interp),
    )

    y = torch.randn(1, rows.numel())
    for dm_model in (dm_vel, dm_denoise):
        lik = _SimpleDiffLikelihood(op, r)
        sm = AncestorSmoothing(
            enabled=True,
            shift_form="letks",
            s_model="online_diag",
            n_noise_members=4,
            forecast_num_steps=2,
            seed=5,
        )
        post = DiffusionPosterior(
            model=dm_model,
            likelihood_model=lik,
            diffusion_term=endpoint_vanishing_diffusion(interp),
            ancestor_smoothing=sm,
        )
        shifted = sm.apply(post, fh, y, num_steps=2, stepper=euler_maruyama_step)
        assert shifted.shape == fh.shape and torch.isfinite(shifted).all()
        assert not torch.equal(shifted, fh)
        # End-to-end sample() via DiffusionPosterior
        out = post.sample(
            base=None,
            batch_size=6,
            num_steps=3,
            field_history=fh.clone(),
            observations=y,
            stepper=euler_maruyama_step,
        )
        assert out.shape == fh[..., -1].shape and torch.isfinite(out).all()


def test_model_mask_auto_detection(tmp_path):
    h_dim, w_dim = 4, 4
    n_pix = h_dim * w_dim
    A, Q, rows, r = _system(d=n_pix, stride=2)
    op = _selection_operator(n_pix, rows, data_size=(1, h_dim, w_dim))

    # Build mask file matching BaseModel's (1, 1, H, W) mask layout
    mask_2d = np.ones((h_dim, w_dim), dtype=np.float32)
    mask_2d[:2, :2] = 0.0
    mask_path = tmp_path / "solid_mask.npz"
    np.savez(mask_path, mask=mask_2d)

    model = FlowMatchingModel(
        interpolation=LinearDeterministicInterpolation(),
        drift_model=_FMVelocity(A, Q),
        mask_path=str(mask_path),
    )
    assert model.mask.shape == (1, 1, h_dim, w_dim)
    post = FlowMatchingPosterior(
        model=model,
        likelihood_model=InterpolantGaussianLikelihood(
            model=model, obs_operator=op, variance=r, likelihood_mode="inflated", model_class="fm"
        ),
    )
    torch.manual_seed(2)
    fh = torch.randn(6, 1, h_dim, w_dim, 2)
    y = torch.randn(1, rows.numel())
    sm = AncestorSmoothing(
        enabled=True, shift_form="letks", s_model="known", sq_known=0.2, mask=None, seed=0
    )
    shifted = sm.apply(post, fh, y, num_steps=2, stepper=euler_step)
    assert torch.isfinite(shifted).all()
    # Solid cells ([:2, :2]) must be untouched; fluid cells must move
    assert torch.equal(shifted[:, :, :2, :2, :], fh[:, :, :2, :2, :])
    assert not torch.equal(shifted[:, :, 2:, 2:, :], fh[:, :, 2:, 2:, :])


def test_multichannel_grid_localisation_and_mask():
    C, H, W = 3, 4, 4
    d_total = C * H * W
    A, Q, _, r = _system(d=d_total, stride=4)
    op = LinearObservationOperator(
        type="random", data_size=(C, H, W), percent_obs=0.25, seed=0
    )
    model = FlowMatchingModel(
        interpolation=LinearDeterministicInterpolation(),
        drift_model=_FMVelocity(A, Q),
    )
    lik = InterpolantGaussianLikelihood(
        model=model, obs_operator=op, variance=r, likelihood_mode="inflated", model_class="fm"
    )
    post = FlowMatchingPosterior(model=model, likelihood_model=lik)
    loc = grid_localisation((C, H, W), radius=1.5, periodic=True)
    spatial_mask = torch.ones(H, W)
    spatial_mask[0, 0] = 0.0

    torch.manual_seed(4)
    fh = torch.randn(8, C, H, W, 2)
    y = torch.randn(1, op.num_obs)
    for form in ("letks", "perturbed"):
        sm = AncestorSmoothing(
            enabled=True,
            shift_form=form,
            s_model="online_cov",
            n_noise_members=4,
            localisation=loc,
            mask=spatial_mask,
            forecast_num_steps=2,
            seed=9,
        )
        shifted = sm.apply(post, fh, y, num_steps=2, stepper=euler_step)
        assert shifted.shape == fh.shape and torch.isfinite(shifted).all()
        # Spatial mask broadcasts across all C=3 channels: pixel (0, 0) untouched everywhere
        assert torch.equal(shifted[:, :, 0, 0, :], fh[:, :, 0, 0, :])
        assert not torch.equal(shifted[:, :, 1:, 1:, :], fh[:, :, 1:, 1:, :])


def test_nonlinear_arctan_operator_end_to_end(lg):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    nl_op = PointwiseObservationOperator(inner=op, nonlinearity="arctan", strength=1.5)
    loc = grid_localisation((1, 1, d), radius=2.5, periodic=True)

    si_lin, stepper = _real_posterior("si", A, Q, op, r=r)
    si_nl = StochasticInterpolantPosterior(
        model=si_lin.model,
        likelihood_model=_LikelihoodStub(nl_op, r),
    )

    torch.manual_seed(6)
    fh = 3.0 * torch.randn(8, 1, 1, d, 2)  # large amplitude -> strong arctan nonlinearity
    y = torch.randn(1, rows.numel())

    for form in ("letks", "perturbed"):
        sm_nl = AncestorSmoothing(
            enabled=True,
            shift_form=form,
            s_model="online_cov",
            n_noise_members=4,
            localisation=loc,
            forecast_num_steps=2,
            seed=11,
        )
        sm_lin = AncestorSmoothing(
            enabled=True,
            shift_form=form,
            s_model="online_cov",
            n_noise_members=4,
            localisation=loc,
            forecast_num_steps=2,
            seed=11,
        )
        out_nl = sm_nl.apply(si_nl, fh, y, num_steps=2, stepper=stepper)
        out_lin = sm_lin.apply(si_lin, fh, y, num_steps=2, stepper=stepper)
        assert out_nl.shape == fh.shape and torch.isfinite(out_nl).all()
        assert len(sm_nl.diagnostics.records) == 1
        assert not torch.allclose(out_nl, out_lin, atol=1e-2)


def test_first_cycle_identical_member_broadcast(lg):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    post, stepper = _real_posterior("si", A, Q, op, r=r)
    sm = AncestorSmoothing(
        enabled=True,
        shift_form="letks",
        s_model="online_diag",
        n_noise_members=4,
        forecast_num_steps=2,
        seed=3,
    )

    # Single-member field_history (1, 1, 1, d, 2) broadcast to ensemble_size=6 (scripts/posterior.py)
    torch.manual_seed(0)
    fh_single = torch.randn(1, 1, 1, d, 2)
    base_single = fh_single[..., -1].clone()
    y_traj = torch.randn(1, rows.numel(), 4)
    traj = post.sample_trajectory(
        base=base_single,
        field_history=fh_single,
        observations=y_traj,
        ensemble_size=6,
        batch_size=6,
        num_steps=4,
        num_physical_steps=4,
        stepper=stepper,
        ancestor_smoothing=sm,
    )
    assert traj.shape == (6, 1, 1, d, 4) and torch.isfinite(traj).all()
    assert len(sm.diagnostics.records) == 2
    # Cycle 1 has identical ancestors -> exact zero shift; cycle 2 has diverged members -> non-zero shift
    assert sm.diagnostics.records[0]["shift_over_spread"] == pytest.approx(0.0, abs=1e-12)
    assert sm.diagnostics.records[1]["shift_over_spread"] > 0.0

    # Also test direct sample() with batch_size=6 and single-member field_history
    post.ancestor_smoothing = AncestorSmoothing(
        enabled=True, shift_form="letks", s_model="known", sq_known=0.2, seed=3
    )
    out = post.sample(
        base=base_single.clone(),
        batch_size=6,
        num_steps=3,
        field_history=fh_single.clone(),
        observations=y_traj[:, :, 0],
        stepper=stepper,
    )
    assert out.shape == (6, 1, 1, d) and torch.isfinite(out).all()


def test_seed_reproducibility_file_loading_and_reset(lg, tmp_path):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    post, stepper = _real_posterior("fm_ode", A, Q, op, r=r)
    torch.manual_seed(1)
    fh = torch.randn(6, 1, 1, d, 2)
    y = torch.randn(1, rows.numel())

    # 1. Seed reproducibility & global RNG independence
    def _make_sm():
        return AncestorSmoothing(
            enabled=True,
            shift_form="perturbed",
            s_model="online_cov",
            n_noise_members=4,
            forecast_num_steps=2,
            seed=42,
        )

    t1 = _trajectory(post, stepper, d, members=6, steps=4, smoother=_make_sm(), seed=10)
    t2 = _trajectory(post, stepper, d, members=6, steps=4, smoother=_make_sm(), seed=10)
    assert torch.equal(t1, t2)

    torch.manual_seed(99)
    expected_next = torch.randn(10)
    torch.manual_seed(99)
    _make_sm().apply(post, fh, y, num_steps=2, stepper=stepper)
    assert torch.equal(torch.randn(10), expected_next)

    # Verify Stage 2 draws are bit-identical when Stage 1 uses forked RNG vs fixed pre-shifted tensor
    sm_seeded = _make_sm()
    pre_shifted = sm_seeded.apply(post, fh, y, num_steps=2, stepper=stepper)
    sm_seeded_fresh = _make_sm()
    post_seeded = FlowMatchingPosterior(
        model=post.model, likelihood_model=post.likelihood_model, ancestor_smoothing=sm_seeded_fresh
    )
    torch.manual_seed(77)
    out_with_sm = post_seeded.sample(
        base=None, batch_size=6, num_steps=4, field_history=fh.clone(), observations=y, stepper=stepper
    )
    torch.manual_seed(77)
    out_from_shifted = post.sample(
        base=None, batch_size=6, num_steps=4, field_history=pre_shifted.clone(), observations=y, stepper=stepper
    )
    assert torch.equal(out_with_sm, out_from_shifted)

    # 2. .npz and .pt file loading for mask and sq_known
    mask_t = torch.ones(1, 1, d, dtype=torch.float32)
    mask_t[..., 0] = 0.0
    sq_t = torch.tensor([[0.3, 0.05], [0.05, 0.25]], dtype=torch.float64)

    mask_npz = tmp_path / "mask.npz"
    mask_pt = tmp_path / "mask.pt"
    mask_pt_dict = tmp_path / "mask_dict.pt"
    np.savez(mask_npz, mask=mask_t.numpy())
    torch.save(mask_t, mask_pt)
    torch.save({"mask": mask_t}, mask_pt_dict)

    sq_npz = tmp_path / "sq.npz"
    sq_pt = tmp_path / "sq.pt"
    sq_pt_dict = tmp_path / "sq_dict.pt"
    np.savez(sq_npz, sq=sq_t.numpy())
    torch.save(sq_t, sq_pt)
    torch.save({"sq": sq_t}, sq_pt_dict)

    ref_file = AncestorSmoothing(
        enabled=True, shift_form="letks", s_model="known", sq_known=sq_t, mask=mask_t, seed=5
    ).apply(post, fh, y, num_steps=2, stepper=stepper)

    for m_src, s_src in (
        (mask_npz, sq_npz),
        (str(mask_pt), str(sq_pt)),
        (mask_pt_dict, sq_pt_dict),
    ):
        got = AncestorSmoothing(
            enabled=True, shift_form="letks", s_model="known", sq_known=s_src, mask=m_src, seed=5
        ).apply(post, fh, y, num_steps=2, stepper=stepper)
        torch.testing.assert_close(got, ref_file)
        assert torch.equal(got[:, :, :, 0, :], fh[:, :, :, 0, :])

    # 3. reset() clears _ema_sq, diagnostics, and current_phys_idx
    sm_ema = AncestorSmoothing(
        enabled=True,
        shift_form="letks",
        s_model="online_cov",
        s_ema_beta=0.8,
        n_noise_members=4,
        forecast_num_steps=2,
        seed=1,
    )
    sm_ema.current_phys_idx = 3
    sm_ema.apply(post, fh, y, num_steps=2, stepper=stepper)
    assert sm_ema._ema_sq is not None
    assert len(sm_ema.diagnostics.records) == 1
    sm_ema.reset()
    assert sm_ema._ema_sq is None
    assert sm_ema.diagnostics.records == []
    assert sm_ema.current_phys_idx is None


def test_batched_correlated_s_shift_letks_matches_scalar_reference(monkeypatch):
    gen = torch.Generator().manual_seed(123)
    E, L, N, Ny = 12, 3, 16, 10
    hist = torch.randn(E, L, N, dtype=torch.float64, generator=gen)
    yhat = torch.randn(E, Ny, dtype=torch.float64, generator=gen)
    y = torch.randn(Ny, dtype=torch.float64, generator=gen)
    # Correlated symmetric positive-definite S
    B = torch.randn(Ny, Ny, dtype=torch.float64, generator=gen)
    S_corr = 0.2 * (B @ B.T) + 0.5 * torch.eye(Ny, dtype=torch.float64)

    # Varying active sensor counts across rows (0, 1, 2, ..., 10), including multiple zero-sensor sites
    rho_xy = torch.zeros(N, Ny, dtype=torch.float64)
    active_counts = [0, 1, 3, 0, 6, 10, 2, 4, 0, 8, 5, 1, 9, 7, 3, 2]
    for i, k in enumerate(active_counts):
        if k > 0:
            perm = torch.randperm(Ny, generator=gen)[:k]
            rho_xy[i, perm] = torch.rand(k, dtype=torch.float64, generator=gen) * 0.9 + 0.1

    mask = torch.linspace(0.0, 1.0, N, dtype=torch.float64)
    mask[1] = 0.0
    mask[2] = 0.25
    mask[4] = 0.75
    mask[5] = 1.0
    lw = [0.5, 0.0, 1.0]
    temper = 0.7

    # Naive scalar per-DOF reference loop
    yc = yhat - yhat.mean(dim=0)
    dbar = y - yhat.mean(dim=0)
    ref = hist.clone()
    for i in range(N):
        if float(mask[i]) == 0.0:
            continue
        r_row = rho_xy[i]
        idx = torch.nonzero(r_row > 0.0, as_tuple=False).reshape(-1)
        if idx.numel() == 0:
            continue
        sr = torch.sqrt(r_row[idx])
        T = sqrt_transform(yc[:, idx] * sr, S_corr[idx][:, idx], dbar[idx] * sr, ds=temper)
        for lag, w_lag in enumerate(lw):
            if w_lag == 0.0:
                continue
            col = hist[:, lag, i]
            anom = col - col.mean()
            ref[:, lag, i] = col + w_lag * mask[i] * ((T.T @ anom) - anom)

    # Exercise small ROW_CHUNK + both tensor and slice-callable rho_xy
    monkeypatch.setattr(asm, "ROW_CHUNK", 5)
    got_tensor, _ = shift_letks(
        hist, yhat, y, S_corr, rho_xy=rho_xy, temper=temper, mask=mask, lag_weights=lw
    )
    got_callable, _ = shift_letks(
        hist,
        yhat,
        y,
        S_corr,
        rho_xy=lambda rows: rho_xy[rows],
        temper=temper,
        mask=mask,
        lag_weights=lw,
    )
    torch.testing.assert_close(got_tensor, ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_callable, ref, rtol=1e-12, atol=1e-12)
    # Zero-sensor sites and zero-mask sites are unchanged
    for zero_i in (0, 1, 3, 8):
        assert torch.equal(got_tensor[:, :, zero_i], hist[:, :, zero_i])


def test_non_5d_field_history_readout_safety():
    gen = torch.Generator().manual_seed(7)
    # 3D (E, N, L) and 4D (E, C, X, L) histories where L != N and L != X
    for shape in ((6, 5, 3), (6, 2, 5, 3)):
        fh = torch.randn(shape, dtype=torch.float64, generator=gen)
        u_prev = fh[..., -1]
        m_true = 0.5 * u_prev

        # Direct readout_fm / readout_si / readout_dm with explicit u_prev
        mu_fm = readout_fm(
            lambda x, h: 0.5 * h[..., -1] - x,
            fh,
            u_prev=u_prev,
            antithetic=True,
            generator=torch.Generator().manual_seed(1),
        )
        assert mu_fm.shape == u_prev.shape
        torch.testing.assert_close(mu_fm, m_true, rtol=1e-12, atol=1e-12)

        lin_interp = LinearStochasticInterpolation(gamma_multiplier=1.0)
        mu_si = readout_si(
            lambda x, h, tau: (0.5 * h[..., -1] - h[..., -1])
            - (x - (1.0 - tau) * h[..., -1] - tau * 0.5 * h[..., -1]) / (1.0 - tau),
            fh,
            u_prev=u_prev,
            tau0=0.25,
            antithetic=True,
            interpolation=lin_interp,
            generator=torch.Generator().manual_seed(1),
        )
        assert mu_si.shape == u_prev.shape
        torch.testing.assert_close(mu_si, m_true, rtol=1e-12, atol=1e-12)

        det_interp = LinearDeterministicInterpolation()
        mu_dm = readout_dm(
            lambda x, h, tau: (x - tau * 0.5 * h[..., -1]) / (1.0 - tau),
            fh,
            det_interp,
            u_prev=u_prev,
            tau0=0.25,
            antithetic=True,
            generator=torch.Generator().manual_seed(1),
        )
        assert mu_dm.shape == u_prev.shape
        torch.testing.assert_close(mu_dm, m_true, rtol=1e-12, atol=1e-12)

        # End-to-end through AncestorSmoothing.apply on non-5D field_history
        class _HalfVel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._p = nn.Parameter(torch.zeros(1), requires_grad=False)

            def forward(self, x, t, field_history=None, field_cond=None, pars_cond=None):
                return 0.5 * field_history[..., -1] - x

        class _FlatOp(nn.Module):
            num_obs = 2

            def forward(self, x):
                return x.reshape(x.shape[0], -1)[:, :2]

        fm = FlowMatchingModel(interpolation=det_interp, drift_model=_HalfVel())
        post = FlowMatchingPosterior(
            model=fm, likelihood_model=_LikelihoodStub(_FlatOp(), 0.25)
        )
        sm = AncestorSmoothing(
            enabled=True, shift_form="letks", s_model="known", sq_known=0.2, seed=2
        )
        fh32 = fh.float()
        shifted = sm.apply(
            post, fh32, torch.zeros(1, 2), num_steps=2, stepper=euler_step
        )
        assert shifted.shape == fh32.shape and torch.isfinite(shifted).all()
        assert not torch.equal(shifted, fh32)


def test_mixed_precision_bfloat16_readout_dtype_preservation(lg):
    A, Q, rows, r, op = lg
    d = A.shape[0]
    seen_dtypes: list[torch.dtype] = []

    class _StrictFloat32Op(nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner
            self.num_obs = inner.num_obs

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_dtypes.append(x.dtype)
            assert x.dtype == torch.float32
            return self.inner(x)

    class _Bf16Wrap(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, *a, **kw) -> torch.Tensor:
            return self.inner(*a, **kw).to(torch.bfloat16)

    strict_op = _StrictFloat32Op(op)
    lik = _LikelihoodStub(strict_op, r)
    fh = torch.randn(6, 1, 1, d, 2, dtype=torch.float32)
    y = torch.randn(1, rows.numel(), dtype=torch.float32)

    fm_post = FlowMatchingPosterior(
        model=FlowMatchingModel(
            interpolation=LinearDeterministicInterpolation(),
            drift_model=_Bf16Wrap(_FMVelocity(A, Q)),
        ),
        likelihood_model=lik,
    )
    si_post = StochasticInterpolantPosterior(
        model=FollmerStochasticInterpolant(
            interpolation=LinearStochasticInterpolation(gamma_multiplier=1.0),
            drift_model=_Bf16Wrap(_SIDrift(A, Q)),
        ),
        likelihood_model=lik,
    )
    dm_post = DiffusionPosterior(
        model=DenoiseDiffusionModel(
            interpolation=LinearDeterministicInterpolation(),
            denoise_model=_Bf16Wrap(_DenoiseNet(A, Q)),
        ),
        likelihood_model=lik,
        diffusion_term=endpoint_vanishing_diffusion(LinearDeterministicInterpolation()),
    )

    for post, stepper in (
        (fm_post, euler_step),
        (si_post, euler_maruyama_step),
        (dm_post, euler_maruyama_step),
    ):
        sm = AncestorSmoothing(
            enabled=True, shift_form="letks", s_model="known", sq_known=0.2, seed=4
        )
        shifted = sm.apply(post, fh, y, num_steps=2, stepper=stepper)
        assert shifted.dtype == torch.float32
        assert torch.isfinite(shifted).all()

    assert seen_dtypes == [torch.float32, torch.float32, torch.float32]
