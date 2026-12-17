"""Black-box checks of the Shifted-Legendre Brownian path for Itô maps.

The class is tested against its contract (shared with WeightedBrownianPath
and KarhunenLoeveBrownianPath), against exact shifted-Legendre Chen algebra,
against closed-form covariances and an independent fine-grid simulation of
the driving Brownian motion, against finite-difference derivatives of the
explicit Wong-Zakai smooth polynomial path, and through model/Hydra/trainer
integration.
"""

import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss, legval
import pytest
import torch
from torch import nn
import torch.autograd.forward_ad as fwAD

from scisi.models.follmer_ito_map_model import FollmerItoMapModel
from scisi.models.interpolations import QuadraticStochasticInterpolation
from scisi.sampling.brownian_path import (
    KarhunenLoeveBrownianPath,
    ShiftedLegendreBrownianPath,
    WeightedBrownianPath,
)

K = 4


def make_path(shape=(4, 2, 3, 3), amplitude=0.7, seed=19, modes=K, dtype=torch.float64):
    return ShiftedLegendreBrownianPath.sample_like(
        torch.zeros(shape, dtype=dtype),
        amplitude,
        generator=torch.Generator().manual_seed(seed),
        num_modes=modes,
    )


# --------------------------------------------------------- independent oracles
def q(t, a):
    return a * a * (t - t * t + t**3 / 3)


def dq(s, t, a):
    u, v = 1.0 - s, 1.0 - t
    return a * a * (t - s) * (u * u + u * v + v * v) / 3.0


def shifted_legendre_np(z, n):
    """Independent evaluation of shifted Legendre polynomial P~_n(z) on [0, 1]."""
    coeff = [0.0] * n + [1.0]
    return legval(2.0 * z - 1.0, coeff)


def chen_matrices_oracle(lam, num_modes):
    """Independent Gauss-Legendre oracle for lower-triangular Chen matrices A, B."""
    nodes, weights = leggauss(num_modes + 2)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    a = torch.zeros((num_modes, num_modes), dtype=torch.float64)
    b = torch.zeros((num_modes, num_modes), dtype=torch.float64)
    for n in range(num_modes):
        pn_left = shifted_legendre_np(lam * x, n)
        pn_right = shifted_legendre_np(lam + (1.0 - lam) * x, n)
        for m in range(num_modes):
            pm = shifted_legendre_np(x, m)
            a[n, m] = (2 * m + 1) * float((pn_left * pm * w).sum())
            b[n, m] = (2 * m + 1) * float((pn_right * pm * w).sum())
    return a, b


def analytic_cov(specs, a):
    """Exact covariance matrix for specs of ('val', t) or ('feat', s, t, n)."""
    d = len(specs)
    cov = torch.zeros(d, d, dtype=torch.float64)
    norm = []
    for spec in specs:
        if spec[0] == "val":
            norm.append((0.0, spec[1], 0))
        else:
            _, s, t, n = spec
            norm.append((s, t, n))
    max_deg = max((n for _, _, n in norm), default=0)
    nodes, weights = leggauss(max_deg + 2)
    for i, (s1, t1, n1) in enumerate(norm):
        dq1 = dq(s1, t1, a)
        q_s1 = q(s1, a)
        for j in range(i, d):
            s2, t2, n2 = norm[j]
            lo, hi = max(s1, s2), min(t1, t2)
            dq2 = dq(s2, t2, a)
            if lo >= hi or dq1 == 0.0 or dq2 == 0.0:
                val = 0.0
            else:
                q_lo, q_hi = q(lo, a), q(hi, a)
                u = 0.5 * (q_hi + q_lo) + 0.5 * (q_hi - q_lo) * nodes
                w = 0.5 * (q_hi - q_lo) * weights
                z1 = (u - q_s1) / dq1
                z2 = (u - q(s2, a)) / dq2
                p1 = shifted_legendre_np(z1, n1)
                p2 = shifted_legendre_np(z2, n2)
                val = float((p1 * p2 * w).sum())
            cov[i, j] = cov[j, i] = val
    return cov


def cov_standard_error(cov, n):
    """Std. error of Gaussian sample covariances: sqrt((S_ii S_jj + S_ij^2)/n)."""
    diag = cov.diagonal()
    return ((diag[:, None] * diag[None, :] + cov**2) / n).sqrt()


def reference_samples(intervals, value_times, a, n, seed, modes=K, steps=2000, chunk=250):
    """Independent fine-grid simulation of shifted-Legendre integrals and M_t."""
    gen = torch.Generator().manual_seed(seed)
    dt = 1.0 / steps
    t_vec = torch.tensor(value_times, dtype=torch.float64)
    feat_out = [torch.zeros(modes, n, dtype=torch.float64) for _ in intervals]
    val_out = torch.zeros(len(value_times), n, dtype=torch.float64)
    for start in range(0, steps, chunk):
        r = (torch.arange(start, start + chunk, dtype=torch.float64) + 0.5) * dt
        dw = torch.randn(chunk, n, dtype=torch.float64, generator=gen) * math.sqrt(dt)
        dm = (a * (1.0 - r))[:, None] * dw
        if value_times:
            val_out += (r[None] < t_vec[:, None]).to(torch.float64) @ dm
        qr = q(r, a)
        for idx, (s, t) in enumerate(intervals):
            mask = (r > s) & (r < t)
            if not mask.any():
                continue
            r_sub = qr[mask].numpy()
            z = (r_sub - q(s, a)) / dq(s, t, a)
            polys = torch.from_numpy(
                np.stack([shifted_legendre_np(z, m) for m in range(modes)], axis=0)
            )
            feat_out[idx] += polys @ dm[mask]
    rows = feat_out + ([val_out] if value_times else [])
    return torch.cat(rows, dim=0)


# ----------------------------------------------------------- 1. contract parity
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shapes_dtypes_devices_match_local_and_kl(dtype):
    shape = (3, 2, 4, 5)
    x = torch.zeros(shape, dtype=dtype)
    leg = ShiftedLegendreBrownianPath.sample_like(
        x, 0.7, generator=torch.Generator().manual_seed(1), num_modes=K
    )
    local = WeightedBrownianPath.sample_like(
        x, 0.7, generator=torch.Generator().manual_seed(1)
    )
    kl = KarhunenLoeveBrownianPath.sample_like(
        x, 0.7, generator=torch.Generator().manual_seed(1), num_modes=K
    )
    assert isinstance(leg, ShiftedLegendreBrownianPath)
    assert leg.num_modes == K
    for attr in ("shape", "device", "dtype", "gamma_multiplier"):
        assert getattr(leg, attr) == getattr(local, attr) == getattr(kl, attr)
    per_entry = torch.tensor([0.1, 0.5, 0.8])
    for s, t in [(0.2, 0.7), (per_entry, per_entry + 0.1), (per_entry[:, None], 1.0)]:
        for a, b in [
            (leg.value(t), local.value(t)),
            (leg.increment(s, t), local.increment(s, t)),
        ]:
            assert a.shape == b.shape == shape
            assert a.dtype == b.dtype == dtype and a.device == b.device
        f_leg = leg.features(s, t, K)
        assert f_leg.shape == local.features(s, t, K).shape == kl.features(s, t, K).shape
        assert f_leg.shape == (3, K * 2, 4, 5)
        assert f_leg.dtype == dtype and f_leg.device == x.device
        assert leg.variance(s, t).shape == (3, 1) and leg.variance(s, t).dtype == dtype
        torch.testing.assert_close(leg.variance(s, t), local.variance(s, t), rtol=0, atol=0)
        torch.testing.assert_close(leg.variance(s, t), kl.variance(s, t), rtol=0, atol=0)


def test_scalar_and_per_entry_times_zero_increment_and_repeats():
    path = make_path()
    assert torch.equal(path.value(0.0), torch.zeros(path.shape, dtype=torch.float64))
    times = torch.tensor([0.2, 0.5, 0.9, 0.35], dtype=torch.float64)
    v = path.value(times)
    torch.testing.assert_close(path.value(times[:, None]), v, rtol=0, atol=0)
    for b in range(4):
        torch.testing.assert_close(
            path.value(float(times[b]))[b], v[b], rtol=1e-14, atol=1e-14
        )
    assert torch.equal(path.increment(0.4, 0.4), torch.zeros_like(v))
    assert torch.equal(path.increment(times, times), torch.zeros_like(v))
    assert torch.equal(
        path.features(0.4, 0.4, K), torch.zeros((4, K * 2, 3, 3), dtype=torch.float64)
    )
    assert torch.equal(
        path.features(times, times, K),
        torch.zeros((4, K * 2, 3, 3), dtype=torch.float64),
    )
    # Mixed batch where some entries have s == t and others have s < t.
    s_mix = torch.tensor([0.2, 0.5, 0.3, 0.8], dtype=torch.float64)
    t_mix = torch.tensor([0.2, 0.9, 0.3, 1.0], dtype=torch.float64)
    f_mix = path.features(s_mix, t_mix, K)
    assert torch.count_nonzero(f_mix[0]) == 0 and torch.count_nonzero(f_mix[2]) == 0
    assert torch.count_nonzero(f_mix[1]) > 0 and torch.count_nonzero(f_mix[3]) > 0
    # Repeated queries remain exact even after intermediate refinements.
    a = path.value(0.37)
    f_01 = path.features(0.1, 0.9, K)
    path.value(0.61), path.value(0.12), path.increment(0.05, 0.95)
    torch.testing.assert_close(path.value(0.37), a, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(
        path.increment(0.12, 0.61),
        path.value(0.61) - path.value(0.12),
        rtol=1e-14,
        atol=1e-14,
    )
    torch.testing.assert_close(path.features(0.1, 0.9, K), f_01, rtol=1e-13, atol=1e-13)
    # Near t=1, variance formula retains precision without cancellation.
    unit = make_path((1, 2), amplitude=1.0)
    torch.testing.assert_close(
        unit.variance(0.99999, 1.0),
        torch.tensor([[1e-15 / 3]], dtype=torch.float64),
        rtol=1e-9,
        atol=0,
    )


def test_validation_errors():
    path = make_path()
    for bad in [-0.1, 1.1, float("nan"), float("inf"), torch.tensor([0.1, 0.2])]:
        with pytest.raises(ValueError):
            path.value(bad)
    with pytest.raises(ValueError):
        path.increment(0.7, 0.3)
    with pytest.raises(ValueError):
        path.variance(0.7, 0.3)
    with pytest.raises(ValueError):
        path.features(0.7, 0.3, K)
    with pytest.raises(ValueError):
        path.features(0.1, 1.2, K)
    with pytest.raises(ValueError):
        path.wong_zakai_start_tangents(0.7, 0.3, K)
    for wrong in (0, K - 1, K + 1):
        with pytest.raises(ValueError):
            path.features(0.1, 0.9, wrong)
        with pytest.raises(ValueError):
            path.wong_zakai_start_tangents(0.1, 0.9, wrong)
    for bad_type in (True, False, 2.5):
        with pytest.raises(TypeError):
            path.features(0.1, 0.9, bad_type)
        with pytest.raises(TypeError):
            make_path(modes=bad_type)
    for bad_modes in (0, -3):
        with pytest.raises(ValueError):
            make_path(modes=bad_modes)
    for bad_amp in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            make_path(amplitude=bad_amp)
    with pytest.raises(ValueError):
        ShiftedLegendreBrownianPath(torch.zeros(4))
    with pytest.raises(ValueError):
        ShiftedLegendreBrownianPath(torch.zeros(0, 2))
    with pytest.raises(TypeError):
        ShiftedLegendreBrownianPath(torch.zeros(2, 2, dtype=torch.int64))


def test_fixed_generator_reproducible_and_seeds_differ():
    a, b, c = make_path(seed=3), make_path(seed=3), make_path(seed=4)
    assert torch.equal(a.features(0.1, 0.6, K), b.features(0.1, 0.6, K))
    assert torch.equal(a.value(0.42), b.value(0.42))
    assert not torch.equal(a.features(0.1, 0.6, K), c.features(0.1, 0.6, K))


def test_zero_amplitude_is_finite_and_zero():
    path = make_path(amplitude=0.0)
    for t in (0.3, 0.9, 0.31, 1.0):
        v = path.value(t)
        assert torch.isfinite(v).all() and torch.count_nonzero(v) == 0
    for s, t in ((0.1, 0.9), (0.3, 0.31), (0.0, 1.0)):
        f = path.features(s, t, K)
        assert torch.isfinite(f).all() and torch.count_nonzero(f) == 0
        feats, df, dm = path.wong_zakai_start_tangents(s, t, K)
        for tensor in (feats, df, dm):
            assert torch.isfinite(tensor).all() and torch.count_nonzero(tensor) == 0


def test_fork_copies_observations_and_refines_independently():
    n, a = 25000, 0.7
    parent = make_path((1, n), amplitude=a, seed=13)
    left, right = parent.value(0.2), parent.value(0.8)
    parent_feat = parent.features(0.2, 0.8, K)
    first = parent.fork(torch.Generator().manual_seed(21))
    second = parent.fork(torch.Generator().manual_seed(22))
    assert isinstance(first, ShiftedLegendreBrownianPath)
    for child in (first, second):
        assert torch.equal(child.value(0.2), left)
        assert torch.equal(child.value(0.8), right)
        assert torch.equal(child.features(0.2, 0.8, K), parent_feat)
    f1 = first.features(0.2, 0.5, K).reshape(K, n)
    f2 = second.features(0.2, 0.5, K).reshape(K, n)
    assert not torch.equal(f1, f2)
    assert torch.equal(first.fork().features(0.2, 0.5, K), first.features(0.2, 0.5, K))
    f_parent = parent.features(0.2, 0.5, K).reshape(K, n)
    assert not torch.equal(f_parent, f1) and not torch.equal(f_parent, f2)
    # Exact conditional Gaussian law of I_{0.2, 0.5} given I_{0.2, 0.8}.
    v_l, v_tot = dq(0.2, 0.5, a), dq(0.2, 0.8, a)
    lam = v_l / v_tot
    a_mat, _ = chen_matrices_oracle(lam, K)
    d_mat = torch.diag(1.0 / (2.0 * torch.arange(K, dtype=torch.float64) + 1.0))
    d_inv = torch.diag(2.0 * torch.arange(K, dtype=torch.float64) + 1.0)
    gain = lam * (d_mat @ a_mat.T @ d_inv)
    cond_cov = v_l * d_mat - v_tot * (gain @ d_mat @ gain.T)
    se = cov_standard_error(cond_cov, n)
    mean = gain @ parent_feat.reshape(K, n)
    for sub in (f1, f2, f_parent):
        resid = sub - mean
        assert ((torch.cov(resid) - cond_cov).abs() / se).max() < 5
        assert (resid.mean(1).abs() / cond_cov.diagonal().div(n).sqrt()).max() < 5
    diff_cov = torch.cov(f1 - f2)
    assert ((diff_cov - 2.0 * cond_cov).abs() / (2.0 * se)).max() < 5


def test_default_fork_generator_uses_global_stream():
    parent = make_path((2, 2), seed=5)
    torch.manual_seed(302)
    before = torch.random.get_rng_state().clone()
    a, b = parent.fork(), parent.fork()
    assert torch.equal(before, torch.random.get_rng_state())
    assert not torch.equal(a.value(0.5), b.value(0.5))


# ------------------------------------ 2. exact shifted-Legendre & Chen algebra
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mode_zero_equals_increment(dtype):
    c = 3
    path = make_path((4, c, 2, 3), amplitude=0.85, seed=7, modes=5, dtype=dtype)
    tol = 1e-5 if dtype == torch.float32 else 1e-13
    s_vec = torch.tensor([0.0, 0.15, 0.4, 0.6], dtype=torch.float64)
    t_vec = torch.tensor([1.0, 0.75, 0.4, 0.95], dtype=torch.float64)
    # Trigger prior splits before comparing.
    path.value(0.52)
    for s, t in [(0.0, 1.0), (0.2, 0.8), (0.33, 0.33), (s_vec, t_vec)]:
        feats = path.features(s, t, 5)
        inc = path.increment(s, t)
        torch.testing.assert_close(feats[:, :c], inc, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "dtype,s,tol",
    [
        (torch.float64, 0.9999, 1e-13),
        (torch.float32, 0.9999, 1e-5),
        (torch.bfloat16, 0.99, 2e-2),
    ],
)
def test_near_end_cancellation_accuracy(dtype, s, tol):
    a, c = 1.0, 2
    path = make_path((1, c, 100, 100), amplitude=a, seed=107, modes=K, dtype=dtype)
    inc = path.increment(s, 1.0)
    feats = path.features(s, 1.0, K)
    assert inc.dtype == feats.dtype == dtype
    assert torch.isfinite(inc).all() and torch.count_nonzero(inc) > 0
    torch.testing.assert_close(feats[:, :c], inc, rtol=tol, atol=0)
    expected_var = dq(s, 1.0, a)
    n = inc.numel()
    emp_var = inc.to(torch.float64).var()
    assert abs(emp_var / expected_var - 1.0) < 5 * math.sqrt(2 / n)
    # Also verify after an intermediate split inside [s, 1.0].
    path.value(0.5 * (s + 1.0))
    inc_split = path.increment(s, 1.0)
    feats_split = path.features(s, 1.0, K)
    assert torch.isfinite(inc_split).all() and torch.count_nonzero(inc_split) > 0
    torch.testing.assert_close(
        feats_split[:, :c],
        inc_split,
        rtol=tol,
        atol=tol * math.sqrt(expected_var),
    )


@pytest.mark.parametrize("modes", [1, 2, 4, 6])
def test_chen_composition_coarse_then_fine_and_fine_then_coarse(modes):
    c = 2
    s, u, t = 0.12, 0.47, 0.89
    lam = dq(s, u, 0.8) / dq(s, t, 0.8)
    a_mat, b_mat = chen_matrices_oracle(lam, modes)

    # (a) Coarse-then-fine: query [s, t] first, then split at u.
    p_cf = make_path((3, c, 2, 2), amplitude=0.8, seed=10 + modes, modes=modes)
    coarse = p_cf.features(s, t, modes).reshape(3, modes, c, 2, 2)
    left = p_cf.features(s, u, modes).reshape(3, modes, c, 2, 2)
    right = p_cf.features(u, t, modes).reshape(3, modes, c, 2, 2)
    composed_cf = torch.einsum("nm,bm...->bn...", a_mat, left) + torch.einsum(
        "nm,bm...->bn...", b_mat, right
    )
    torch.testing.assert_close(composed_cf, coarse, rtol=1e-13, atol=1e-13)
    # Re-querying coarse after splitting reproduces the original tensor.
    torch.testing.assert_close(
        p_cf.features(s, t, modes).reshape(3, modes, c, 2, 2),
        coarse,
        rtol=1e-13,
        atol=1e-13,
    )

    # (b) Fine-then-coarse: query [s, u] and [u, t] first, then fold to [s, t].
    p_fc = make_path((3, c, 2, 2), amplitude=0.8, seed=20 + modes, modes=modes)
    left2 = p_fc.features(s, u, modes).reshape(3, modes, c, 2, 2)
    right2 = p_fc.features(u, t, modes).reshape(3, modes, c, 2, 2)
    coarse2 = p_fc.features(s, t, modes).reshape(3, modes, c, 2, 2)
    composed_fc = torch.einsum("nm,bm...->bn...", a_mat, left2) + torch.einsum(
        "nm,bm...->bn...", b_mat, right2
    )
    torch.testing.assert_close(composed_fc, coarse2, rtol=1e-13, atol=1e-13)


def test_chen_composition_three_way_splits_and_associativity():
    modes, c = 5, 2
    s, u1, u2, t = 0.05, 0.28, 0.67, 0.94

    def fold(left, right, a_t, m_t, b_t):
        lam = dq(a_t, m_t, 0.9) / dq(a_t, b_t, 0.9)
        a_mat, b_mat = chen_matrices_oracle(lam, modes)
        return torch.einsum("nm,bm...->bn...", a_mat, left) + torch.einsum(
            "nm,bm...->bn...", b_mat, right
        )

    for order in ("coarse_first", "fine_first"):
        path = make_path((2, c, 3), amplitude=0.9, seed=33, modes=modes)
        if order == "coarse_first":
            whole = path.features(s, t, modes).reshape(2, modes, c, 3)
            f1 = path.features(s, u1, modes).reshape(2, modes, c, 3)
            f2 = path.features(u1, u2, modes).reshape(2, modes, c, 3)
            f3 = path.features(u2, t, modes).reshape(2, modes, c, 3)
        else:
            f1 = path.features(s, u1, modes).reshape(2, modes, c, 3)
            f2 = path.features(u1, u2, modes).reshape(2, modes, c, 3)
            f3 = path.features(u2, t, modes).reshape(2, modes, c, 3)
            whole = path.features(s, t, modes).reshape(2, modes, c, 3)
        left_assoc = fold(fold(f1, f2, s, u1, u2), f3, s, u2, t)
        right_assoc = fold(f1, fold(f2, f3, u1, u2, t), s, u1, t)
        torch.testing.assert_close(left_assoc, whole, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(right_assoc, whole, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(left_assoc, right_assoc, rtol=1e-13, atol=1e-13)


def test_single_mode_reduces_to_brownian_bridge():
    n, a = 30000, 0.75
    path = make_path((1, n), amplitude=a, seed=44, modes=1)
    inc_full = path.increment(0.2, 0.8)
    torch.testing.assert_close(
        path.features(0.2, 0.8, 1), inc_full, rtol=1e-14, atol=1e-14
    )
    inc_left = path.features(0.2, 0.5, 1)
    inc_right = path.features(0.5, 0.8, 1)
    torch.testing.assert_close(inc_left + inc_right, inc_full, rtol=1e-14, atol=1e-14)
    v_l, v_r = dq(0.2, 0.5, a), dq(0.5, 0.8, a)
    frac = v_l / (v_l + v_r)
    resid = (inc_left - frac * inc_full).flatten()
    bridge_var = v_l * v_r / (v_l + v_r)
    assert abs(resid.var() / bridge_var - 1.0) < 5 * math.sqrt(2 / n)
    assert resid.mean().abs() < 5 * math.sqrt(bridge_var / n)


def test_marginal_variances_mode_independence_and_disjoint_intervals():
    a, modes = 0.8, 5
    path = make_path((8, 2, 50, 50), amplitude=a, seed=11, modes=modes)
    # Trigger an intermediate split before reading features on two disjoint intervals.
    path.value(0.52)
    f1 = path.features(0.1, 0.45, modes).reshape(8, modes, 2, 50, 50)
    f2 = path.features(0.55, 0.92, modes).reshape(8, modes, 2, 50, 50)
    for (s, t), f in [((0.1, 0.45), f1), ((0.55, 0.92), f2)]:
        flat = f.permute(1, 0, 2, 3, 4).reshape(modes, -1)
        n = flat.shape[1]
        expected_var = torch.tensor(
            [dq(s, t, a) / (2 * m + 1) for m in range(modes)], dtype=torch.float64
        )
        assert (flat.mean(1).abs() / expected_var.div(n).sqrt()).max() < 5
        assert (flat.var(1) / expected_var - 1.0).abs().max() < 5 * math.sqrt(2 / n)
        torch.testing.assert_close(
            torch.corrcoef(flat),
            torch.eye(modes, dtype=torch.float64),
            atol=5 / math.sqrt(n),
            rtol=0,
        )
        kurt = ((flat - flat.mean(1, keepdim=True)) ** 4).mean(1) / flat.var(1) ** 2
        assert (kurt - 3.0).abs().max() < 5 * math.sqrt(24 / n)
    # Disjoint intervals are independent across all mode pairs.
    flat1 = f1.permute(1, 0, 2, 3, 4).reshape(modes, -1)
    flat2 = f2.permute(1, 0, 2, 3, 4).reshape(modes, -1)
    joint_corr = torch.corrcoef(torch.cat([flat1, flat2], dim=0))
    cross = joint_corr[:modes, modes:]
    assert cross.abs().max() < 5 / math.sqrt(flat1.shape[1])
    # Independent across batch entries.
    per_batch = f1.reshape(8, -1)
    off = torch.corrcoef(per_batch) - torch.eye(8, dtype=torch.float64)
    assert off.abs().max() < 5 / math.sqrt(per_batch.shape[1])


def test_feature_major_layout_multi_channel():
    a, c_count, s, u, t = 0.9, 3, 0.15, 0.45, 0.85
    path = make_path((1, c_count, 100, 100), amplitude=a, seed=17, modes=K)
    feats = path.features(s, t, K)  # [1, K*C, H, W]
    inc_sub = path.increment(s, u)  # [1, C, H, W]
    inc_full = path.increment(s, t)
    # Deterministic check: mode 0 occupies channels 0..C-1.
    torch.testing.assert_close(feats[:, :c_count], inc_full, rtol=1e-13, atol=1e-13)
    # Statistical check: channel n*C + c2 couples to inc_sub[:, c] iff c == c2.
    feats_flat = feats.reshape(K * c_count, -1)
    sub_flat = inc_sub.reshape(c_count, -1)
    n = sub_flat.shape[1]
    specs = [("feat", s, t, m) for m in range(K)] + [("feat", s, u, 0)]
    cov_exact = analytic_cov(specs, a)
    for m in range(K):
        expected_cov = float(cov_exact[m, K])
        se = float(cov_standard_error(cov_exact, n)[m, K])
        for c in range(c_count):
            for c2 in range(c_count):
                emp = float((feats_flat[m * c_count + c2] * sub_flat[c]).mean())
                if c == c2:
                    assert abs(emp - expected_cov) < 5 * se
                else:
                    zero_se = math.sqrt(float(cov_exact[m, m] * cov_exact[K, K]) / n)
                    assert abs(emp) < 5 * zero_se


# ------------------------------------ 3. closed-form & independent simulation
INTERVALS = [(0.1, 0.6), (0.35, 0.9), (0.45, 0.55)]  # well-resolved on 1/2000 grid
VALUE_TIMES = [0.75, 0.2, 1.0, 0.5, 0.5005]  # includes close pair (0.5, 0.5005)


def _query_samples(intervals, value_times, a, n, seed, modes=K, query_values_first=False):
    path = make_path((1, n), amplitude=a, seed=seed, modes=modes)
    if query_values_first:
        vals = [path.value(t).flatten() for t in value_times]
        feats = [path.features(s, t, modes).reshape(modes, n) for s, t in intervals]
    else:
        feats = [path.features(s, t, modes).reshape(modes, n) for s, t in intervals]
        vals = [path.value(t).flatten() for t in value_times]
    return torch.cat(feats + [torch.stack(vals)], dim=0)


@pytest.mark.parametrize("a", [1.0, 0.6])
def test_joint_law_matches_closed_form_and_independent_fine_grid_simulation(a):
    n = 20000
    specs = [
        ("feat", s, t, m) for s, t in INTERVALS for m in range(K)
    ] + [("val", t) for t in VALUE_TIMES]
    analytic = analytic_cov(specs, a)
    ref = reference_samples(INTERVALS, VALUE_TIMES, a, n, seed=101, modes=K)
    got = _query_samples(INTERVALS, VALUE_TIMES, a, n, seed=202, modes=K)
    cov_ref, cov_got = torch.cov(ref), torch.cov(got)
    se = cov_standard_error(analytic, n)
    # Reference fine-grid simulation reproduces closed form (validates oracle).
    assert ((cov_ref - analytic).abs() / se).max() < 5
    assert ((cov_got - analytic).abs() / se).max() < 5
    assert ((cov_got - cov_ref).abs() / (math.sqrt(2) * se)).max() < 5
    assert (got.mean(1).abs() / analytic.diagonal().div(n).sqrt()).max() < 5
    # Close pair (0.5, 0.5005): increment variance matches both exact and reference.
    base_v = len(INTERVALS) * K
    i, j = base_v + VALUE_TIMES.index(0.5), base_v + VALUE_TIMES.index(0.5005)
    exact = dq(0.5, 0.5005, a)
    for samples in (got, ref):
        inc = samples[j] - samples[i]
        assert abs(inc.var() / exact - 1.0) < 5 * math.sqrt(2 / n)


def test_query_order_does_not_change_joint_law():
    a, n = 1.0, 20000
    specs = [
        ("feat", s, t, m) for s, t in INTERVALS for m in range(K)
    ] + [("val", t) for t in VALUE_TIMES]
    analytic = analytic_cov(specs, a)
    se = cov_standard_error(analytic, n)
    got_a = _query_samples(
        INTERVALS, VALUE_TIMES, a, n, seed=41, modes=K, query_values_first=False
    )
    # Reverse interval order and query values first, then permute back.
    rev_intervals = list(reversed(INTERVALS))
    rev_values = list(reversed(VALUE_TIMES))
    got_b_raw = _query_samples(
        rev_intervals, rev_values, a, n, seed=42, modes=K, query_values_first=True
    )
    perm = []
    for s, t in INTERVALS:
        idx = rev_intervals.index((s, t))
        perm.extend(range(idx * K, (idx + 1) * K))
    base_v = len(INTERVALS) * K
    for t in VALUE_TIMES:
        perm.append(base_v + rev_values.index(t))
    got_b = got_b_raw[perm]
    assert ((torch.cov(got_a) - torch.cov(got_b)).abs() / (math.sqrt(2) * se)).max() < 5


def test_many_queries_are_stable_and_exact():
    a, n = 1.0, 4000
    gen = torch.Generator().manual_seed(9)
    times = torch.rand(40, generator=gen, dtype=torch.float64).tolist()
    times += [times[3] + 1e-7, 1.0, 0.0]
    path = make_path((1, n), amplitude=a, seed=55, modes=K)
    vals = torch.stack([path.value(t).flatten() for t in times])
    assert torch.isfinite(vals).all()
    assert torch.count_nonzero(vals[-1]) == 0
    # Tiny-gap features have exact mode variances.
    tiny = path.features(times[3], times[40], K).reshape(K, n)
    assert torch.isfinite(tiny).all()
    exact_dq = dq(times[3], times[40], a)
    for m in range(K):
        assert abs(tiny[m].var() / (exact_dq / (2 * m + 1)) - 1.0) < 5 * math.sqrt(2 / n)
    # Full value covariance matches closed form.
    vals, nz_times = vals[:-1], times[:-1]
    analytic = analytic_cov([("val", t) for t in nz_times], a)
    se = cov_standard_error(analytic, n)
    assert ((torch.cov(vals) - analytic).abs() / se).max() < 5.5


# -------------------------------------------- 4. Wong-Zakai start tangents
def _wz_polynomial_features_and_endpoint(feats_modes, s0, t, s_new, a):
    """Evaluate shifted-Legendre features on [s_new, t] and path value at s_new
    for the explicit degree-N Wong-Zakai polynomial path M^{(N, s0, t)}(r).

    Here dM/dz = sum_{m=0}^{N-1} (2m + 1) I^{(m)}_{s0, t} P~_m(z) for
    z(r) = (q(r) - q(s0)) / (q(t) - q(s0)).
    """
    num_modes = feats_modes.shape[1]
    dq0 = dq(s0, t, a)
    dq_new = dq(s_new, t, a)
    q_s0, q_new = q(s0, a), q(s_new, a)
    nodes, weights = leggauss(num_modes + 4)
    # Quadrature over u in [q(s_new), q(t)] -> z_new in [0, 1].
    z_new = 0.5 * (nodes + 1.0)
    w_new = 0.5 * weights
    u = q_new + dq_new * z_new
    z0 = (u - q_s0) / dq0
    # Evaluate dM/du(u) = (1/dq0) sum_m (2m+1) I_m P~_m(z0) at quadrature nodes.
    dm_dz0_basis = torch.from_numpy(
        np.stack([(2 * m + 1) * shifted_legendre_np(z0, m) for m in range(num_modes)])
    )  # [N, Q]
    p_new = torch.from_numpy(
        np.stack([shifted_legendre_np(z_new, n) for n in range(num_modes)])
    )  # [N, Q]
    # Integral_s_new^t P~_n(z_new) dM = (dq_new / dq0) * sum_q w_q P~_n(z_new_q) (dM/dz0)(z0_q).
    transfer = (dq_new / dq0) * (p_new * torch.from_numpy(w_new)) @ dm_dz0_basis.T
    new_modes = torch.einsum("nm,bm...->bn...", transfer, feats_modes)
    # Path increment M^{(N, s0, t)}(s_new) - M^{(N, s0, t)}(s0) = int_0^{z0(s_new)} (dM/dz0) dz.
    z_end = (q_new - q_s0) / dq0
    z_seg = z_end * z_new
    seg_basis = torch.from_numpy(
        np.stack([(2 * m + 1) * shifted_legendre_np(z_seg, m) for m in range(num_modes)])
    )
    seg_weights = z_end * (seg_basis @ torch.from_numpy(w_new))
    m_rel = torch.einsum("m,bm...->b...", seg_weights, feats_modes)
    return new_modes, m_rel


@pytest.mark.parametrize("num_modes", [1, 2, 4, 6])
@pytest.mark.parametrize("s,t", [(0.15, 0.72), (0.0, 0.65), (0.25, 1.0)])
def test_wong_zakai_start_tangents_match_finite_differences(num_modes, s, t):
    a, b_size, c = 0.8, 3, 2
    path = make_path((b_size, c, 2, 2), amplitude=a, seed=71 + num_modes, modes=num_modes)
    feats, d_feats_ds, dm_ds = path.wong_zakai_start_tangents(s, t, num_modes)
    torch.testing.assert_close(feats, path.features(s, t, num_modes), rtol=0, atol=0)
    torch.testing.assert_close(dm_ds, -d_feats_ds[:, :c], rtol=0, atol=0)

    modes = feats.reshape(b_size, num_modes, c, 2, 2)
    # 1st-order forward difference on strict restriction [s + eps, t] subset of [s, t].
    eps_fwd = 1e-7
    f_plus, m_plus = _wz_polynomial_features_and_endpoint(modes, s, t, s + eps_fwd, a)
    fd_feats_fwd = ((f_plus - modes) / eps_fwd).reshape_as(feats)
    fd_dm_fwd = m_plus / eps_fwd
    torch.testing.assert_close(d_feats_ds, fd_feats_fwd, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(dm_ds, fd_dm_fwd, rtol=1e-3, atol=1e-4)

    # 2nd-order one-sided forward difference strictly inside [s, t] (high precision).
    h = 5e-7
    f_1, m_1 = _wz_polynomial_features_and_endpoint(modes, s, t, s + h, a)
    f_2, m_2 = _wz_polynomial_features_and_endpoint(modes, s, t, s + 2.0 * h, a)
    fd_feats_2 = ((-3.0 * modes + 4.0 * f_1 - f_2) / (2.0 * h)).reshape_as(feats)
    fd_dm_2 = (4.0 * m_1 - m_2) / (2.0 * h)
    torch.testing.assert_close(d_feats_ds, fd_feats_2, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(dm_ds, fd_dm_2, rtol=1e-7, atol=1e-8)

    # Central finite difference on the same smooth polynomial path.
    f_lo, m_lo = _wz_polynomial_features_and_endpoint(modes, s, t, s - h, a)
    fd_feats_cen = ((f_1 - f_lo) / (2.0 * h)).reshape_as(feats)
    fd_dm_cen = (m_1 - m_lo) / (2.0 * h)
    torch.testing.assert_close(d_feats_ds, fd_feats_cen, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(dm_ds, fd_dm_cen, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wong_zakai_start_tangents_edge_cases_and_batched(dtype):
    c = 2
    path = make_path((4, c, 3, 3), amplitude=0.7, seed=83, modes=K, dtype=dtype)
    # Diagonal s == t at interior and boundary points -> exact finite zeros.
    for t_diag in (0.0, 0.5, 1.0):
        feats, df, dm = path.wong_zakai_start_tangents(t_diag, t_diag, K)
        assert feats.dtype == df.dtype == dm.dtype == dtype
        assert feats.shape == df.shape == (4, K * c, 3, 3) and dm.shape == (4, c, 3, 3)
        for tensor in (feats, df, dm):
            assert torch.isfinite(tensor).all() and torch.count_nonzero(tensor) == 0

    # Mixed per-entry batch: s == t, s == 0, interior, and t == 1 simultaneously.
    s_batch = torch.tensor([0.4, 0.0, 0.2, 0.6], dtype=torch.float64)
    t_batch = torch.tensor([0.4, 0.5, 0.8, 1.0], dtype=torch.float64)
    feats, df, dm = path.wong_zakai_start_tangents(s_batch, t_batch, K)
    assert torch.isfinite(feats).all() and torch.isfinite(df).all() and torch.isfinite(dm).all()
    assert torch.count_nonzero(feats[0]) == 0
    assert torch.count_nonzero(df[0]) == 0
    assert torch.count_nonzero(dm[0]) == 0
    tol = 1e-5 if dtype == torch.float32 else 1e-13
    for b in range(1, 4):
        sb, tb = float(s_batch[b]), float(t_batch[b])
        f_b, df_b, dm_b = path.wong_zakai_start_tangents(sb, tb, K)
        torch.testing.assert_close(feats[b], f_b[b], rtol=tol, atol=tol)
        torch.testing.assert_close(df[b], df_b[b], rtol=tol, atol=tol)
        torch.testing.assert_close(dm[b], dm_b[b], rtol=tol, atol=tol)

    # num_modes == 1 exact closed form: dm_ds = (q'(s) / dq(s,t)) * I_0, d_feats_ds = -dm_ds.
    p1 = make_path((4, c, 2, 2), amplitude=0.6, seed=91, modes=1, dtype=dtype)
    f1, df1, dm1 = p1.wong_zakai_start_tangents(0.2, 0.7, 1)
    rate = 3.0 * (1.0 - 0.2) ** 2 / ((0.7 - 0.2) * (0.8**2 + 0.8 * 0.3 + 0.3**2))
    torch.testing.assert_close(dm1, f1 * rate, rtol=tol, atol=tol)
    torch.testing.assert_close(df1, -dm1, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wong_zakai_start_tangents_2d_state(dtype):
    b_size, c = 3, 5
    path = make_path((b_size, c), amplitude=0.8, seed=97, modes=K, dtype=dtype)
    feats, df, dm = path.wong_zakai_start_tangents(0.2, 0.8, K)
    assert feats.shape == df.shape == (b_size, K * c)
    assert dm.shape == (b_size, c)
    assert feats.dtype == df.dtype == dm.dtype == dtype
    assert torch.isfinite(feats).all() and torch.isfinite(df).all() and torch.isfinite(dm).all()
    torch.testing.assert_close(dm, -df[:, :c], rtol=0, atol=0)
    if dtype == torch.float64:
        h = 5e-7
        modes = feats.reshape(b_size, K, c)
        f_hi, m_hi = _wz_polynomial_features_and_endpoint(modes, 0.2, 0.8, 0.2 + h, 0.8)
        f_lo, m_lo = _wz_polynomial_features_and_endpoint(modes, 0.2, 0.8, 0.2 - h, 0.8)
        torch.testing.assert_close(
            df, ((f_hi - f_lo) / (2.0 * h)).reshape_as(feats), rtol=1e-7, atol=1e-8
        )
        torch.testing.assert_close(dm, (m_hi - m_lo) / (2.0 * h), rtol=1e-7, atol=1e-8)

    # Mixed batch with diagonal entry.
    s_b = torch.tensor([0.3, 0.1, 0.5], dtype=torch.float64)
    t_b = torch.tensor([0.3, 0.9, 1.0], dtype=torch.float64)
    f_m, df_m, dm_m = path.wong_zakai_start_tangents(s_b, t_b, K)
    assert f_m.shape == df_m.shape == (b_size, K * c) and dm_m.shape == (b_size, c)
    assert torch.count_nonzero(f_m[0]) == 0
    assert torch.count_nonzero(df_m[0]) == 0
    assert torch.count_nonzero(dm_m[0]) == 0


def test_larger_num_modes_chen_variances_and_tangents():
    modes, a, c = 16, 0.8, 2
    s, u, t = 0.15, 0.48, 0.85
    lam = dq(s, u, a) / dq(s, t, a)
    a_mat, b_mat = chen_matrices_oracle(lam, modes)

    # Chen composition (coarse-then-fine and fine-then-coarse).
    p_cf = make_path((2, c, 2, 2), amplitude=a, seed=111, modes=modes)
    coarse = p_cf.features(s, t, modes).reshape(2, modes, c, 2, 2)
    left = p_cf.features(s, u, modes).reshape(2, modes, c, 2, 2)
    right = p_cf.features(u, t, modes).reshape(2, modes, c, 2, 2)
    composed = torch.einsum("nm,bm...->bn...", a_mat, left) + torch.einsum(
        "nm,bm...->bn...", b_mat, right
    )
    torch.testing.assert_close(composed, coarse, rtol=1e-11, atol=1e-11)

    p_fc = make_path((2, c, 2, 2), amplitude=a, seed=112, modes=modes)
    left2 = p_fc.features(s, u, modes).reshape(2, modes, c, 2, 2)
    right2 = p_fc.features(u, t, modes).reshape(2, modes, c, 2, 2)
    coarse2 = p_fc.features(s, t, modes).reshape(2, modes, c, 2, 2)
    composed2 = torch.einsum("nm,bm...->bn...", a_mat, left2) + torch.einsum(
        "nm,bm...->bn...", b_mat, right2
    )
    torch.testing.assert_close(composed2, coarse2, rtol=1e-11, atol=1e-11)

    # Mode variances after an intermediate split.
    p_var = make_path((4, c, 50, 50), amplitude=a, seed=113, modes=modes)
    p_var.value(u)
    flat = (
        p_var.features(s, t, modes)
        .reshape(4, modes, c, 50, 50)
        .permute(1, 0, 2, 3, 4)
        .reshape(modes, -1)
    )
    n = flat.shape[1]
    expected_var = torch.tensor(
        [dq(s, t, a) / (2 * m + 1) for m in range(modes)], dtype=torch.float64
    )
    assert (flat.var(1) / expected_var - 1.0).abs().max() < 5 * math.sqrt(2 / n)

    # Finite Wong-Zakai start tangents matching central finite differences.
    feats, d_feats_ds, dm_ds = p_cf.wong_zakai_start_tangents(s, t, modes)
    assert (
        torch.isfinite(feats).all()
        and torch.isfinite(d_feats_ds).all()
        and torch.isfinite(dm_ds).all()
    )
    torch.testing.assert_close(dm_ds, -d_feats_ds[:, :c], rtol=0, atol=0)
    h = 5e-7
    f_modes = feats.reshape(2, modes, c, 2, 2)
    f_hi, m_hi = _wz_polynomial_features_and_endpoint(f_modes, s, t, s + h, a)
    f_lo, m_lo = _wz_polynomial_features_and_endpoint(f_modes, s, t, s - h, a)
    torch.testing.assert_close(
        d_feats_ds, ((f_hi - f_lo) / (2.0 * h)).reshape_as(feats), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(dm_ds, (m_hi - m_lo) / (2.0 * h), rtol=1e-5, atol=1e-6)


# -------------------------------------------- 5. model, Hydra & trainer integration
class LinearVelocity(nn.Module):
    """Minimal velocity network that depends on x, cond, and path_features."""

    def __init__(self, scale=0.25):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(scale))
        self.x_weight = nn.Parameter(torch.tensor(0.3))
        self.feat_weight = nn.Parameter(torch.tensor(0.4))
        self.seen = []

    def forward(self, x, cond, path_features=None, **kwargs):
        self.seen.append(path_features)
        out = self.x_weight * x + self.bias + 0.1 * cond[:, :1].reshape(-1, 1, 1, 1)
        if path_features is not None:
            grouped = path_features.reshape(x.shape[0], -1, *x.shape[1:])
            out = out + self.feat_weight * grouped.mean(dim=1)
        return out


def ito(features=None, num=3):
    kwargs = {} if features is None else {"brownian_features": features}
    return FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.5, wiener_process=True),
        LinearVelocity(),
        num_path_features=num,
        **kwargs,
    )


def test_model_selects_shifted_legendre_path_and_explicit_path_features():
    x = torch.randn(2, 2, 4, 4)
    default = ito()
    assert default.brownian_features == "local"
    assert type(default.make_brownian_path(x)) is WeightedBrownianPath

    model = ito("shifted_legendre", num=3)
    assert model.brownian_features == "shifted_legendre"
    path = model.make_brownian_path(x, torch.Generator().manual_seed(0))
    assert isinstance(path, ShiftedLegendreBrownianPath) and path.num_modes == 3
    assert path.gamma_multiplier == 0.5

    s_t = torch.full((2, 1), 0.2)
    t_t = torch.full((2, 1), 0.6)
    out = model.average_velocity(x, s_t, t_t, brownian_path=path)
    assert out.shape == x.shape
    torch.testing.assert_close(
        model.map_model.seen[-1], path.features(s_t, t_t, 3), rtol=0, atol=0
    )
    assert model.map_model.seen[-1].shape == (2, 6, 4, 4)

    # Diagonal without a path passes zeros.
    model.average_velocity(x, 0.3, 0.3)
    assert torch.count_nonzero(model.map_model.seen[-1]) == 0

    # Explicit path_features bypasses brownian_path (even off-diagonal with None)
    # and propagates forward-mode AD dual tensors cleanly.
    feats, d_feats_ds, dm_ds = path.wong_zakai_start_tangents(s_t, t_t, 3)
    explicit = model.average_velocity(x, s_t, t_t, path_features=feats)
    torch.testing.assert_close(explicit, out, rtol=0, atol=0)
    with fwAD.dual_level():
        dual_out = model.average_velocity(
            fwAD.make_dual(x, dm_ds),
            fwAD.make_dual(s_t, torch.ones_like(s_t)),
            t_t,
            path_features=fwAD.make_dual(feats, d_feats_ds),
        )
        primal, tangent = fwAD.unpack_dual(dual_out)
    torch.testing.assert_close(primal, out, rtol=0, atol=0)
    expected_tangent = (
        model.map_model.x_weight * dm_ds
        + 0.1
        + model.map_model.feat_weight * d_feats_ds.reshape(2, 3, 2, 4, 4).mean(dim=1)
    )
    torch.testing.assert_close(tangent, expected_tangent, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError):
        ito("legendre")


def test_model_explicit_path_features_and_num_features_validation():
    x = torch.randn(2, 2, 4, 4)
    model = ito("shifted_legendre", num=3)
    path = model.make_brownian_path(x, torch.Generator().manual_seed(0))
    feats = path.features(0.2, 0.6, 3)

    # Passing both brownian_path and path_features raises ValueError.
    with pytest.raises(ValueError, match="not both"):
        model.average_velocity(x, 0.2, 0.6, brownian_path=path, path_features=feats)

    # Wrong path_features shapes raise ValueError.
    for bad_shape in ((2, 4, 4, 4), (1, 6, 4, 4), (2, 6, 3, 4)):
        with pytest.raises(ValueError, match="shape"):
            model.average_velocity(
                x, 0.2, 0.6, path_features=torch.zeros(bad_shape)
            )

    # Diagonal s == t with explicit path_features works and forwards it.
    custom = torch.full((2, 6, 4, 4), 0.5)
    out = model.average_velocity(x, 0.4, 0.4, path_features=custom)
    assert out.shape == x.shape
    torch.testing.assert_close(model.map_model.seen[-1], custom, rtol=0, atol=0)

    # Bool num_path_features is rejected.
    for bad_num in (True, False, 0):
        with pytest.raises(ValueError):
            ito("shifted_legendre", num=bad_num)


def test_bfloat16_support_and_fwad():
    c = 2
    path = make_path((3, c, 4, 4), amplitude=0.7, seed=123, modes=K, dtype=torch.bfloat16)
    feats = path.features(0.2, 0.8, K)
    inc = path.increment(0.2, 0.8)
    assert feats.dtype == inc.dtype == torch.bfloat16
    assert torch.isfinite(feats).all() and torch.isfinite(inc).all()
    torch.testing.assert_close(feats[:, :c], inc, rtol=2e-2, atol=1e-3)

    # Mixed batch including s == t in bfloat16.
    s_b = torch.tensor([0.3, 0.1, 0.5], dtype=torch.float64)
    t_b = torch.tensor([0.3, 0.7, 1.0], dtype=torch.float64)
    f_m, df_m, dm_m = path.wong_zakai_start_tangents(s_b, t_b, K)
    for tensor in (f_m, df_m, dm_m):
        assert tensor.dtype == torch.bfloat16 and torch.isfinite(tensor).all()
        assert torch.count_nonzero(tensor[0]) == 0
    torch.testing.assert_close(dm_m, -df_m[:, :c], rtol=0, atol=0)

    # Zero amplitude in bfloat16.
    z_path = make_path(
        (2, c, 3, 3), amplitude=0.0, seed=124, modes=K, dtype=torch.bfloat16
    )
    for tensor in (
        z_path.features(0.1, 0.9, K),
        z_path.increment(0.1, 0.9),
        *z_path.wong_zakai_start_tangents(0.1, 0.9, K),
    ):
        assert tensor.dtype == torch.bfloat16
        assert torch.isfinite(tensor).all() and torch.count_nonzero(tensor) == 0

    # FollmerItoMapModel.average_velocity in bfloat16 with fwAD duals.
    model = ito("shifted_legendre", num=3).to(torch.bfloat16)
    x = torch.randn(2, c, 4, 4, dtype=torch.bfloat16)
    m_path = model.make_brownian_path(x, torch.Generator().manual_seed(5))
    s_t = torch.full((2, 1), 0.2, dtype=torch.bfloat16)
    t_t = torch.full((2, 1), 0.7, dtype=torch.bfloat16)
    f_bf, df_bf, dm_bf = m_path.wong_zakai_start_tangents(s_t, t_t, 3)
    ref_out = model.average_velocity(x, s_t, t_t, path_features=f_bf)
    with fwAD.dual_level():
        dual_out = model.average_velocity(
            fwAD.make_dual(x, dm_bf),
            fwAD.make_dual(s_t, torch.ones_like(s_t)),
            t_t,
            path_features=fwAD.make_dual(f_bf, df_bf),
        )
        primal, tangent = fwAD.unpack_dual(dual_out)
    assert primal.dtype == tangent.dtype == torch.bfloat16
    assert torch.isfinite(primal).all() and torch.isfinite(tangent).all()
    torch.testing.assert_close(primal, ref_out, rtol=0, atol=0)
    expected_tangent = (
        model.map_model.x_weight * dm_bf
        + 0.1
        + model.map_model.feat_weight * df_bf.reshape(2, 3, c, 4, 4).mean(dim=1)
    )
    torch.testing.assert_close(tangent, expected_tangent, rtol=5e-2, atol=5e-2)


def _compose(overrides):
    from hydra import compose, initialize_config_dir

    config_dir = str(Path(__file__).resolve().parents[1] / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        return compose(config_name="stochastic_navier_stokes", overrides=overrides)


def test_hydra_config_instantiates_shifted_legendre_and_default():
    from hydra.utils import instantiate

    torch.set_num_threads(1)
    cfg = _compose(["models=ito_map", "model.brownian_features=shifted_legendre"])
    model = instantiate(cfg.model).eval()
    assert model.brownian_features == "shifted_legendre"
    x = torch.randn(1, 1, 32, 32)
    path = model.make_brownian_path(x, torch.Generator().manual_seed(0))
    assert isinstance(path, ShiftedLegendreBrownianPath)
    assert path.num_modes == model.num_path_features == cfg.model.num_path_features
    history = torch.randn(1, 1, 32, 32, cfg.len_field_history)
    with torch.no_grad():
        out = model.average_velocity(x, 0.2, 0.7, history, brownian_path=path)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert _compose(["models=ito_map"]).model.brownian_features == "local"
    legacy = instantiate(_compose(["models=ito_map", "~model.brownian_features"]).model)
    assert legacy.brownian_features == "local"


@pytest.mark.parametrize("off_diagonal", ["progressive_self_distillation", "wong_zakai"])
def test_map_trainer_step_with_shifted_legendre(tmp_path, off_diagonal):
    from scisi.training.map_trainer import MapTrainer
    from scisi.training.trainer import EarlyStopping

    def batch():
        gen = torch.Generator().manual_seed(11)
        base = torch.randn(3, 1, 2, 2, generator=gen)
        return {
            "base": base,
            "target": base + torch.randn(base.shape, generator=gen),
            "field_history": base.unsqueeze(-1),
        }

    torch.manual_seed(0)
    model = ito("shifted_legendre", num=4)
    model.map_model.bias.data.fill_(0.0)
    instance = MapTrainer(
        num_epochs=1,
        model=model,
        train_dataloader=[batch()],
        val_dataloader=[batch()],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
        gradient_clipper=None,
        early_stopping=EarlyStopping(patience=3),
        device="cpu",
        checkpoint_dir=str(tmp_path),
        warmup_epochs=0,
        off_diagonal=off_diagonal,
    )
    model.map_model.seen.clear()
    loss = instance._train_step(instance._prepare_batch(batch()))
    assert torch.isfinite(loss) and instance.global_step == 1
    assert instance.model.map_model.bias.item() != 0.0
    seen = [f for f in instance.model.map_model.seen if f is not None]
    assert seen and all(f.shape == (3, 4, 2, 2) for f in seen)
    assert any(torch.count_nonzero(f) > 0 for f in seen)
