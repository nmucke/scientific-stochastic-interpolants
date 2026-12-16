"""Pre-sampling ancestor smoothing for sequential data assimilation.

Two-stage sequential update at assimilation cycle ``n``:

1. **Shift** (this module): move the conditioning ensemble ``u^{n-1}`` (and its
   history slots) using the new observation ``y^n`` and predictive covariance
   ``S = R + H Cov(u^n | u^{n-1}) H^T``.
2. **Generate** (existing guided sampler): draw ``u^n ~ p(u^n | y^n, u^{n-1})``
   from the shifted conditioning histories.

This module implements:

- Geometry and Step B model-noise observation covariance estimators
  (:func:`periodic_chordal_dist`, :func:`model_noise_obs_var`,
  :func:`model_noise_obs_cov`, :func:`stationary_obs_cov_1d`,
  :func:`stationary_obs_cov_2d`, re-exporting :func:`gaspari_cohn`).
- Step A antithetic mean-forecast read-outs (:func:`readout_fm`,
  :func:`readout_si`, :func:`readout_dm`).
- Steps C1/C2/C3 and D ensemble shift primitives in float64
  (:func:`shift_perturbed`, :func:`sqrt_transform`, :func:`shift_sqrt`,
  :func:`shift_letks`, plus optional :func:`shift_hybrid_enkpf`).
- :class:`AncestorSmoothing`, a :class:`BaseSmoother` subclass wired into
  :class:`BasePosterior` and directly instantiable from Hydra configs.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch

from scisi.particle_filter.enkf import gaspari_cohn
from scisi.posterior_models.base_smoother import BaseSmoother
from scisi.posterior_models.forecast_correction import (
    DTYPE,
    ROW_CHUNK,
    CoordinateLocalisation,
    _forked_rng,
    _model_device,
    draw_unguided_forecast,
    grid_localisation,
)

logger = logging.getLogger(__name__)
Tensor = torch.Tensor
RhoXY = Union[Tensor, Callable[[slice], Tensor]]

SHIFT_FORMS = ("letks", "perturbed", "sqrt")
S_MODELS = ("known", "online_diag", "online_cov", "stationary", "constant")
LETKS_CHUNK = 512


def _to_plain(x: Any) -> Any:
    """Recursively convert non-tensor sequences (e.g. Hydra ListConfig) to lists."""
    if isinstance(x, Sequence) and not isinstance(x, (str, bytes, Path, Tensor)):
        return [_to_plain(v) for v in x]
    return x


def _load_tensor(src: Union[str, Path], key: str) -> Tensor:
    """Load a tensor from a ``.npz`` or ``.pt`` file (with ``weights_only=True``)."""
    path = Path(src)
    if path.suffix == ".npz":
        with np.load(path) as npz:
            chosen = key if key in npz else npz.files[0]
            return torch.as_tensor(npz[chosen])
    obj = torch.load(path, map_location="cpu", weights_only=True)
    loaded = obj[key] if isinstance(obj, dict) else obj
    if not torch.is_tensor(loaded):
        raise ValueError(f"Loaded {key!r} from {path} is not a tensor")
    return loaded


def _cholesky_pd(S: Tensor) -> Tensor:
    """Lower Cholesky factor of 2D or batched 3D ``S`` with jitter fallback."""
    L, info = torch.linalg.cholesky_ex(S)
    L_mat: Tensor = L
    if bool((info == 0).all()):
        return L_mat
    eye = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device)
    diag_scale = S.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-30)
    jitter = 1e-10
    for _ in range(8):
        bad = info != 0
        logger.warning(
            "ancestor smoothing: jittering %d indefinite S block(s) by %.2e * scale",
            int(bad.sum().item()),
            jitter,
        )
        if S.ndim == 2:
            L_new, info = torch.linalg.cholesky_ex(S + (jitter * diag_scale) * eye)
            L_mat = L_new
        else:
            S_bad = S[bad] + (jitter * diag_scale[bad])[:, None, None] * eye
            L_new, info_new = torch.linalg.cholesky_ex(S_bad)
            L_mat = L_mat.clone()
            L_mat[bad] = L_new
            info = info.clone()
            info[bad] = info_new
        if bool((info == 0).all()):
            return L_mat
        jitter *= 100.0
    raise RuntimeError("ancestor smoothing: matrix is not positive definite")


def _compute_device(device: torch.device) -> torch.device:
    """Use CPU for float64 linear algebra when the input lives on MPS."""
    return torch.device("cpu") if device.type == "mps" else device


def _to_f64(x: Any, dev: torch.device) -> Tensor:
    """Convert tensor, array, scalar, or sequence to float64 on ``dev`` (MPS-safe)."""
    if torch.is_tensor(x):
        return x.to(dev).to(DTYPE)
    return torch.as_tensor(_to_plain(x), dtype=DTYPE, device=dev)


def _mix_seed(seed: int, counter: int) -> int:
    """Derive a per-call RNG seed decorrelated from ``seed``."""
    digest = hashlib.blake2b(
        f"ancestor-smoothing:{int(seed)}:{int(counter)}".encode(), digest_size=8
    )
    return int.from_bytes(digest.digest(), "little") >> 1


def _randn(
    shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Draw standard normal noise, handling ``generator`` device placement."""
    if generator is None:
        return torch.randn(tuple(shape), dtype=dtype, device=device)
    return torch.randn(
        tuple(shape), dtype=dtype, device=generator.device, generator=generator
    ).to(device)


def _slice_batch(
    t: Optional[Tensor],
    sl: slice,
    n_total: int,
    device: Optional[torch.device] = None,
) -> Optional[Tensor]:
    """Slice or broadcast a conditioning tensor along batch dim 0."""
    if t is None:
        return None
    size = sl.stop - sl.start
    out = t.expand(size, *t.shape[1:]) if t.shape[0] == 1 and n_total > 1 else t[sl]
    return out if device is None else out.to(device)


# ---------------------------------------------------------------------------
# Geometry & Step B: model-noise observation covariance S_q
# ---------------------------------------------------------------------------


def periodic_chordal_dist(
    a: Tensor,
    b: Tensor,
    period: Union[float, Sequence[float]],
) -> Tensor:
    """Chordal distance on a periodic 1D or ND domain (PSD with Gaspari-Cohn).

    Args:
        a: Coordinates of shape ``(Na,)`` or ``(Na, D)``.
        b: Coordinates of shape ``(Nb,)`` or ``(Nb, D)``.
        period: Domain period (scalar or length-``D`` sequence).

    Returns:
        Pairwise chordal distances of shape ``(Na, Nb)``.
    """
    a_t = torch.as_tensor(a)
    b_t = torch.as_tensor(b, device=a_t.device)
    if a_t.is_floating_point() and b_t.is_floating_point():
        dtype = torch.promote_types(a_t.dtype, b_t.dtype)
    else:
        dtype = torch.float32 if a_t.device.type == "mps" else DTYPE
    a_t, b_t = a_t.to(dtype=dtype), b_t.to(dtype=dtype)
    p = torch.as_tensor(period, dtype=dtype, device=a_t.device)
    if a_t.ndim == 1:
        p_scalar = p.reshape(-1)[0]
        diff = (a_t[:, None] - b_t[None, :]).abs()
        return (p_scalar / math.pi) * torch.sin(math.pi * diff / p_scalar).abs()
    diff = (a_t[:, None, :] - b_t[None, :, :]).abs()
    chord = (p / math.pi) * torch.sin(math.pi * diff / p)
    return torch.sqrt(torch.sum(chord**2, dim=-1))


def model_noise_obs_var(hf: Tensor, hf2: Tensor) -> Tensor:
    """Diagonal of ``H Cov(u^n | u^{n-1}) H^T`` from paired unguided forecasts."""
    return 0.5 * ((hf - hf2) ** 2).mean(dim=0)


def model_noise_obs_cov(
    hf: Tensor,
    hf2: Tensor,
    rho_yy: Optional[Tensor] = None,
    shrinkage: float = 0.0,
    ema_prev: Optional[Tensor] = None,
    ema_beta: float = 0.0,
) -> Tensor:
    """Correlated estimate of ``H Cov(u^n | u^{n-1}) H^T`` from paired forecasts.

    Supports diagonal shrinkage, Gaspari-Cohn tapering ``rho_yy``, and temporal
    EMA smoothing across assimilation cycles.
    """
    diff = hf - hf2
    cq = 0.5 * (diff.T @ diff) / diff.shape[0]
    if shrinkage > 0.0:
        cq = (1.0 - shrinkage) * cq + shrinkage * torch.diag(cq.diagonal())
    if rho_yy is not None:
        cq = rho_yy.to(dtype=cq.dtype, device=cq.device) * cq
    if ema_prev is not None and ema_beta > 0.0:
        cq = (
            ema_beta * ema_prev.to(dtype=cq.dtype, device=cq.device)
            + (1.0 - ema_beta) * cq
        )
    return cq


def stationary_obs_cov_1d(hf: Tensor, hf2: Tensor) -> Tensor:
    """Translation-invariant Toeplitz estimate of ``S_q`` on a periodic 1D grid."""
    diff = hf - hf2
    ny = diff.shape[1]
    psd = 0.5 * (torch.fft.rfft(diff, dim=1).abs() ** 2).mean(dim=0) / ny
    acf: Tensor = torch.fft.irfft(psd, n=ny)
    grid = torch.arange(ny, device=diff.device)
    return acf[(grid[:, None] - grid[None, :]) % ny]


def stationary_obs_cov_2d(
    hf: Tensor,
    hf2: Tensor,
    grid_shape: tuple[int, int],
) -> Tensor:
    """Translation-invariant BCCB estimate of ``S_q`` on a periodic 2D grid.

    Pools paired forecast differences across all 2D circular shifts via 2D FFT
    for a single-channel ``(H, W)`` uniform periodic sensor grid with
    ``Ny = H * W`` flattened in row-major order.
    """
    hy, wy = int(grid_shape[0]), int(grid_shape[1])
    ny = hy * wy
    diff = hf - hf2
    if diff.shape[1] != ny:
        raise ValueError(
            f"Expected Ny={ny} for grid_shape={(hy, wy)}, got {diff.shape[1]}"
        )
    diff_2d = diff.reshape(diff.shape[0], hy, wy)
    psd = 0.5 * (torch.fft.rfft2(diff_2d, dim=(-2, -1)).abs() ** 2).mean(dim=0) / ny
    acf: Tensor = torch.fft.irfft2(psd, s=(hy, wy))
    ii = torch.arange(hy, device=diff.device)
    jj = torch.arange(wy, device=diff.device)
    di = (ii[:, None] - ii[None, :]) % hy
    dj = (jj[:, None] - jj[None, :]) % wy
    return acf[di[:, None, :, None], dj[None, :, None, :]].reshape(ny, ny)


# ---------------------------------------------------------------------------
# Step A: antithetic mean-forecast read-outs
# ---------------------------------------------------------------------------


def _sample_readout_noise(
    u_prev: Tensor,
    shared_noise: bool = True,
    mask: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Draw ``N(0, I)`` read-out noise matching ``u_prev`` with sharing & mask."""
    if shared_noise and u_prev.ndim >= 2:
        single = _randn(u_prev.shape[1:], u_prev.dtype, u_prev.device, generator)
        eps = single.unsqueeze(0).expand_as(u_prev).clone()
    else:
        eps = _randn(u_prev.shape, u_prev.dtype, u_prev.device, generator)
    if mask is not None:
        eps = eps * mask.to(dtype=eps.dtype, device=eps.device)
    return eps


def readout_fm(
    velocity0: Callable[[Tensor, Tensor], Tensor],
    hist: Tensor,
    *,
    u_prev: Optional[Tensor] = None,
    antithetic: bool = True,
    shared_noise: bool = True,
    mask: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Mean forecast ``E[u^n | hist]`` from an FM/DM velocity at ``tau = 0``.

    For linear paths (``alpha = 1 - tau, beta = tau``),
    ``mu = v_0(eps, hist) + eps``. Antithetic evaluation
    ``0.5 * (v_0(eps, hist) + v_0(-eps, hist))`` cancels odd-order network
    error and read-out sampling noise.
    """
    u0 = (hist[:, -1] if hist.ndim == 3 else hist) if u_prev is None else u_prev
    eps = _sample_readout_noise(
        u0, shared_noise=shared_noise, mask=mask, generator=generator
    )
    if antithetic:
        return 0.5 * (velocity0(eps, hist) + velocity0(-eps, hist))
    return velocity0(eps, hist) + eps


def _si_schedule(
    tau: float,
    dtype: torch.dtype,
    device: torch.device,
    interpolation: Optional[Any],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Evaluate SI schedule terms ``(al, be, sig, ga, ga_d, u_coeff, denom)``."""
    t_t = torch.tensor(tau, dtype=dtype, device=device)
    if interpolation is None:
        al = 1.0 - t_t
        be = t_t**2
        ga = 1.0 - t_t
        ga_d = torch.tensor(-1.0, dtype=dtype, device=device)
        sig = (1.0 - t_t) * torch.sqrt(t_t)
        u_coeff = torch.tensor(0.0, dtype=dtype, device=device)
        denom = t_t * (2.0 - t_t)
        return al, be, sig, ga, ga_d, u_coeff, denom
    al = torch.as_tensor(interpolation.alpha(t_t), dtype=dtype, device=device)
    al_d = torch.as_tensor(interpolation.alpha_diff(t_t), dtype=dtype, device=device)
    be = torch.as_tensor(interpolation.beta(t_t), dtype=dtype, device=device)
    be_d = torch.as_tensor(interpolation.beta_diff(t_t), dtype=dtype, device=device)
    ga = torch.as_tensor(interpolation.gamma(t_t), dtype=dtype, device=device)
    ga_d = torch.as_tensor(interpolation.gamma_diff(t_t), dtype=dtype, device=device)
    sig = torch.as_tensor(interpolation.sigma(t_t), dtype=dtype, device=device)
    return al, be, sig, ga, ga_d, al * ga_d - al_d * ga, be_d * ga - be * ga_d


def readout_si(
    drift: Callable[[Tensor, Tensor, float], Tensor],
    hist: Tensor,
    *,
    u_prev: Optional[Tensor] = None,
    tau0: float = 0.2,
    antithetic: bool = True,
    shared_noise: bool = True,
    mask: Optional[Tensor] = None,
    tau_refine: Optional[float] = None,
    interpolation: Optional[Any] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Mean forecast ``E[u^n | hist]`` from an SI drift ``b_tau``.

    When ``interpolation is None``, uses the default quadratic schedule
    ``alpha = 1 - tau, beta = tau^2, sigma = (1 - tau) * sqrt(tau)``.
    Otherwise evaluates the general schedule identity from ``interpolation``.
    Optional ``tau_refine`` runs a second fixed-point read-out anchored at the
    first estimate, reusing the same ``eps``.
    """
    u0 = (hist[:, -1] if hist.ndim == 3 else hist) if u_prev is None else u_prev
    eps = _sample_readout_noise(
        u0, shared_noise=shared_noise, mask=mask, generator=generator
    )

    def _eval(anchor: Tensor, tau: float) -> Tensor:
        al, be, sig, ga, ga_d, u_coeff, denom = _si_schedule(
            tau, u0.dtype, u0.device, interpolation
        )
        base = al * u0 + be * anchor

        def _invert(xt: Tensor) -> Tensor:
            b = drift(xt, hist, tau)
            return (ga * b - ga_d * xt + u_coeff * u0) / denom

        if not antithetic:
            return _invert(base + sig * eps)
        return 0.5 * (_invert(base + sig * eps) + _invert(base - sig * eps))

    mu = _eval(u0, tau0)
    if tau_refine is not None:
        mu = _eval(mu, tau_refine)
    return mu


def readout_dm(
    denoise: Callable[[Tensor, Tensor, float], Tensor],
    hist: Tensor,
    interpolation: Any,
    *,
    u_prev: Optional[Tensor] = None,
    tau0: float = 0.2,
    antithetic: bool = True,
    shared_noise: bool = True,
    mask: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Mean forecast ``E[u^n | hist]`` via Tweedie denoiser read-out at ``tau0``."""
    u0 = (hist[:, -1] if hist.ndim == 3 else hist) if u_prev is None else u_prev
    eps = _sample_readout_noise(
        u0, shared_noise=shared_noise, mask=mask, generator=generator
    )
    t_t = torch.tensor(tau0, dtype=u0.dtype, device=u0.device)
    al = torch.as_tensor(interpolation.alpha(t_t), dtype=u0.dtype, device=u0.device)
    be = torch.as_tensor(interpolation.beta(t_t), dtype=u0.dtype, device=u0.device)
    base = be * u0

    def _tweedie(xt: Tensor) -> Tensor:
        return (xt - al * denoise(xt, hist, tau0)) / be

    if not antithetic:
        return _tweedie(base + al * eps)
    return 0.5 * (_tweedie(base + al * eps) + _tweedie(base - al * eps))


# ---------------------------------------------------------------------------
# Steps C1, C2, C3 & D: float64 ensemble shift primitives
# ---------------------------------------------------------------------------


def _prepare_y(y: Tensor, ny: int, dev: torch.device) -> Tensor:
    y64 = _to_f64(y, dev)
    if y64.ndim == 2 and y64.shape[0] == 1:
        y64 = y64.squeeze(0)
    if y64.ndim != 1 or y64.shape[0] != ny:
        raise ValueError(
            f"Expected y of shape ({ny},) or (1, {ny}), got {tuple(y.shape)}"
        )
    return y64


def _prepare_s(s: Tensor, ny: int, dev: torch.device) -> Tensor:
    s64 = _to_f64(s, dev)
    if (s64.ndim == 1 and s64.shape[0] == ny) or (
        s64.ndim == 2 and s64.shape == (ny, ny)
    ):
        return s64
    raise ValueError(
        f"Expected S of shape ({ny},) or ({ny}, {ny}), got {tuple(s.shape)}"
    )


def _prepare_lag_weights(
    lag_weights: Optional[Union[Sequence[float], Tensor]],
    n_lags: int,
    dev: torch.device,
) -> Tensor:
    if lag_weights is None:
        return torch.ones(n_lags, dtype=DTYPE, device=dev)
    lw = _to_f64(lag_weights, dev).reshape(-1)
    if lw.shape[0] != n_lags:
        raise ValueError(f"Expected lag_weights of length {n_lags}, got {lw.shape[0]}")
    return lw


def _prepare_mask(
    mask: Optional[Tensor],
    n_state: int,
    dev: torch.device,
) -> Optional[Tensor]:
    if mask is None:
        return None
    m64 = _to_f64(mask, dev).reshape(-1)
    if m64.numel() == 1:
        return m64.expand(n_state)
    if m64.numel() != n_state:
        raise ValueError(f"Expected mask of length 1 or {n_state}, got {m64.numel()}")
    return m64


def _rho_chunk(rho_xy: RhoXY, rows: slice, dev: torch.device) -> Tensor:
    taper = rho_xy(rows) if callable(rho_xy) else rho_xy[rows]
    return taper.to(dev).to(DTYPE)


def _whiten(Yc: Tensor, dbar: Tensor, S: Tensor) -> tuple[Tensor, Tensor]:
    """Whiten observation anomalies ``(E, Ny)`` and innovation ``(Ny,)`` by ``S``."""
    if S.ndim == 1:
        inv_sd = torch.rsqrt(S)
        return Yc * inv_sd, dbar * inv_sd
    Ls = _cholesky_pd(S)
    yt = torch.linalg.solve_triangular(Ls, Yc.T, upper=False).T
    dt = torch.linalg.solve_triangular(Ls, dbar.unsqueeze(1), upper=False).squeeze(1)
    return yt, dt


def _compute_diagnostics(
    hist: Tensor,
    out: Tensor,
    Cyy: Tensor,
    S: Tensor,
    dbar: Tensor,
) -> dict[str, float]:
    """Compute innovation chi-squared, shift-over-spread, and spread ratio."""
    s_mat = torch.diag(S) if S.ndim == 1 else S
    L_tot = _cholesky_pd(Cyy + s_mat)
    sol = torch.cholesky_solve(dbar.unsqueeze(1), L_tot).squeeze(1)
    v_before = hist[:, -1].var(dim=0, unbiased=True).sum()
    v_after = out[:, -1].var(dim=0, unbiased=True).sum()
    mean_shift = torch.linalg.vector_norm(
        out[:, -1].mean(dim=0) - hist[:, -1].mean(dim=0)
    )
    return {
        "innovation_chi2": float((dbar @ sol) / dbar.shape[0]),
        "shift_over_spread": float(mean_shift / (torch.sqrt(v_before) + 1e-300)),
        "spread_ratio": float(torch.sqrt(v_after / (v_before + 1e-300))),
    }


def _eigh_sqrt_transform(
    gram: Tensor,
    rhs: Tensor,
    E: int,
    ds: float,
) -> Tensor:
    """Compute ``T = wbar 1^T + W`` from whitened Gram matrix and RHS.

    Supports unbatched ``([E, E], [E]) -> [E, E]`` and batched
    ``([B, E, E], [B, E]) -> [B, E, E]``.
    """
    lam, U = torch.linalg.eigh(gram)
    lam_t: Tensor = lam.clamp_min(0.0)
    u_mat: Tensor = U
    ds_f = float(ds)
    dinv = 1.0 / ((E - 1) + ds_f * lam_t)
    wbar = ds_f * (
        (u_mat * dinv.unsqueeze(-2)) @ (u_mat.transpose(-1, -2) @ rhs.unsqueeze(-1))
    ).squeeze(-1)
    W = (u_mat * torch.sqrt((E - 1) * dinv).unsqueeze(-2)) @ u_mat.transpose(-1, -2)
    T: Tensor = wbar.unsqueeze(-1) + W
    return T


def _apply_sqrt_transform(
    hist64: Tensor,
    T: Tensor,
    lw: Tensor,
    m64: Optional[Tensor],
) -> Tensor:
    """Apply a global ``E x E`` square-root transform ``T`` across history lags."""
    out = hist64.clone()
    for lag in range(hist64.shape[1]):
        w_lag = float(lw[lag])
        if w_lag == 0.0:
            continue
        anom = hist64[:, lag] - hist64[:, lag].mean(dim=0, keepdim=True)
        inc = (T.T @ anom) - anom
        if m64 is not None:
            inc = inc * m64
        out[:, lag] = hist64[:, lag] + w_lag * inc
    return out


def _apply_batched_sqrt_transform(
    out: Tensor,
    hist64: Tensor,
    T_batch: Tensor,
    rows: slice,
    active_lags: Sequence[int],
    lw: Tensor,
    m64: Optional[Tensor],
) -> None:
    """Apply per-site ``[B, E, E]`` transforms across ``active_lags`` for ``rows``."""
    m_chunk = None if m64 is None else m64[rows]
    for lag in active_lags:
        col = hist64[:, lag, rows]
        anom = col - col.mean(dim=0, keepdim=True)
        inc = torch.einsum("bef,eb->fb", T_batch, anom) - anom
        if m_chunk is not None:
            inc = inc * m_chunk
        out[:, lag, rows] = col + float(lw[lag]) * inc


def shift_perturbed(
    hist: Tensor,
    yhat: Tensor,
    y: Tensor,
    S: Tensor,
    *,
    rho_xy: Optional[RhoXY] = None,
    rho_yy: Optional[Tensor] = None,
    temper: float = 1.0,
    gain: float = 1.0,
    mask: Optional[Tensor] = None,
    lag_weights: Optional[Union[Sequence[float], Tensor]] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[Tensor, dict[str, float]]:
    """Ancestor shift, perturbed-observation form (Form C1).

    Computes in float64 with centered perturbations ``zeta ~ N(0, S / temper)``.
    Uses an ensemble-space fast path when ``rho_xy is None and E <= N``, and
    chunks over state rows when ``rho_xy`` is provided (tensor or slice
    callable).
    """
    E, L, N = hist.shape
    if E < 2:
        raise ValueError("shift_perturbed requires at least 2 ensemble members")
    if float(temper) <= 0.0:
        raise ValueError("temper must be positive")
    dev = _compute_device(hist.device)
    hist64 = hist.to(dev).to(DTYPE)
    yhat64 = yhat.to(dev).to(DTYPE)
    ny = yhat64.shape[1]
    y64 = _prepare_y(y, ny, dev)
    s64 = _prepare_s(S, ny, dev)
    lw = _prepare_lag_weights(lag_weights, L, dev)
    m64 = _prepare_mask(mask, N, dev)

    y_mean = yhat64.mean(dim=0)
    yc = yhat64 - y_mean
    cyy = (yc.T @ yc) / (E - 1)
    if rho_yy is not None:
        cyy = rho_yy.to(dev).to(DTYPE) * cyy

    s_eff = s64 / float(temper)
    z = _randn((E, ny), DTYPE, dev, generator)
    if s_eff.ndim == 1:
        zeta = z * torch.sqrt(s_eff)
        s_eff_mat = torch.diag(s_eff)
    else:
        Ls = _cholesky_pd(s_eff)
        zeta = z @ Ls.T
        s_eff_mat = s_eff
    zeta = zeta - zeta.mean(dim=0, keepdim=True)

    innov = y64 + zeta - yhat64
    wy = torch.cholesky_solve(innov.T, _cholesky_pd(cyy + s_eff_mat)).T

    out = hist64.clone()
    active_lags = [lag for lag in range(L) if float(lw[lag]) != 0.0]
    gain_f = float(gain)
    if rho_xy is None:
        for lag in active_lags:
            anom = hist64[:, lag] - hist64[:, lag].mean(dim=0, keepdim=True)
            if E <= N:
                inc = ((wy @ yc.T) / (E - 1)) @ anom
            else:
                inc = wy @ ((anom.T @ yc) / (E - 1)).T
            if m64 is not None:
                inc = inc * m64
            out[:, lag] = out[:, lag] + (gain_f * float(lw[lag])) * inc
    elif active_lags:
        anoms = [
            hist64[:, lag] - hist64[:, lag].mean(dim=0, keepdim=True)
            for lag in active_lags
        ]
        for start in range(0, N, ROW_CHUNK):
            rows = slice(start, min(start + ROW_CHUNK, N))
            taper = _rho_chunk(rho_xy, rows, dev)
            m_chunk = None if m64 is None else m64[rows]
            for lag, anom in zip(active_lags, anoms):
                cxy_chunk = (anom[:, rows].T @ yc) / (E - 1)
                inc = wy @ (taper * cxy_chunk).T
                if m_chunk is not None:
                    inc = inc * m_chunk
                out[:, lag, rows] = out[:, lag, rows] + (gain_f * float(lw[lag])) * inc

    diag = _compute_diagnostics(hist64, out, cyy, s64, y64 - y_mean)
    return out.to(dtype=hist.dtype).to(device=hist.device), diag


def sqrt_transform(
    Yc: Tensor,
    S: Tensor,
    dbar: Tensor,
    ds: float = 1.0,
) -> Tensor:
    """``E x E`` deterministic square-root transform ``T = wbar 1^T + W``.

    Supports 1D diagonal or 2D full/tapered ``S`` via an ``E x E`` symmetric
    eigendecomposition in float64.
    """
    E = Yc.shape[0]
    if E < 2:
        raise ValueError("sqrt_transform requires at least 2 ensemble members")
    dev = _compute_device(Yc.device)
    yc64 = Yc.to(dev).to(DTYPE)
    s64 = _prepare_s(S, yc64.shape[1], dev)
    d64 = dbar.to(dev).to(DTYPE)
    yt, dt = _whiten(yc64, d64, s64)
    T = _eigh_sqrt_transform(yt @ yt.T, yt @ dt, E, ds)
    return T.to(dtype=Yc.dtype).to(device=Yc.device)


def shift_sqrt(
    hist: Tensor,
    y: Tensor,
    predict_obs: Callable[[Tensor], Tensor],
    S: Tensor,
    *,
    n_pseudo: int = 1,
    temper: float = 1.0,
    mask: Optional[Tensor] = None,
    lag_weights: Optional[Union[Sequence[float], Tensor]] = None,
) -> Tensor:
    """Ancestor shift, deterministic square-root form (Form C2, unlocalised).

    ``predict_obs(hist) -> (E, Ny)`` is re-evaluated at each of ``n_pseudo``
    homotopy pseudo-steps.
    """
    E, L, N = hist.shape
    if E < 2:
        raise ValueError("shift_sqrt requires at least 2 ensemble members")
    if int(n_pseudo) < 1:
        raise ValueError("n_pseudo must be >= 1")
    if float(temper) <= 0.0:
        raise ValueError("temper must be positive")
    dev = _compute_device(hist.device)
    out = hist.to(dev).to(DTYPE).clone()
    lw = _prepare_lag_weights(lag_weights, L, dev)
    m64 = _prepare_mask(mask, N, dev)
    ds = float(temper) / int(n_pseudo)
    s64: Optional[Tensor] = None
    y64: Optional[Tensor] = None

    for _ in range(int(n_pseudo)):
        yhat = predict_obs(out.to(dtype=hist.dtype).to(device=hist.device))
        yhat64 = yhat.to(dev).to(DTYPE)
        ny = yhat64.shape[1]
        if s64 is None:
            s64 = _prepare_s(S, ny, dev)
            y64 = _prepare_y(y, ny, dev)
        assert y64 is not None
        y_mean = yhat64.mean(dim=0)
        T = sqrt_transform(yhat64 - y_mean, s64, y64 - y_mean, ds=ds)
        out = _apply_sqrt_transform(out, T, lw, m64)

    return out.to(dtype=hist.dtype).to(device=hist.device)


def shift_letks(
    hist: Tensor,
    yhat: Tensor,
    y: Tensor,
    S: Tensor,
    *,
    rho_xy: Optional[RhoXY] = None,
    temper: float = 1.0,
    mask: Optional[Tensor] = None,
    lag_weights: Optional[Union[Sequence[float], Tensor]] = None,
) -> tuple[Tensor, dict[str, float]]:
    """Ancestor shift, deterministic R-localised square-root form (Form C3 / LETKS).

    Reduces identically to global :func:`sqrt_transform` when ``rho_xy is None``.
    When ``rho_xy`` is provided (tensor ``[N, Ny]`` or slice callable), weights
    each grid point's active sensors ``I_i = {j : rho_xy[i, j] > 0}`` by
    ``sqrt(rho_xy[i, j])`` and applies batched local ``E x E`` transforms for
    both 1D diagonal and 2D correlated ``S``.
    """
    E, L, N = hist.shape
    if E < 2:
        raise ValueError("shift_letks requires at least 2 ensemble members")
    if float(temper) <= 0.0:
        raise ValueError("temper must be positive")
    dev = _compute_device(hist.device)
    hist64 = hist.to(dev).to(DTYPE)
    yhat64 = yhat.to(dev).to(DTYPE)
    ny = yhat64.shape[1]
    y64 = _prepare_y(y, ny, dev)
    s64 = _prepare_s(S, ny, dev)
    lw = _prepare_lag_weights(lag_weights, L, dev)
    m64 = _prepare_mask(mask, N, dev)

    y_mean = yhat64.mean(dim=0)
    yc = yhat64 - y_mean
    dbar = y64 - y_mean
    ds_f = float(temper)

    if rho_xy is None:
        T = sqrt_transform(yc, s64, dbar, ds=ds_f)
        out = _apply_sqrt_transform(hist64, T, lw, m64)
    else:
        out = hist64.clone()
        active_lags = [lag for lag in range(L) if float(lw[lag]) != 0.0]
        if active_lags and s64.ndim == 1:
            inv_sd = torch.rsqrt(s64)
            yc_w = yc * inv_sd
            dbar_w = dbar * inv_sd
            for start in range(0, N, LETKS_CHUNK):
                rows = slice(start, min(start + LETKS_CHUNK, N))
                rho_c = _rho_chunk(rho_xy, rows, dev).clamp_min(0.0)
                w_yc = rho_c[:, None, :] * yc_w[None, :, :]
                T_batch = _eigh_sqrt_transform(w_yc @ yc_w.T, w_yc @ dbar_w, E, ds=ds_f)
                _apply_batched_sqrt_transform(
                    out, hist64, T_batch, rows, active_lags, lw, m64
                )
        elif active_lags:
            for start in range(0, N, ROW_CHUNK):
                rows = slice(start, min(start + ROW_CHUNK, N))
                rho_block = _rho_chunk(rho_xy, rows, dev).clamp_min(0.0)
                if m64 is not None:
                    rho_block = torch.where(
                        m64[rows, None] == 0.0,
                        torch.zeros_like(rho_block),
                        rho_block,
                    )
                k_max = int((rho_block > 0.0).sum(dim=1).max().item())
                if k_max == 0:
                    continue
                b_blk = rho_block.shape[0]
                sub = max(1, min(b_blk, (2**20) // max(k_max * k_max, 1)))
                for sub_s in range(0, b_blk, sub):
                    sub_e = min(sub_s + sub, b_blk)
                    rho_sub = rho_block[sub_s:sub_e]
                    sub_rows = slice(start + sub_s, start + sub_e)
                    vals, idx = torch.topk(rho_sub, k=k_max, dim=1)
                    valid = vals > 0.0
                    sr = vals.clamp_min(0.0).sqrt()
                    s_loc = s64[idx[:, :, None], idx[:, None, :]]
                    pair_valid = valid[:, :, None] & valid[:, None, :]
                    s_loc = (
                        torch.where(pair_valid, s_loc, torch.zeros_like(s_loc))
                        + (~valid).to(DTYPE).diag_embed()
                    )
                    L_loc = _cholesky_pd(s_loc)
                    yc_loc = yc[:, idx].permute(1, 0, 2) * sr[:, None, :]
                    d_loc = dbar[idx] * sr
                    yt_T = torch.linalg.solve_triangular(
                        L_loc, yc_loc.transpose(-1, -2), upper=False
                    )
                    dt = torch.linalg.solve_triangular(
                        L_loc, d_loc.unsqueeze(-1), upper=False
                    )
                    gram = yt_T.transpose(-1, -2) @ yt_T
                    rhs = (yt_T.transpose(-1, -2) @ dt).squeeze(-1)
                    T_batch = _eigh_sqrt_transform(gram, rhs, E, ds=ds_f)
                    _apply_batched_sqrt_transform(
                        out, hist64, T_batch, sub_rows, active_lags, lw, m64
                    )

    cyy = (yc.T @ yc) / (E - 1)
    diag = _compute_diagnostics(hist64, out, cyy, s64, dbar)
    return out.to(dtype=hist.dtype).to(device=hist.device), diag


def shift_hybrid_enkpf(
    hist: Tensor,
    y: Tensor,
    predict_obs: Callable[[Tensor], Tensor],
    S: Tensor,
    *,
    ess_frac: float = 0.5,
    generator: Optional[torch.Generator] = None,
) -> tuple[Tensor, float]:
    """Optional nonlinear Stage 1 extension: adaptive Hybrid EnKPF.

    Splits the observation likelihood into ``p^gamma * p^(1 - gamma)`` using
    the largest ``gamma in [0, 1]`` keeping ``ESS(gamma) >= ess_frac * E``.
    Applies exact 1D quantile OT (when ``N == L == 1``) or systematic
    resampling for ``gamma``, followed by deterministic :func:`shift_sqrt` for
    the remaining ``1 - gamma``.
    """
    E, L, N = hist.shape
    if E < 2:
        raise ValueError("shift_hybrid_enkpf requires at least 2 ensemble members")
    dev = _compute_device(hist.device)
    out = hist.to(dev).to(DTYPE).clone()
    yhat64 = predict_obs(hist).to(dev).to(DTYPE)
    ny = yhat64.shape[1]
    y64 = _prepare_y(y, ny, dev)
    s64 = _prepare_s(S, ny, dev)

    res = y64 - yhat64
    if s64.ndim == 1:
        ll = -0.5 * torch.sum((res**2) / s64, dim=1)
    else:
        z = torch.linalg.solve_triangular(_cholesky_pd(s64), res.T, upper=False).T
        ll = -0.5 * torch.sum(z**2, dim=1)
    ll = ll - ll.max()

    def _ess(gam: float) -> tuple[float, Tensor]:
        w = torch.exp(gam * ll)
        w = w / w.sum()
        return float(1.0 / torch.sum(w**2)), w

    target_ess = float(ess_frac) * E
    ess1, w1 = _ess(1.0)
    if ess1 >= target_ess:
        gam, w = 1.0, w1
    else:
        lo, hi = 0.0, 1.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            if _ess(mid)[0] >= target_ess:
                lo = mid
            else:
                hi = mid
        gam, w = lo, _ess(lo)[1]

    if gam > 1e-6:
        if N == 1 and L == 1:
            x = out[:, 0, 0]
            order = torch.argsort(x)
            xs, ws = x[order], w[order]
            cdf = (torch.cumsum(ws, dim=0) - 0.5 * ws) / ws.sum()
            q = (torch.arange(E, dtype=DTYPE, device=dev) + 0.5) / E
            hi_idx = torch.searchsorted(cdf, q).clamp(1, E - 1)
            lo_idx = hi_idx - 1
            cdf_lo, cdf_hi = cdf[lo_idx], cdf[hi_idx]
            frac = ((q - cdf_lo) / (cdf_hi - cdf_lo).clamp_min(1e-300)).clamp(0.0, 1.0)
            interp = xs[lo_idx] + frac * (xs[hi_idx] - xs[lo_idx])
            out[:, 0, 0] = torch.where(
                q <= cdf[0], xs[0], torch.where(q >= cdf[-1], xs[-1], interp)
            )
        else:
            u0 = (
                0.5
                if generator is None
                else float(
                    torch.rand((), device=generator.device, generator=generator).item()
                )
            )
            positions = (u0 + torch.arange(E, dtype=DTYPE, device=dev)) / E
            idx = torch.searchsorted(torch.cumsum(w, dim=0), positions).clamp(max=E - 1)
            out = out[idx]

    out_orig = out.to(dtype=hist.dtype).to(device=hist.device)
    if 1.0 - gam > 1e-6:
        out_orig = shift_sqrt(out_orig, y, predict_obs, S, n_pseudo=1, temper=1.0 - gam)
    return out_orig, float(gam)


# ---------------------------------------------------------------------------
# Diagnostics & BaseSmoother integration
# ---------------------------------------------------------------------------


class SmootherDiagnostics:
    """Per-step diagnostic log for :class:`AncestorSmoothing`."""

    KEYS = ("innovation_chi2", "shift_over_spread", "spread_ratio")

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear all recorded steps."""
        self.records = []

    def add(self, phys_idx: Optional[int], diag: dict[str, float]) -> None:
        """Append one step's diagnostics."""
        self.records.append({"phys_idx": phys_idx, **diag})

    def as_dict(self) -> dict[str, Any]:
        """Return column-oriented dictionary of recorded metrics."""
        if not self.records:
            return {}
        out: dict[str, Any] = {"phys_idx": [r["phys_idx"] for r in self.records]}
        for key in self.KEYS:
            if key in self.records[0]:
                out[key] = [r[key] for r in self.records]
        return out


def _to_hist(field_history: Tensor) -> Tensor:
    """Reshape ``[E, *state_shape, L]`` to ``[E, L, N]``."""
    e_dim, l_dim = field_history.shape[0], field_history.shape[-1]
    return field_history.reshape(e_dim, -1, l_dim).transpose(1, 2).contiguous()


def _from_hist(hist: Tensor, orig_shape: torch.Size) -> Tensor:
    """Reshape ``[E, L, N]`` back to ``[E, *state_shape, L]``."""
    return hist.transpose(1, 2).reshape(orig_shape)


def _extract_obs(observations: Tensor, e_dim: int, ny: int) -> Tensor:
    """Extract a single 1D observation vector ``(Ny,)`` from ``observations``."""
    if observations.ndim == 1 and observations.shape[0] == ny:
        return observations
    if observations.ndim == 2 and observations.shape[1] == ny:
        if observations.shape[0] == 1:
            return observations[0]
        if observations.shape[0] == e_dim and torch.allclose(
            observations, observations[:1]
        ):
            return observations[0]
    raise ValueError(
        f"Expected observations of shape ({ny},), (1, {ny}), or identical "
        f"({e_dim}, {ny}), got {tuple(observations.shape)}"
    )


class AncestorSmoothing(BaseSmoother):
    """Pre-sampling ancestor smoother for sequential assimilation.

    Runs Steps A (antithetic mean-forecast read-out), B (predictive covariance
    ``S = R + S_q``), and C/D (ensemble shift of ``field_history``) inside
    :meth:`BasePosterior._pre_sample` before Stage 2 guided generation.

    All parameters are flat keyword arguments so Hydra
    ``hydra.utils.instantiate`` works directly.
    """

    def __init__(
        self,
        enabled: bool = True,
        shift_form: str = "letks",
        temper: float = 1.0,
        gain: float = 1.0,
        n_pseudo: int = 1,
        readout_tau0: float = 0.2,
        readout_antithetic: bool = True,
        readout_shared_noise: bool = True,
        readout_tau_refine: Optional[float] = None,
        s_model: str = "online_cov",
        sq_known: Optional[Union[float, Sequence[Any], Tensor, str, Path]] = None,
        n_noise_members: int = 8,
        s_shrinkage: float = 0.1,
        s_ema_beta: float = 0.8,
        stationary_grid_shape: Optional[Sequence[int]] = None,
        localisation: Optional[CoordinateLocalisation] = None,
        lag_weights: Optional[Sequence[float]] = None,
        mask: Optional[Union[Tensor, Sequence[Any], str, Path]] = None,
        forecast_num_steps: Optional[int] = None,
        forecast_stepper: Optional[Callable[..., Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the ancestor smoother.

        Args:
            enabled: Master switch; ``False`` makes :meth:`apply` a no-op.
            shift_form: Update form: ``"letks"`` (C3), ``"perturbed"`` (C1), or
                ``"sqrt"`` (C2, unlocalised).
            temper: Likelihood tempering factor in ``(0, 1]`` (divides ``S``).
            gain: Update multiplier (``> 0``); only allowed with
                ``shift_form="perturbed"`` when ``!= 1.0``.
            n_pseudo: Number of homotopy pseudo-steps (``>= 1``); only allowed
                with ``shift_form="sqrt"`` when ``> 1``.
            readout_tau0: Pseudo-time in ``(0, 1)`` for SI / Tweedie read-out.
            readout_antithetic: Use antithetic ``+/- eps`` read-out pairs.
            readout_shared_noise: Share read-out noise across ensemble members.
            readout_tau_refine: Optional second pseudo-time in ``(0, 1)`` for
                two-step SI fixed-point refinement.
            s_model: Model-noise observation covariance estimator: ``"known"``,
                ``"constant"``, ``"online_diag"``, ``"online_cov"``, or
                ``"stationary"``.
            sq_known: Known model-noise observation covariance
                ``S_q = Cov(H(x_1) | hist)`` (scalar, ``[Ny]``, ``[Ny, Ny]``,
                or ``.pt``/``.npz`` path), required when ``s_model`` is
                ``"known"`` or ``"constant"``. Added to ``R`` to form
                ``S = R + S_q`` (NOT total ``S``).
            n_noise_members: Number of members used for paired forecasts in
                online ``S_q`` estimation.
            s_shrinkage: Diagonal shrinkage weight in ``[0, 1]`` for
                ``s_model="online_cov"``.
            s_ema_beta: Temporal EMA smoothing weight in ``[0, 1)`` for
                ``s_model="online_cov"``.
            stationary_grid_shape: Optional ``(H, W)`` 2D sensor grid shape for
                ``s_model="stationary"`` (2D FFT pooling; 1D FFT if ``None``).
            localisation: Optional :class:`CoordinateLocalisation` (not
                supported with ``shift_form="sqrt"``).
            lag_weights: Optional per-slot weights of length ``L``.
            mask: Optional spatial mask tensor, sequence, or ``.npz``/``.pt``
                path (overrides ``posterior.model.mask``).
            forecast_num_steps: Optional override for unguided forecast steps.
            forecast_stepper: Optional override for unguided forecast stepper.
            seed: Optional base RNG seed (forked per call).
        """
        if shift_form not in SHIFT_FORMS:
            raise ValueError(f"shift_form must be one of {SHIFT_FORMS}")
        if not (0.0 < float(temper) <= 1.0):
            raise ValueError("temper must lie in (0, 1]")
        if float(gain) <= 0.0:
            raise ValueError("gain must be positive")
        if int(n_pseudo) < 1:
            raise ValueError("n_pseudo must be >= 1")
        if shift_form == "sqrt" and localisation is not None:
            raise ValueError(
                "shift_form='sqrt' does not support localisation; "
                "use 'letks' or 'perturbed'"
            )
        if int(n_pseudo) > 1 and shift_form != "sqrt":
            raise ValueError("n_pseudo > 1 is only supported for shift_form='sqrt'")
        if float(gain) != 1.0 and shift_form != "perturbed":
            raise ValueError("gain != 1.0 is only supported for shift_form='perturbed'")
        if not (0.0 < float(readout_tau0) < 1.0):
            raise ValueError("readout_tau0 must lie in (0, 1)")
        if readout_tau_refine is not None and not (
            0.0 < float(readout_tau_refine) < 1.0
        ):
            raise ValueError("readout_tau_refine must lie in (0, 1)")
        if s_model not in S_MODELS:
            raise ValueError(f"s_model must be one of {S_MODELS}")
        if int(n_noise_members) < 1:
            raise ValueError("n_noise_members must be >= 1")
        if not (0.0 <= float(s_shrinkage) <= 1.0):
            raise ValueError("s_shrinkage must lie in [0, 1]")
        if not (0.0 <= float(s_ema_beta) < 1.0):
            raise ValueError("s_ema_beta must lie in [0, 1)")
        if stationary_grid_shape is not None and (
            len(stationary_grid_shape) != 2
            or any(int(dim) < 1 for dim in stationary_grid_shape)
        ):
            raise ValueError(
                "stationary_grid_shape must be a 2-tuple of positive integers"
            )
        if forecast_num_steps is not None and int(forecast_num_steps) < 1:
            raise ValueError("forecast_num_steps must be >= 1")

        self.enabled = bool(enabled)
        self.shift_form = shift_form
        self.temper = float(temper)
        self.gain = float(gain)
        self.n_pseudo = int(n_pseudo)
        self.readout_tau0 = float(readout_tau0)
        self.readout_antithetic = bool(readout_antithetic)
        self.readout_shared_noise = bool(readout_shared_noise)
        self.readout_tau_refine = (
            None if readout_tau_refine is None else float(readout_tau_refine)
        )
        self.s_model = s_model
        self.sq_known = sq_known
        self.n_noise_members = int(n_noise_members)
        self.s_shrinkage = float(s_shrinkage)
        self.s_ema_beta = float(s_ema_beta)
        self.stationary_grid_shape = (
            None
            if stationary_grid_shape is None
            else (int(stationary_grid_shape[0]), int(stationary_grid_shape[1]))
        )
        self.localisation = localisation
        self.lag_weights = (
            None if lag_weights is None else [float(w) for w in lag_weights]
        )
        self.mask = mask
        self.forecast_num_steps = (
            None if forecast_num_steps is None else int(forecast_num_steps)
        )
        self.forecast_stepper = forecast_stepper
        self.seed = None if seed is None else int(seed)

        self.diagnostics = SmootherDiagnostics()
        self.current_phys_idx: Optional[int] = None
        self._ema_sq: Optional[Tensor] = None
        self._calls = 0
        self._loaded_mask: Optional[tuple[Any, Tensor]] = None
        self._loaded_sq: Optional[tuple[Any, Tensor]] = None

    def reset(self) -> None:
        """Reset per-trajectory diagnostics and EMA covariance state.

        Does not reset the call counter ``_calls`` (each call and trajectory
        gets fresh seeded noise; instantiate a new smoother to repeat a run).
        """
        self.diagnostics.reset()
        self._ema_sq = None
        self.current_phys_idx = None

    def check_supported(self, posterior: Any) -> None:
        """Reject SMC/unsupported posteriors and validate ``s_model`` settings."""
        from scisi.posterior_models.base_posterior import BasePosterior

        cls = type(posterior)
        resample = getattr(posterior, "resample", None)
        custom = isinstance(posterior, BasePosterior) and any(
            getattr(cls, h) is not getattr(BasePosterior, h)
            for h in ("_post_step", "_post_sample")
        )
        if (
            not getattr(posterior, "supports_ancestor_smoothing", True)
            or bool(resample)
            or (custom and resample is None)
        ):
            raise NotImplementedError(
                f"{cls.__name__} does not support ancestor smoothing: "
                "it is (or may be) an SMC sampler that already reweights ancestors."
            )
        if self.s_model in ("known", "constant") and self.sq_known is None:
            raise ValueError(f"s_model={self.s_model!r} requires sq_known")

    def _resolve_mask(
        self,
        posterior: Any,
        state_shape: tuple[int, ...],
    ) -> tuple[Optional[Tensor], Optional[Tensor]]:
        """Resolve optional spatial mask into ``(state_mask [1, *S], flat_mask [N])``."""
        raw: Optional[Tensor] = None
        if self.mask is not None:
            if isinstance(self.mask, (str, Path)):
                if self._loaded_mask is None or self._loaded_mask[0] != self.mask:
                    self._loaded_mask = (self.mask, _load_tensor(self.mask, "mask"))
                raw = self._loaded_mask[1]
            else:
                raw = torch.as_tensor(_to_plain(self.mask))
        else:
            model_mask = getattr(getattr(posterior, "model", None), "mask", None)
            if torch.is_tensor(model_mask) and model_mask.numel() > 1:
                raw = model_mask

        if raw is None:
            return None, None

        m = raw.detach()
        if m.ndim == len(state_shape) + 1 and m.shape[0] == 1:
            m = m.squeeze(0)
        if m.ndim == 1 and m.numel() == math.prod(state_shape):
            m = m.reshape(state_shape)
        else:
            m = m.expand(state_shape)
        return m.unsqueeze(0), m.reshape(-1)

    def _load_sq_known(self) -> Tensor:
        """Load or convert ``self.sq_known`` to a tensor (cached for file paths)."""
        if self.sq_known is None:
            raise ValueError(f"s_model={self.s_model!r} requires sq_known")
        if isinstance(self.sq_known, (str, Path)):
            if self._loaded_sq is None or self._loaded_sq[0] != self.sq_known:
                self._loaded_sq = (self.sq_known, _load_tensor(self.sq_known, "sq"))
            return self._loaded_sq[1]
        if torch.is_tensor(self.sq_known):
            return self.sq_known
        return torch.as_tensor(_to_plain(self.sq_known), dtype=DTYPE)

    def _predict_mean_obs(
        self,
        posterior: Any,
        field_history: Tensor,
        operator: Any,
        field_cond: Optional[Tensor],
        pars_cond: Optional[Tensor],
        batch_size: int,
        state_mask: Optional[Tensor],
    ) -> Tensor:
        """Step A: mean-forecast read-out ``mu_hat`` mapped to observation space."""
        from scisi.models.diffusion_model import DenoiseDiffusionModel
        from scisi.models.flow_matching_model import FlowMatchingModel
        from scisi.models.follmer_stochastic_interpolant import (
            FollmerStochasticInterpolant,
        )

        model = posterior.model
        n_total = field_history.shape[0]
        dev = _model_device(posterior, field_history.device)
        fh_dtype, fh_dev = field_history.dtype, field_history.device
        u_prev = field_history[..., -1]
        bs = max(1, int(batch_size))

        def _eval_chunked(
            fn: Callable[..., Tensor],
            x: Tensor,
            hist: Tensor,
            tau: float,
        ) -> Tensor:
            chunks: list[Tensor] = []
            for start in range(0, x.shape[0], bs):
                sl = slice(start, min(start + bs, x.shape[0]))
                x_sl = x[sl].to(dev)
                t_sl = torch.full((x_sl.shape[0], 1), tau, dtype=x_sl.dtype, device=dev)
                out_sl = fn(
                    x_sl,
                    t_sl,
                    hist[sl].to(dev),
                    _slice_batch(field_cond, sl, n_total, dev),
                    _slice_batch(pars_cond, sl, n_total, dev),
                )
                chunks.append(out_sl.to(dtype=fh_dtype, device=fh_dev))
            return torch.cat(chunks, dim=0)

        vel_fn: Optional[Callable[..., Tensor]] = None
        if isinstance(model, FlowMatchingModel):
            vel_fn = model.drift
        elif (
            isinstance(model, DenoiseDiffusionModel)
            and model.velocity_model is not None
        ):
            vel_fn = model.velocity_model

        if hasattr(model, "mean_forecast"):
            mu_hat: Tensor = model.mean_forecast(
                field_history.to(dev),
                field_cond=None if field_cond is None else field_cond.to(dev),
                pars_cond=None if pars_cond is None else pars_cond.to(dev),
            ).to(dtype=fh_dtype, device=fh_dev)
        elif vel_fn is not None:
            fn_v = vel_fn
            mu_hat = readout_fm(
                lambda x, h: _eval_chunked(fn_v, x, h, 0.0),
                field_history,
                u_prev=u_prev,
                antithetic=self.readout_antithetic,
                shared_noise=self.readout_shared_noise,
                mask=state_mask,
            )
        elif (
            isinstance(model, DenoiseDiffusionModel) and model.denoise_model is not None
        ):
            fn_d = model.denoise_model
            mu_hat = readout_dm(
                lambda x, h, tau: _eval_chunked(fn_d, x, h, tau),
                field_history,
                model.interpolation,
                u_prev=u_prev,
                tau0=self.readout_tau0,
                antithetic=self.readout_antithetic,
                shared_noise=self.readout_shared_noise,
                mask=state_mask,
            )
        elif isinstance(model, FollmerStochasticInterpolant):
            mu_hat = readout_si(
                lambda x, h, tau: _eval_chunked(model.drift, x, h, tau),
                field_history,
                u_prev=u_prev,
                tau0=self.readout_tau0,
                antithetic=self.readout_antithetic,
                shared_noise=self.readout_shared_noise,
                mask=state_mask,
                tau_refine=self.readout_tau_refine,
                interpolation=model.interpolation,
            )
        else:
            raise NotImplementedError(
                f"Unsupported model type for ancestor smoothing readout: "
                f"{type(model).__name__}"
            )

        obs_pred: Tensor = operator(mu_hat.to(dtype=fh_dtype, device=fh_dev))
        return obs_pred

    def _estimate_s(
        self,
        posterior: Any,
        field_history: Tensor,
        operator: Any,
        obs_var: Union[float, Tensor],
        ny: int,
        num_steps: int,
        stepper: Callable[..., Any],
        field_cond: Optional[Tensor],
        pars_cond: Optional[Tensor],
        batch_size: int,
        rho_yy: Optional[Tensor],
        dev: torch.device,
    ) -> Tensor:
        """Step B: form ``S = R + S_q`` in float64 on ``dev``."""
        R = _to_f64(obs_var, dev).reshape(-1)
        if R.numel() == 1:
            R = R.expand(ny)
        elif R.numel() != ny:
            raise ValueError(f"obs_var has {R.numel()} entries, expected 1 or {ny}")

        if self.s_model in ("known", "constant"):
            sq_raw = self._load_sq_known().to(dev).to(DTYPE)
            if sq_raw.ndim == 0 or (sq_raw.ndim == 1 and sq_raw.numel() == 1):
                sq_raw = sq_raw.reshape(1).expand(ny)
            sq = _prepare_s(sq_raw, ny, dev)
        else:
            n_total = field_history.shape[0]
            m = min(self.n_noise_members, n_total)
            sl = slice(0, m)
            fh_m = field_history[sl]
            fc_m = _slice_batch(field_cond, sl, n_total)
            pc_m = _slice_batch(pars_cond, sl, n_total)
            raw_steps = (
                self.forecast_num_steps
                if self.forecast_num_steps is not None
                else getattr(posterior, "ode_steps", num_steps)
            )
            steps = int(num_steps if raw_steps is None else raw_steps)
            fstep = self.forecast_stepper or stepper

            def _draw_obs() -> Tensor:
                f = draw_unguided_forecast(
                    posterior,
                    fh_m,
                    steps,
                    fstep,
                    field_cond=fc_m,
                    pars_cond=pc_m,
                    batch_size=batch_size,
                )
                obs_f: Tensor = operator(
                    f.to(dtype=field_history.dtype, device=field_history.device)
                )
                return obs_f.to(dev).to(DTYPE)

            hf1, hf2 = _draw_obs(), _draw_obs()
            if self.s_model == "online_diag":
                sq = model_noise_obs_var(hf1, hf2)
            elif self.s_model == "online_cov":
                ema_prev = (
                    self._ema_sq
                    if self._ema_sq is not None and self._ema_sq.shape == (ny, ny)
                    else None
                )
                sq = model_noise_obs_cov(
                    hf1,
                    hf2,
                    rho_yy=rho_yy,
                    shrinkage=self.s_shrinkage,
                    ema_prev=ema_prev,
                    ema_beta=self.s_ema_beta,
                )
                self._ema_sq = sq.detach().clone()
            elif self.stationary_grid_shape is not None:
                sq = stationary_obs_cov_2d(hf1, hf2, self.stationary_grid_shape)
            else:
                spatial_dims = sum(1 for d in field_history.shape[2:-1] if d > 1)
                if spatial_dims >= 2:
                    logger.warning(
                        "ancestor smoothing: s_model='stationary' without "
                        "stationary_grid_shape uses 1D FFT on a %dD spatial state",
                        spatial_dims,
                    )
                sq = stationary_obs_cov_1d(hf1, hf2)

        return R + sq if sq.ndim == 1 else torch.diag(R) + sq

    def apply(
        self,
        posterior: Any,
        field_history: Tensor,
        observations: Tensor,
        num_steps: int,
        stepper: Callable[..., Any],
        field_cond: Optional[Tensor] = None,
        pars_cond: Optional[Tensor] = None,
        batch_size: int = 128,
    ) -> Tensor:
        """Return the ancestor-smoothed ``field_history`` before Stage 2 sampling."""
        if not self.enabled:
            return field_history
        E = field_history.shape[0]
        if E < 2:
            raise ValueError("AncestorSmoothing requires at least 2 ensemble members")

        lik = posterior.likelihood_model
        operator = getattr(lik, "obs_operator", None)
        obs_var = getattr(lik, "original_variance", None)
        if operator is None or obs_var is None:
            raise ValueError(
                "AncestorSmoothing requires likelihood_model.obs_operator and "
                "likelihood_model.original_variance"
            )

        state_shape = tuple(int(s) for s in field_history.shape[1:-1])
        state_mask, flat_mask = self._resolve_mask(posterior, state_shape)
        dev = _compute_device(field_history.device)
        devices = [
            field_history.device,
            _model_device(posterior, field_history.device),
        ]
        rng_ctx = (
            contextlib.nullcontext()
            if self.seed is None
            else _forked_rng(devices, _mix_seed(self.seed, self._calls))
        )

        with torch.no_grad(), rng_ctx:
            yhat = self._predict_mean_obs(
                posterior,
                field_history,
                operator,
                field_cond,
                pars_cond,
                batch_size,
                state_mask,
            )
            ny = yhat.shape[1]
            y_vec = _extract_obs(observations, E, ny)

            ref = torch.empty(0, dtype=DTYPE, device=dev)
            loc = self.localisation
            rho_yy = None if loc is None else loc.obs_obs(operator, ref)
            rho_xy: Optional[Callable[[slice], Tensor]] = (
                None
                if loc is None
                else (lambda rows: loc.state_obs(operator, rows, ref))
            )

            S = self._estimate_s(
                posterior,
                field_history,
                operator,
                obs_var,
                ny,
                num_steps,
                stepper,
                field_cond,
                pars_cond,
                batch_size,
                rho_yy,
                dev,
            )

            hist = _to_hist(field_history)
            if self.shift_form == "letks":
                out_hist, diag = shift_letks(
                    hist,
                    yhat,
                    y_vec,
                    S,
                    rho_xy=rho_xy,
                    temper=self.temper,
                    mask=flat_mask,
                    lag_weights=self.lag_weights,
                )
            elif self.shift_form == "perturbed":
                out_hist, diag = shift_perturbed(
                    hist,
                    yhat,
                    y_vec,
                    S,
                    rho_xy=rho_xy,
                    rho_yy=rho_yy,
                    temper=self.temper,
                    gain=self.gain,
                    mask=flat_mask,
                    lag_weights=self.lag_weights,
                )
            else:
                first_call = True

                def _predict(h: Tensor) -> Tensor:
                    nonlocal first_call
                    if first_call:
                        first_call = False
                        return yhat
                    fh = _from_hist(h, field_history.shape)
                    return self._predict_mean_obs(
                        posterior,
                        fh,
                        operator,
                        field_cond,
                        pars_cond,
                        batch_size,
                        state_mask,
                    )

                out_hist = shift_sqrt(
                    hist,
                    y_vec,
                    _predict,
                    S,
                    n_pseudo=self.n_pseudo,
                    temper=self.temper,
                    mask=flat_mask,
                    lag_weights=self.lag_weights,
                )
                yhat64 = yhat.to(dev).to(DTYPE)
                y_mean64 = yhat64.mean(dim=0)
                yc64 = yhat64 - y_mean64
                cyy64 = (yc64.T @ yc64) / (E - 1)
                diag = _compute_diagnostics(
                    hist.to(dev).to(DTYPE),
                    out_hist.to(dev).to(DTYPE),
                    cyy64,
                    S,
                    y_vec.to(dev).to(DTYPE) - y_mean64,
                )

        self.diagnostics.add(self.current_phys_idx, diag)
        self._calls += 1
        return _from_hist(out_hist, field_history.shape).to(
            dtype=field_history.dtype, device=field_history.device
        )


__all__ = [
    "AncestorSmoothing",
    "CoordinateLocalisation",
    "LETKS_CHUNK",
    "SHIFT_FORMS",
    "S_MODELS",
    "SmootherDiagnostics",
    "gaspari_cohn",
    "grid_localisation",
    "model_noise_obs_cov",
    "model_noise_obs_var",
    "periodic_chordal_dist",
    "readout_dm",
    "readout_fm",
    "readout_si",
    "shift_hybrid_enkpf",
    "shift_letks",
    "shift_perturbed",
    "shift_sqrt",
    "sqrt_transform",
    "stationary_obs_cov_1d",
    "stationary_obs_cov_2d",
]
