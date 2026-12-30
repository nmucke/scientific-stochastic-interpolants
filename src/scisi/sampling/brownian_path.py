"""Coherent Gaussian drivers for conditional Itô maps.

The repository's stochastic interpolants use diffusion ``a * (1 - u)`` per lead
cell. On a single lead (``num_leads=1``), the integrated noise is a Brownian
motion in the variance clock ``q(t) = a**2 * (t - t**2 + t**3 / 3)``. For
Unified Horizon (``num_leads=L > 1``), normalized time ``t`` in ``[0, 1]`` is
partitioned into ``L`` equal cells with cumulative variance clock
``Q(t) = (cell) * a**2 / 3 + q(u(t))`` and ``Q(1) = L * a**2 / 3``. Lazy
Gaussian bridges give exact joint laws at any finite set of queried times,
without an SDE grid.
"""

from bisect import bisect_left
from functools import lru_cache
import math
from typing import Optional, Union

from numpy.polynomial.legendre import leggauss
import torch


def _validate_positive_int(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _cell_phase(t: float, num_leads: int) -> tuple[int, float]:
    """Map normalized time t in [0, 1] to (0-based cell index, local phase u)."""
    if num_leads == 1:
        return 0, t
    scaled = num_leads * t
    cell = min(int(math.floor(scaled)), num_leads - 1)
    u = min(max(scaled - cell, 0.0), 1.0)
    return cell, u


def _cell_unit_variance(u0: float, u1: float) -> float:
    """Cancellation-free unit-amplitude variance integral of (1 - v)^2 on [u0, u1]."""
    a, b = 1.0 - u0, 1.0 - u1
    return (u1 - u0) * (a * a + a * b + b * b) / 3.0


class _WeightedPathBase:
    """Shared time validation, variances and increments of ``M_t``.

    Subclasses cache M per batch entry and implement ``value``, ``features``
    and ``_copy_cache`` (used by ``fork``).
    """

    def __init__(
        self,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_leads: int = 1,
    ) -> None:
        if x.ndim < 2 or x.shape[0] == 0:
            raise ValueError("x must have a nonempty batch and a channel dimension")
        if not x.is_floating_point():
            raise TypeError("x must be a floating-point tensor")
        amplitude = float(gamma_multiplier)
        if not math.isfinite(amplitude) or amplitude < 0:
            raise ValueError("gamma_multiplier must be finite and nonnegative")
        _validate_positive_int(num_leads, "num_leads")
        self.shape = x.shape
        self.device = x.device
        self.dtype = x.dtype
        self.gamma_multiplier = amplitude
        self.generator = generator
        self.num_leads = num_leads

    def fork(self, generator: Optional[torch.Generator] = None):
        """Copy the observed path values, then independently refine between them.

        Cached tensors are shared and treated as immutable; the time/value lists
        are copied so new queries cannot modify the parent or sibling caches.
        The provided generator is used only for new queries. With ``None``, use
        the global torch RNG, advancing it normally; the parent's generator
        state is never copied or reset. For independent reproducible forks,
        provide differently seeded generators or one generator advanced across
        calls. Identically reseeding each fork would duplicate its refinements.
        """
        child = object.__new__(type(self))
        child.shape = self.shape
        child.device = self.device
        child.dtype = self.dtype
        child.gamma_multiplier = self.gamma_multiplier
        child.generator = generator
        child.num_leads = self.num_leads
        self._copy_cache(child)
        return child

    def _copy_cache(self, child) -> None:
        raise NotImplementedError

    def _randn(self, shape) -> torch.Tensor:
        return torch.randn(
            shape, device=self.device, dtype=self.dtype, generator=self.generator
        )

    def _batch_times(self, t) -> list[float]:
        # Use double precision for the variance clock, also for float32 states.
        times = torch.as_tensor(t, dtype=torch.float64).detach().to(device="cpu")
        times = times.reshape(-1)
        if times.numel() == 1:
            times = times.expand(self.shape[0])
        if times.numel() != self.shape[0]:
            raise ValueError("time must be scalar or contain one value per batch entry")
        if not torch.isfinite(times).all() or ((times < 0) | (times > 1)).any():
            raise ValueError("time must lie in [0, 1] and be finite")
        return times.tolist()

    def _interval_times(
        self, s, t, label: str = "increment"
    ) -> tuple[list[float], list[float]]:
        starts, ends = self._batch_times(s), self._batch_times(t)
        if any(end < start for start, end in zip(starts, ends)):
            raise ValueError(f"{label} end must not precede its start")
        return starts, ends

    def variance(self, s, t) -> torch.Tensor:
        """Return exact increment variances, with shape [batch, 1]."""
        starts, ends = self._interval_times(s, t, "increment")
        values = [self._variance_between(a, b) for a, b in zip(starts, ends)]
        return torch.tensor(values, device=self.device, dtype=self.dtype)[:, None]

    def _unit_variance_between(self, s: float, t: float) -> float:
        """Cancellation-free unit-amplitude clock increment (Q(t) - Q(s)) / a^2."""
        if self.num_leads == 1:
            return _cell_unit_variance(s, t)
        c_s, u_s = _cell_phase(s, self.num_leads)
        c_t, u_t = _cell_phase(t, self.num_leads)
        if c_s == c_t:
            return _cell_unit_variance(u_s, u_t)
        tail = (1.0 - u_s) ** 3 / 3.0
        middle = (c_t - c_s - 1) / 3.0
        head = _cell_unit_variance(0.0, u_t)
        return tail + middle + head

    def _variance_between(self, s: float, t: float) -> float:
        return self.gamma_multiplier**2 * self._unit_variance_between(s, t)

    def value(self, t) -> torch.Tensor:
        raise NotImplementedError

    def increment(self, s, t) -> torch.Tensor:
        """Return M_t - M_s from the shared realization; zero for s=t."""
        starts, ends = self._interval_times(s, t, "increment")
        # Passing double tensors avoids rounding Python-float lists to float32.
        starts_t = torch.tensor(starts, dtype=torch.float64)
        ends_t = torch.tensor(ends, dtype=torch.float64)
        return self.value(ends_t) - self.value(starts_t)

    def _feature_interval(self, s, t, num_features):
        """Validate the feature count and interval; return double [B] times."""
        _validate_positive_int(num_features, "num_features")
        starts, ends = self._interval_times(s, t, "feature interval")
        return (
            torch.tensor(starts, dtype=torch.float64),
            torch.tensor(ends, dtype=torch.float64),
        )


class WeightedBrownianPath(_WeightedPathBase):
    """A batch of independent paths of ``M_t = integral a*(1-r) dW_r``.

    Each coordinate of the state has its own independent driver. Reusing this
    object in a composed map preserves the same driving realization. Times
    may differ across batch entries. Path queries are random sampling
    operations and are intentionally not differentiable in query times.

    Values are cached; querying additional times samples their conditional
    Gaussian bridge law. Seeds reproduce an identical *query sequence*.
    Different query orders produce the same distribution, not necessarily
    the same realization for a given seed.
    """

    def __init__(
        self,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_leads: int = 1,
    ) -> None:
        super().__init__(x, gamma_multiplier, generator, num_leads=num_leads)
        zero = torch.zeros_like(x, requires_grad=False)
        end_scale = (
            self.gamma_multiplier / math.sqrt(3.0)
            if self.num_leads == 1
            else self.gamma_multiplier * math.sqrt(self.num_leads / 3.0)
        )
        end = self._randn(x.shape) * end_scale
        self._times = [[0.0, 1.0] for _ in range(x.shape[0])]
        self._values = [[zero[b], end[b]] for b in range(x.shape[0])]

    @classmethod
    def sample_like(
        cls,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_leads: int = 1,
    ) -> "WeightedBrownianPath":
        """Sample a driver with the batch, state shape, device and dtype of x."""
        return cls(
            x,
            gamma_multiplier=gamma_multiplier,
            generator=generator,
            num_leads=num_leads,
        )

    def _copy_cache(self, child) -> None:
        child._times = [times.copy() for times in self._times]
        child._values = [values.copy() for values in self._values]

    def value(self, t) -> torch.Tensor:
        """Query M_t, preserving the exact Gaussian joint law with cached values."""
        query = self._batch_times(t)
        result: list[Optional[torch.Tensor]] = [None] * self.shape[0]
        missing = []
        means = []
        variances = []
        for batch, time in enumerate(query):
            times = self._times[batch]
            values = self._values[batch]
            index = bisect_left(times, time)
            if index < len(times) and times[index] == time:
                result[batch] = values[index]
                continue
            left, right = times[index - 1], times[index]
            left_value, right_value = values[index - 1], values[index]
            left_variance = self._variance_between(left, time)
            right_variance = self._variance_between(time, right)
            total_variance = left_variance + right_variance
            weight = left_variance / total_variance if total_variance > 0 else 0.0
            means.append(left_value + weight * (right_value - left_value))
            variances.append(weight * right_variance)
            missing.append((batch, time, index))
        if missing:
            scale = torch.tensor(variances, device=self.device, dtype=self.dtype)
            scale = scale.sqrt().reshape(-1, *([1] * (len(self.shape) - 1)))
            draws = torch.stack(means) + scale * self._randn(
                (len(missing), *self.shape[1:])
            )
            for draw, (batch, time, index) in zip(draws, missing):
                self._times[batch].insert(index, time)
                self._values[batch].insert(index, draw)
                result[batch] = draw
        return torch.stack(result)

    def features(self, s, t, num_features: int) -> torch.Tensor:
        """Return chronological local martingale increments as spatial channels.

        Equal subdivisions of [s,t] give K features per physical channel.
        Output shape is [B, K*C, ...], with feature-major channel ordering.
        They retain their physical noise scale (no variance normalization).
        Their sum is the full interval increment. Using finitely many such
        features compresses the path; this is distinct from the exact joint
        law of the represented Gaussian values themselves.
        """
        starts, ends = self._feature_interval(s, t, num_features)
        values = [self.value(starts)]
        for index in range(1, num_features):
            time = starts + (ends - starts) * (index / num_features)
            values.append(self.value(time))
        values.append(self.value(ends))
        return torch.cat(
            [right - left for left, right in zip(values[:-1], values[1:])], dim=1
        )


class KarhunenLoeveBrownianPath(_WeightedPathBase):
    """``M_t`` driven by W whose first K Karhunen–Loève coefficients are explicit.

    On [0,1], ``W_t = sum_n xi_n phi_n(t)`` with ``xi_n = int e_n dW`` iid
    N(0,1), ``e_n(r) = sqrt(2) cos(w_n r)``, ``w_n = (n - 1/2) pi``. Then
    ``M_t = sum_{n<=K} xi_n m_n(t) + R_t`` with ``m_n(t) = E[M_t xi_n]`` and a
    centered Gaussian residual R independent of xi_1..xi_K, with covariance
    ``C_R(t,t') = q(min(t,t')) - sum_n m_n(t) m_n(t')``. R is not Markov, so a
    new time is drawn from R's exact Gaussian conditional given *all* cached
    times of its batch entry; the conditioning weights are scalars shared by
    all state coordinates. Features are xi_1..xi_K (Itô maps, arXiv
    2606.11156, Sec. 2.4), identical for every interval of one path.

    Caching, forking and seeding semantics match ``WeightedBrownianPath``.
    """

    # Relative eigenvalue cutoff of the pseudo-inverse and relative variance
    # below which a cached time carries no information about R (e.g. t=0).
    _RTOL = 1e-10

    def __init__(
        self,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_modes: int = 4,
        num_leads: int = 1,
    ) -> None:
        super().__init__(x, gamma_multiplier, generator, num_leads=num_leads)
        if self.num_leads != 1:
            raise ValueError(
                "KarhunenLoeveBrownianPath only supports num_leads=1; "
                "use ShiftedLegendreBrownianPath or WeightedBrownianPath for Unified Horizon."
            )
        _validate_positive_int(num_modes, "num_modes")
        self.num_modes = num_modes
        self._xi = self._randn((x.shape[0], num_modes, *x.shape[1:]))
        zero = torch.zeros_like(x, requires_grad=False)
        self._times = [[0.0] for _ in range(x.shape[0])]
        self._values = [[zero[b]] for b in range(x.shape[0])]
        self._residuals = [[zero[b]] for b in range(x.shape[0])]

    @classmethod
    def sample_like(
        cls,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_modes: int = 4,
        num_leads: int = 1,
    ) -> "KarhunenLoeveBrownianPath":
        """Sample a driver with the batch, state shape, device and dtype of x."""
        return cls(
            x,
            gamma_multiplier=gamma_multiplier,
            generator=generator,
            num_modes=num_modes,
            num_leads=num_leads,
        )

    def _copy_cache(self, child) -> None:
        child.num_modes = self.num_modes
        child._xi = self._xi
        child._times = [times.copy() for times in self._times]
        child._values = [values.copy() for values in self._values]
        child._residuals = [values.copy() for values in self._residuals]

    def _modes(self, times: torch.Tensor) -> torch.Tensor:
        """Unit-amplitude couplings m_n(t)/a, double [len(times), K]."""
        omega = torch.arange(1, self.num_modes + 1, dtype=torch.float64)
        omega = (omega - 0.5) * math.pi
        wt = times[:, None] * omega
        # 1 - cos(wt) = 2 sin^2(wt/2) avoids cancellation at small t.
        return math.sqrt(2.0) * (
            (1 - times[:, None]) * torch.sin(wt) / omega
            + 2 * torch.sin(wt / 2) ** 2 / omega**2
        )

    def _residual_kernel(self, times: torch.Tensor) -> torch.Tensor:
        """Unit-amplitude C_R/a^2 on the given double times."""
        low = torch.minimum(times[:, None], times[None, :])
        modes = self._modes(times)
        return low * (1 - low + low * low / 3) - modes @ modes.T

    def value(self, t) -> torch.Tensor:
        """Query M_t, preserving the exact Gaussian joint law with cached values."""
        query = self._batch_times(t)
        result: list[Optional[torch.Tensor]] = [None] * self.shape[0]
        missing = []
        means = []
        variances = []
        for batch, time in enumerate(query):
            times = self._times[batch]
            index = bisect_left(times, time)
            if index < len(times) and times[index] == time:
                result[batch] = self._values[batch][index]
                continue
            grid = torch.tensor(times + [time], dtype=torch.float64)
            kernel = self._residual_kernel(grid)
            prior = kernel[-1, -1].clamp_min(0.0).item()
            # Times with zero residual variance (t=0) carry no information; the
            # eigenvalue cutoff below handles near-degenerate cached times.
            keep = kernel.diagonal()[:-1] > 0.0
            keep_index = keep.nonzero().flatten()
            if prior <= 0.0 or keep_index.numel() == 0:
                weights = torch.zeros(0, dtype=torch.float64)
                variance = prior
            else:
                gram = kernel[keep_index][:, keep_index]
                cross = kernel[keep_index, -1]
                eigval, eigvec = torch.linalg.eigh(gram)
                cutoff = self._RTOL * eigval.abs().max()
                inverse = torch.where(
                    eigval > cutoff, 1 / eigval, torch.zeros_like(eigval)
                )
                weights = eigvec @ (inverse * (eigvec.T @ cross))
                variance = max(prior - float(cross @ weights), 0.0)
            residuals = self._residuals[batch]
            if weights.numel():
                stacked = torch.stack([residuals[i] for i in keep_index.tolist()])
                weights = weights.to(device=self.device, dtype=self.dtype)
                mean = torch.tensordot(weights, stacked, dims=1)
            else:
                mean = torch.zeros_like(residuals[0])
            means.append(mean)
            variances.append(self.gamma_multiplier**2 * variance)
            missing.append((batch, time, index))
        if missing:
            scale = torch.tensor(variances, device=self.device, dtype=self.dtype)
            scale = scale.sqrt().reshape(-1, *([1] * (len(self.shape) - 1)))
            draws = torch.stack(means) + scale * self._randn(
                (len(missing), *self.shape[1:])
            )
            rows = [batch for batch, _, _ in missing]
            modes = self._modes(
                torch.tensor([time for _, time, _ in missing], dtype=torch.float64)
            )
            modes = (self.gamma_multiplier * modes).to(self.device, self.dtype)
            coupled = torch.einsum("bk,bk...->b...", modes, self._xi[rows])
            for residual, path, (batch, time, index) in zip(
                draws, coupled + draws, missing
            ):
                self._times[batch].insert(index, time)
                self._residuals[batch].insert(index, residual)
                self._values[batch].insert(index, path)
                result[batch] = path
        return torch.stack(result)

    def features(self, s, t, num_features: int) -> torch.Tensor:
        """Return the KL coefficients xi_1..xi_K as spatial channels.

        Output shape is [B, K*C, ...], feature-major ([xi_1 over C channels,
        xi_2 over C channels, ...]); unit variance and independent of [s,t].
        ``num_features`` must equal ``num_modes``.
        """
        self._feature_interval(s, t, num_features)
        if num_features != self.num_modes:
            raise ValueError("num_features must equal the number of KL modes")
        return self._xi.reshape(self.shape[0], -1, *self.shape[2:]).clone()


def _shifted_legendre(z: torch.Tensor, num_modes: int) -> torch.Tensor:
    """Evaluate shifted Legendre polynomials P~_0..P~_{N-1} on [0, 1] in float64."""
    z = torch.as_tensor(z, dtype=torch.float64)
    x = 2.0 * z - 1.0
    polys = [torch.ones_like(x)]
    if num_modes > 1:
        polys.append(x)
    for n in range(1, num_modes - 1):
        polys.append(((2 * n + 1) * x * polys[-1] - n * polys[-2]) / (n + 1))
    return torch.stack(polys, dim=0)


@lru_cache(maxsize=32)
def _gauss_legendre_unit(
    num_modes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nodes, weights = leggauss(num_modes)
    x = torch.tensor(0.5 * (nodes + 1.0), dtype=torch.float64)
    w = torch.tensor(0.5 * weights, dtype=torch.float64)
    p_x = _shifted_legendre(x, num_modes)
    n = torch.arange(num_modes, dtype=torch.float64)
    quad = (p_x * w).T * (2.0 * n + 1.0)  # [Q, N]
    signs = (-1.0) ** (n[:, None] + n[None, :])
    return x, quad, signs


def _legendre_chen_matrices(
    lam: Union[float, torch.Tensor], num_modes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return lower-triangular Chen matrices A(lam), B(lam) in float64.

    Accepts a scalar float (returning ``[N, N]``) or a 1D tensor of shape
    ``[M]`` (returning ``[M, N, N]``). Follows Theorem B.3 of arXiv:2610.29605:
    ``A_{n,m}(lam) = (2m + 1) int_0^1 P~_m(x) P~_n(lam * x) dx`` (exact via
    N-point Gauss-Legendre quadrature) and ``B_{n,m}(lam) = (-1)^{n+m} A_{n,m}(1 - lam)``.
    """
    lam_t = torch.as_tensor(lam, dtype=torch.float64)
    if lam_t.ndim > 1:
        raise ValueError("lam must be a scalar or 1D tensor")
    scalar = lam_t.ndim == 0
    lam_1d = lam_t.reshape(-1)
    x, quad, signs = _gauss_legendre_unit(num_modes)
    p_lam = _shifted_legendre(lam_1d[:, None] * x[None, :], num_modes)  # [N, M, Q]
    a = torch.tril(p_lam.permute(1, 0, 2) @ quad)
    p_comp = _shifted_legendre((1.0 - lam_1d)[:, None] * x[None, :], num_modes)
    a_comp = torch.tril(p_comp.permute(1, 0, 2) @ quad)
    b = signs * a_comp
    if scalar:
        return a[0], b[0]
    return a, b


@lru_cache(maxsize=32)
def _legendre_start_derivative_matrix(num_modes: int) -> torch.Tensor:
    """Return upper-triangular Wong-Zakai start-time derivative matrix D in float64."""
    idx = torch.arange(num_modes)
    n = idx[:, None]
    m = idx[None, :]
    signs = torch.where(((n + m) % 2) == 0, 1.0, -1.0).to(torch.float64)
    upper = -(2.0 * m.to(torch.float64) + 1.0) * signs
    d = torch.triu(upper, diagonal=1)
    d.diagonal().copy_(-(idx.to(torch.float64) + 1.0))
    return d


class ShiftedLegendreBrownianPath(_WeightedPathBase):
    """Shifted Legendre stochastic-integral driver in the variance clock ``q(t)``.

    Each elementary cached interval ``[u, v]`` stores the first ``num_modes``
    shifted Legendre stochastic integrals ``I_{u,v}^{(n)}`` of ``M_t = W~_{q(t)}``
    with independent Gaussian marginals ``N(0, (q(v) - q(u)) / (2n + 1))``.
    Splitting an interval uses exact Hoffman-Ribak conditioning against the
    lower-triangular Chen composition matrices; querying ``features(s, t, N)``
    folds elementary intervals via Chen composition so mode 0 equals ``M_t - M_s``.

    Caching, forking and seeding semantics match ``WeightedBrownianPath``.
    """

    def __init__(
        self,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_modes: int = 4,
        num_leads: int = 1,
    ) -> None:
        super().__init__(x, gamma_multiplier, generator, num_leads=num_leads)
        _validate_positive_int(num_modes, "num_modes")
        self.num_modes = num_modes
        modes = torch.arange(num_modes, dtype=torch.float64)
        amplitude = (
            self.gamma_multiplier
            if self.num_leads == 1
            else self.gamma_multiplier * math.sqrt(self.num_leads)
        )
        mode_std = (amplitude / torch.sqrt(3.0 * (2.0 * modes + 1.0))).to(
            device=self.device, dtype=self.dtype
        )
        scale = mode_std.reshape(1, num_modes, *([1] * (len(self.shape) - 1)))
        initial = self._randn((x.shape[0], num_modes, *x.shape[1:])) * scale
        self._times = [[0.0, 1.0] for _ in range(x.shape[0])]
        self._coeffs = [[initial[b]] for b in range(x.shape[0])]

    @classmethod
    def sample_like(
        cls,
        x: torch.Tensor,
        gamma_multiplier: float = 1.0,
        generator: Optional[torch.Generator] = None,
        num_modes: int = 4,
        num_leads: int = 1,
    ) -> "ShiftedLegendreBrownianPath":
        """Sample a driver with the batch, state shape, device and dtype of x."""
        return cls(
            x,
            gamma_multiplier=gamma_multiplier,
            generator=generator,
            num_modes=num_modes,
            num_leads=num_leads,
        )

    def _copy_cache(self, child) -> None:
        child.num_modes = self.num_modes
        child._times = [times.copy() for times in self._times]
        child._coeffs = [coeffs.copy() for coeffs in self._coeffs]

    def negate(
        self, generator: Optional[torch.Generator] = None
    ) -> "ShiftedLegendreBrownianPath":
        """Return the exact antithetic twin path with negated cached modes.

        Pre-refine the parent path to all required query times before calling
        ``negate()`` so every queried interval returns the exact negated cached
        realization without drawing independent conditional bridges.
        """
        child = self.fork(generator=generator)
        child._coeffs = [[-c for c in coeffs] for coeffs in self._coeffs]
        return child

    def interleave_antithetic(
        self, generator: Optional[torch.Generator] = None
    ) -> "ShiftedLegendreBrownianPath":
        """Return a doubled-batch path interleaving each entry with its negated twin.

        Entry ``2 * k`` holds a copy of parent entry ``k`` and entry ``2 * k + 1``
        holds its exact negative from ``self.negate()``. Pre-refine ``self`` to
        all required query times before calling this method.
        """
        twin = self.negate(generator=generator)
        combined = self.fork(generator=generator)
        combined.shape = (2 * self.shape[0], *self.shape[1:])
        combined._times = [
            times.copy()
            for pair in zip(self._times, twin._times)
            for times in pair
        ]
        combined._coeffs = [
            coeffs.copy()
            for pair in zip(self._coeffs, twin._coeffs)
            for coeffs in pair
        ]
        return combined

    def _ensure_times(self, query: list[Optional[float]]) -> list[Optional[int]]:
        indices: list[Optional[int]] = [None] * self.shape[0]
        missing = []
        for batch, time in enumerate(query):
            if time is None:
                continue
            times = self._times[batch]
            coeffs = self._coeffs[batch]
            index = bisect_left(times, time)
            if index < len(times) and times[index] == time:
                indices[batch] = index
                continue
            left, right = times[index - 1], times[index]
            parent = coeffs[index - 1]
            v_left = self._variance_between(left, time)
            v_right = self._variance_between(time, right)
            if v_left == 0.0 or v_right == 0.0:
                left_c = parent if v_left > 0.0 else torch.zeros_like(parent)
                right_c = parent if v_right > 0.0 else torch.zeros_like(parent)
                times.insert(index, time)
                coeffs[index - 1] = left_c
                coeffs.insert(index, right_c)
                indices[batch] = index
                continue
            missing.append((batch, time, index, parent, v_left, v_right))

        if missing:
            m = len(missing)
            v_left = torch.tensor([item[4] for item in missing], dtype=torch.float64)
            v_right = torch.tensor([item[5] for item in missing], dtype=torch.float64)
            v_total = v_left + v_right
            lam = v_left / v_total
            a, b_mat = _legendre_chen_matrices(lam, self.num_modes)
            mode_weights = 2.0 * torch.arange(self.num_modes, dtype=torch.float64) + 1.0
            ratio = mode_weights[None, :] / mode_weights[:, None]
            k_left = lam[:, None, None] * ratio * a.transpose(-1, -2)
            k_right = (1.0 - lam)[:, None, None] * ratio * b_mat.transpose(-1, -2)
            a_t, b_t, k_left_t, k_right_t = torch.stack(
                (a, b_mat, k_left, k_right), dim=0
            ).to(device=self.device, dtype=self.dtype)
            stds = torch.sqrt(
                torch.stack((v_left, v_right), dim=1)[:, :, None] / mode_weights
            ).to(device=self.device, dtype=self.dtype)
            stds = stds.reshape(m, 2, self.num_modes, *([1] * (len(self.shape) - 1)))
            priors = self._randn((m, 2, self.num_modes, *self.shape[1:])) * stds
            prior_left, prior_right = priors[:, 0], priors[:, 1]
            parents = torch.stack([item[3] for item in missing], dim=0)
            residual = parents - (
                torch.einsum("bnm,bm...->bn...", a_t, prior_left)
                + torch.einsum("bnm,bm...->bn...", b_t, prior_right)
            )
            left_cs = prior_left + torch.einsum("bnm,bm...->bn...", k_left_t, residual)
            right_cs = prior_right + torch.einsum(
                "bnm,bm...->bn...", k_right_t, residual
            )
            for left_c, right_c, (batch, time, index, *_) in zip(
                left_cs, right_cs, missing
            ):
                self._times[batch].insert(index, time)
                self._coeffs[batch][index - 1] = left_c
                self._coeffs[batch].insert(index, right_c)
                indices[batch] = index

        return indices

    def value(self, t) -> torch.Tensor:
        """Query M_t, preserving the exact Gaussian joint law with cached values."""
        return self.increment(0.0, t)

    def increment(self, s, t) -> torch.Tensor:
        """Return M_t - M_s directly from elementary mode-0 increments; zero for s=t."""
        starts, ends = self._interval_times(s, t, "increment")
        # Inserting ends after starts cannot shift start_indices because s < t.
        start_indices = self._ensure_times(
            [a if a < b else None for a, b in zip(starts, ends)]
        )
        end_indices = self._ensure_times(
            [b if a < b else None for a, b in zip(starts, ends)]
        )
        result = []
        for batch, (s_idx, e_idx) in enumerate(zip(start_indices, end_indices)):
            if s_idx is None or e_idx is None:
                result.append(
                    torch.zeros(self.shape[1:], device=self.device, dtype=self.dtype)
                )
            else:
                result.append(
                    torch.stack([c[0] for c in self._coeffs[batch][s_idx:e_idx]]).sum(
                        dim=0
                    )
                )
        return torch.stack(result)

    def _features_on_interval(
        self, starts: list[float], ends: list[float]
    ) -> torch.Tensor:
        # Inserting ends after starts cannot shift start_indices because s < t.
        start_indices = self._ensure_times(
            [a if a < b else None for a, b in zip(starts, ends)]
        )
        end_indices = self._ensure_times(
            [b if a < b else None for a, b in zip(starts, ends)]
        )
        result = []
        for batch, (s_idx, e_idx) in enumerate(zip(start_indices, end_indices)):
            if s_idx is None or e_idx is None:
                result.append(
                    torch.zeros(
                        (self.num_modes, *self.shape[1:]),
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
                continue
            times = self._times[batch]
            coeffs = self._coeffs[batch]
            acc = coeffs[s_idx]
            v_acc = self._variance_between(times[s_idx], times[s_idx + 1])
            for j in range(s_idx + 1, e_idx):
                v_next = self._variance_between(times[j], times[j + 1])
                v_total = v_acc + v_next
                c_next = coeffs[j]
                if v_total == 0.0:
                    acc = torch.zeros_like(acc)
                elif v_acc == 0.0:
                    acc = c_next
                elif v_next > 0.0:
                    lam = v_acc / v_total
                    a, b_mat = _legendre_chen_matrices(lam, self.num_modes)
                    a_t, b_t = torch.stack((a, b_mat), dim=0).to(
                        device=self.device, dtype=self.dtype
                    )
                    acc = torch.einsum("nm,m...->n...", a_t, acc) + torch.einsum(
                        "nm,m...->n...", b_t, c_next
                    )
                v_acc = v_total
            result.append(acc)
        return torch.stack(result).reshape(self.shape[0], -1, *self.shape[2:])

    def features(self, s, t, num_features: int) -> torch.Tensor:
        """Return shifted Legendre stochastic integrals on [s, t] as spatial channels.

        Output shape is [B, N*C, ...], feature-major (mode 0 over all C channels,
        mode 1 over all C channels, ...), so ``features(s, t, N)[:, :C]`` equals
        ``increment(s, t)``. ``num_features`` must equal ``num_modes``.
        """
        starts_t, ends_t = self._feature_interval(s, t, num_features)
        if num_features != self.num_modes:
            raise ValueError("num_features must equal the number of Legendre modes")
        return self._features_on_interval(starts_t.tolist(), ends_t.tolist())

    def wong_zakai_start_tangents(
        self, s, t, num_features: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(feats, d_feats_ds, dm_ds)`` for the truncated Wong-Zakai path.

        Here ``dm_ds = +dM_s/ds = -d_feats_ds[:, :C]`` is the start-time
        derivative of the degree-N Wong-Zakai path on ``[s, t]``. Batch entries
        with ``s == t`` return zero features and zero tangents.
        """
        starts, ends = self._feature_interval(s, t, num_features)
        if num_features != self.num_modes:
            raise ValueError("num_features must equal the number of Legendre modes")
        feats = self._features_on_interval(starts.tolist(), ends.tolist())
        if self.num_leads == 1:
            a = 1.0 - starts
            b = 1.0 - ends
            denom = (ends - starts) * (a * a + a * b + b * b)
            active = ends > starts
            safe_denom = torch.where(active, denom, torch.ones_like(denom))
            rate = torch.where(
                active, 3.0 * a * a / safe_denom, torch.zeros_like(denom)
            )
        else:
            rate_vals = []
            for start, end in zip(starts.tolist(), ends.tolist()):
                if end <= start:
                    rate_vals.append(0.0)
                    continue
                _, u_s = _cell_phase(start, self.num_leads)
                dq_unit = self._unit_variance_between(start, end)
                if dq_unit <= 0.0:
                    rate_vals.append(0.0)
                else:
                    q_prime_unit = self.num_leads * (1.0 - u_s) ** 2
                    rate_vals.append(q_prime_unit / dq_unit)
            rate = torch.tensor(rate_vals, dtype=torch.float64)
        d_mat = _legendre_start_derivative_matrix(num_features).to(
            device=self.device, dtype=self.dtype
        )
        modes = feats.reshape(self.shape[0], num_features, *self.shape[1:])
        d_modes = torch.einsum("nm,bm...->bn...", d_mat, modes)
        rate_view = rate.to(device=self.device, dtype=self.dtype).reshape(
            self.shape[0], *([1] * (len(self.shape) - 1))
        )
        d_feats_ds = d_modes.reshape_as(feats) * rate_view
        dm_ds = -d_feats_ds[:, : self.shape[1]]
        return feats, d_feats_ds, dm_ds
