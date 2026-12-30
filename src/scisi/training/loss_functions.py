import math

import torch
import torch.nn as nn

POLAR_CONTRIBUTION = 1e-3


def cross_pair_energy_score(
    ensemble: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Cross-pair unbiased Energy Score (beta = 1, normalized by sqrt(D)).

    Args:
        ensemble: Ensemble predictions of shape ``[B, M, C, ...]`` where
            ``M = 2P >= 4`` members are ordered as antithetic pairs
            ``(0, 1), (2, 3), ...``.
        target: Ground-truth state of shape ``[B, C, ...]``.
        eps: Small positive constant inside ``sqrt`` so gradients remain finite
            when distances vanish.

    Returns:
        Scalar mean Energy Score across the batch, with the spread term
        restricted strictly to independent cross-pairs
        ``C = {(m, m') : m // 2 != m' // 2}`` (``|C| = M * (M - 2)``).
    """
    if ensemble.ndim < 3:
        raise ValueError(
            f"ensemble must have shape [B, M, C, ...], got {tuple(ensemble.shape)}."
        )
    expected_target = (ensemble.shape[0], *ensemble.shape[2:])
    if target.shape != expected_target:
        raise ValueError(
            f"target must have shape {expected_target}, got {tuple(target.shape)}."
        )
    m = ensemble.shape[1]
    if m < 4 or m % 2 != 0:
        raise ValueError(
            f"ensemble size M must be an even integer >= 4, got {m}."
        )
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and non-negative.")

    compute_dtype = torch.promote_types(ensemble.dtype, torch.float32)
    ens = ensemble.to(dtype=compute_dtype).flatten(2)  # [B, M, D]
    tgt = target.to(dtype=compute_dtype).flatten(1).unsqueeze(1)  # [B, 1, D]

    # Term 1: (1 / M) sum_m ||y_hat^(m) - y||_2 / sqrt(D)
    err_diff = ens - tgt
    error_term = torch.sqrt((err_diff * err_diff).mean(dim=-1) + eps).mean(dim=1)

    # Term 2: -1 / (2 |C|) sum_{(m, m') in C} ||y_hat^(m) - y_hat^(m')||_2 / sqrt(D)
    # By symmetry, averaging over unordered cross-pairs i // 2 < j // 2 matches
    # averaging over all |C| = M * (M - 2) ordered cross-pairs.
    idx_i = []
    idx_j = []
    for i in range(m):
        for j in range(i + 1, m):
            if i // 2 != j // 2:
                idx_i.append(i)
                idx_j.append(j)
    pair_diff = ens[:, idx_i] - ens[:, idx_j]
    spread_term = torch.sqrt((pair_diff * pair_diff).mean(dim=-1) + eps).mean(dim=1)

    return (error_term - 0.5 * spread_term).mean()


class LatitudeWeightedMSELoss(nn.Module):
    """
    Latitude weighted MSE loss.

    IMplementation is based on the following paper:
    https://arxiv.org/pdf/2507.20478v1
    """

    def __init__(
        self,
        latitudes: torch.Tensor,
        polar_contribution: float = POLAR_CONTRIBUTION,
    ):
        super(LatitudeWeightedMSELoss, self).__init__()
        self.latitudes = latitudes

        # Convert latitude from degrees to radians
        self.latitudes = torch.deg2rad(self.latitudes)

        self.polar_contribution = polar_contribution

        self.latitude_weights = self._compute_latitude_weights()

    def _compute_latitude_weights(self) -> torch.Tensor:
        """Compute the latitude weights."""

        expected_cos_latitudes = torch.mean(torch.cos(self.latitudes))

        weights = (
            self.polar_contribution
            + (1 - self.polar_contribution)
            * torch.cos(self.latitudes)
            / expected_cos_latitudes
        )

        return weights

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        latitude_weights = self.latitude_weights.repeat(
            pred.shape[0], pred.shape[1], 1
        ).unsqueeze(-1)
        latitude_weights = latitude_weights.to(pred.device)

        return torch.mean(latitude_weights * (pred - true) ** 2)
