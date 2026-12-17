"""Analytic dynamics and offline lifecycle checks for MapTrainer."""

import copy
import json
from pathlib import Path

from numpy.polynomial.legendre import leggauss
import pytest
import torch
from torch import nn

from scisi.architectures.map_conditioning import MapConditionedNetwork
from scisi.architectures.u_net import UNet
from scisi.models.flow_map_model import FlowMapModel
from scisi.models.follmer_ito_map_model import FollmerItoMapModel
from scisi.models.interpolations import (
    LinearDeterministicInterpolation,
    QuadraticStochasticInterpolation,
)
from scisi.sampling.brownian_path import (
    KarhunenLoeveBrownianPath,
    WeightedBrownianPath,
)
from scisi.training.map_trainer import (
    OFF_DIAGONAL_LOSSES,
    MapTrainer,
    lagrangian_self_distillation_loss,
    progressive_self_distillation_loss,
    wong_zakai_imf_loss,
    wong_zakai_loss,
)
from scisi.training.trainer import EarlyStopping


class ConstantMapNetwork(nn.Module):
    def __init__(self, value=0.4):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))

    def forward(self, x, cond, **kwargs):
        return self.value.expand_as(x)


def batch():
    generator = torch.Generator().manual_seed(11)
    base = torch.randn(3, 1, 2, 2, generator=generator)
    return {
        "base": base,
        "target": base + torch.randn(base.shape, generator=generator),
        "field_history": base.unsqueeze(-1),
    }


def trainer(tmp_path, stochastic, value=0.4, brownian_features="local", **kwargs):
    network = ConstantMapNetwork(value)
    if stochastic:
        model = FollmerItoMapModel(
            QuadraticStochasticInterpolation(gamma_multiplier=0.3),
            network,
            brownian_features=brownian_features,
        )
    else:
        model = FlowMapModel(LinearDeterministicInterpolation(), network)
    return MapTrainer(
        num_epochs=kwargs.pop("num_epochs", 1),
        model=model,
        train_dataloader=[batch(), batch()],
        val_dataloader=[batch()],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9),
        gradient_clipper=None,
        early_stopping=EarlyStopping(patience=3),
        device="cpu",
        checkpoint_dir=str(tmp_path),
        warmup_epochs=0,
        **kwargs,
    )


WONG_ZAKAI_OFF_DIAGONAL = ["wong_zakai", "wong_zakai_imf"]
OFF_DIAGONAL = [
    "progressive_self_distillation",
    "lagrangian_self_distillation",
    *WONG_ZAKAI_OFF_DIAGONAL,
]


def _brownian_features(off_diagonal):
    return "shifted_legendre" if off_diagonal in WONG_ZAKAI_OFF_DIAGONAL else "local"


class LinearFlowMapNetwork(nn.Module):
    """Average velocity of dx/dt = a x: exact, or the one-step Euler map."""

    def __init__(self, a=0.7, exact=True):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(a))
        self.exact = exact

    def forward(self, x, cond, **kwargs):
        gap = (cond[:, 1:] - cond[:, :1]).reshape(-1, 1, 1, 1)
        if not self.exact:
            return self.a * x
        # (e^{a h} - 1) / h, continued to a at h = 0.
        safe = torch.where(gap > 0, gap, torch.ones_like(gap))
        ratio = torch.where(gap > 0, torch.expm1(self.a * safe) / safe, self.a)
        return ratio * x


@pytest.mark.parametrize(
    "loss",
    [
        progressive_self_distillation_loss,
        lagrangian_self_distillation_loss,
        wong_zakai_loss,
        wong_zakai_imf_loss,
    ],
)
@pytest.mark.parametrize("exact", [True, False])
def test_off_diagonal_losses_vanish_exactly_for_the_true_flow_map(loss, exact):
    model = FlowMapModel(
        LinearDeterministicInterpolation(), LinearFlowMapNetwork(exact=exact)
    )
    x = torch.randn(4, 1, 2, 2)
    s = torch.tensor([[0.0], [0.1], [0.3], [0.5]])
    t = torch.tensor([[1.0], [0.6], [0.4], [0.9]])
    u = (s + t) / 2
    value = loss(model, model, nn.MSELoss(), x, s, u, t, None, {})
    if exact:
        assert value.item() < 1e-10
    else:
        assert value.item() > 1e-3


class ExactLinearWongZakaiNetwork(nn.Module):
    """Exact average drift of dX/dr = a X + dM^{(N)}/dr on [s, t].

    G_{s,t}(x; I) = ((e^{a(t-s)} - 1)/(t-s)) x
                    + (1/(t-s)) int_s^t (e^{a(t-r)} - 1) dM_r^{(N,s,t)}/dr dr
    evaluated via Gauss-Legendre quadrature over u = (r - s)/(t - s) in [0, 1].
    Setting ``active_modes < num_modes`` drops Legendre modes n >= active_modes.
    """

    def __init__(self, a=0.7, num_modes=3, active_modes=None, quad_order=16):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a)))
        self.num_modes = num_modes
        self.active_modes = num_modes if active_modes is None else active_modes
        nodes, weights = leggauss(quad_order)
        self.register_buffer("u", torch.tensor(0.5 * (nodes + 1.0), dtype=torch.float64))
        self.register_buffer("w", torch.tensor(0.5 * weights, dtype=torch.float64))

    def forward(self, x, cond, path_features=None, **kwargs):
        s = cond[:, :1]
        t = cond[:, 1:]
        gap = t - s
        safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))
        ratio = torch.where(gap > 0, torch.expm1(self.a * safe_gap) / safe_gap, self.a)
        drift = ratio.reshape(-1, 1, 1, 1) * x
        if path_features is None or self.active_modes == 0:
            return drift

        u = self.u.to(device=x.device, dtype=x.dtype)
        w = self.w.to(device=x.device, dtype=x.dtype)
        r = s + gap * u[None, :]
        a_s, a_t, a_r = 1.0 - s, 1.0 - t, 1.0 - r
        denom = a_s * a_s + a_s * a_t + a_t * a_t
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        z = u[None, :] * (a_s * a_s + a_s * a_r + a_r * a_r) / safe_denom

        xi = 2.0 * z - 1.0
        polys = [torch.ones_like(xi)]
        if self.active_modes > 1:
            polys.append(xi)
        for n in range(1, self.active_modes - 1):
            polys.append(((2 * n + 1) * xi * polys[-1] - n * polys[-2]) / (n + 1))
        p_stack = torch.stack(polys, dim=1)

        exp_ratio = torch.where(
            gap > 0,
            torch.expm1(self.a * (t - r)) / safe_gap,
            self.a * (1.0 - u[None, :]),
        )
        integrand = exp_ratio * (3.0 * a_r * a_r / safe_denom) * w[None, :]
        integrand = torch.where(denom > 0, integrand, torch.zeros_like(integrand))
        mode_weights = 2.0 * torch.arange(
            self.active_modes, device=x.device, dtype=x.dtype
        ) + 1.0
        kernel = torch.einsum("bq,bmq,m->bm", integrand, p_stack, mode_weights)
        modes = path_features.reshape(x.shape[0], self.num_modes, *x.shape[1:])
        integral = torch.einsum("bm,bm...->b...", kernel, modes[:, : self.active_modes])
        return drift + integral


@pytest.mark.parametrize("loss", [wong_zakai_loss, wong_zakai_imf_loss])
@pytest.mark.parametrize("active_modes", [3, 2, 1])
def test_wong_zakai_losses_vanish_exactly_for_stochastic_linear_flow(
    loss, active_modes
):
    torch.manual_seed(17)
    num_modes = 3
    model = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.8),
        ExactLinearWongZakaiNetwork(
            a=0.7, num_modes=num_modes, active_modes=active_modes
        ),
        num_path_features=num_modes,
        brownian_features="shifted_legendre",
    ).double()
    x = torch.randn(4, 1, 2, 2, dtype=torch.float64)
    s = torch.tensor([[0.0], [0.1], [0.3], [0.5]], dtype=torch.float64)
    t = torch.tensor([[1.0], [0.6], [0.4], [0.9]], dtype=torch.float64)
    path = model.make_brownian_path(x, generator=torch.Generator().manual_seed(19))

    value = loss(model, model, nn.MSELoss(), x, s, None, t, path, {})
    if active_modes == num_modes:
        assert value.item() < 1e-10
    else:
        assert value.item() > 1e-4


class AffineMapNetwork(nn.Module):
    """Analytic map G_{s,t}(x; I) = w0 * x + w1 * (t - s) * x + sum_n c_n * I^{(n)}."""

    def __init__(self, w0=0.4, w1=0.6, num_modes=3):
        super().__init__()
        self.w0 = nn.Parameter(torch.tensor(float(w0)))
        self.w1 = nn.Parameter(torch.tensor(float(w1)))
        self.c = nn.Parameter(
            torch.linspace(0.2, 0.2 * num_modes, num_modes)
        )
        self.num_modes = num_modes

    def forward(self, x, cond, path_features=None, **kwargs):
        gap = (cond[:, 1:] - cond[:, :1]).reshape(-1, 1, 1, 1)
        out = (self.w0 + self.w1 * gap) * x
        if path_features is not None:
            modes = path_features.reshape(x.shape[0], self.num_modes, *x.shape[1:])
            out = out + torch.einsum("m,bm...->b...", self.c, modes)
        return out


@pytest.mark.parametrize("stochastic", [False, True])
def test_wong_zakai_full_jvp_vs_imf_exact_gradients(stochastic):
    torch.manual_seed(23)
    num_modes = 3

    def make_model(w0, w1):
        net = AffineMapNetwork(w0=w0, w1=w1, num_modes=num_modes)
        if stochastic:
            return FollmerItoMapModel(
                QuadraticStochasticInterpolation(gamma_multiplier=0.7),
                net,
                num_path_features=num_modes,
                brownian_features="shifted_legendre",
            )
        return FlowMapModel(LinearDeterministicInterpolation(), net)

    ema_model = make_model(w0=1.1, w1=-0.3).eval().requires_grad_(False)
    x = torch.randn(4, 1, 2, 2)
    s = torch.tensor([[0.0], [0.15], [0.3], [0.5]])
    t = torch.tensor([[0.9], [0.65], [0.5], [1.0]])
    path = (
        ema_model.make_brownian_path(x, generator=torch.Generator().manual_seed(29))
        if stochastic
        else None
    )

    def run_loss(loss_fn):
        model = make_model(w0=0.4, w1=0.6)
        loss = loss_fn(model, ema_model, nn.MSELoss(), x, s, None, t, path, {})
        loss.backward()
        grads = {
            name: param.grad.detach().clone()
            for name, param in model.map_model.named_parameters()
            if param.grad is not None
        }
        return loss.detach(), grads

    def run_reference(stopgrad_jvp):
        model = make_model(w0=0.4, w1=0.6)
        net = model.map_model
        gap = (t - s).reshape(-1, 1, 1, 1)
        with torch.no_grad():
            b_s = ema_model.map_model.w0 * x
            if stochastic:
                feats, d_feats_ds, dm_ds = path.wong_zakai_start_tangents(
                    s, t, num_modes
                )
                modes = feats.reshape(x.shape[0], num_modes, *x.shape[1:])
                d_modes = d_feats_ds.reshape(x.shape[0], num_modes, *x.shape[1:])
                v_s = b_s + dm_ds
            else:
                v_s = b_s
        velocity = (net.w0 + net.w1 * gap) * x
        d_velocity = -net.w1 * x + (net.w0 + net.w1 * gap) * v_s
        if stochastic:
            velocity = velocity + torch.einsum("m,bm...->b...", net.c, modes)
            d_velocity = d_velocity + torch.einsum("m,bm...->b...", net.c, d_modes)
        if stopgrad_jvp:
            d_velocity = d_velocity.detach()
        loss = nn.MSELoss()(velocity - gap * d_velocity, b_s)
        loss.backward()
        grads = {
            name: param.grad.detach().clone()
            for name, param in net.named_parameters()
            if param.grad is not None
        }
        return loss.detach(), grads

    loss_full, grads_full = run_loss(wong_zakai_loss)
    loss_imf, grads_imf = run_loss(wong_zakai_imf_loss)
    ref_full, expected_full = run_reference(stopgrad_jvp=False)
    ref_imf, expected_imf = run_reference(stopgrad_jvp=True)

    torch.testing.assert_close(loss_full, loss_imf, rtol=0, atol=0)
    torch.testing.assert_close(loss_full, ref_full)
    torch.testing.assert_close(loss_imf, ref_imf)

    expected_names = {"w0", "w1", "c"} if stochastic else {"w0", "w1"}
    assert set(grads_full) == expected_names
    assert set(grads_imf) == expected_names
    for name in expected_names:
        assert torch.isfinite(grads_full[name]).all()
        assert torch.isfinite(grads_imf[name]).all()
        assert grads_full[name].abs().max() > 1e-4
        assert grads_imf[name].abs().max() > 1e-4
        torch.testing.assert_close(grads_full[name], expected_full[name])
        torch.testing.assert_close(grads_imf[name], expected_imf[name])
        assert (grads_full[name] - grads_imf[name]).abs().max() > 1e-3


def _small_unet(
    dropout_rate=0.5, *, in_channels=1, out_channels=1, with_attention=False
):
    attention = (
        {
            "target": "scisi.architectures.attention.SpatialAttention",
            "pos_embedding_type": "rotary",
            "heads": 2,
            "patch_size": 2,
            "dropout_rate": dropout_rate,
            "qk_norm": True,
            "embedding_dim": 8,
        }
        if with_attention
        else {"target": "torch.nn.Identity"}
    )
    return UNet(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=[4, 8],
        cond_dim=1,
        cond_embedding_dim=8,
        len_field_history=2,
        multiplier=1,
        num_blocks=1,
        dropout_rate=dropout_rate,
        padding="torch.nn.CircularPad2d",
        attention_in_layers=[False, with_attention],
        attention=attention,
    )


def _make_unet_map_model(
    stochastic,
    *,
    num_modes=3,
    channels=1,
    dropout_rate=0.5,
    with_attention=False,
    gamma_multiplier=0.5,
):
    network = MapConditionedNetwork(
        _small_unet(
            dropout_rate=dropout_rate,
            in_channels=channels,
            out_channels=channels,
            with_attention=with_attention,
        ),
        path_channels=num_modes * channels if stochastic else 0,
    )
    if stochastic:
        return FollmerItoMapModel(
            QuadraticStochasticInterpolation(gamma_multiplier=gamma_multiplier),
            network,
            num_path_features=num_modes,
            brownian_features="shifted_legendre",
        )
    return FlowMapModel(LinearDeterministicInterpolation(), network)


@pytest.mark.parametrize("loss_fn", [wong_zakai_loss, wong_zakai_imf_loss])
@pytest.mark.parametrize("stochastic", [False, True])
def test_wong_zakai_map_conditioned_unet_gradients_and_eval_mode(loss_fn, stochastic):
    torch.set_num_threads(1)
    torch.manual_seed(31)
    model = _make_unet_map_model(stochastic, num_modes=3, dropout_rate=0.5)
    network = model.map_model
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    x = torch.randn(2, 1, 8, 8)
    conditions = {"field_history": torch.randn(2, 1, 8, 8, 2)}
    s = torch.tensor([[0.1], [0.4]])
    t = torch.tensor([[0.7], [0.9]])
    path = (
        model.make_brownian_path(x, generator=torch.Generator().manual_seed(37))
        if stochastic
        else None
    )

    model.train()
    torch.manual_seed(101)
    loss_a = loss_fn(model, ema_model, nn.MSELoss(), x, s, None, t, path, conditions)
    assert model.training

    torch.manual_seed(202)
    loss_b = loss_fn(model, ema_model, nn.MSELoss(), x, s, None, t, path, conditions)
    assert model.training
    # _eval_mode disables dropout during the JVP so repeated calls match exactly.
    torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)

    # Standalone self-target call also disables dropout on ema_model.
    torch.manual_seed(303)
    self_a = loss_fn(model, model, nn.MSELoss(), x, s, None, t, path, conditions)
    torch.manual_seed(404)
    self_b = loss_fn(model, model, nn.MSELoss(), x, s, None, t, path, conditions)
    assert model.training
    torch.testing.assert_close(self_a, self_b, rtol=0, atol=0)

    loss_a.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert network.backbone.cond_encoder.gap[-1].weight.grad.abs().sum() > 0
    if stochastic:
        assert network.backbone.init_conv.projection.weight.grad.abs().sum() > 0

    model.eval()
    loss_fn(model, ema_model, nn.MSELoss(), x, s, None, t, path, conditions)
    assert not model.training


@pytest.mark.parametrize("loss_fn", [wong_zakai_loss, wong_zakai_imf_loss])
@pytest.mark.parametrize("stochastic", [False, True])
def test_wong_zakai_bf16_autocast_forward_and_backward(loss_fn, stochastic):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    model = _make_unet_map_model(stochastic, num_modes=3, dropout_rate=0.1)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    x = torch.randn(2, 1, 8, 8)
    conditions = {"field_history": torch.randn(2, 1, 8, 8, 2)}
    s = torch.tensor([[0.1], [0.4]])
    t = torch.tensor([[0.7], [0.9]])
    path = (
        model.make_brownian_path(x, generator=torch.Generator().manual_seed(43))
        if stochastic
        else None
    )

    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = loss_fn(model, ema_model, nn.MSELoss(), x, s, None, t, path, conditions)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("loss_fn", [wong_zakai_loss, wong_zakai_imf_loss])
@pytest.mark.parametrize("stochastic", [False, True])
def test_wong_zakai_attention_unet_jvp_forward_and_backward(loss_fn, stochastic):
    torch.set_num_threads(1)
    torch.manual_seed(47)
    model = _make_unet_map_model(
        stochastic, num_modes=3, dropout_rate=0.1, with_attention=True
    )
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    x = torch.randn(2, 1, 8, 8)
    conditions = {"field_history": torch.randn(2, 1, 8, 8, 2)}
    s = torch.tensor([[0.1], [0.4]])
    t = torch.tensor([[0.7], [0.9]])
    path = (
        model.make_brownian_path(x, generator=torch.Generator().manual_seed(53))
        if stochastic
        else None
    )

    loss = loss_fn(model, ema_model, nn.MSELoss(), x, s, None, t, path, conditions)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    attn_grads = [
        p.grad
        for name, p in model.named_parameters()
        if "attention" in name and p.grad is not None
    ]
    assert attn_grads and any(g.abs().sum() > 0 for g in attn_grads)


@pytest.mark.parametrize("loss_fn", [wong_zakai_loss, wong_zakai_imf_loss])
def test_wong_zakai_edge_cases(loss_fn):
    torch.set_num_threads(1)
    torch.manual_seed(59)

    # Multi-channel (C=2) with num_modes=1.
    mc_model = _make_unet_map_model(True, num_modes=1, channels=2, dropout_rate=0.0)
    mc_ema = copy.deepcopy(mc_model).eval().requires_grad_(False)
    x_mc = torch.randn(2, 2, 8, 8)
    cond_mc = {"field_history": torch.randn(2, 2, 8, 8, 2)}
    s = torch.tensor([[0.1], [0.4]])
    t = torch.tensor([[0.7], [0.9]])
    path_mc = mc_model.make_brownian_path(
        x_mc, generator=torch.Generator().manual_seed(61)
    )
    loss_mc = loss_fn(
        mc_model, mc_ema, nn.MSELoss(), x_mc, s, None, t, path_mc, cond_mc
    )
    assert torch.isfinite(loss_mc)
    loss_mc.backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in mc_model.parameters()
        if p.grad is not None
    )

    # gamma_multiplier=0.0 (deterministic limit of FollmerItoMapModel).
    zero_gamma = _make_unet_map_model(
        True, num_modes=2, channels=1, dropout_rate=0.0, gamma_multiplier=0.0
    )
    zero_gamma_ema = copy.deepcopy(zero_gamma).eval().requires_grad_(False)
    x_1c = torch.randn(2, 1, 8, 8)
    cond_1c = {"field_history": torch.randn(2, 1, 8, 8, 2)}
    path_zero = zero_gamma.make_brownian_path(
        x_1c, generator=torch.Generator().manual_seed(67)
    )
    loss_zero = loss_fn(
        zero_gamma, zero_gamma_ema, nn.MSELoss(), x_1c, s, None, t, path_zero, cond_1c
    )
    assert torch.isfinite(loss_zero)
    loss_zero.backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in zero_gamma.parameters()
        if p.grad is not None
    )

    # s == t reduces to diagonal matching with finite gradients.
    diag_model = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.5),
        AffineMapNetwork(w0=0.4, w1=0.6, num_modes=2),
        num_path_features=2,
        brownian_features="shifted_legendre",
    )
    diag_ema = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.5),
        AffineMapNetwork(w0=1.1, w1=-0.3, num_modes=2),
        num_path_features=2,
        brownian_features="shifted_legendre",
    ).eval().requires_grad_(False)
    x_diag = torch.randn(3, 1, 2, 2)
    s_diag = torch.tensor([[0.0], [0.3], [1.0]])
    path_diag = diag_model.make_brownian_path(
        x_diag, generator=torch.Generator().manual_seed(71)
    )
    loss_diag = loss_fn(
        diag_model, diag_ema, nn.MSELoss(), x_diag, s_diag, None, s_diag, path_diag, {}
    )
    with torch.no_grad():
        expected = nn.MSELoss()(
            diag_model.average_velocity(x_diag, s_diag, s_diag),
            diag_ema.average_velocity(x_diag, s_diag, s_diag),
        )
    torch.testing.assert_close(loss_diag, expected)
    loss_diag.backward()
    assert torch.isfinite(diag_model.map_model.w0.grad).all()


@pytest.mark.parametrize("loss_fn", list(OFF_DIAGONAL_LOSSES.values()))
def test_off_diagonal_losses_support_2d_states(loss_fn):
    class Linear2DMap(nn.Module):
        def __init__(self, a=0.5):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(a))

        def forward(self, x, cond, **kwargs):
            gap = cond[:, 1:] - cond[:, :1]
            safe = torch.where(gap > 0, gap, torch.ones_like(gap))
            ratio = torch.where(gap > 0, torch.expm1(self.a * safe) / safe, self.a)
            return ratio * x

    model = FlowMapModel(LinearDeterministicInterpolation(), Linear2DMap())
    x = torch.randn(4, 3)
    s = torch.tensor([[0.0], [0.1], [0.3], [0.5]])
    t = torch.tensor([[1.0], [0.6], [0.4], [0.9]])
    u = (s + t) / 2
    loss = loss_fn(model, model, nn.MSELoss(), x, s, u, t, None, {})
    assert loss.item() < 1e-10


def test_lagrangian_loss_backpropagates_through_the_time_derivative():
    model = FlowMapModel(
        LinearDeterministicInterpolation(), LinearFlowMapNetwork(exact=False)
    )
    target = FlowMapModel(LinearDeterministicInterpolation(), LinearFlowMapNetwork())
    x = torch.randn(4, 1, 2, 2)
    s, t = torch.zeros(4, 1), torch.ones(4, 1)
    lagrangian_self_distillation_loss(
        model, target.requires_grad_(False), nn.MSELoss(), x, s, None, t, None, {}
    ).backward()
    assert model.map_model.a.grad is not None and model.map_model.a.grad != 0


class TimeAndPathNetwork(nn.Module):
    """A smooth map that depends on time, state and the Brownian features."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, cond, field_history=None, field_cond=None, pars_cond=None, path_features=None):
        t = cond[:, 1:].reshape(-1, 1, 1, 1)
        return self.a * t * x + t**2 * path_features.sum(1, keepdim=True)


@pytest.mark.parametrize("features", ["karhunen_loeve", "local"])
def test_lagrangian_time_derivative_holds_brownian_features_fixed(features):
    """KL features do not move with t (exact); local ones are frozen at [s, t]."""
    torch.manual_seed(3)
    model = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.5),
        TimeAndPathNetwork(),
        brownian_features=features,
    )
    x = torch.randn(3, 1, 2, 2)
    s, t = torch.full((3, 1), 0.2), torch.full((3, 1), 0.7)
    path = model.make_brownian_path(x)
    loss = lagrangian_self_distillation_loss(
        model, model, nn.MSELoss(), x, s, None, t, path, {}
    )

    def displacement(time, frozen):
        if frozen:  # features of [s, t], used at a nearby end time
            features = path.features(s, t, model.num_path_features)
            cond = torch.cat([s, time], -1)
            velocity = model.map_model(x, cond, path_features=features)
        else:  # features recomputed for [s, time]
            velocity = model.average_velocity(x, s, time, brownian_path=path)
        return (time - s).reshape(-1, 1, 1, 1) * velocity

    h = 1e-3
    with torch.no_grad():
        mapped = x + displacement(t, True) + path.increment(s, t)
        target = model.average_velocity(mapped, t, t)
        frozen = (displacement(t + h, True) - displacement(t - h, True)) / (2 * h)
        moving = (displacement(t + h, False) - displacement(t - h, False)) / (2 * h)
    torch.testing.assert_close(loss, nn.MSELoss()(frozen, target), rtol=1e-4, atol=1e-6)
    if features == "karhunen_loeve":
        torch.testing.assert_close(frozen, moving, rtol=1e-4, atol=1e-6)
    else:
        assert (frozen - moving).abs().max() > 1e-2


@pytest.mark.parametrize("brownian_features", ["local", "shifted_legendre"])
def test_lagrangian_with_interval_dependent_features_warns(
    tmp_path, caplog, brownian_features
):
    with caplog.at_level("WARNING"):
        instance = trainer(
            tmp_path,
            True,
            off_diagonal="lagrangian_self_distillation",
            brownian_features=brownian_features,
        )
    assert instance.model.brownian_features == brownian_features
    assert "Karhunen-Loeve" in caplog.text
    assert brownian_features in caplog.text


def test_lagrangian_with_karhunen_loeve_features_does_not_warn(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        trainer(
            tmp_path,
            True,
            off_diagonal="lagrangian_self_distillation",
            brownian_features="karhunen_loeve",
        )
    assert caplog.text == ""


def test_unknown_off_diagonal_loss_is_rejected_before_creating_checkpoint_dir(tmp_path):
    checkpoint_dir = tmp_path / "unknown_loss"
    with pytest.raises(ValueError, match="Unknown off_diagonal"):
        trainer(checkpoint_dir, False, off_diagonal="euler")
    assert not checkpoint_dir.exists()


@pytest.mark.parametrize("off_diagonal", WONG_ZAKAI_OFF_DIAGONAL)
@pytest.mark.parametrize("brownian_features", ["local", "karhunen_loeve"])
def test_wong_zakai_trainer_rejects_incompatible_brownian_features(
    tmp_path, off_diagonal, brownian_features
):
    checkpoint_dir = tmp_path / f"{off_diagonal}_{brownian_features}"
    with pytest.raises(ValueError, match="shifted_legendre"):
        trainer(
            checkpoint_dir,
            True,
            off_diagonal=off_diagonal,
            brownian_features=brownian_features,
        )
    assert not checkpoint_dir.exists()


@pytest.mark.parametrize("off_diagonal", WONG_ZAKAI_OFF_DIAGONAL)
def test_wong_zakai_trainer_accepts_shifted_legendre_and_deterministic(
    tmp_path, off_diagonal
):
    stochastic_trainer = trainer(
        tmp_path / "stoch",
        True,
        off_diagonal=off_diagonal,
        brownian_features="shifted_legendre",
    )
    assert stochastic_trainer.model.brownian_features == "shifted_legendre"
    assert stochastic_trainer.off_diagonal_loss is OFF_DIAGONAL_LOSSES[off_diagonal]

    det_trainer = trainer(tmp_path / "det", False, off_diagonal=off_diagonal)
    assert det_trainer.off_diagonal_loss is OFF_DIAGONAL_LOSSES[off_diagonal]


@pytest.mark.parametrize("loss", [wong_zakai_loss, wong_zakai_imf_loss])
@pytest.mark.parametrize(
    "path_cls", [WeightedBrownianPath, KarhunenLoeveBrownianPath]
)
def test_wong_zakai_loss_rejects_non_legendre_paths(loss, path_cls):
    model = FollmerItoMapModel(
        QuadraticStochasticInterpolation(gamma_multiplier=0.5),
        ConstantMapNetwork(),
        brownian_features="shifted_legendre",
    )
    x = torch.randn(2, 1, 2, 2)
    s = torch.full((2, 1), 0.2)
    t = torch.full((2, 1), 0.8)
    path = path_cls.sample_like(x, gamma_multiplier=0.5)
    with pytest.raises(ValueError, match="shifted_legendre"):
        loss(model, model, nn.MSELoss(), x, s, None, t, path, {})


@pytest.mark.parametrize("off_diagonal", WONG_ZAKAI_OFF_DIAGONAL)
@pytest.mark.parametrize(
    ("model_preset", "extra_overrides", "expected_cls"),
    [
        ("ito_map", ["model.brownian_features=shifted_legendre"], FollmerItoMapModel),
        ("flow_map", [], FlowMapModel),
    ],
)
def test_hydra_compose_and_instantiate_wong_zakai_configs(
    tmp_path, off_diagonal, model_preset, extra_overrides, expected_cls
):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    config_dir = str(Path(__file__).resolve().parents[1] / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="stochastic_navier_stokes",
            overrides=[
                f"models={model_preset}",
                *extra_overrides,
                f"trainer.off_diagonal={off_diagonal}",
            ],
        )
    assert cfg.trainer.off_diagonal == off_diagonal
    assert cfg.trainer._target_ == "scisi.training.map_trainer.MapTrainer"
    expected_loss = (
        wong_zakai_loss if off_diagonal == "wong_zakai" else wong_zakai_imf_loss
    )
    assert OFF_DIAGONAL_LOSSES[cfg.trainer.off_diagonal] is expected_loss

    model = instantiate(cfg.model)
    assert isinstance(model, expected_cls)
    if expected_cls is FollmerItoMapModel:
        assert model.brownian_features == "shifted_legendre"

    instantiated_trainer = instantiate(
        cfg.trainer,
        model=model,
        train_dataloader=[batch()],
        val_dataloader=[batch()],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        device="cpu",
        checkpoint_dir=str(tmp_path),
    )
    assert isinstance(instantiated_trainer, MapTrainer)
    assert instantiated_trainer.off_diagonal_loss is expected_loss


@pytest.mark.parametrize("off_diagonal", WONG_ZAKAI_OFF_DIAGONAL)
@pytest.mark.parametrize("stochastic", [False, True])
def test_wong_zakai_validate_non_constant_model(tmp_path, off_diagonal, stochastic):
    num_modes = 3
    net = AffineMapNetwork(w0=0.4, w1=0.6, num_modes=num_modes)
    if stochastic:
        model = FollmerItoMapModel(
            QuadraticStochasticInterpolation(gamma_multiplier=0.5),
            net,
            num_path_features=num_modes,
            brownian_features="shifted_legendre",
        )
    else:
        model = FlowMapModel(LinearDeterministicInterpolation(), net)
    instance = MapTrainer(
        num_epochs=1,
        model=model,
        train_dataloader=[batch()],
        val_dataloader=[batch()],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        gradient_clipper=None,
        early_stopping=EarlyStopping(patience=3),
        device="cpu",
        checkpoint_dir=str(tmp_path),
        off_diagonal=off_diagonal,
        warmup_epochs=0,
    )
    rng = torch.random.get_rng_state().clone()
    val_a = instance._validate()
    val_b = instance._validate()
    assert val_a == val_b
    for key in ("loss", "diagonal_loss", "off_diagonal_loss"):
        assert torch.isfinite(torch.tensor(val_a[key])) and val_a[key] > 0
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("off_diagonal", OFF_DIAGONAL)
@pytest.mark.parametrize("stochastic", [False, True])
def test_constant_drift_has_zero_off_diagonal_loss(tmp_path, stochastic, off_diagonal):
    torch.manual_seed(7)
    instance = trainer(
        tmp_path,
        stochastic,
        off_diagonal=off_diagonal,
        brownian_features=_brownian_features(off_diagonal),
    )
    instance._compute_loss(instance._prepare_batch(batch()))
    assert instance.components["off_diagonal_loss"] < 1e-10


@pytest.mark.parametrize("off_diagonal", OFF_DIAGONAL)
@pytest.mark.parametrize("stochastic", [False, True])
def test_optimizer_updates_student_without_ema_gradients(
    tmp_path, stochastic, off_diagonal
):
    instance = trainer(
        tmp_path,
        stochastic,
        value=0.0,
        off_diagonal=off_diagonal,
        brownian_features=_brownian_features(off_diagonal),
    )
    original = instance.model.map_model.value.detach().clone()
    loss = instance._train_step(instance._prepare_batch(batch()))
    assert torch.isfinite(loss)
    assert instance.global_step == 1
    assert instance.model.map_model.value.grad is not None
    assert instance.model.map_model.value.item() != original.item()
    assert all(
        not p.requires_grad and p.grad is None for p in instance.ema_model.parameters()
    )
    assert instance.ema_model.map_model.value.item() != original.item()


@pytest.mark.parametrize("off_diagonal", OFF_DIAGONAL)
def test_training_saves_student_ema_and_history(tmp_path, off_diagonal):
    instance = trainer(
        tmp_path,
        True,
        value=0.0,
        off_diagonal=off_diagonal,
        brownian_features=_brownian_features(off_diagonal),
    )
    original_batch = batch()
    instance._prepare_batch(original_batch)
    assert "t" not in original_batch and "noise" not in original_batch
    history = instance.train()
    assert len(history) == 1 and history[0]["step"] == 2
    for key in ("train_loss", "val_loss", "train_diagonal_loss", "val_off_diagonal_loss"):
        assert key in history[0]
    assert all(
        (tmp_path / name).exists()
        for name in ("model.pth", "ema.pth", "last.pth", "history.json")
    )
    assert json.loads((tmp_path / "history.json").read_text())[0]["step"] == 2
    # Fixed validation draws give identical loss without perturbing caller RNG.
    rng = torch.random.get_rng_state().clone()
    assert instance._validate() == instance._validate()
    assert torch.equal(rng, torch.random.get_rng_state())


def test_diagonal_epochs_then_linear_warmup_in_epochs(tmp_path):
    instance = trainer(tmp_path, False, diagonal_epochs=2)
    instance.warmup_epochs = 4
    batch_ = instance._prepare_batch(batch())
    for epoch, weight in [(0, 0.0), (1, 0.0), (2, 0.25), (3, 0.5), (5, 1.0), (9, 1.0)]:
        instance.epoch = epoch
        instance._compute_loss(batch_)
        assert instance._current_off_diagonal_weight() == weight
        if weight == 0.0:
            assert instance.components["off_diagonal_loss"] == 0.0


def test_early_stopping_waits_for_the_full_off_diagonal_weight(tmp_path):
    instance = trainer(tmp_path, False, diagonal_epochs=2)
    instance.warmup_epochs = 2
    instance.early_stopping.patience = 1
    # A stale best (e.g. from a resumed diagonal-phase epoch) is discarded.
    instance.early_stopping.best_loss = 0.0
    for epoch, val_loss in [(0, 1.0), (1, 2.0), (2, 3.0)]:
        instance.epoch = epoch
        assert not instance._check_early_stopping(val_loss)
        assert instance.early_stopping.save_checkpoint
        assert instance.early_stopping.best_loss == float("inf")
    instance.epoch = 3  # first full-weight epoch: normal early stopping
    assert not instance._check_early_stopping(5.0)
    assert instance.early_stopping.best_loss == 5.0
    instance.epoch = 4
    assert instance._check_early_stopping(6.0)
    assert not instance.early_stopping.save_checkpoint


def test_nontrivial_mask_is_rejected_before_training_initialization(tmp_path):
    model = FlowMapModel(LinearDeterministicInterpolation(), ConstantMapNetwork())
    model.mask = torch.tensor([[[[1.0, 0.0]]]])
    with pytest.raises(ValueError, match="identically-one mask"):
        MapTrainer(
            1,
            model,
            [batch()],
            [batch()],
            torch.optim.SGD(model.parameters(), lr=0.01),
            None,
            EarlyStopping(),
            device="cpu",
            checkpoint_dir=tmp_path / "masked",
        )
    assert not (tmp_path / "masked").exists()


@pytest.mark.parametrize(
    "off_diagonal",
    ["progressive_self_distillation", *WONG_ZAKAI_OFF_DIAGONAL],
)
def test_resume_restores_ema_and_matches_uninterrupted_training(tmp_path, off_diagonal):
    features = _brownian_features(off_diagonal)
    torch.manual_seed(3)
    uninterrupted = trainer(
        tmp_path / "all",
        True,
        value=0.0,
        num_epochs=2,
        off_diagonal=off_diagonal,
        brownian_features=features,
    )
    uninterrupted.train()

    torch.manual_seed(3)
    trainer(
        tmp_path / "first",
        True,
        value=0.0,
        num_epochs=1,
        off_diagonal=off_diagonal,
        brownian_features=features,
    ).train()
    resumed = trainer(
        tmp_path / "resume",
        True,
        value=5.0,
        num_epochs=2,
        off_diagonal=off_diagonal,
        brownian_features=features,
        resume_from=tmp_path / "first" / "last.pth",
    )
    resumed.train()

    for a, b in (
        (uninterrupted.model, resumed.model),
        (uninterrupted.ema_model, resumed.ema_model),
    ):
        torch.testing.assert_close(a.map_model.value, b.map_model.value, rtol=0, atol=0)
    assert uninterrupted.history == resumed.history
