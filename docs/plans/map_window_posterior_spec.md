# Implementation Specification: `MapWindowPosterior` (Simplified Rolling-Window Latent-Space EnRTO)

**Target repository:** `scientific-stochastic-interpolants` (`scisi`)  
**Target branch:** Feature branch off `origin/dev`, PR into `dev` (per [AGENTS.md](../../AGENTS.md); never PR into `main`, and keep `src/`, `tests/`, `config/` free of `research/` dependencies).

---

## 1. Objective & Scope

Implement a new `BasePosterior` subclass, **`MapWindowPosterior`**, that performs **Rolling-Window Latent-Space EnRTO (Randomize-Then-Optimize)** data assimilation using `scisi`'s 1-step differentiable generative map models (`FlowMapModel` and `FollmerItoMapModel`).

### In Scope (Simplified v1)
- Online rolling window of length $W \ge 1$ (`window_size`, default `2`) with **warm-starting** of the $W-1$ interior latents across assimilation cycles.
- **Pure EnRTO** optimization via batched **Adam** (default) or optional **L-BFGS**, with exact Gaussian prior vs. observation variance weighting ($\frac{1}{2}\|\Xi - \tilde{\Xi}\|^2$ vs. $\frac{1}{2}\|r\|_{R^{-1}}^2$).
- Support for **`FlowMapModel`** and **`FollmerItoMapModel`** (`shifted_legendre`, `local`, and `karhunen_loeve` Brownian features), defaulting to **`optimize_mode0_only=True`** for Itô maps (4× smaller latent space; higher Brownian modes drawn once per step/member and held frozen).
- **Frozen left boundary** $h^{k-W}$ (no lag-$W$ LETKS / 4D-EnVar coupling in v1).
- Per-physical-step **gradient checkpointing** (`use_checkpoint=True`) and ensemble **batch chunking** (`batch_size`) for 24 GiB single-GPU compatibility.
- Full support for linear and nonlinear observation operators (`obs_operator`), sparse-in-time assimilation (`assimilate_every`, `assimilate_from`), `step_callback`, and Hydra instantiation.

### Explicitly Out of Scope (Deferred to Future PRs)
- Phase 2 pCNL / MALA debiasing.
- Matrix-free Gauss–Newton–CG solver.
- Left-boundary `AncestorSmoothing` / 4D-EnVar coupling.
- Multi-substep map composition (`map_steps > 1`; v1 assumes 1-step maps $s=0 \to t=1$).

---

## 2. Files to Create & Modify

| Action | Path | Purpose |
| :--- | :--- | :--- |
| **Create** | `src/scisi/posterior_models/map_window_posterior.py` | `MapWindowPosterior`, `_MapLatentAdapter` subclasses, `WindowDiagnostics`. |
| **Modify** | `scripts/posterior.py` | Add `model.map_model.len_field_history` fallback and `BaseMapModel` handling alongside `FollmerStochasticInterpolant`. |
| **Create** | `config/posterior/map_window_stochastic_navier_stokes_posterior.yaml` | Hydra preset for running `MapWindowPosterior` via `scripts/posterior.py`. |
| **Create** | `tests/test_map_window_posterior.py` | Unit, exact linear-Gaussian, bimodal nonlinear, adapter parity, checkpointing, and Hydra tests. |

---

## 3. Mathematical Formulation

### 3.1 Shapes & Conventions
Matching `BasePosterior` ([base_posterior.py](../../src/scisi/posterior_models/base_posterior.py)) and `BaseMapModel` ([base_map_model.py](../../src/scisi/models/base_map_model.py)):
- State tensor: `x` of shape `[E, C, *spatial]` (e.g., `[E, C, H, W]` for 2D fields, `[E, C, D]` or `[E, D]` in synthetic tests; do **not** hardcode 4D spatial rank — slice time along `dim=-1`!).
- Conditioning history: `field_history` of shape `[E, *state_shape, L]` (`L >= 1`).
- Observations: `observations` of shape `[1, N_y, T_future]` or `[E, N_y, T_future]` (or `[N_y, T_future]` normalized to `[1, N_y, T_future]`).
- Optional conditioning:
  - `field_cond`: `None`, static `[1 or E, C_cond, *spatial]`, or time-dependent `[1 or E, C_cond, *spatial, T_future]`.
  - `pars_cond`: `None` or `[1 or E, T_future]` (sliced as `pars_cond[:, t_idx : t_idx + 1]`).
- Observation noise variance $R$: `likelihood_model.original_variance` (or fallback `variance`), either scalar float/0D tensor or 1D diagonal tensor `[N_y]` (strictly positive).

### 3.2 Differentiable 1-Step Map Pushforward & Latent Adapters

Every map transition $x^{t+1} = \Phi_\theta(h^t, \xi^{t+1}; \text{aux}^{t+1})$ must be **autograd-differentiable** w.r.t. both `h^t` and `xi^{t+1}` without touching `BrownianPath`'s Python caches. Implement a small internal adapter hierarchy `_MapLatentAdapter` selected automatically from `type(model)` and `model.brownian_features`:

1. **`_FlowMapAdapter`** (`isinstance(model, FlowMapModel)` or `getattr(model, "gaussian_base", False)`):
   - Active latent `xi`: shape `[B, *state_shape]`, $\xi \sim \mathcal{N}(0, I)$.
   - Frozen aux: `None`.
   - Step ($s=0, t=1$):
     ```python
     v = model.average_velocity(
         x=xi, s=0.0, t=1.0,
         field_history=field_history, field_cond=field_cond, pars_cond=pars_cond,
     )
     x_next = xi + v * model.mask
     ```

2. **`_ShiftedLegendreAdapter`** (`FollmerItoMapModel`, `brownian_features == "shifted_legendre"`):
   - Let $K = \texttt{model.num\_path\_features}$, $\gamma_0 = \texttt{model.gamma\_multiplier}$, and
     $$\sigma_n = \frac{\gamma_0}{\sqrt{3(2n + 1)}}, \qquad n = 0, \dots, K-1.$$
   - If `optimize_mode0_only=True` (default):
     - Active latent `xi`: `[B, C, *spatial]` ($\xi_0 \sim \mathcal{N}(0, I)$).
     - Frozen aux: `[B, K-1, C, *spatial]` ($\xi_{1:K-1} \sim \mathcal{N}(0, I)$, drawn once per step/member; empty when $K=1$).
   - If `optimize_mode0_only=False`:
     - Active latent `xi`: `[B, K, C, *spatial]`; frozen aux: `None`.
   - Feature assembly (feature-major `[B, K*C, *spatial]` matching `ShiftedLegendreBrownianPath.features`):
     - $I^{(n)} = \sigma_n \xi_n$, `path_features = cat([I^(0), ..., I^(K-1)], dim=1)`.
     - Martingale increment: $M_1 = I^{(0)}$.
   - Step ($x = h^t[\dots, -1]$, $s=0, t=1$):
     ```python
     v = model.average_velocity(
         x=x, s=0.0, t=1.0,
         field_history=field_history, field_cond=field_cond, pars_cond=pars_cond,
         path_features=path_features,
     )
     x_next = x + (v + I_0) * model.mask
     ```

3. **`_LocalBrownianAdapter`** (`FollmerItoMapModel`, `brownian_features == "local"`):
   - Sub-interval variances on $[j/K, (j+1)/K]$: $v_j = q((j+1)/K) - q(j/K)$ where $q(t) = \gamma_0^2(t - t^2 + t^3/3)$, with $\sum_j v_j = q(1) = \gamma_0^2 / 3$.
   - If `optimize_mode0_only=False`:
     - Active `xi`: `[B, K, C, *spatial]`; $\Delta M_j = \sqrt{v_j}\,\xi_j$; `path_features = cat([DeltaM_0, ..., DeltaM_{K-1}], dim=1)`; $M_1 = \sum_j \Delta M_j$.
   - If `optimize_mode0_only=True`:
     - Active `xi`: `[B, C, *spatial]` ($\xi_0 \sim \mathcal{N}(0, I)$), giving $M_1 = \frac{\gamma_0}{\sqrt{3}}\,\xi_0$.
     - Frozen aux: draw $\tilde{\Delta}_j = \sqrt{v_j}\,\tilde{z}_j$ once and store the exact orthogonal bridge residual $r_j = \tilde{\Delta}_j - \frac{v_j}{q(1)}\sum_m \tilde{\Delta}_m$.
     - Reconstruct $\Delta M_j = \frac{v_j}{q(1)} M_1 + r_j$ (preserves the exact joint Gaussian law $\text{Cov}(\Delta M_j, \Delta M_m) = v_j \delta_{jm}$ and $\sum_j \Delta M_j = M_1$ identically!).

4. **`_KLBrownianAdapter`** (`FollmerItoMapModel`, `brownian_features == "karhunen_loeve"`):
   - On $[0, 1]$, $\omega_n = (n - \frac{1}{2})\pi$ ($n=1,\dots,K$), $m_n = \frac{\sqrt{2}}{\omega_n^2}$ (exact value of `KarhunenLoeveBrownianPath._modes(1.0)`), and residual variance $c_R = \max(0, \frac{1}{3} - \sum_{n=1}^K m_n^2)$.
   - `path_features` is the raw feature-major concatenation of $\xi_{1:K}$, and $M_1 = \gamma_0 \sum_{n=1}^K m_n \xi_n + \gamma_0 \sqrt{c_R}\,\xi_{\text{res}}$.
   - If `optimize_mode0_only=True`: active `xi` is $\xi_1$ (`[B, C, *spatial]`), frozen aux is $(\xi_{2:K}, \xi_{\text{res}})$.
   - If `optimize_mode0_only=False`: active `xi` is $\xi_{1:K}$ (`[B, K, C, *spatial]`), frozen aux is $\xi_{\text{res}}$ (or optionally include $\xi_{\text{res}}$).

### 3.3 Windowed EnRTO Objective

At physical step `t_idx` ($0$-indexed into generated steps, absolute physical index `phys_idx = L + t_idx`), the active window covers generated indices `start_idx .. t_idx` of length
$$w = \min(\texttt{window\_size},\; \texttt{t\_idx} + 1).$$
*(Ramp-up behavior: for the first $W-1$ generated steps, the window grows naturally $1 \to 2 \to \dots \to W$ without sliding the left anchor `left_history`; once `t_idx >= W`, the window slides right by 1 step per cycle.)*

Let $\Xi_i = (\xi_i^{(0)}, \dots, \xi_i^{(w-1)})$ be member $i$'s stacked active latents inside the window. At the start of each cycle that contains **at least one assimilated observation** (or at every assimilated cycle; see Section 3.4):
1. Draw fresh independent perturbations **once** for this cycle (if `randomize=True`; set both to `0` if `randomize=False` for deterministic MAP):
   $$\tilde{\Xi}_i \sim \mathcal{N}(0, I), \qquad \tilde{\varepsilon}_i^{(\tau)} \sim \mathcal{N}(0, R), \qquad \tilde{y}_i^{(\tau)} = y^{(\tau)} + \tilde{\varepsilon}_i^{(\tau)}.$$
2. Unroll $w$ steps from the frozen left anchor `left_history` (appending each newly generated `x_next` onto the rolling $L$-frame history buffer inside the differentiable graph):
   $$h^{(0)} = \texttt{left\_history}, \qquad x^{(\tau)} = \Phi_\theta(h^{(\tau)}, \xi^{(\tau)}; \text{aux}^{(\tau)}), \qquad h^{(\tau+1)} = \mathrm{cat}\big(h^{(\tau)}[\dots, 1:],\, x^{(\tau)}.\text{unsqueeze}(-1)\big).$$
3. Evaluate the per-member randomized-MAP loss (summed across batch chunk $B$ for vectorized gradients):
   $$J_i(\Xi_i) = \frac{1}{2}\|\Xi_i - \tilde{\Xi}_i\|_2^2 + \frac{1}{2}\sum_{\tau \in \mathcal{O}_w} \sum_{j=1}^{N_y} \frac{\big(\tilde{y}_{i,j}^{(\tau)} - \big[H(x_i^{(\tau)})\big]_j\big)^2}{R_j},$$
   where $\mathcal{O}_w \subseteq \{0, \dots, w-1\}$ is the subset of window slots that are assimilated (`_is_assim_step(phys_idx)` is `True`).
4. Run `num_optim_steps` of Adam (default) or L-BFGS on $\Xi$ (initialized from warm-started $\Xi^{(0)}$).
5. Re-evaluate the final forward rollout under `torch.no_grad()` to obtain $(x^{(0)}, \dots, x^{(w-1)})$.
6. Emit $x^{(w-1)}$ as the filtering analysis at `t_idx`. If `w == window_size` (the window is full and will slide on the next cycle), retire slot `0`:
   - `left_history = cat([left_history[..., 1:], x^(0).unsqueeze(-1)], dim=-1)`
   - drop `active_xi[0]` and `frozen_aux[0]` so the remaining $W-1$ latents carry over as the warm-start for cycle `t_idx + 1`.

### 3.4 Sparse-in-Time Assimilation (`assimilate_every > 1`)
- When `t_idx` is **not** an assimilated step (`not _is_assim_step(phys_idx)`):
  - Append a fresh prior draw $\xi_{\text{new}} \sim \mathcal{N}(0, I)$ (and `aux_new`) to the window buffer and advance one step via a single `no_grad` call to $\Phi_\theta$ (**no optimization** needed because no new observation arrived!).
  - If the buffer length exceeds `window_size`, retire slot `0` into `left_history`.
- When an assimilated step *does* arrive later, all previously unassimilated steps still sitting inside the $W$-step window automatically get smoothed backward by the new observation (their slots simply have $\tau \notin \mathcal{O}_w$, so no nonexistent observation is read, while $\Phi_\theta$ backprops through them)!

---

## 4. Class & API Design (`src/scisi/posterior_models/map_window_posterior.py`)

### 4.1 Class Declaration & Flags
```python
class MapWindowPosterior(BasePosterior):
    """Rolling-window latent-space EnRTO posterior for 1-step Flow/Itô maps."""

    supports_forecast_correction: bool = False
    supports_ancestor_smoothing: bool = False
```
Setting both flags to `False` guarantees `BasePosterior.__init__` rejects accidentally enabling `forecast_correction` or `ancestor_smoothing` (which would double-count $p(y^{k+1} \mid x^k)$).

### 4.2 `__init__` Signature & Parameter Spec
```python
def __init__(
    self,
    model: BaseMapModel,
    likelihood_model: nn.Module,
    window_size: int = 2,
    num_optim_steps: int = 20,
    lr: float = 0.1,
    optimizer: str = "adam",
    lr_schedule: str = "constant",
    optimize_mode0_only: bool = True,
    randomize: bool = True,
    warm_start: bool = True,
    use_checkpoint: bool = True,
    return_smoothed: bool = False,
    variance: Optional[float] = None,
    seed: Optional[int] = None,
    diffusion_term: Optional[Callable] = None,
    forecast_correction: Optional[BaseCorrector] = None,
    ancestor_smoothing: Optional[BaseSmoother] = None,
) -> None:
```

| Parameter | Type & Default | Validation / Behavior |
| :--- | :--- | :--- |
| `model` | `BaseMapModel` | Must be `isinstance(model, BaseMapModel)`; raise `TypeError` otherwise. |
| `likelihood_model` | `nn.Module` | Must expose `obs_operator`; reads `original_variance` (falling back to `variance`, raising `ValueError` if neither is set or if $\le 0$). |
| `window_size` | `int = 2` | Must be `>= 1`. |
| `num_optim_steps` | `int = 20` | Must be `>= 0` (`0` = unguided prior rollout, useful for sanity checks). |
| `lr` | `float = 0.1` | Must be `> 0`. |
| `optimizer` | `str = "adam"` | One of `("adam", "lbfgs")`. |
| `lr_schedule` | `str = "constant"` | One of `("constant", "cosine")` (cosine anneals `lr -> 0.1 * lr` over `num_optim_steps` for Adam). |
| `optimize_mode0_only` | `bool = True` | For `FollmerItoMapModel`, optimizes only mode 0 ($\xi_0$) and freezes higher Brownian modes; ignored by `FlowMapModel`. |
| `randomize` | `bool = True` | `True` = EnRTO (draws $\tilde{\Xi}, \tilde{\varepsilon}$); `False` = deterministic windowed MAP ($\tilde{\Xi}=0, \tilde{\varepsilon}=0$). |
| `warm_start` | `bool = True` | `True` = initialize interior $W-1$ latents from previous cycle; `False` = cold-start at `0` (or prior draw) every cycle (for ablations). |
| `use_checkpoint` | `bool = True` | Wrap each 1-step $\Phi_\theta$ call inside `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when `grad` is enabled. |
| `return_smoothed` | `bool = False` | If `False`, `sample_trajectory` returns the online filtering trajectory (`x^{k+1}` at each step). If `True`, overwrites trajectory slots in the window with their updated smoothed states so the final returned tensor contains fixed-lag smoothed estimates $p(x^t \mid y^{1:\min(T, t+W-1)})$. |
| `seed` | `Optional[int] = None` | Optional RNG seed (uses a dedicated `torch.Generator` so runs are deterministic without perturbing global RNG). |

Pass `diffusion_term=diffusion_term or (lambda t: torch.zeros_like(t))` and `gaussian_base=bool(getattr(model, "gaussian_base", False))` to `super().__init__(...)`.

### 4.3 Required Method Overrides
- **`_one_step(...)`**: Raise `NotImplementedError` (same pattern as `DFlowPosterior`).
- **`sample(...)`**: Single-step ($W=1$) EnRTO with the exact signature of `BasePosterior.sample`, for compatibility with single-window callers. Note: uses its own `_repeat_batch` helper (calling `BaseMapModel._repeat_condition`), **never** `self.model._prepare_batch`.
- **`sample_trajectory(...)`**: Overrides `BasePosterior.sample_trajectory` with the **exact same parameter signature and return shape** (`[E, *state_shape, num_physical_steps]` on CPU):
  - Expands singleton `field_history` / `field_cond` / `pars_cond` to `ensemble_size` using `_repeat_batch`.
  - Ignores `num_steps` and `stepper` cleanly (1-step maps do not use SDE/ODE steppers; log a debug/warning once if `num_steps != 1`).
  - Processes ensemble members in independent chunks of `batch_size` inside each cycle (so `step_callback(phys_idx, full_ensemble_state)` receives the full `[E, *state_shape]` tensor and preserves early-abort NaN padding semantics).
  - Records lightweight per-cycle diagnostics in `self.diagnostics` (list of dicts with `phys_idx`, `window_len`, `loss_init`, `loss_final`, `prior_norm_mean`, `obs_mse_mean`, `grad_norm_final`).

---

## 5. Critical Codebase Pitfalls & Implementation Guardrails

Implementing agents **must** account for these 6 repo-specific pitfalls:

1. **Never call `self.model._prepare_batch`:** `BaseMapModel` does not implement `_prepare_batch`; use `self.model._repeat_condition(tensor, ensemble_size)` (or a local helper handling `None` and singleton batch dim 0).
2. **Never pass `stepper` or `diffusion_term` to `self.model.sample`:** `BaseMapModel.sample` rejects them with `TypeError`. Use the internal `_MapLatentAdapter.step(...)` for both assimilated and free-running steps so prior and posterior share the exact same parameterization.
3. **Never pollute `model.parameters()` gradients:** Use `torch.autograd.grad(total_loss, active_xi_list)` instead of `total_loss.backward()` (or temporarily freeze model parameters). Using `torch.autograd.grad(..., inputs=...)` is cleaner, avoids storing model weight `.grad` buffers (~200 MB saved on 49M-param UNets), and never mutates `p.requires_grad`.
   - *Adam note:* With `torch.autograd.grad`, assign `xi_param.grad = g` manually right before `opt.step()` (with `xi_param` being the single stacked `[B, w, *latent_shape]` leaf tensor!). This keeps Adam's moment buffers cleanly vectorized across all $B$ members in one call.
   - *L-BFGS note:* If `optimizer == "lbfgs"`, note that `torch.optim.LBFGS` shares a single scalar loss/line-search across the batch; document this and use `line_search_fn="strong_wolfe"` with `history_size=5`.
4. **Device & dtype hygiene:**
   - Keep `left_history`, `active_xi`, and `frozen_aux` on CPU between chunks if `batch_size < ensemble_size` (move only the current `[B, ...]` slice to `self.device`), or keep on `self.device` when `batch_size >= ensemble_size`.
   - Ensure scalar/1D `R` is broadcast safely against `obs_operator(x)`'s output shape `[B, N_y]`, and compute `obs_loss` in at least `float32` (never `bfloat16`/`float16`) to avoid precision loss when $R$ is small.
   - Support MPS cleanly (avoid float64-only ops on MPS; use `model.dtype` for forward passes).
5. **Observation shape normalization:** Handle `observations` of shape `[N_y, T]`, `[1, N_y, T]`, or `[E, N_y, T]` (and in `sample()`, `[N_y]`, `[1, N_y]`, or `[E, N_y]`).
6. **`scripts/posterior.py` compatibility:** Update lines ~48–52 and ~88–90 of [scripts/posterior.py](../../scripts/posterior.py):
   - Add `or OmegaConf.select(cfg, "model.map_model.len_field_history")` when resolving `len_field_history`.
   - For `BaseMapModel`, set `init_data["base"] = None` if `model.gaussian_base` is `True`, and keep `base` as `x_0` if `False` (same logic as `FollmerStochasticInterpolant`).

---

## 6. Reference Core Loop Pseudocode

```python
# State maintained across cycles for ensemble size E:
# left_history: [E, *state_shape, L]
# window_xi:    list of length <= W, each [E, *active_latent_shape]
# window_aux:   list of length <= W, each Optional[Tensor] (frozen higher modes)
# window_tidx:  list of length <= W, generated step indices in the window

for t_idx in range(num_physical_steps - L):
    phys_idx = L + t_idx

    # 1. Append fresh latent for the new step
    xi_new, aux_new = adapter.sample_prior(ensemble_size, state_shape, generator)
    window_xi.append(xi_new)
    window_aux.append(aux_new)
    window_tidx.append(t_idx)
    w = len(window_xi)

    # 2. Assimilate if this step is observed; else 1-step no-grad forward pass
    if _is_assim_step(phys_idx) and self.num_optim_steps > 0:
        for sl in batch_slices(ensemble_size, batch_size):
            # Stack warm-started latents -> leaf [B, w, *active_latent_shape]
            xi_init = torch.stack([z[sl] for z in window_xi], dim=1).to(device)
            if not self.warm_start:
                xi_init = torch.zeros_like(xi_init)
            xi_var = xi_init.detach().clone().requires_grad_(True)

            # Randomize EnRTO targets ONCE for this cycle
            xi_tilde = randn_like(xi_var) if self.randomize else torch.zeros_like(xi_var)
            y_targets = {}  # tau -> [B, N_y] perturbed obs for observed slots tau
            for tau, step_i in enumerate(window_tidx):
                if _is_assim_step(L + step_i):
                    y_tau = get_obs(observations, sl, step_i, device)
                    eps = randn_like(y_tau) * R.sqrt() if self.randomize else 0.0
                    y_targets[tau] = y_tau + eps

            opt = torch.optim.Adam([xi_var], lr=self.lr)
            for opt_step in range(self.num_optim_steps):
                with torch.enable_grad():
                    xs = rollout_window(
                        adapter, left_history[sl].to(device), xi_var,
                        [a[sl].to(device) if a is not None else None for a in window_aux],
                        conds_for(window_tidx, sl),
                        use_checkpoint=self.use_checkpoint,
                    )
                    prior_loss = 0.5 * ((xi_var - xi_tilde) ** 2).sum()
                    obs_loss = sum(
                        0.5 * (((y_targets[tau] - obs_op(xs[tau])) ** 2) / R).sum()
                        for tau in y_targets
                    )
                    total_loss = prior_loss + obs_loss
                (grad,) = torch.autograd.grad(total_loss, xi_var)
                xi_var.grad = grad
                opt.step()
                xi_var.grad = None

            # Write back updated latents for this batch chunk
            for tau in range(w):
                window_xi[tau][sl] = xi_var[:, tau].detach().cpu()

    # 3. Clean no-grad rollout to obtain physical states x^(0)..x^(w-1)
    xs_full = rollout_window_no_grad_chunked(...)  # list of w tensors [E, *state_shape] on CPU
    trajectory.append(xs_full[-1].clone())
    if self.return_smoothed:
        for tau, step_i in enumerate(window_tidx[:-1]):
            trajectory[L + step_i] = xs_full[tau].clone()

    # 4. Slide window when full (retire slot 0 into left_history)
    if w == self.window_size:
        left_history = torch.cat(
            [left_history[..., 1:], xs_full[0].unsqueeze(-1)], dim=-1
        )
        window_xi.pop(0)
        window_aux.pop(0)
        window_tidx.pop(0)

    # 5. Optional divergence callback
    if step_callback is not None and step_callback(phys_idx, xs_full[-1]):
        # Pad remaining steps with NaN and break (matching BasePosterior)
        ...
```

---

## 7. Hydra Config Preset (`config/posterior/map_window_stochastic_navier_stokes_posterior.yaml`)

Follow the exact structure of [stochastic_navier_stokes_posterior.yaml](../../config/posterior/stochastic_navier_stokes_posterior.yaml):

```yaml
# @package _global_
pre_trained_model:
  project: stochastic_navier_stokes
  name: follmer_ito_map_small

obs_operator:
  _target_: scisi.likelihood_models.observation_operators.LinearObservationOperator
  type: grid
  skip_grid: 8

likelihood_model:
  _target_: scisi.likelihood_models.gaussian_likelihood.InterpolantGaussianLikelihood
  variance: 0.0025
  ensemble_size: 25
  likelihood_mode: inflated_shared
  model_class: si

posterior_model:
  _target_: scisi.posterior_models.map_window_posterior.MapWindowPosterior
  window_size: 3
  num_optim_steps: 20
  lr: 0.1
  optimizer: adam
  lr_schedule: cosine
  optimize_mode0_only: true
  randomize: true
  warm_start: true
  use_checkpoint: true
  return_smoothed: false
```

---

## 8. Verification & Test Plan (`tests/test_map_window_posterior.py`)

All tests must run cleanly on CPU in `< 30 s` total via `pytest tests/test_map_window_posterior.py`:

1. **Exact Linear-Gaussian Filtering Gate (Bias Elimination):**
   - Build a tiny synthetic linear `FlowMapModel` and `FollmerItoMapModel` implementing $x^{t+1} = a x^t + \sigma_q \xi^{t+1}$ (scalar $a=1, Q=1, H=1, R=1$, plus 2D damped rotation with partial observation $H=[1, 0]$).
   - Run `sample_trajectory` for 15 steps with $E = 512$, `num_optim_steps=40`, `lr=0.15`, `window_size=4`.
   - Assert ensemble mean tracks exact Kalman filter mean, steady-state variance matches exact Kalman variance ($0.618$ for scalar $a=Q=H=R=1$, vs. biased $2/3$ at $W=1$!), and lag-1 innovation autocorrelation is near $0$ (statistically indistinguishable from $0$, clearly lower than $W=1$).
2. **Bimodal Nonlinear Observation Test ($h(x) = x^2$):**
   - 2-step problem: $x^0 \sim \mathcal{N}(0, 1)$, $x^1 = 0.85 x^0 + 0.45 \xi^1$, $y^1 = (x^1)^2 + \varepsilon$ ($y^1 = 2.25$, $R = 0.35$).
   - Run `MapWindowPosterior(window_size=2, randomize=True)` with $E = 128$.
   - Assert **both** positive ($x^0 > 0.5, x^1 > 0.8$) and negative ($x^0 < -0.5, x^1 < -0.8$) modes each receive $\ge 25\%$ of the ensemble, and the trough $|x^0| < 0.4$ holds $< 15\%$ of the ensemble.
3. **All 4 Map Adapters Exact Prior & Gradient Flow Tests:**
   - Test `FlowMapModel` and `FollmerItoMapModel` with `shifted_legendre`, `local`, and `karhunen_loeve` (both `optimize_mode0_only=True` and `False`).
   - With `num_optim_steps=0` (or $R = 10^{10}$), verify sample mean/variance matches `model.sample(...)` statistically.
   - Verify non-zero gradient flows from $y^{k+1}$ back into $\xi^k$ (`window_size=2`).
   - Verify `model.parameters()` have `.grad is None` after `sample_trajectory`.
4. **Systems & Edge-Case Tests:**
   - `use_checkpoint=True` vs. `use_checkpoint=False`: identical trajectories (within `atol=1e-5`) under the same `seed`.
   - `batch_size < ensemble_size` vs. `batch_size == ensemble_size`: identical shapes and finite outputs; deterministic given `seed`.
   - `assimilate_every=2` and `assimilate_from`: unobserved steps skip optimization while still being smoothed by subsequent observed steps inside the window.
   - `return_smoothed=True`: returns updated past states; shape equals `[E, *state_shape, num_physical_steps]`.
   - `step_callback` returning `True` aborts early and NaN-pads remaining physical steps.
   - Spatial `model.mask` with zeroed solid cells: masked cells remain unchanged in output states.
   - `optimizer="lbfgs"` and `lr_schedule="cosine"` smoke tests.
5. **Validation & Hydra Tests:**
   - Rejects non-`BaseMapModel`, rejects enabled `forecast_correction` or `ancestor_smoothing`, rejects invalid `window_size < 1`, `lr <= 0`, `variance <= 0`.
   - `hydra.utils.instantiate` succeeds on `posterior_model` from `config/posterior/map_window_stochastic_navier_stokes_posterior.yaml`.

---

## 9. Definition of Done (Checklist for Implementing Agent)

- [ ] New branch created off `origin/dev`; zero changes to `research/` or dev-only files from `src/`/`tests/`.
- [ ] `src/scisi/posterior_models/map_window_posterior.py` implemented cleanly with docstrings and type annotations.
- [ ] `scripts/posterior.py` updated for `BaseMapModel` / `map_model.len_field_history`.
- [ ] `config/posterior/map_window_stochastic_navier_stokes_posterior.yaml` added.
- [ ] `tests/test_map_window_posterior.py` passes completely (`pytest tests/test_map_window_posterior.py`).
- [ ] Existing posterior tests remain green (`pytest tests/test_ancestor_smoothing.py tests/test_brownian_path_legendre.py tests/test_forecast_correction.py`).
