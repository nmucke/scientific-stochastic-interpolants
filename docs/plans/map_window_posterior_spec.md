# Implementation Specification: `MapWindowPosterior` (Simplified Rolling-Window Latent-Space EnRTO)

**Target repository:** `scientific-stochastic-interpolants` (`scisi`)  
**Target branch:** Feature branch off `origin/dev`, PR into `dev` (per [AGENTS.md](../../AGENTS.md); never PR into `main`, and keep `src/`, `tests/`, `config/` free of `research/` dependencies).

---

## 1. Objective & Scope

Implement a new `BasePosterior` subclass, **`MapWindowPosterior`**, that performs **Rolling-Window Latent-Space EnRTO (Randomize-Then-Optimize)** data assimilation using `scisi`'s differentiable generative map models:
- **`FlowMapModel`** (`horizon_steps = 1`),
- **Single-lead `FollmerItoMapModel`** (`horizon_steps = 1`), and
- **Two-stage Unified Horizon + Multi-Lead Unrolled `FollmerItoMapModel`** (`horizon_steps = H > 1`, trained via Stage 1 Unified Horizon + Stage 2 Unrolled Training in `MapTrainer`).

### In Scope (Simplified v1)
- Online rolling window of length $W \ge 1$ (`window_size`, default `2`) with **warm-starting** of the $W-1$ interior cell latents across assimilation cycles.
- **Unified macro-block rollout** covering both `horizon_steps == 1` ($W$ blocks of size 1) and `horizon_steps = H > 1` ($\lceil W/H \rceil$ blocks of up to $H$ leads), supporting:
  - **`block_rollout="parallel"`** (default for Unified Horizon `shifted_legendre`): evaluates all knots $\ell = 1, \dots, b$ inside a block directly from `t0 = 0` to `ell / H` via exact differentiable **Chen composition** of independent per-cell latents—matching `MapTrainer._rollout_block` (Stage-2 Unrolled Training) at neural depth 1 per block.
  - **`block_rollout="sequential"`**: chains single-lead cells `l/H -> (l+1)/H` sequentially, matching `BaseMapModel.sample_trajectory`.
- **Pure EnRTO** optimization via batched **Adam** (default) or optional **L-BFGS**, with exact Gaussian prior vs. observation variance weighting ($\frac{1}{2}\|\Xi - \tilde{\Xi}\|^2$ vs. $\frac{1}{2}\|r\|_{R^{-1}}^2$).
- Support for `shifted_legendre`, `local`, and `karhunen_loeve` (for `H = 1`) Brownian features, defaulting to **`optimize_mode0_only=True`** for Itô maps (4× smaller latent space; higher Brownian modes drawn once per step/member and held frozen).
- **Frozen left boundary** $h^{k-W}$ (no lag-$W$ LETKS / 4D-EnVar coupling in v1).
- Per-block/per-step **gradient checkpointing** (`use_checkpoint=True`) and ensemble **batch chunking** (`batch_size`) for 24 GiB single-GPU compatibility.
- Full support for linear and nonlinear observation operators (`obs_operator`), sparse-in-time assimilation (`assimilate_every`, `assimilate_from`), `step_callback`, optional `ema.pth` loading in `scripts/posterior.py`, and Hydra instantiation.

### Explicitly Out of Scope (Deferred to Future PRs)
- Phase 2 pCNL / MALA debiasing.
- Matrix-free Gauss–Newton–CG solver.
- Left-boundary `AncestorSmoothing` / 4D-EnVar coupling.
- Multi-substep refinement within a single lead cell (`num_steps > 1` per cell).

---

## 2. Files to Create & Modify

| Action | Path | Purpose |
| :--- | :--- | :--- |
| **Create** | `src/scisi/posterior_models/map_window_posterior.py` | `MapWindowPosterior`, `_MapLatentAdapter` subclasses, differentiable Chen-composition helper, `WindowDiagnostics`. |
| **Modify** | `scripts/posterior.py` | Add `model.map_model.len_field_history` fallback, `BaseMapModel` init handling, and optional `pre_trained_model.checkpoint` (`model.pth` / `ema.pth`). |
| **Create** | `config/posterior/map_window_stochastic_navier_stokes_posterior.yaml` | Hydra preset for running `MapWindowPosterior` via `scripts/posterior.py` (including `ema.pth` support for Stage-2 Unrolled Itô Maps). |
| **Create** | `tests/test_map_window_posterior.py` | Unit, Chen-composition parity, exact linear-Gaussian (both `H=1` and `H>1`), bimodal nonlinear, adapter parity, checkpointing, and Hydra tests. |

---

## 3. Mathematical Formulation

### 3.1 Shapes & Conventions
Matching `BasePosterior` ([base_posterior.py](../../src/scisi/posterior_models/base_posterior.py)) and `BaseMapModel` ([base_map_model.py](../../src/scisi/models/base_map_model.py)):
- State tensor: `x` of shape `[E, C, *spatial]` (e.g., `[E, C, H_y, W_x]` for 2D fields, `[E, C, D]` or `[E, D]` in synthetic tests; do **not** hardcode 4D spatial rank — slice time along `dim=-1`!).
- Conditioning history: `field_history` of shape `[E, *state_shape, L]` (`L >= 1`).
- Observations: `observations` of shape `[1, N_y, T_future]` or `[E, N_y, T_future]` (or `[N_y, T_future]` normalized to `[1, N_y, T_future]`).
- Optional conditioning:
  - `field_cond`: `None`, static `[1 or E, C_cond, *spatial]`, or time-dependent `[1 or E, C_cond, *spatial, T_future]`.
  - `pars_cond`: `None` or `[1 or E, T_future]` (sliced as `pars_cond[:, t_idx : t_idx + 1]`).
- Observation noise variance $R$: `likelihood_model.original_variance` (or fallback `variance`), either scalar float/0D tensor or 1D diagonal tensor `[N_y]` (strictly positive).
- Model horizon: $H = \texttt{int(getattr(model, "horizon\_steps", 1))}$.

### 3.2 Differentiable Map Pushforward & Latent Adapters

Every single lead cell $\tau$ in the window owns one **independent standard-normal cell latent** $\xi^{(\tau)} \sim \mathcal{N}(0, I)$ (and optional frozen higher-mode tensor `aux^(tau)`), regardless of whether $H = 1$ or $H > 1$.

Why this works identically for Unified Horizon (`H > 1`): in [brownian_path.py](../../src/scisi/sampling/brownian_path.py), Unified Horizon partitions $[0, 1]$ into $H$ equal lead cells $[l/H, (l+1)/H]$ with cumulative variance clock $Q(t) = l \cdot \frac{\gamma_0^2}{3} + q(u(t))$. Every individual cell $[l/H, (l+1)/H]$ is disjoint and has the **exact same variance increment** $\Delta Q = \frac{\gamma_0^2}{3}$ and local phase $u \in [0, 1]$ as a single-lead model on $[0, 1]$. Consequently:
1. Per-cell latent scaling $\sigma_n = \frac{\gamma_0}{\sqrt{3(2n+1)}}$ is **independent of $H$ and cell index $l$**.
2. Sliding the window forward by 1 physical step shifts physical transition $x^{t_0+l} \to x^{t_0+l+1}$ from cell $l$ to cell $l-1$ with **identical latent distribution**, so warm-starting $\xi^{(l-1)}_{\text{next}} \leftarrow \xi^{(l)}_{\text{prev}}$ is statistically exact!

Implement a small internal adapter hierarchy `_MapLatentAdapter` selected automatically from `type(model)` and `model.brownian_features`:

1. **`_FlowMapAdapter`** (`isinstance(model, FlowMapModel)` or `getattr(model, "gaussian_base", False)`):
   - Requires `horizon_steps == 1`.
   - Active latent `xi`: `[B, *state_shape]`, $\xi \sim \mathcal{N}(0, I)$; frozen aux: `None`.
   - Step ($s=0, t=1$):
     ```python
     v = model.average_velocity(
         x=xi, s=0.0, t=1.0,
         field_history=field_history, field_cond=field_cond, pars_cond=pars_cond,
     )
     x_next = xi + v * model.mask
     ```

2. **`_ShiftedLegendreAdapter`** (`FollmerItoMapModel`, `brownian_features == "shifted_legendre"`, supports any $H \ge 1$):
   - Let $K = \texttt{model.num\_path\_features}$, $\gamma_0 = \texttt{model.gamma\_multiplier}$, and
     $$\sigma_n = \frac{\gamma_0}{\sqrt{3(2n + 1)}}, \qquad n = 0, \dots, K-1.$$
   - If `optimize_mode0_only=True` (default):
     - Active cell latent `xi`: `[B, C, *spatial]` ($\xi_0 \sim \mathcal{N}(0, I)$).
     - Frozen cell aux: `[B, K-1, C, *spatial]` ($\xi_{1:K-1} \sim \mathcal{N}(0, I)$, drawn once per step/member; empty when $K=1$).
   - If `optimize_mode0_only=False`:
     - Active cell latent `xi`: `[B, K, C, *spatial]`; frozen aux: `None`.
   - Cell mode assembly: `cell_modes` of shape `[B, K, C, *spatial]` where `cell_modes[:, n] = sigma_n * xi_n`.
   - **Single-cell sequential step** on $[s, t] = [l/H, (l+1)/H]$ (`dt = 1.0 / H`):
     ```python
     path_features = cell_modes.reshape(B, K * C, *spatial)  # feature-major
     inc = cell_modes[:, 0]  # M_t - M_s = I^(0)
     v = model.average_velocity(
         x=x, s=s, t=t,
         field_history=field_history, field_cond=field_cond, pars_cond=pars_cond,
         path_features=path_features,
     )
     x_next = x + (dt * v + inc) * model.mask
     ```
   - **Parallel-knot Unified Horizon block step** (`H > 1`, `block_rollout == "parallel"`, block length $b \in \{1, \dots, H\}$ matching `MapTrainer._rollout_block`):
     Given elementary cell modes `[cell_modes[0], ..., cell_modes[b-1]]` on cells $[0, 1/H], \dots, [(b-1)/H, b/H]$, compose the prefix interval modes on $[0, \ell / H]$ ($\ell = 1, \dots, b$) using `_legendre_chen_matrices` from [brownian_path.py](../../src/scisi/sampling/brownian_path.py):
     ```python
     acc = cell_modes[0]  # [B, K, C, *spatial], exact features on [0, 1/H]
     prefix_modes = [acc]
     for j in range(1, b):
         a, b_mat = _legendre_chen_matrices(j / (j + 1), K)
         a_t = a.to(device=acc.device, dtype=acc.dtype)
         b_t = b_mat.to(device=acc.device, dtype=acc.dtype)
         acc = (
             torch.einsum("nm,bm...->bn...", a_t, acc)
             + torch.einsum("nm,bm...->bn...", b_t, cell_modes[j])
         )
         prefix_modes.append(acc)  # exact features on [0, (j + 1) / H]
     ```
     Then evaluate each knot $\ell = 1, \dots, b$ directly from block start `x_block` (`s = 0.0, t = ell / H`, `dt = ell / H`):
     ```python
     pf = prefix_modes[ell - 1].reshape(B, K * C, *spatial)
     inc = prefix_modes[ell - 1][:, 0]  # exact sum_{j < ell} I_j^(0) = M_{ell/H}
     v = model.average_velocity(
         x=x_block, s=0.0, t=ell / H,
         field_history=hist_block, field_cond=fc_block, pars_cond=pc_block,
         path_features=pf,
     )
     x_ell = x_block + ((ell / H) * v + inc) * model.mask
     ```
     *Note:* All $b$ knots are independent of each other given `x_block` and `hist_block` (depth-1 backprop inside the block; optionally batchable across $\ell = 1, \dots, b$ into a single `[b * B, ...]` UNet forward call if memory permits, or looped over $\ell$ with per-knot or per-block checkpointing!).

3. **`_LocalBrownianAdapter`** (`FollmerItoMapModel`, `brownian_features == "local"`, supports $H \ge 1$ in `sequential` mode):
   - Sub-interval variances on one cell's local phase $u \in [j/K, (j+1)/K]$: $v_j = q((j+1)/K) - q(j/K)$ where $q(u) = \gamma_0^2(u - u^2 + u^3/3)$, $\sum_j v_j = q(1) = \gamma_0^2 / 3$.
   - If `optimize_mode0_only=False`: active `xi` is `[B, K, C, *spatial]`; $\Delta M_j = \sqrt{v_j}\,\xi_j$; $M_{\text{inc}} = \sum_j \Delta M_j$.
   - If `optimize_mode0_only=True`: active `xi` is `[B, C, *spatial]` giving $M_{\text{inc}} = \frac{\gamma_0}{\sqrt{3}}\,\xi_0$; frozen aux stores the exact orthogonal Gaussian bridge residual $r_j = \tilde{\Delta}_j - \frac{v_j}{q(1)}\sum_m \tilde{\Delta}_m$, reconstructing $\Delta M_j = \frac{v_j}{q(1)} M_{\text{inc}} + r_j$.
   - Step on $[s, t] = [l/H, (l+1)/H]$ (`dt = 1.0 / H`): `x_next = x + (dt * v + M_inc) * model.mask`.
   - *(When $H > 1$, `WeightedBrownianPath.features(0, ell/H, K)` subdivides `[0, ell/H]` across cell boundaries, so require `block_rollout == "sequential"` for `brownian_features == "local"` when $H > 1$.)*

4. **`_KLBrownianAdapter`** (`FollmerItoMapModel`, `brownian_features == "karhunen_loeve"`, `H == 1` only — `FollmerItoMapModel` already rejects `H > 1` with KL):
   - On $[0, 1]$, $\omega_n = (n - \frac{1}{2})\pi$ ($n=1,\dots,K$), $m_n = \frac{\sqrt{2}}{\omega_n^2}$, and residual variance $c_R = \max(0, \frac{1}{3} - \sum_{n=1}^K m_n^2)$.
   - `path_features` is the raw feature-major concatenation of $\xi_{1:K}$, and $M_1 = \gamma_0 \sum_{n=1}^K m_n \xi_n + \gamma_0 \sqrt{c_R}\,\xi_{\text{res}}$.
   - If `optimize_mode0_only=True`: active `xi` is $\xi_1$ (`[B, C, *spatial]`), frozen aux is $(\xi_{2:K}, \xi_{\text{res}})$.
   - If `optimize_mode0_only=False`: active `xi` is $\xi_{1:K}$ (`[B, K, C, *spatial]`), frozen aux is $\xi_{\text{res}}$.

### 3.3 Unified Macro-Block Window Rollout & EnRTO Objective

At generated step `t_idx` ($0$-indexed, `phys_idx = L + t_idx`), the active window covers `start_idx .. t_idx` of length
$$w = \min(\texttt{window\_size},\; \texttt{t\_idx} + 1).$$

**Unified macro-block rollout (`rollout_window`)** over the $w$ leads from `left_history` (`[B, *state_shape, L]`):
- Partition the $w$ leads into consecutive blocks of size $b = \min(H, w - \text{offset})$ (for $H = 1$, this is $w$ blocks of size 1; for $H \ge w$, this is 1 block of size $w$; for $w > H$, this is $\lceil w/H \rceil$ chained blocks matching `MapTrainer._compute_unrolled_loss`!).
- Inside each block starting at `x_block = cur_history[..., -1]` with fixed `hist_block = cur_history` and block-start conditioning `(fc_block, pc_block)`:
  - If `H > 1` and `block_rollout == "parallel"`: evaluate all $b$ knots $\ell = 1, \dots, b$ via Chen composition from `x_block`, producing `block_preds = [x^(1), ..., x^(b)]`.
  - Otherwise (`H == 1` or `block_rollout == "sequential"`): advance $b$ sequential cells `s = l/H -> t = (l+1)/H` (`l = 0 .. b-1`), producing `block_preds`.
  - Wrap each block call in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when `use_checkpoint=True` and `torch.is_grad_enabled()`.
  - Re-anchor history after the block identically to `MapTrainer._rollout_block` ([map_trainer.py](../../src/scisi/training/map_trainer.py#L367-L374)):
    ```python
    if b >= L:
        cur_history = torch.stack(block_preds[-L:], dim=-1)
    else:
        cur_history = torch.cat([cur_history[..., b:], torch.stack(block_preds, dim=-1)], dim=-1)
    ```

**Per-member Randomized-MAP (EnRTO) objective** (drawn **once** at the start of each assimilated cycle and held fixed across all `num_optim_steps`):
$$\tilde{\Xi}_i \sim \mathcal{N}(0, I), \qquad \tilde{\varepsilon}_i^{(\tau)} \sim \mathcal{N}(0, R), \qquad \tilde{y}_i^{(\tau)} = y^{(\tau)} + \tilde{\varepsilon}_i^{(\tau)},$$
$$J_i(\Xi_i) = \frac{1}{2}\|\Xi_i - \tilde{\Xi}_i\|_2^2 + \frac{1}{2}\sum_{\tau \in \mathcal{O}_w} \sum_{j=1}^{N_y} \frac{\big(\tilde{y}_{i,j}^{(\tau)} - \big[H_{\text{obs}}(x_i^{(\tau)})\big]_j\big)^2}{R_j},$$
where $\mathcal{O}_w \subseteq \{0, \dots, w-1\}$ is the subset of window slots with observations (`_is_assim_step(L + window_tidx[tau])` is `True`). Set $\tilde{\Xi}_i = 0, \tilde{\varepsilon}_i = 0$ when `randomize=False` (deterministic windowed MAP).

**Sliding & warm-start:**
- Emit $x^{(w-1)}$ as the filtering analysis at `t_idx`.
- When the window is full (`w == window_size`), retire slot `0`:
  - `left_history = cat([left_history[..., 1:], x^(0).unsqueeze(-1)], dim=-1)`
  - pop slot `0` from `window_xi`, `window_aux`, `window_tidx` so the remaining $W-1$ latents carry over as the warm-start for cycle `t_idx + 1`.

### 3.4 Sparse-in-Time Assimilation (`assimilate_every > 1`)
- When `t_idx` is **not** assimilated (`not _is_assim_step(phys_idx)`): append fresh $(\xi_{\text{new}}, \text{aux}_{\text{new}})$ and run a single `no_grad` window rollout (no optimization, since no new observation arrived); retire slot `0` if `w == window_size`.
- When an assimilated step arrives, all unassimilated steps still inside the $W$-step window automatically get smoothed backward by the new observation (their slots simply omit observation terms because $\tau \notin \mathcal{O}_w$).

---

## 4. Class & API Design (`src/scisi/posterior_models/map_window_posterior.py`)

### 4.1 Class Declaration & Flags
```python
class MapWindowPosterior(BasePosterior):
    """Rolling-window latent-space EnRTO posterior for 1-step & Unified Horizon maps."""

    supports_forecast_correction: bool = False
    supports_ancestor_smoothing: bool = False
```
Setting both flags to `False` guarantees `BasePosterior.__init__` rejects accidentally enabling `forecast_correction` or `ancestor_smoothing` (preventing observation double-counting).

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
    block_rollout: str = "auto",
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
| `model` | `BaseMapModel` | Must satisfy `isinstance(model, BaseMapModel)`; raise `TypeError` otherwise. |
| `likelihood_model` | `nn.Module` | Must expose `obs_operator`; reads `original_variance` (falling back to `variance`; raise `ValueError` if missing or $\le 0$). |
| `window_size` | `int = 2` | Must be `>= 1`. For Unified Horizon (`H > 1`), typical values are `H` (1 block) or `2 * H` (matching Stage-2 `unroll_steps`). |
| `num_optim_steps` | `int = 20` | Must be `>= 0` (`0` = unguided prior rollout). |
| `lr` | `float = 0.1` | Must be `> 0`. |
| `optimizer` | `str = "adam"` | One of `("adam", "lbfgs")`. |
| `lr_schedule` | `str = "constant"` | One of `("constant", "cosine")` (cosine anneals `lr -> 0.1 * lr` over `num_optim_steps` for Adam). |
| `block_rollout` | `str = "auto"` | One of `("auto", "parallel", "sequential")`. `"auto"` resolves to `"parallel"` when `horizon_steps > 1` and `brownian_features == "shifted_legendre"` (matching Stage-2 `MapTrainer._rollout_block`), and `"sequential"` otherwise. Explicitly passing `"parallel"` with `horizon_steps > 1` and `brownian_features != "shifted_legendre"` raises `ValueError`. |
| `optimize_mode0_only` | `bool = True` | For `FollmerItoMapModel`, optimizes only mode 0 ($\xi_0$) per cell and freezes higher Brownian modes; ignored by `FlowMapModel`. |
| `randomize` | `bool = True` | `True` = EnRTO ($\tilde{\Xi}, \tilde{\varepsilon}$); `False` = deterministic windowed MAP ($\tilde{\Xi}=0, \tilde{\varepsilon}=0$). |
| `warm_start` | `bool = True` | `True` = initialize interior $W-1$ cell latents from previous cycle; `False` = cold-start at `0` every cycle. |
| `use_checkpoint` | `bool = True` | Wrap each block call in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when `grad` is enabled. |
| `return_smoothed` | `bool = False` | `False`: returns online filtering trajectory (`x^{k+1}` per step). `True`: overwrites active window slots in `trajectory` with their smoothed states so the returned tensor holds fixed-lag smoothed estimates $p(x^t \mid y^{1:\min(T, t+W-1)})$. |
| `seed` | `Optional[int] = None` | Optional RNG seed (uses a dedicated `torch.Generator`). |

Pass `diffusion_term=diffusion_term or (lambda t: torch.zeros_like(t))` and `gaussian_base=bool(getattr(model, "gaussian_base", False))` to `super().__init__(...)`.

### 4.3 Required Method Overrides
- **`_one_step(...)`**: Raise `NotImplementedError` (same pattern as `DFlowPosterior`).
- **`sample(...)`**: Single-step ($W=1$) EnRTO with the exact signature of `BasePosterior.sample` (for Unified Horizon `H > 1`, executes lead 0 `[0, 1/H]` via `rollout_window` of length 1). Uses `self.model._repeat_condition`, **never** `_prepare_batch`.
- **`sample_trajectory(...)`**: Overrides `BasePosterior.sample_trajectory` with the **exact same signature and return shape** (`[E, *state_shape, num_physical_steps]` on CPU):
  - Expands singleton `field_history` / `field_cond` / `pars_cond` via `_repeat_condition`.
  - Ignores `num_steps` and `stepper` cleanly (log debug once if `num_steps != 1`).
  - Chunks ensemble members by `batch_size` inside each cycle so `step_callback(phys_idx, full_ensemble_state)` sees the full `[E, *state_shape]` ensemble and preserves NaN-padding early abort.
  - Logs per-cycle diagnostics in `self.diagnostics` (`phys_idx`, `window_len`, `loss_init`, `loss_final`, `prior_norm_mean`, `obs_mse_mean`, `grad_norm_final`).

---

## 5. Critical Codebase Pitfalls & Implementation Guardrails

1. **Never call `self.model._prepare_batch`:** `BaseMapModel` implements `_repeat_condition(value, batch_size)`, not `_prepare_batch`.
2. **Never pass `stepper` or `diffusion_term` to `self.model.sample`:** `BaseMapModel.sample` rejects them with `TypeError`. Use the internal `_rollout_window` for both assimilated and free-running steps.
3. **Never accumulate gradients on `model.parameters()`:** Compute `(grad,) = torch.autograd.grad(total_loss, xi_var)` and assign `xi_var.grad = grad` before `opt.step()`, then `xi_var.grad = None`. This avoids 200+ MB of parameter `.grad` buffers on UNets and never mutates `p.requires_grad`.
4. **Preserve `(t - s)` velocity scaling in Unified Horizon:** Remember `BaseMapModel.map` multiplies `velocity` by `(t - s)` (`1/H` for sequential cells, `ell/H` for parallel knots `0 -> ell/H`), while `noise_increment` is NOT multiplied by `(t - s)`.
5. **Conditioning alignment in Unified Horizon blocks:** Match `BaseMapModel.sample_trajectory` (lines 274–280): within a macro-block starting at generated step `block_start_tidx`, use `fc_block = field_cond[..., block_start_tidx]` (when 5D) and `pc_block = pars_cond[:, block_start_tidx : block_start_tidx + 1]`.
6. **Device, dtype & observation shapes:**
   - Compute `prior_loss` and `obs_loss` in at least `float32` (even under mixed precision).
   - Keep `left_history`, `window_xi`, `window_aux` on CPU when `batch_size < ensemble_size` and slice chunks onto `self.device`.
   - Normalize `observations` of shape `[N_y, T]`, `[1, N_y, T]`, or `[E, N_y, T]`, and support scalar or `[N_y]` `original_variance`.
   - Support MPS (avoid float64-only ops on MPS tensors; compute `_legendre_chen_matrices` on CPU in float64 — already cached/fast — then `.to(device=x.device, dtype=x.dtype)`).
7. **`scripts/posterior.py` updates:**
   - Add `or OmegaConf.select(cfg, "model.map_model.len_field_history")` when resolving `len_field_history`.
   - Support optional `checkpoint = posterior_cfg.pre_trained_model.get("checkpoint", "model.pth")` so users can load `ema.pth` saved by `MapTrainer` (Stage 1 / Stage 2).
   - For `BaseMapModel`, set `init_data["base"] = None` only when `model.gaussian_base` is `True` (keep `x_0` for `FollmerItoMapModel`).

---

## 6. Reference Core Rollout & Cycle Pseudocode

```python
def _rollout_window(
    adapter, left_history, xi_var, window_aux, window_tidx,
    field_cond, pars_cond, use_checkpoint: bool,
) -> list[torch.Tensor]:
    """Differentiable rollout over w leads partitioned into blocks of up to H leads."""
    H = adapter.horizon_steps
    w = xi_var.shape[1]
    L = left_history.shape[-1]
    cur_hist = left_history
    xs_out: list[torch.Tensor] = []

    offset = 0
    while offset < w:
        b = min(H, w - offset)
        block_xi = xi_var[:, offset : offset + b]
        block_aux = window_aux[offset : offset + b]
        block_tidx = window_tidx[offset : offset + b]

        def run_block(hist_in, xi_in, _aux=block_aux, _tidx=block_tidx):
            # Inside adapter.rollout_block:
            # - If H > 1 and block_rollout == "parallel":
            #     compose prefix_modes via _legendre_chen_matrices(j/(j+1), K)
            #     evaluate ell = 1..b directly from (x=hist_in[..., -1], s=0, t=ell/H)
            # - Else (H == 1 or block_rollout == "sequential"):
            #     chain l = 0..b-1 from s=l/H to t=(l+1)/H
            preds = adapter.rollout_block(
                hist_in, xi_in, _aux, _tidx, field_cond, pars_cond
            )  # list of b tensors [B, *state_shape]
            return tuple(preds)

        if use_checkpoint and (cur_hist.requires_grad or block_xi.requires_grad):
            block_preds = list(
                torch.utils.checkpoint.checkpoint(
                    run_block, cur_hist, block_xi, use_reentrant=False
                )
            )
        else:
            block_preds = list(run_block(cur_hist, block_xi))

        xs_out.extend(block_preds)
        if offset + b < w:
            stacked = torch.stack(block_preds, dim=-1)
            if b >= L:
                cur_hist = stacked[..., -L:]
            else:
                cur_hist = torch.cat([cur_hist[..., b:], stacked], dim=-1)
        offset += b

    return xs_out
```

Inside `sample_trajectory` for each `t_idx in range(num_physical_steps - L)`:
1. Append fresh cell latent `(xi_new, aux_new)` and `t_idx` to `(window_xi, window_aux, window_tidx)` (`w = len(window_xi)`).
2. If `_is_assim_step(L + t_idx)` and `self.num_optim_steps > 0`:
   - For each batch slice `sl` of size `<= batch_size`:
     - Build leaf `xi_var` (`[B, w, *active_latent_shape]`, warm-started from `window_xi` or zeros if `not warm_start`).
     - Draw EnRTO targets `xi_tilde` and `y_targets[tau]` **once** for observed slots `tau` in the window.
     - Run `num_optim_steps` of Adam (or L-BFGS) minimizing `0.5 * ||xi_var - xi_tilde||^2 + sum_{tau} 0.5 * ||(y_targets[tau] - obs_op(xs[tau])) / sqrt(R)||^2` using `torch.autograd.grad(total_loss, xi_var)`.
     - Store updated `xi_var` slices back into `window_xi`.
3. Run clean `no_grad` chunked `_rollout_window` to get `xs_full` (`w` CPU tensors `[E, *state_shape]`).
4. Append `xs_full[-1]` to `trajectory` (and update interior slots if `return_smoothed=True`).
5. If `w == self.window_size`: retire slot `0` (`left_history = cat([left_history[..., 1:], xs_full[0].unsqueeze(-1)], dim=-1)` and pop index `0` from `window_xi`, `window_aux`, `window_tidx`).
6. Invoke optional `step_callback(L + t_idx, xs_full[-1])`; if `True`, NaN-pad remaining steps and break.

---

## 7. Hydra Config Preset (`config/posterior/map_window_stochastic_navier_stokes_posterior.yaml`)

Follow [stochastic_navier_stokes_posterior.yaml](../../config/posterior/stochastic_navier_stokes_posterior.yaml):

```yaml
# @package _global_
pre_trained_model:
  project: stochastic_navier_stokes
  name: follmer_ito_map_unrolled
  checkpoint: ema.pth  # model.pth or ema.pth (MapTrainer saves EMA weights to ema.pth)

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
  window_size: 4  # matches horizon_steps (1 block) or multiple thereof
  num_optim_steps: 20
  lr: 0.1
  optimizer: adam
  lr_schedule: cosine
  block_rollout: auto  # "parallel" for Unified Horizon shifted_legendre, else "sequential"
  optimize_mode0_only: true
  randomize: true
  warm_start: true
  use_checkpoint: true
  return_smoothed: false
```

---

## 8. Verification & Test Plan (`tests/test_map_window_posterior.py`)

All tests must run cleanly on CPU in `< 30 s` total via `pytest tests/test_map_window_posterior.py`:

1. **Exact Differentiable Chen-Composition Parity (Unified Horizon Gate):**
   - For `H = 4`, `K = 4`, construct a `ShiftedLegendreBrownianPath(..., num_leads=4)` refined at `1/4, 2/4, 3/4`, extract its 4 elementary cell coefficients, and verify our differentiable Chen-composition helper reproduces `path.features(0.0, ell / 4, 4)` and `path.increment(0.0, ell / 4)` for all $\ell = 1, 2, 3, 4$ to `atol=1e-6`, with non-zero gradients into every cell latent `cell_modes[j]` ($j < \ell$).
2. **Exact Linear-Gaussian Filtering Gate (Bias Elimination — `H=1` AND `H>1`):**
   - Build tiny synthetic linear `FlowMapModel` (`H=1`), single-lead `FollmerItoMapModel` (`H=1`), and Unified Horizon `FollmerItoMapModel` (`H=4`, `brownian_features="shifted_legendre"`, tested in both `block_rollout="parallel"` and `"sequential"`, for both `W=4` single-block and `W=6` multi-block!).
   - Verify on scalar ($a=1, Q=1, H_{\text{obs}}=1, R=1$) and 2D partial-obs damped rotation ($H_{\text{obs}}=[1, 0]$) with $E = 512$, `num_optim_steps=40`:
     - Ensemble mean tracks exact Kalman filter mean;
     - Steady-state variance matches exact Kalman variance ($0.618$ for scalar, vs. biased $2/3$ at $W=1$);
     - Lag-1 innovation autocorrelation is near $0$.
3. **Bimodal Nonlinear Observation Test ($h(x) = x^2$):**
   - 2-step problem ($x^0 \sim \mathcal{N}(0,1)$, $x^1 = 0.85 x^0 + 0.45 \xi^1$, $y^1 = (x^1)^2 + \varepsilon$, $y^1 = 2.25, R = 0.35$, $E = 128$, `window_size=2`).
   - Assert both positive ($x^0 > 0.5, x^1 > 0.8$) and negative ($x^0 < -0.5, x^1 < -0.8$) modes each receive $\ge 25\%$ of members, and the trough $|x^0| < 0.4$ holds $< 15\%$.
4. **All Map Adapters Prior Parity & Gradient Flow:**
   - Test `FlowMapModel`, `FollmerItoMapModel` (`shifted_legendre`, `local`, `karhunen_loeve` at `H=1`, plus `shifted_legendre` & `local` at `H=4`), both `optimize_mode0_only=True` and `False`.
   - With `num_optim_steps=0`, verify prior mean/variance matches `model.sample_trajectory(...)` statistically.
   - Verify non-zero gradient flows from $y^{k+1}$ back into earlier cell latents $\xi^k$, and `model.parameters()` keep `.grad is None`.
5. **Systems & Edge-Case Tests:**
   - `use_checkpoint=True` vs. `False`: bit-for-bit / `atol=1e-5` equivalence under fixed `seed`.
   - `batch_size < ensemble_size`: identical shapes, finite outputs, deterministic with `seed`.
   - `assimilate_every=2` and `assimilate_from`: unobserved steps skip optimization while still getting smoothed backward by subsequent observations inside the window.
   - `return_smoothed=True`, `step_callback` NaN-padding abort, spatial `model.mask` invariance, `optimizer="lbfgs"`, and `lr_schedule="cosine"`.
6. **Validation & Hydra Tests:**
   - Rejects non-`BaseMapModel`, rejects enabled `forecast_correction` or `ancestor_smoothing`, rejects `block_rollout="parallel"` with `horizon_steps > 1` and `brownian_features="local"`, rejects invalid `window_size < 1`, `lr <= 0`, `variance <= 0`.
   - `hydra.utils.instantiate` succeeds on `posterior_model` from `config/posterior/map_window_stochastic_navier_stokes_posterior.yaml`.

---

## 9. Definition of Done (Checklist for Implementing Agent)

- [ ] New branch created off `origin/dev`; zero changes to `research/` or dev-only files from `src/`/`tests/`.
- [ ] `src/scisi/posterior_models/map_window_posterior.py` implemented cleanly with docstrings and type annotations, supporting both `horizon_steps == 1` and Unified Horizon (`horizon_steps > 1`, parallel Chen-composed knots & sequential cells).
- [ ] `scripts/posterior.py` updated for `BaseMapModel`, `map_model.len_field_history`, and optional `checkpoint` (`ema.pth` / `model.pth`).
- [ ] `config/posterior/map_window_stochastic_navier_stokes_posterior.yaml` added.
- [ ] `tests/test_map_window_posterior.py` passes completely (`pytest tests/test_map_window_posterior.py`).
- [ ] Existing posterior & map tests remain green (`pytest tests/test_ancestor_smoothing.py tests/test_brownian_path_legendre.py tests/test_unified_horizon.py tests/test_unrolled_training.py`).
