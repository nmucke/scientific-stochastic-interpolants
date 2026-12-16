"""Run posterior sampling (data assimilation) with any trained flow/diffusion model.

Loads checkpoints/<project>/<name>/{config.yaml,model.pth}, synthesizes noisy
observations from one test trajectory, samples the posterior ensemble, logs
metrics and makes the case's figures (scisi.plotting.cases). Settings live in
config/posterior.yaml and config/posterior/*.yaml:

    python scripts/posterior.py
    python scripts/posterior.py posterior=udales_posterior
    python scripts/posterior.py posterior=stochastic_navier_stokes_posterior \
        ensemble_size=8 num_steps=50
"""

import contextlib
import logging

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from scisi.metrics.lsim import LSiM_distance
from scisi.models.follmer_stochastic_interpolant import FollmerStochasticInterpolant
from scisi.plotting.cases import plot_case
from scisi.posterior_models.flow_matching_posterior import FlowMatchingPosterior
from scisi.utils.device_utils import set_device

torch.set_default_dtype(torch.float32)

logger = logging.getLogger(__name__)


@hydra.main(config_path="../config", config_name="posterior", version_base=None)
def main(posterior_cfg: DictConfig) -> None:
    if posterior_cfg.get("seed") is not None:
        torch.manual_seed(int(posterior_cfg.seed))

    project = posterior_cfg.pre_trained_model.project
    name = posterior_cfg.pre_trained_model.name
    run_dir = f"checkpoints/{project}/{name}"

    logger.info(f"Loading config from {run_dir}...")
    cfg = OmegaConf.merge(
        OmegaConf.load(f"{run_dir}/config.yaml"), posterior_cfg.run_overrides
    )
    logger.info(f"Model is {cfg.model._target_}...")

    set_device(cfg)
    device = cfg.trainer.device
    len_field_history = (
        cfg.get("len_field_history")
        or OmegaConf.select(cfg, "model.drift_model.len_field_history")
        or OmegaConf.select(cfg, "model.denoise_model.len_field_history")
    )

    logger.info("Instantiating preprocesser...")
    preprocesser = hydra.utils.instantiate(cfg.preprocesser)

    logger.info("Instantiating test data...")
    test_dataset = hydra.utils.instantiate(cfg.test_data)

    logger.info("Loading model from checkpoint...")
    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(
        torch.load(
            f"{run_dir}/model.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    model.to(device)

    logger.info("Preparing and preprocessing trajectory...")
    sample = test_dataset[posterior_cfg.test_sample_index]
    trajectory = sample["x"].unsqueeze(0)
    num_physical_steps = min(posterior_cfg.num_physical_steps, trajectory.shape[-1])
    field_cond, pars_cond = sample.get("field_cond"), sample.get("pars_cond")
    field_cond = field_cond.unsqueeze(0) if field_cond is not None else None
    pars_cond = pars_cond.unsqueeze(0) if pars_cond is not None else None
    init_data = preprocesser.transform(
        base=trajectory[..., len_field_history - 1],
        field_history=trajectory[..., 0:len_field_history],
        is_batch=True,
    )
    # Conditioning for the i-th generated step sits at index i, so drop the history.
    for key, value in (("field_cond", field_cond), ("pars_cond", pars_cond)):
        if value is None:
            continue
        if key == "pars_cond" or value.ndim == 5:  # time-dependent
            value = value[..., len_field_history:]
        # Only normalize conditioning the preprocesser has statistics for.
        if getattr(preprocesser, f"{key}_mean", None) is not None:
            value = preprocesser.transform(
                **{key: value}, is_batch=True, is_trajectory=True
            )[key]
        init_data[key] = value
    init_data = {k: v.to(device) for k, v in init_data.items() if v is not None}

    if not isinstance(model, FollmerStochasticInterpolant):
        init_data["base"] = None

    logger.info("Instantiating observation operator, likelihood and posterior...")
    obs_operator = hydra.utils.instantiate(
        posterior_cfg.obs_operator,
        data_size=tuple(trajectory[0, ..., 0].shape),
        _convert_="all",
    )
    logger.info(
        f"Observations: {obs_operator.num_obs}/{obs_operator.num_dofs} "
        f"({100.0 * obs_operator.num_obs / obs_operator.num_dofs:.2f}%)"
    )
    likelihood_model = hydra.utils.instantiate(
        posterior_cfg.likelihood_model,
        obs_operator=obs_operator,
        model=model,
    )
    posterior_model = hydra.utils.instantiate(
        posterior_cfg.posterior_model,
        model=model,
        likelihood_model=likelihood_model,
    )
    posterior_model.to(device)

    logger.info("Preparing noisy observations...")
    norm_trajectory = preprocesser.transform(
        base=trajectory[..., :num_physical_steps],
        is_batch=True,
        is_trajectory=True,
    )["base"]
    obs_std = float(posterior_cfg.likelihood_model.variance) ** 0.5
    with torch.no_grad():
        observations = torch.stack(
            [
                obs_operator(norm_trajectory[..., t].to(device)).cpu()
                for t in range(num_physical_steps)
            ],
            dim=-1,
        )
    observations = observations + torch.randn_like(observations) * obs_std

    is_ode = isinstance(posterior_model, FlowMatchingPosterior) and posterior_model.is_ode
    stepper = hydra.utils.get_method(
        posterior_cfg.ode_stepper if is_ode else posterior_cfg.sde_stepper
    )

    use_mixed_precision = posterior_cfg.mixed_precision and device.startswith("cuda")
    logger.info(
        f"Sampling {posterior_cfg.ensemble_size} posterior trajectories with "
        f"{posterior_cfg.num_steps} steps using "
        f"{'mixed' if use_mixed_precision else 'full'} precision..."
    )
    with (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_mixed_precision
        else contextlib.nullcontext()
    ):
        predicted_trajectory = posterior_model.sample_trajectory(
            **init_data,
            observations=observations[..., len_field_history:],
            ensemble_size=posterior_cfg.ensemble_size,
            batch_size=posterior_cfg.batch_size,
            num_steps=posterior_cfg.num_steps,
            num_physical_steps=num_physical_steps,
            stepper=stepper,
            assimilate_every=posterior_cfg.assimilate_every,
        )

    logger.info("Inverse transforming predicted trajectory...")
    predicted_trajectory = preprocesser.inverse_transform(
        base=predicted_trajectory.float().cpu(),
        is_batch=True,
        is_trajectory=True,
    )["base"]

    num_steps = min(trajectory.shape[-1], predicted_trajectory.shape[-1])
    true_trajectory = trajectory[0, ..., :num_steps].cpu()  # [C, H, W, T]
    predicted_trajectory = predicted_trajectory[..., :num_steps]  # [B, C, H, W, T]

    logger.info("Computing metrics on the first channel and ensemble member...")
    true_field, predicted_field = true_trajectory[0], predicted_trajectory[0, 0]
    lsim = [
        LSiM_distance(true_field[..., t], predicted_field[..., t])
        for t in range(num_steps)
    ]
    rmse = [
        torch.sqrt(torch.mean((true_field[..., t] - predicted_field[..., t]) ** 2))
        for t in range(num_steps)
    ]
    logger.info(f"LSiM: {np.mean(lsim):.4f} ± {np.std(lsim):.4f}")
    logger.info(f"RMSE: {np.mean(rmse):.4f} ± {np.std(rmse):.4f}")

    figure_path = posterior_cfg.figure_dir
    logger.info(f"Plotting to {figure_path}...")
    plot_case(
        project,
        true_trajectory,
        predicted_trajectory,
        test_dataset,
        figure_path,
        show=posterior_cfg.show_plots,
    )


if __name__ == "__main__":
    main()
