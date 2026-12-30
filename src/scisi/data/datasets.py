import logging
import os
import pdb
from typing import Any

import numpy as np
import pandas as pd
import torch
import xarray as xr

from scisi.data.load_data import load_stochastic_navier_stokes
from scisi.preprocessing.preprocessor import Preprocesser

logger = logging.getLogger(__name__)


class StochasticNavierStokesDataset(torch.utils.data.Dataset):
    """Dataset for the stochastic Navier-Stokes data."""

    horizon_steps: int = 1
    unroll_steps: int = 0

    @property
    def total_future(self) -> int:
        return self.horizon_steps * max(self.unroll_steps, 1)

    def __init__(
        self,
        paths: str,
        files: str,
        len_field_history: int,
        tajectories_ids: list[int] | str | None = None,
        preprocesser: Preprocesser | None = None,
        train_or_test: str = "train",
        horizon_steps: int = 1,
        unroll_steps: int = 0,
    ) -> None:
        """
        Initialize the dataset.

        Args:
            paths: List of paths to the data.
            files: List of files to load.
            len_field_history: Length of the history.
            tajectories_ids: List of trajectories ids to load. (a,b) to load trajectories from a to b.
            preprocesser: Preprocesser to use.
            train_or_test: Train or test.
            horizon_steps: Number of future lead steps per block (1 for single-lead, >1 for Unified Horizon).
            unroll_steps: Number of blocks to unroll during Unrolled Training (0 = off).
        """
        if (
            isinstance(horizon_steps, bool)
            or not isinstance(horizon_steps, int)
            or horizon_steps < 1
        ):
            raise ValueError("horizon_steps must be a positive integer.")
        if (
            isinstance(unroll_steps, bool)
            or not isinstance(unroll_steps, int)
            or unroll_steps < 0
        ):
            raise ValueError("unroll_steps must be a non-negative integer.")
        self.data = load_stochastic_navier_stokes(paths, files)
        self.data = torch.from_numpy(self.data)
        self.data = torch.permute(
            self.data, (0, 2, 3, 1)
        )  # [num_trajectories, num_channels, height, width, num_steps]
        self.data = self.data.unsqueeze(1)
        self.len_field_history = len_field_history
        self.horizon_steps = horizon_steps
        self.unroll_steps = unroll_steps
        self.preprocesser = preprocesser
        self.train_or_test = train_or_test

        if isinstance(tajectories_ids, list):
            self.data = self.data[tajectories_ids]
        elif isinstance(tajectories_ids, str):
            # Convert string tuple '(a,b)' to tuple of ints
            tajectories_ids = tuple(  # type: ignore[assignment]
                int(x) for x in tajectories_ids.strip("()").split(",")
            )
            self.data = self.data[tajectories_ids[0] : tajectories_ids[1]]  # type: ignore[misc]

        self.num_trajectories = self.data.shape[0]
        self.num_channels = self.data.shape[1]
        self.height = self.data.shape[2]
        self.width = self.data.shape[3]
        self.num_steps = self.data.shape[-1]

        if self.train_or_test == "train":
            self.data = self._prepare_data_windows()

    def _prepare_data_windows(self) -> torch.Tensor:
        """
        Prepare the data.

        Returns:
            torch.Tensor: Data windows.
                [num_trajectories * (num_steps - len_field_history - total_future),
                 num_channels, height, width, len_field_history + total_future]
        """
        window_size = self.len_field_history + self.total_future
        steps_per_trajectory = self.num_steps - window_size
        if steps_per_trajectory < 1:
            raise ValueError(
                f"Trajectories have {self.num_steps} steps, which is too short for "
                f"len_field_history={self.len_field_history}, "
                f"horizon_steps={self.horizon_steps}, and "
                f"unroll_steps={self.unroll_steps} "
                f"(total_future={self.total_future})."
            )

        logger.info(
            f"Preparing data windows for {self.num_trajectories} "
            f"trajectories with {self.num_steps} steps, "
            f"{self.len_field_history} history, "
            f"{self.horizon_steps} horizon_steps, and "
            f"{self.unroll_steps} unroll_steps."
        )

        data = torch.zeros(
            self.num_trajectories * steps_per_trajectory,
            self.num_channels,
            self.height,
            self.width,
            window_size,
        )
        for trajectory in range(self.num_trajectories):
            for step in range(steps_per_trajectory):
                window = self.data[
                    trajectory, :, :, :, step : step + window_size
                ]
                data[trajectory * steps_per_trajectory + step] = window

        return data

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.train_or_test == "train":
            return int(
                self.num_trajectories
                * (self.num_steps - self.len_field_history - self.total_future)
            )
        else:
            return int(self.num_trajectories)

    def _prepare_train_sample(self, sample: torch.Tensor) -> dict:
        """
        Prepare the train sample.

        Returns:
            dict: Sample.
                'field_history': Field history. [C, H, W, len_field_history]
                'base': Base. [C, H, W]
                'target': Target. [C, H, W] when total_future == 1, or
                    [C, H, W, total_future] for Unified Horizon / Unrolled Training.
        """
        total_future = self.total_future
        if total_future == 1:
            field_history = sample[:, :, :, :-1]
            base = sample[:, :, :, -2]
            target = sample[:, :, :, -1]

            sample = {
                "base": base,
                "target": target,
                "field_history": field_history,
            }
            if self.preprocesser is not None:
                sample = self.preprocesser.transform(**sample)

            return {
                "field_history": sample["field_history"],
                "base": sample["base"],
                "target": sample["target"],
            }

        field_history = sample[:, :, :, :-total_future]
        base = field_history[:, :, :, -1]
        target = sample[:, :, :, -total_future:]
        if self.preprocesser is not None:
            transformed = self.preprocesser.transform(
                base=base,
                field_history=field_history,
            )
            target_transformed = self.preprocesser.transform(
                target=target,
                is_trajectory=True,
            )
            return {
                "field_history": transformed["field_history"],
                "base": transformed["base"],
                "target": target_transformed["target"],
            }

        return {
            "field_history": field_history,
            "base": base,
            "target": target,
        }

    def __getitem__(self, idx: int) -> dict:
        """Get the item at the given index."""

        sample = self.data[idx]

        if self.train_or_test == "train":
            return self._prepare_train_sample(sample)
        else:
            return {
                "x": sample,
            }


class KNMIDataset(torch.utils.data.Dataset):
    """Dataset for the KNMIData."""

    def __init__(
        self,
        paths: list[str],
        files: list[str],
        len_field_history: int,
        starting_time: int | None = None,
        ending_time: int | None = None,
        preprocesser: Preprocesser | None = None,
        train_or_test: str = "train",
        save_in_memory: bool = True,
        cache_dir: str | None = None,
        use_exisiting_cache: bool = False,
    ) -> None:
        """
        Initialize the dataset.
        """

        self.paths = paths
        self.files = files
        self.starting_time = starting_time
        self.ending_time = ending_time
        self.len_field_history = len_field_history
        self.preprocesser = preprocesser
        self.train_or_test = train_or_test
        self.save_in_memory = save_in_memory
        self.cache_dir = cache_dir
        self.use_exisiting_cache = use_exisiting_cache

        self.num_trajectories = len(self.files)

        if self.train_or_test == "train":
            self.data, self.field_cond, self.pars_cond = self._prepare_data_windows()
        else:
            self.data = []
            self.field_cond = []
            self.pars_cond = []

            for trajectory in range(self.num_trajectories):
                tas, ym, time, self.lat, self.lon = self._load_file(
                    self.paths[trajectory], self.files[trajectory]
                )

                self.data.append(tas)
                self.field_cond.append(ym)
                self.pars_cond.append(time)

            self.data = torch.concat(self.data, dim=0)
            self.field_cond = torch.concat(self.field_cond, dim=0)
            self.pars_cond = torch.concat(self.pars_cond, dim=0)

            del tas, ym, time

    def _load_file(
        self, path: str, file: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load the file."""

        time = []
        tas = []
        ym = []
        data = np.load(os.path.join(path, file))
        if self.starting_time is not None:
            data["time"] = data["time"][self.starting_time : self.ending_time]
            data["tas"] = data["tas"][self.starting_time : self.ending_time]
            data["ym"] = data["ym"][self.starting_time : self.ending_time]
        time.append(data["time"] % 365)  # days
        tas.append(data["tas"])  # temperature at surface
        ym.append(data["ym"])  # yearly mean temperature per grid cell

        lat = torch.from_numpy(data["lat"])
        lon = torch.from_numpy(data["lon"])

        # Stack the data
        time = np.stack(time, axis=0)
        tas = np.stack(tas, axis=0)
        ym = np.stack(ym, axis=0)

        # Convert to torch.Tensor
        time = torch.from_numpy(time)
        tas = torch.from_numpy(tas)
        ym = torch.from_numpy(ym)

        # Permute the data to have time as the last dimension
        tas = tas.permute(0, 2, 3, 1)  # type: ignore[attr-defined]
        ym = ym.permute(0, 2, 3, 1)  # type: ignore[attr-defined]

        # Unsqueeze the data to have channels as the second dimension
        tas = tas.unsqueeze(1)  # type: ignore[attr-defined]
        ym = ym.unsqueeze(1)  # type: ignore[attr-defined]

        time = time.float()  # type: ignore[attr-defined]
        lat = lat.float()
        lon = lon.float()

        return tas, ym, time, lat, lon

    def _prepare_data_windows(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare the data.

        Returns:
            torch.Tensor: Data windows. [num_trajectories * (num_steps - len_field_history - 1), num_channels, height, width, len_field_history + 1]
        """

        logger.info(
            f"Preparing data windows for {self.num_trajectories} "
            f"and {self.len_field_history} history."
        )

        if self.save_in_memory:
            data = []
            field_cond = []
            pars_cond = []

        if self.use_exisiting_cache and (not self.save_in_memory):
            logger.info(f"Using existing cache directory {self.cache_dir}...")

            tas, ym, time, self.lat, self.lon = self._load_file(
                self.paths[0], self.files[0]
            )

            self.num_channels = tas.shape[1]
            self.height = tas.shape[2]
            self.width = tas.shape[3]
            self.num_steps = tas.shape[-1]

            del tas, ym, time
        else:
            if not self.save_in_memory:

                logger.info(
                    f"Saving data windows to cache directory {self.cache_dir}..."
                )
                # Create cache folder for storing data windows
                os.makedirs(self.cache_dir, exist_ok=True)  # type: ignore[arg-type]
                counter = 0

            for trajectory in range(self.num_trajectories):

                tas, ym, time, self.lat, self.lon = self._load_file(
                    self.paths[0], self.files[trajectory]
                )

                self.num_channels = tas.shape[1]
                self.height = tas.shape[2]
                self.width = tas.shape[3]
                self.num_steps = tas.shape[-1]

                tas = tas.squeeze(0)
                ym = ym.squeeze(0)
                time = time.squeeze(0)

                for step in range(self.num_steps - self.len_field_history - 1):
                    data_window = tas[:, :, :, step : step + self.len_field_history + 1]
                    field_cond_window = ym[:, :, :, step + self.len_field_history + 1]
                    pars_cond_window = time[step + self.len_field_history + 1]

                    if self.save_in_memory:
                        data.append(data_window)
                        field_cond.append(field_cond_window)
                        pars_cond.append(pars_cond_window)
                    else:
                        np.savez(
                            os.path.join(self.cache_dir, f"sample_{counter}.npz"),  # type: ignore[arg-type]
                            data=data_window.numpy(),
                            field_cond=field_cond_window.numpy(),
                            pars_cond=pars_cond_window.numpy(),
                        )
                        counter += 1
                logger.info(f"Saved trajectory {trajectory} to cache directory.")

        if self.save_in_memory:
            data = torch.stack(data)
            field_cond = torch.stack(field_cond)
            pars_cond = torch.stack(pars_cond)
            return data, field_cond, pars_cond
        else:
            return None, None, None

    def _prepare_train_sample(
        self, sample: torch.Tensor, field_cond: torch.Tensor, pars_cond: torch.Tensor
    ) -> dict:
        """
        Prepare the train sample.

        Returns:
            dict: Sample.
                'base': Base. [B, C, H, W]
                'field_cond': Field conditional. [B, C, H, W]
                'pars_cond': Pars conditional. [B, D]
        """
        target = sample[:, :, :, -1]
        base = sample[:, :, :, -2]
        field_history = sample[:, :, :, :-1]

        if self.preprocesser is not None:
            sample = self.preprocesser.transform(
                base=base,
                target=target,
                field_cond=field_cond,
                field_history=field_history,
            )

        return {
            "base": sample["base"],
            "field_history": sample["field_history"],
            "field_cond": sample["field_cond"],
            "pars_cond": pars_cond,
            "target": sample["target"],
        }

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.train_or_test == "train":
            return int(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1)
            )
        else:
            return int(self.num_trajectories)

    def __getitem__(self, idx: int) -> dict:
        """Get the item at the given index."""

        if self.save_in_memory:
            sample = self.data[idx]
            field_cond = self.field_cond[idx]
            pars_cond = self.pars_cond[idx]
        else:
            data = np.load(os.path.join(self.cache_dir, f"sample_{idx}.npz"))  # type: ignore[arg-type]
            sample = data["data"]
            field_cond = data["field_cond"]
            pars_cond = data["pars_cond"]

            sample = torch.from_numpy(sample)
            field_cond = torch.from_numpy(field_cond)
            pars_cond = torch.from_numpy(pars_cond)
            pars_cond = pars_cond.unsqueeze(0)
            pars_cond = pars_cond.float()

        if self.train_or_test == "train":
            return self._prepare_train_sample(sample, field_cond, pars_cond)
        else:
            return {
                "x": sample,
                "field_cond": field_cond,
                "pars_cond": pars_cond,
            }


class WeatherDataset(torch.utils.data.Dataset):
    """Dataset for the KNMIData."""

    def __init__(
        self,
        paths: list[str],
        files: list[str],
        len_field_history: int,
        starting_time: int | None = None,
        ending_time: int | None = None,
        preprocesser: Preprocesser | None = None,
        train_or_test: str = "train",
        save_in_memory: bool = True,
        cache_dir: str | None = None,
        use_exisiting_cache: bool = False,
    ) -> None:
        """
        Initialize the dataset.
        """

        self.paths = paths
        self.files = files
        self.starting_time = starting_time
        self.ending_time = ending_time

        data = self._load_file(self.paths[0], self.files)

        self.num_trajectories = data.shape[0]
        self.num_channels = data.shape[1]
        self.height = data.shape[2]
        self.width = data.shape[3]
        self.num_steps = data.shape[-1]
        self.len_field_history = len_field_history
        self.preprocesser = preprocesser
        self.train_or_test = train_or_test
        self.save_in_memory = save_in_memory
        self.cache_dir = cache_dir
        self.use_exisiting_cache = use_exisiting_cache

        if self.train_or_test == "train":
            self.data = self._prepare_data_windows(data)
        else:
            self.data = data

        del data

    def _load_file(self, path: str, files: list[str]) -> torch.Tensor:
        """Load the files."""

        data = []
        for file in files:
            sample = np.load(os.path.join(path, file))["vil"]
            sample = torch.from_numpy(sample)
            sample = sample.unsqueeze(1)
            sample = sample.float()
            data.append(sample)

        return torch.concat(data, dim=0)

    def _prepare_data_windows(
        self,
        data: torch.Tensor,
    ) -> torch.Tensor | None:
        """
        Prepare the data.

        Returns:
            torch.Tensor: Data windows. [num_trajectories * (num_steps - len_field_history - 1), num_channels, height, width, len_field_history + 1]
        """

        logger.info(
            f"Preparing data windows for {self.num_trajectories} "
            f"trajectories with {self.num_steps} steps and "
            f"{self.len_field_history} history."
        )

        if self.save_in_memory:
            data_windows = torch.zeros(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1),
                self.num_channels,
                self.height,
                self.width,
                self.len_field_history + 1,
            )

        if self.use_exisiting_cache and (not self.save_in_memory):
            logger.info(f"Using existing cache directory {self.cache_dir}...")
        else:
            if not self.save_in_memory:
                logger.info(
                    f"Saving data windows to cache directory {self.cache_dir}..."
                )
                # Create cache folder for storing data windows
                os.makedirs(self.cache_dir, exist_ok=True)  # type: ignore[arg-type]

            counter = 0
            for trajectory in range(self.num_trajectories):
                for step in range(self.num_steps - self.len_field_history - 1):
                    window = data[
                        trajectory, :, :, :, step : step + self.len_field_history + 1
                    ]

                    if self.save_in_memory:
                        data_windows[counter] = window
                    else:
                        np.savez(
                            os.path.join(self.cache_dir, f"sample_{counter}.npz"),  # type: ignore[arg-type]
                            data=window.numpy(),
                        )

                    counter += 1

        if self.save_in_memory:
            return data_windows
        else:
            return None

    def _prepare_train_sample(
        self,
        sample: torch.Tensor,
    ) -> dict:
        """
        Prepare the train sample.

        Returns:
            dict: Sample.
                'base': Base. [B, C, H, W]
        """
        target = sample[:, :, :, -1]
        base = sample[:, :, :, -2]
        field_history = sample[:, :, :, :-1]

        if self.preprocesser is not None:
            sample = self.preprocesser.transform(
                base=base,
                target=target,
                field_history=field_history,
            )

        return {
            "base": sample["base"],
            "field_history": sample["field_history"],
            "target": sample["target"],
        }

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.train_or_test == "train":
            return int(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1)
            )
        else:
            return int(self.num_trajectories)

    def __getitem__(self, idx: int) -> dict:
        """Get the item at the given index."""

        if self.save_in_memory:
            sample = self.data[idx]  # type: ignore[index]
        else:
            sample = np.load(os.path.join(self.cache_dir, f"sample_{idx}.npz"))["data"]  # type: ignore[arg-type]

            sample = torch.from_numpy(sample)
        if self.train_or_test == "train":
            return self._prepare_train_sample(sample)
        else:
            return {
                "x": sample,
            }


class UDalesDataset(torch.utils.data.Dataset):
    """Dataset for the stochastic Navier-Stokes data."""

    def __init__(
        self,
        paths: str,
        files: str,
        len_field_history: int,
        preprocesser: Preprocesser | None = None,
        train_or_test: str = "train",
        starting_time: int = 0,
        ending_time: int = 200,
        skip_steps: int = 1,
        save_in_memory: bool = True,
        cache_dir: str | None = None,
        use_exisiting_cache: bool = False,
    ) -> None:
        """
        Initialize the dataset.

        Args:
            paths: List of paths to the data.
            files: String of files to load. (e.g. "(1,10)" to load files 1 to 10)
            len_field_history: Length of the history.
            preprocesser: Preprocesser to use.
            train_or_test: Train or test.
            starting_time: Starting time.
            ending_time: Ending time.
            skip_steps: Skip steps.
            save_in_memory: Save in memory.
            cache_dir: Cache directory.
            use_exisiting_cache: Use existing cache.
        """
        self.paths = paths

        # Convert string tuple '(a,b)' to tuple of ints
        ids = tuple(int(x) for x in files.strip("()").split(","))
        self.files = [f"sim_{i}.nc" for i in range(ids[0], ids[1] + 1)]
        self.files = [f"{paths[0]}/{file}" for file in self.files]
        self.starting_time = starting_time
        self.ending_time = ending_time
        self.skip_steps = skip_steps
        self.num_steps = (ending_time - starting_time) // skip_steps + 1
        self.len_field_history = len_field_history
        self.preprocesser = preprocesser
        self.train_or_test = train_or_test
        self.save_in_memory = save_in_memory
        self.cache_dir = cache_dir
        self.use_exisiting_cache = use_exisiting_cache

        self.num_trajectories = len(self.files)

        self.mask = np.load(f"{paths[0]}/mask.npz")["mask"]
        self.mask = torch.from_numpy(self.mask).unsqueeze(0)
        self.mask = self.mask.to(dtype=torch.float32)

        self.height = 128
        self.width = 128
        self.num_channels = 5

        if self.train_or_test == "train":
            if (not self.use_exisiting_cache) and (not self.save_in_memory):
                self._prepare_data_windows()
        else:
            self.data = torch.stack(
                [self._load_file(file) for file in self.files], dim=0
            )

    def _load_file(self, file: str) -> torch.Tensor:
        """Load the file."""
        data = xr.open_dataset(file)

        u = torch.from_numpy(data.u.values)
        v = torch.from_numpy(data.v.values)
        w = torch.from_numpy(data.w.values)
        thl = torch.from_numpy(data.thl.values)
        # qt = torch.from_numpy(data.qt.values)

        torch_data = torch.stack(
            [u, v, w, thl], dim=0
        )  # [num_channels, num_steps, height, width]

        torch_data = torch_data.permute(
            0, 2, 3, 1
        )  # [num_channels, height, width, num_steps]
        return torch_data[..., self.starting_time : self.ending_time : self.skip_steps]

    def _prepare_data_windows(self) -> None:
        """Prepare the data windows."""

        logger.info(
            f"Preparing data windows for {self.num_trajectories} "
            f"trajectories with {self.num_steps} steps and "
            f"{self.len_field_history} history."
        )

        if self.save_in_memory:
            logger.info(f"Saving data windows to memory...")
            self.data = torch.zeros(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1),
                self.num_channels,
                self.height,
                self.width,
                self.len_field_history + 1,
            )
        else:
            logger.info(f"Saving data windows to cache directory {self.cache_dir}...")
            # Create cache folder for storing data windows
            os.makedirs(self.cache_dir, exist_ok=True)  # type: ignore[arg-type]

        counter = 0
        for file in self.files:
            sample = self._load_file(file)

            for step in range(self.num_steps - self.len_field_history - 1):
                window = sample[:, :, :, step : step + self.len_field_history + 1]
                if self.save_in_memory:
                    self.data[counter] = window
                else:
                    np.savez(
                        os.path.join(self.cache_dir, f"sample_{counter}.npz"),  # type: ignore[arg-type]
                        data=window.numpy(),
                    )
                counter += 1

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.train_or_test == "train":
            return int(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1)
            )
        else:
            return int(self.num_trajectories)

    def _prepare_train_sample(self, sample: torch.Tensor) -> dict:
        """
        Prepare the train sample.

        Returns:
            dict: Sample.
                'field_history': Field history. [B, C, H, W, L]
                'base': Base. [B, C, H, W]
                'target': Target. [B, C, H, W]
        """

        field_history = sample[:, :, :, :-1]
        base = sample[:, :, :, -2]
        target = sample[:, :, :, -1]

        if self.preprocesser is not None:
            sample = self.preprocesser.transform(
                base=base,
                target=target,
                field_history=field_history,
            )

        return {
            "field_history": sample["field_history"],
            "base": sample["base"],
            "target": sample["target"],
            "field_cond": self.mask,
        }

    def __getitem__(self, idx: int) -> dict:
        """Get the item at the given index."""

        if self.save_in_memory:
            sample = self.data[idx]
        else:
            sample = np.load(os.path.join(self.cache_dir, f"sample_{idx}.npz"))["data"]  # type: ignore[arg-type]

            sample = torch.from_numpy(sample)

        if self.train_or_test == "train":
            return self._prepare_train_sample(sample)
        else:
            return {
                "x": sample,
                "field_cond": self.mask.unsqueeze(-1).repeat(1, 1, 1, sample.shape[-1]),
            }


class XieAndCastroDataset(torch.utils.data.Dataset):
    """Dataset for the stochastic Navier-Stokes data."""

    def __init__(
        self,
        paths: str,
        files: str,
        len_field_history: int,
        preprocesser: Preprocesser | None = None,
        train_or_test: str = "train",
        starting_time: int = 0,
        ending_time: int = 200,
        skip_steps: int = 1,
        save_in_memory: bool = True,
        cache_dir: str | None = None,
        use_exisiting_cache: bool = False,
    ) -> None:
        """
        Initialize the dataset.

        Args:
            paths: List of paths to the data.
            files: String of files to load. (e.g. "(1,10)" to load files 1 to 10)
            len_field_history: Length of the history.
            preprocesser: Preprocesser to use.
            train_or_test: Train or test.
            starting_time: Starting time.
            ending_time: Ending time.
            skip_steps: Skip steps.
            save_in_memory: Save in memory.
            cache_dir: Cache directory.
            use_exisiting_cache: Use existing cache.
        """
        self.paths = paths

        # Convert string tuple '(a,b)' to tuple of ints
        ids = tuple(int(x) for x in files.strip("()").split(","))
        self.files = [f"sim_{i}.nc" for i in range(ids[0], ids[1] + 1)]
        self.files = [f"{paths[0]}/{file}" for file in self.files]
        self.starting_time = starting_time
        self.ending_time = ending_time
        self.skip_steps = skip_steps
        self.num_steps = (ending_time - starting_time) // skip_steps + 1
        self.len_field_history = len_field_history
        self.preprocesser = preprocesser
        self.train_or_test = train_or_test
        self.save_in_memory = save_in_memory
        self.cache_dir = cache_dir
        self.use_exisiting_cache = use_exisiting_cache

        self.num_trajectories = len(self.files)

        self.mask = np.load(f"{paths[0]}/mask.npz")["mask"]
        self.mask = torch.from_numpy(self.mask).unsqueeze(0)
        self.mask = self.mask.to(dtype=torch.float32)

        self.height = 128
        self.width = 128
        self.num_channels = 5

        if self.train_or_test == "train":
            if (not self.use_exisiting_cache) and (not self.save_in_memory):
                self._prepare_data_windows()
        else:
            self.data = torch.stack(
                [self._load_file(file) for file in self.files], dim=0
            )

    def _load_file(self, file: str) -> torch.Tensor:
        """Load the file."""
        data = xr.open_dataset(file, engine="netcdf4")

        u = torch.from_numpy(data.u.values)
        v = torch.from_numpy(data.v.values)
        w = torch.from_numpy(data.w.values)
        pres = torch.from_numpy(data.pres.values)
        # qt = torch.from_numpy(data.qt.values)

        torch_data = torch.stack(
            [u, v, w, pres], dim=0
        )  # [num_channels, num_steps, height, width]

        torch_data = torch_data.permute(
            0, 2, 3, 1
        )  # [num_channels, height, width, num_steps]
        return torch_data[..., self.starting_time : self.ending_time : self.skip_steps]

    def _prepare_data_windows(self) -> None:
        """Prepare the data windows."""

        logger.info(
            f"Preparing data windows for {self.num_trajectories} "
            f"trajectories with {self.num_steps} steps and "
            f"{self.len_field_history} history."
        )

        if self.save_in_memory:
            logger.info(f"Saving data windows to memory...")
            self.data = torch.zeros(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1),
                self.num_channels,
                self.height,
                self.width,
                self.len_field_history + 1,
            )
        else:
            logger.info(f"Saving data windows to cache directory {self.cache_dir}...")
            # Create cache folder for storing data windows
            os.makedirs(self.cache_dir, exist_ok=True)  # type: ignore[arg-type]

        counter = 0
        for file in self.files:
            sample = self._load_file(file)

            for step in range(self.num_steps - self.len_field_history - 1):
                window = sample[:, :, :, step : step + self.len_field_history + 1]
                if self.save_in_memory:
                    self.data[counter] = window
                else:
                    np.savez(
                        os.path.join(self.cache_dir, f"sample_{counter}.npz"),  # type: ignore[arg-type]
                        data=window.numpy(),
                    )
                counter += 1

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.train_or_test == "train":
            return int(
                self.num_trajectories * (self.num_steps - self.len_field_history - 1)
            )
        else:
            return int(self.num_trajectories)

    def _prepare_train_sample(self, sample: torch.Tensor) -> dict:
        """
        Prepare the train sample.

        Returns:
            dict: Sample.
                'field_history': Field history. [B, C, H, W, L]
                'base': Base. [B, C, H, W]
                'target': Target. [B, C, H, W]
        """

        field_history = sample[:, :, :, :-1]
        base = sample[:, :, :, -2]
        target = sample[:, :, :, -1]

        if self.preprocesser is not None:
            sample = self.preprocesser.transform(
                base=base,
                target=target,
                field_history=field_history,
            )

        return {
            "field_history": sample["field_history"],
            "base": sample["base"],
            "target": sample["target"],
            "field_cond": self.mask,
        }

    def __getitem__(self, idx: int) -> dict:
        """Get the item at the given index."""

        if self.save_in_memory:
            sample = self.data[idx]
        else:
            sample = np.load(os.path.join(self.cache_dir, f"sample_{idx}.npz"))["data"]  # type: ignore[arg-type]

            sample = torch.from_numpy(sample)

        if self.train_or_test == "train":
            return self._prepare_train_sample(sample)
        else:
            return {
                "x": sample,
                "field_cond": self.mask.unsqueeze(-1).repeat(1, 1, 1, sample.shape[-1]),
            }


KTH_ACTIONS = (
    "walking",
    "jogging",
    "running",
    "boxing",
    "handwaving",
    "handclapping",
)


def _parse_ids(ids: Any) -> list[int] | None:
    """Parse ids given as a list, a single int or an inclusive '(a,b)' range string."""
    if ids is None:
        return None
    if isinstance(ids, str):
        bounds = [int(x) for x in ids.strip("()[] ").split(",")]
        if len(bounds) != 2:
            raise ValueError(f"Expected an '(a,b)' range, got {ids!r}")
        return list(range(bounds[0], bounds[1] + 1))
    if isinstance(ids, int):
        return [ids]
    return [int(x) for x in ids]


class KTHDataset(torch.utils.data.Dataset):
    """Dataset for the KTH human action video data (64x64 grayscale or its latents)."""

    def __init__(
        self,
        paths: str,
        files: str,
        len_field_history: int,
        persons: list[int] | str | None = None,
        actions: list[str] | None = None,
        preprocesser: Preprocesser | None = None,
        train_or_test: str = "train",
        test_clip_length: int = 40,
        num_test_clips: int | None = 256,
        frame_skip: int = 1,
        seed: int = 0,
    ) -> None:
        """
        Initialize the dataset.

        Pixel frames (uint8 [N, H, W]) are kept as uint8 and converted to float in
        [0, 1] per item. Latent frames (float [N, C, H, W], from
        scripts/encode_kth.py) are returned as they are. Train
        samples are windows of len_field_history + 1 frames within one video; test
        samples are num_test_clips clips of test_clip_length frames, drawn with a
        seeded RNG (video uniform, start frame uniform within the video). Videos
        shorter than the window or clip are skipped.

        Args:
            paths: List of paths to the data.
            files: List of files to load (the kth_64.npz written by scripts/download_kth.py
                or the kth_64_latents.npz written by scripts/encode_kth.py).
            len_field_history: Length of the history.
            persons: List of person ids to load. (a,b) to load persons a to b, inclusive. None loads all.
            actions: List of actions to load. None loads all six.
            preprocesser: Preprocesser to use (train samples only, like the other datasets).
            train_or_test: Train or test.
            test_clip_length: Number of frames per test clip (history + forecast).
            num_test_clips: Number of test clips. None takes the first clip of every video.
            frame_skip: Temporal stride between consecutive frames of a sample.
            seed: Seed for drawing the test clips.
        """
        if train_or_test not in ("train", "test"):
            raise ValueError(
                f"train_or_test must be 'train' or 'test', got {train_or_test!r}"
            )
        if frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")

        file = f"{paths[0]}/{files[0]}"
        logger.info(f"Loading data from {file}")
        with np.load(file) as data:
            offsets = data["offsets"].astype(np.int64)
            video_persons = data["person"].astype(np.int64)
            video_actions = data["action"].astype(str)
            video_scenarios = data["scenario"].astype(np.int64)
            video_names = data["names"].astype(str)
            selected = np.ones(len(video_persons), dtype=bool)
            person_ids = _parse_ids(persons)
            if person_ids is not None:
                selected &= np.isin(video_persons, person_ids)
            if actions is not None:
                actions = [str(action) for action in actions]
                unknown = set(actions) - set(KTH_ACTIONS)
                if unknown:
                    raise ValueError(f"Unknown KTH actions: {sorted(unknown)}")
                selected &= np.isin(video_actions, actions)
            videos = np.flatnonzero(selected)
            frames = data["frames"]
            # Keep only the selected videos, concatenated, in the stored dtype.
            self.frames = torch.from_numpy(
                np.concatenate([frames[offsets[v] : offsets[v + 1]] for v in videos])
                if len(videos)
                else np.zeros((0, *frames.shape[1:]), dtype=frames.dtype)
            )
            del frames

        lengths = offsets[videos + 1] - offsets[videos]
        self.offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self.lengths = lengths
        self.person = video_persons[videos]
        self.action = video_actions[videos]
        self.scenario = video_scenarios[videos]
        self.names = video_names[videos]

        self.path = paths[0]  # data directory, which also holds vqvae.ckpt
        self.len_field_history = len_field_history
        self.preprocesser = preprocesser
        self.train_or_test = train_or_test
        self.test_clip_length = test_clip_length
        self.frame_skip = frame_skip
        self.seed = seed
        self.num_videos = len(videos)
        self.is_latent = self.frames.ndim == 4  # [N, C, H, W] instead of [N, H, W]
        self.num_channels = self.frames.shape[1] if self.is_latent else 1
        self.height = self.frames.shape[-2]
        self.width = self.frames.shape[-1]

        num_frames = (
            len_field_history + 1 if train_or_test == "train" else test_clip_length
        )
        self.num_frames = num_frames
        span = frame_skip * (num_frames - 1) + 1
        eligible = np.flatnonzero(lengths >= span)
        if len(eligible) < self.num_videos:
            logger.info(
                f"Skipping {self.num_videos - len(eligible)} videos shorter than {span} frames"
            )

        if train_or_test == "train":
            # Index of (video, start) pairs; windows never cross video boundaries.
            counts = lengths[eligible] - span + 1
            self.video_index = np.repeat(eligible, counts)
            self.start_index = np.concatenate(
                [np.arange(c) for c in counts] if len(counts) else [[]]
            ).astype(np.int64)
        elif num_test_clips is None:
            self.video_index = eligible
            self.start_index = np.zeros(len(eligible), dtype=np.int64)
        else:
            if not len(eligible):
                raise ValueError(
                    f"No videos with at least {span} frames to draw test clips from"
                )
            rng = np.random.default_rng(seed)
            self.video_index = eligible[rng.integers(0, len(eligible), num_test_clips)]
            self.start_index = rng.integers(0, lengths[self.video_index] - span + 1)

        logger.info(
            f"KTH {train_or_test}: {self.num_videos} videos, {len(self)} samples "
            f"of {num_frames} frames (frame_skip={frame_skip})."
        )

    def __len__(self) -> int:
        """Get the length of the dataset."""
        return int(len(self.video_index))

    def _get_frames(self, idx: int) -> torch.Tensor:
        """
        Get the frames of the sample at the given index.

        Returns:
            torch.Tensor: Pixel frames in [0, 1] or latent frames.
                [num_channels, height, width, num_frames]
        """
        start = self.offsets[self.video_index[idx]] + self.start_index[idx]
        stop = start + self.frame_skip * (self.num_frames - 1) + 1
        frames = self.frames[start : stop : self.frame_skip]
        if self.is_latent:
            return frames.permute(1, 2, 3, 0).to(torch.float32)
        return frames.permute(1, 2, 0).unsqueeze(0).to(torch.float32) / 255.0

    def _prepare_train_sample(self, sample: torch.Tensor) -> dict:
        """
        Prepare the train sample.

        Returns:
            dict: Sample.
                'field_history': Field history. [B, C, H, W, L]
                'base': Base. [B, C, H, W]
                'target': Target. [B, C, H, W]
        """

        field_history = sample[:, :, :, :-1]
        base = sample[:, :, :, -2]
        target = sample[:, :, :, -1]

        sample = {
            "base": base,
            "target": target,
            "field_history": field_history,
        }
        if self.preprocesser is not None:
            sample = self.preprocesser.transform(**sample)

        return {
            "field_history": sample["field_history"],
            "base": sample["base"],
            "target": sample["target"],
        }

    def __getitem__(self, idx: int) -> dict:
        """Get the item at the given index."""

        sample = self._get_frames(idx)

        if self.train_or_test == "train":
            return self._prepare_train_sample(sample)
        else:
            return {
                "x": sample,
            }
