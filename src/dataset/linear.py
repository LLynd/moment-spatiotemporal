import torch
import numpy as np
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Union, Dict, Tuple, Optional, List
from scipy.integrate import solve_ivp


@dataclass
class Batch:
    index: torch.Tensor
    data: torch.Tensor  # (batch_size, 2, seq_len)
    initial: torch.Tensor  # (batch_size, 2)


def time_series_collate_fn(batch):
    indices = torch.tensor([item[0] for item in batch])
    data = torch.stack([item[1] for item in batch])
    initial_conditions = torch.stack([item[2] for item in batch])
    return Batch(indices, data, initial_conditions)


class LinearSystemDataset(Dataset):
    def __init__(
        self,
        split: str = "train",
        mode: str = "synthetic",
        synthetic_params: Optional[Dict] = None,
        data_path: Optional[Union[str, Dict[str, str]]] = None,
        train_ratio: float = 0.8,
        seed: int = 42,
    ):
        """
        Time series dataset for foundation model training.

        Args:
            split: "train" or "test"
            mode: "synthetic" or "file"
            synthetic_params: Parameters for synthetic data generation
            data_path: Path to data file(s)
            train_ratio: Train-test split ratio (for synthetic/single-file mode)
            seed: Random seed for reproducibility
        """
        super().__init__()
        assert split in ["train", "test"], "Split must be 'train' or 'test'"
        assert mode in ["synthetic", "file"], "Mode must be 'synthetic' or 'file'"

        self.split = split
        self.mode = mode
        self.seed = seed
        self.data = None
        self.initial_conditions = None

        default_synthetic_params = {
            "num_trajectories": 6000,
            "system_type": "stable_node",
            "num_timepoints": 96,
            "t_span": (0, 10),
            "distribution_config": {
                "train": {"type": "uniform", "params": {"low": -2, "high": 2}},
                "test": {"type": "uniform", "params": {"low": -2, "high": 2}},
            },
        }

        if mode == "synthetic":
            self.synthetic_params = {**default_synthetic_params, **(synthetic_params or {})}
            self._generate_synthetic_data(train_ratio)

        elif mode == "file":
            self._load_file_data(data_path, train_ratio)

    def _generate_synthetic_data(self, train_ratio: float):
        params = self.synthetic_params
        num_total = params["num_trajectories"]

        # Determine how many trajectories for this split
        if self.split == "train":
            num_samples = int(num_total * train_ratio)
            dist_cfg = params["distribution_config"]["train"]
            seed = self.seed
        else:
            num_samples = num_total - int(num_total * train_ratio)
            dist_cfg = params["distribution_config"]["test"]
            seed = self.seed + 1  # avoid overlap

        initials = self._sample_initial_conditions(
            num_trajectories=num_samples,
            dist_type=dist_cfg["type"],
            dist_params=dist_cfg.get("params", {}),
            seed=seed,
        )

        # Generate trajectories
        A = self._system_matrix(params["system_type"])
        time = np.linspace(*params["t_span"], params["num_timepoints"])

        trajectories = []
        for x0 in initials:
            sol = solve_ivp(lambda t, z: A @ z, params["t_span"], x0, t_eval=time)
            trajectories.append(sol.y.T)

        # Convert to tensors
        self.data = torch.tensor(np.array(trajectories), dtype=torch.float32).permute(0, 2, 1)
        self.initial_conditions = torch.tensor(initials, dtype=torch.float32)

    def _load_file_data(self, data_path: Union[str, Dict], train_ratio: float):
        """Load time series data from file(s) on CPU"""
        if isinstance(data_path, dict):
            # Separate train/test files
            path = data_path[self.split]
            data_np = np.load(path)
            initial_path = path.replace(".npy", "_initial.npy")
            try:
                initial_np = np.load(initial_path)
            except FileNotFoundError:
                initial_np = data_np[:, :, 0]
        else:
            full_data_np = np.load(data_path)
            try:
                full_initial_np = np.load(data_path.replace(".npy", "_initial.npy"))
            except FileNotFoundError:
                full_initial_np = full_data_np[:, :, 0]

            num_train = int(len(full_data_np) * train_ratio)
            rng = np.random.default_rng(self.seed)
            indices = np.arange(len(full_data_np))
            rng.shuffle(indices)

            if self.split == "train":
                data_np = full_data_np[indices[:num_train]]
                initial_np = full_initial_np[indices[:num_train]]
            else:
                data_np = full_data_np[indices[num_train:]]
                initial_np = full_initial_np[indices[num_train:]]

        self.data = torch.tensor(data_np, dtype=torch.float32).permute(0, 2, 1)
        self.initial_conditions = torch.tensor(initial_np, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return index, self.data[index], self.initial_conditions[index]

    @staticmethod
    def _sample_initial_conditions(
        num_trajectories: int,
        dist_type: str = "uniform",
        dist_params: Optional[Dict] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        dist_params = dist_params or {}

        if dist_type == "uniform":
            low = dist_params.get("low", -2)
            high = dist_params.get("high", 2)
            dim = dist_params.get("dim", 2)
            samples = rng.uniform(low, high, size=(num_trajectories, dim))

        elif dist_type == "gaussian":
            mean = np.array(dist_params.get("mean", [0, 0]))
            std = np.array(dist_params.get("std", [1, 1]))
            clip = dist_params.get("clip", None)
            samples = rng.normal(mean, std, size=(num_trajectories, len(mean)))
            if clip is not None:
                samples = np.clip(samples, clip[0], clip[1])

        elif dist_type == "univariate":
            low = dist_params.get("low", -2)
            high = dist_params.get("high", 2)
            axis = dist_params.get("axis", 0)
            samples = np.zeros((num_trajectories, 2))
            samples[:, axis] = rng.uniform(low, high, size=num_trajectories)

        else:
            raise ValueError(f"Unknown dist_type: {dist_type}")

        return samples

    @staticmethod
    def _system_matrix(system_type: str) -> np.ndarray:
        system_matrices = {
            "stable_node": np.diag([-1.2, -0.8]),
            "unstable_node": np.diag([1.5, 0.9]),
            "saddle": np.diag([-1.0, 0.8]),
            "stable_spiral": np.array([[-0.2, -2.0], [2.0, -0.2]]),
            "unstable_spiral": np.array([[0.2, -2.0], [2.0, 0.2]]),
            "center": np.array([[0, -1.5], [1.5, 0]]),
        }
        return system_matrices[system_type]
