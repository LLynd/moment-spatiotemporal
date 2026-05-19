import torch
import numpy as np
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Union, Dict, Tuple, Optional, List
import math


@dataclass
class Batch:
    index: torch.Tensor
    data: torch.Tensor  # (batch_size, num_channels, seq_len)
    initial: torch.Tensor  # (batch_size, num_channels)


def time_series_collate_fn(batch):
    indices = torch.tensor([item[0] for item in batch])
    data = torch.stack([item[1] for item in batch])
    initial_conditions = torch.stack([item[2] for item in batch])
    return Batch(indices, data, initial_conditions)


class CoregionalizationDataset(Dataset):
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
        Time series dataset for Linear Model of Coregionalization (LMC).
        
        In LMC, multiple outputs (channels) are modeled as linear combinations
        of latent functions (kernels) with coregionalization matrices.

        Args:
            split: "train" or "test"
            mode: "synthetic" or "file"
            synthetic_params: Parameters for synthetic data generation
            data_path: Path to data file(s)
            train_ratio: Train-test split ratio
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
            "num_kernels": 3,
            "num_channels": 5,
            "num_timepoints": 96,
            "t_span": (0, 10),
            "kernel_params": {
                "rbf": {"lengthscale": 1.0, "variance": 1.0},
                "matern32": {"lengthscale": 1.5, "variance": 0.8},
                "periodic": {"lengthscale": 1.0, "period": 2.0, "variance": 0.6},
            },
            "mixing_weights_dist": {
                "train": {"type": "uniform", "params": {"low": -1, "high": 1}},
                "test": {"type": "uniform", "params": {"low": -1, "high": 1}},
            },
            "noise_std": 0.1,
            "initial_conditions_dist": {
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
        num_kernels = params["num_kernels"]
        num_channels = params["num_channels"]
        num_timepoints = params["num_timepoints"]

        # Determine split sizes
        if self.split == "train":
            num_samples = int(num_total * train_ratio)
            mixing_seed = self.seed
            ic_seed = self.seed
        else:
            num_samples = num_total - int(num_total * train_ratio)
            mixing_seed = self.seed + 1
            ic_seed = self.seed + 2

        # Sample initial conditions
        ic_dist = params["initial_conditions_dist"][self.split]
        initial_conditions = self._sample_initial_conditions(
            num_trajectories=num_samples,
            num_channels=num_channels,
            dist_type=ic_dist["type"],
            dist_params=ic_dist["params"],
            seed=ic_seed,
        )

        # Generate mixing weights (coregionalization matrices)
        mixing_weights = self._sample_mixing_weights(
            num_trajectories=num_samples,
            num_channels=num_channels,
            num_kernels=num_kernels,
            dist_type=params["mixing_weights_dist"][self.split]["type"],
            dist_params=params["mixing_weights_dist"][self.split]["params"],
            seed=mixing_seed,
        )

        # Generate time grid
        time = np.linspace(*params["t_span"], num_timepoints)

        # Generate latent kernel functions
        kernel_functions = self._generate_kernel_functions(
            time=time,
            num_kernels=num_kernels,
            kernel_params=params["kernel_params"],
            seed=self.seed,
        )  # (num_kernels, num_timepoints)

        # Generate trajectories by mixing kernels
        trajectories = []
        for i in range(num_samples):
            # Mix kernels: (num_channels, num_kernels) @ (num_kernels, num_timepoints)
            trajectory = mixing_weights[i] @ kernel_functions
            # Add initial condition offset and noise
            trajectory = trajectory + initial_conditions[i][:, np.newaxis]
            trajectory += np.random.normal(0, params["noise_std"], trajectory.shape)
            trajectories.append(trajectory)

        # Convert to tensors
        self.data = torch.tensor(np.array(trajectories), dtype=torch.float32)
        self.initial_conditions = torch.tensor(initial_conditions, dtype=torch.float32)

    def _load_file_data(self, data_path: Union[str, Dict], train_ratio: float):
        """Load time series data from file(s)"""
        if isinstance(data_path, dict):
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

        self.data = torch.tensor(data_np, dtype=torch.float32)
        self.initial_conditions = torch.tensor(initial_np, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return index, self.data[index], self.initial_conditions[index]

    @staticmethod
    def _sample_initial_conditions(
        num_trajectories: int,
        num_channels: int,
        dist_type: str = "uniform",
        dist_params: Optional[Dict] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        dist_params = dist_params or {}

        if dist_type == "uniform":
            low = dist_params.get("low", -2)
            high = dist_params.get("high", 2)
            samples = rng.uniform(low, high, size=(num_trajectories, num_channels))

        elif dist_type == "gaussian":
            mean = dist_params.get("mean", 0)
            std = dist_params.get("std", 1)
            clip = dist_params.get("clip", None)
            samples = rng.normal(mean, std, size=(num_trajectories, num_channels))
            if clip is not None:
                samples = np.clip(samples, clip[0], clip[1])

        elif dist_type == "univariate":
            low = dist_params.get("low", -2)
            high = dist_params.get("high", 2)
            axis = dist_params.get("axis", 0)
            samples = np.zeros((num_trajectories, num_channels))
            samples[:, axis] = rng.uniform(low, high, size=num_trajectories)

        else:
            raise ValueError(f"Unknown dist_type: {dist_type}")

        return samples

    @staticmethod
    def _sample_mixing_weights(
        num_trajectories: int,
        num_channels: int,
        num_kernels: int,
        dist_type: str = "uniform",
        dist_params: Optional[Dict] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        dist_params = dist_params or {}

        if dist_type == "uniform":
            low = dist_params.get("low", -1)
            high = dist_params.get("high", 1)
            weights = rng.uniform(low, high, size=(num_trajectories, num_channels, num_kernels))

        elif dist_type == "gaussian":
            mean = dist_params.get("mean", 0)
            std = dist_params.get("std", 1)
            weights = rng.normal(mean, std, size=(num_trajectories, num_channels, num_kernels))

        elif dist_type == "sparse":
            # Sparse mixing with some weights set to zero
            low = dist_params.get("low", -1)
            high = dist_params.get("high", 1)
            sparsity = dist_params.get("sparsity", 0.3)
            weights = rng.uniform(low, high, size=(num_trajectories, num_channels, num_kernels))
            # Randomly set some weights to zero
            mask = rng.random(size=weights.shape) < sparsity
            weights[mask] = 0.0

        else:
            raise ValueError(f"Unknown dist_type: {dist_type}")

        return weights

    @staticmethod
    def _generate_kernel_functions(
        time: np.ndarray,
        num_kernels: int,
        kernel_params: Dict,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        num_timepoints = len(time)
        kernel_functions = np.zeros((num_kernels, num_timepoints))

        kernel_types = list(kernel_params.keys())
        
        for i in range(num_kernels):
            kernel_type = kernel_types[i % len(kernel_types)]
            params = kernel_params[kernel_type]

            if kernel_type == "rbf":
                # Radial Basis Function kernel - sample smooth function
                lengthscale = params.get("lengthscale", 1.0)
                variance = params.get("variance", 1.0)
                # Use simpler approach: sample from GP with small noise
                kernel_functions[i] = _sample_rbf_function(time, lengthscale, variance, rng)

            elif kernel_type == "matern32":
                # Matern 3/2 kernel
                lengthscale = params.get("lengthscale", 1.0)
                variance = params.get("variance", 1.0)
                kernel_functions[i] = _sample_matern32_function(time, lengthscale, variance, rng)

            elif kernel_type == "periodic":
                # Periodic kernel
                lengthscale = params.get("lengthscale", 1.0)
                period = params.get("period", 2.0)
                variance = params.get("variance", 1.0)
                kernel_functions[i] = _sample_periodic_function(time, lengthscale, period, variance, rng)

            elif kernel_type == "linear":
                # Linear trend
                slope = params.get("slope", 0.1)
                intercept = params.get("intercept", 0.0)
                noise_std = params.get("noise_std", 0.1)
                kernel_functions[i] = slope * time + intercept + rng.normal(0, noise_std, num_timepoints)

            elif kernel_type == "sine":
                # Sinusoidal pattern
                frequency = params.get("frequency", 1.0)
                amplitude = params.get("amplitude", 1.0)
                phase = params.get("phase", 0.0)
                noise_std = params.get("noise_std", 0.1)
                kernel_functions[i] = amplitude * np.sin(2 * np.pi * frequency * time + phase) + rng.normal(0, noise_std, num_timepoints)

            else:
                raise ValueError(f"Unknown kernel type: {kernel_type}")

        return kernel_functions


# Fixed kernel sampling functions that avoid matrix shape issues
def _sample_rbf_function(time, lengthscale=1.0, variance=1.0, rng=None):
    """Sample smooth function using RBF kernel without large matrix operations"""
    if rng is None:
        rng = np.random.default_rng()
    
    num_points = len(time)
    # Use Fourier-based method for efficient sampling
    freq = np.fft.fftfreq(num_points, d=time[1]-time[0])
    psd = variance * np.sqrt(2*np.pi) * lengthscale * np.exp(-2 * (np.pi * freq * lengthscale)**2)
    
    # Generate complex white noise
    white_noise = rng.normal(0, 1, num_points) + 1j * rng.normal(0, 1, num_points)
    
    # Color the noise
    colored_noise = np.fft.ifft(white_noise * np.sqrt(psd))
    return colored_noise.real


def _sample_matern32_function(time, lengthscale=1.0, variance=1.0, rng=None):
    """Sample from Matern 3/2 kernel using harmonic representation"""
    if rng is None:
        rng = np.random.default_rng()
    
    num_points = len(time)
    # Simplified approach: use filtered noise
    base_signal = rng.normal(0, 1, num_points)
    
    # Apply exponential smoothing to create Matern-like correlation
    alpha = 1.0 / lengthscale
    smoothed = np.zeros(num_points)
    smoothed[0] = base_signal[0]
    for i in range(1, num_points):
        dt = time[i] - time[i-1]
        smoothed[i] = smoothed[i-1] * np.exp(-alpha * dt) + base_signal[i] * np.sqrt(1 - np.exp(-2 * alpha * dt))
    
    return variance * smoothed / np.std(smoothed)


def _sample_periodic_function(time, lengthscale=1.0, period=2.0, variance=1.0, rng=None):
    """Sample periodic function"""
    if rng is None:
        rng = np.random.default_rng()
    
    num_points = len(time)
    # Generate base periodic signal with noise
    base_freq = 2 * np.pi / period
    n_harmonics = 3
    
    signal = np.zeros(num_points)
    for k in range(1, n_harmonics + 1):
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = np.exp(-0.5 * (k * base_freq * lengthscale)**2)
        signal += amplitude * np.sin(k * base_freq * time + phase)
    
    # Add some noise for realism
    noise_std = 0.1 * variance
    signal += rng.normal(0, noise_std, num_points)
    
    return variance * signal / (np.std(signal) + 1e-8)