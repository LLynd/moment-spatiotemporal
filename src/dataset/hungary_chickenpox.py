import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, Subset
from dataclasses import dataclass, field
from typing import Union, Dict, Tuple, Optional

@dataclass
class Batch:
    index: torch.Tensor
    data: torch.Tensor  # (batch_size, num_counties, seq_len)
    initial: Optional[torch.Tensor] = None  # not available for this dataset

def time_series_collate_fn(batch):
    indices = torch.tensor([item[0] for item in batch])
    data = torch.stack([item[1] for item in batch])
    return Batch(indices, data)

class ChickenpoxDataset(Dataset):
    def __init__(
        self,
        split: str = "train",
        data_path: str = "data/hungary_chickenpox(1).csv",
        train_ratio: float = 0.8,
        seq_len: int = 96,
        seed: int = 42
    ):
        super().__init__()
        assert split in ["train", "test"], "Split must be 'train' or 'test'"
        
        self.split = split
        self.seq_len = seq_len
        self.seed = seed
        self.data = None
        
        # Load and preprocess data
        df = pd.read_csv(data_path)
        df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
        df.sort_values('Date', inplace=True)
        
        # Extract counties data (all columns except Date)
        counties_data = df.drop('Date', axis=1).values.astype(np.float32)
        
        # Normalize data per county
        self.mean = counties_data.mean(axis=0)
        self.std = counties_data.std(axis=0)
        counties_data = (counties_data - self.mean) / self.std
        
        # Create sliding windows
        windows = []
        for i in range(len(counties_data) - seq_len + 1):
            windows.append(counties_data[i:i+seq_len])
        
        full_data = np.array(windows)  # (num_windows, seq_len, num_counties)
        full_data = torch.tensor(full_data, dtype=torch.float32).permute(0, 2, 1)  # (num_windows, num_counties, seq_len)
        
        # Split into train/test
        num_samples = len(full_data)
        num_train = int(num_samples * train_ratio)
        
        indices = np.arange(num_samples)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
        
        if split == "train":
            selected_indices = indices[:num_train]
        else:
            selected_indices = indices[num_train:]
        
        self.data = Subset(full_data, selected_indices)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if isinstance(self.data, Subset):
            return index, self.data[index]
        else:
            return index, self.data[index]