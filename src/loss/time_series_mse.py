import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLoss, LossType


class TimeSeriesMSELoss(BaseLoss):
    def __init__(self, reduce_time=True, reduce_features=True):
        """
        MSE loss for time series reconstructions
        
        Args:
            reduce_time: Whether to average over the time dimension
            reduce_features: Whether to average over feature dimensions
        """
        super().__init__()
        self.reduce_time = reduce_time
        self.reduce_features = reduce_features
        
    def __str__(self) -> str:
        return LossType.TIME_SERES_MSE.value
    
    def forward(self, pred_series, target_series) -> torch.Tensor:
        """
        Compute MSE loss between predicted and target time series
        
        Args:
            pred_series: (batch_size, seq_len, features)
            target_series: (batch_size, seq_len, features)
            
        Returns:
            loss: Scalar tensor representing the mean squared error
        """
        # Compute element-wise squared error
        sq_err = (pred_series - target_series) ** 2
        
        # Apply reduction to get a scalar value
        if self.reduce_time:
            sq_err = sq_err.mean(dim=1)  # Reduce time dimension
            
        if self.reduce_features:
            # Check if we've already reduced the time dimension
            if self.reduce_time:
                # After time reduction, features are now at dim 1
                sq_err = sq_err.mean(dim=1)
            else:
                # Features are at dim 2
                sq_err = sq_err.mean(dim=2)
                
        # Return the mean over the batch dimension
        return sq_err.mean()