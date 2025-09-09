import torch
import torch.nn as nn

from .base import BaseLoss, LossType


class TimeSeriesMAELoss(BaseLoss):
    def __init__(self, reduce_time=True, reduce_features=True):
        """
        MAE loss for time series reconstructions
        
        Args:
            reduce_time: Whether to average over the time dimension
            reduce_features: Whether to average over feature dimensions
        """
        super().__init__()
        self.reduce_time = reduce_time
        self.reduce_features = reduce_features
        
    def __str__(self) -> str:
        return LossType.TIME_SERIES_MAE.value  # Ensure this enum value exists in LossType
    
    def forward(self, pred_series, target_series) -> torch.Tensor:
        """
        Compute MAE loss between predicted and target time series
        
        Args:
            pred_series: (batch_size, seq_len, features)
            target_series: (batch_size, seq_len, features)
            
        Returns:
            loss: Scalar tensor representing the mean absolute error
        """
        # Compute element-wise absolute error
        abs_err = torch.abs(pred_series - target_series)
        
        # Apply reduction to get a scalar value
        if self.reduce_time:
            abs_err = abs_err.mean(dim=1)  # Reduce time dimension
            
        if self.reduce_features:
            # Check if we've already reduced the time dimension
            if self.reduce_time:
                # After time reduction, features are now at dim 1
                abs_err = abs_err.mean(dim=1)
            else:
                # Features are at dim 2
                abs_err = abs_err.mean(dim=2)
                
        # Return the mean over the batch dimension
        return abs_err.mean()