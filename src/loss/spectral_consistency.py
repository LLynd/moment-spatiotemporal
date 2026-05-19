import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLoss, LossType

class SpectralConsistencyLoss(nn.Module):
    """
    Loss function that combines MSE with spectral consistency regularization
    to preserve frequency characteristics of the time series.
    """
    def __init__(self, mse_weight=1.0, spectral_weight=0.1, reduce_time=True, reduce_features=True):
        super().__init__()
        self.mse_weight = mse_weight
        self.spectral_weight = spectral_weight
        self.reduce_time = reduce_time
        self.reduce_features = reduce_features
        
    def forward(self, pred_series, target_series):
        """
        Compute combined MSE and spectral consistency loss.
        
        Args:
            pred_series: (batch_size, seq_len, features)
            target_series: (batch_size, seq_len, features)
            
        Returns:
            loss: Combined loss value
        """
        # MSE loss
        mse_loss = F.mse_loss(pred_series, target_series, reduction='none')
        
        # Apply reductions
        if self.reduce_time:
            mse_loss = mse_loss.mean(dim=1)
            
        if self.reduce_features:
            mse_loss = mse_loss.mean(dim=-1)
            
        mse_loss = mse_loss.mean()
        
        # Spectral consistency loss
        spectral_loss = self.spectral_consistency_loss(pred_series, target_series)
        
        # Combined loss
        total_loss = self.mse_weight * mse_loss + self.spectral_weight * spectral_loss
        
        return total_loss
    
    def spectral_consistency_loss(self, pred, target):
        """
        Compute spectral consistency loss using FFT.
        """
        # Compute FFT
        pred_fft = torch.fft.fft(pred, dim=1)
        target_fft = torch.fft.fft(target, dim=1)
        
        # Magnitude spectrum
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)
        
        # Phase spectrum
        pred_phase = torch.angle(pred_fft)
        target_phase = torch.angle(target_fft)
        
        # Spectral loss (magnitude and phase differences)
        mag_loss = F.mse_loss(pred_mag, target_mag)
        phase_loss = F.mse_loss(pred_phase, target_phase)
        
        return mag_loss + phase_loss