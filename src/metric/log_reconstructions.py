import torch
import wandb
import matplotlib.pyplot as plt
import numpy as np
from typing import Literal, Optional
from scipy.spatial import KDTree

from .base import BaseMetric

import logging
log = logging.getLogger(__name__)

class ReconstructionPlotMetric(BaseMetric):
    LOG_TIMING: Literal['epoch', 'train_end', 'step'] = 'epoch'
    
    def __init__(self, num_samples=5, dataset_type='linear'):
        super(ReconstructionPlotMetric, self).__init__()
        self.originals = []
        self.reconstructions = []
        self.num_samples = num_samples
        self.dataset_type = dataset_type
        
    def forward(self, batch_input, batch_output, batch_misc=None):
        # Store samples for later plotting
        self.originals.append(batch_input.detach().cpu())
        self.reconstructions.append(batch_output.detach().cpu())
        
    def compute_and_log(self, fabric, misc=None, log_prefix=""):
        # Only process on rank 0 to avoid duplication
        if not fabric.is_global_zero:
            return
            
        # Get dataset type from misc if available, otherwise use default
        dataset_type = misc.get('dataset_type', self.dataset_type) if misc else self.dataset_type
        
        # Get loss function from misc if available
        loss_fn = misc.get('loss_fn', None) if misc else None
        
        # Concatenate all batches
        originals = torch.cat(self.originals)
        reconstructions = torch.cat(self.reconstructions)
        
        if dataset_type == 'hungary_chickenpox' or dataset_type == 'real':
            figures = self._create_real_dataset_plots(originals, reconstructions, loss_fn)
        else:  # Synthetic datasets
            figures = self._create_synthetic_dataset_plots(originals, reconstructions, loss_fn)
        
        # Log to WandB if available
        try:
            wandb.log({
                f"{log_prefix}reconstructions": [wandb.Image(fig) for fig in figures]
            })
        except Exception as e:
            log.error(f"Failed to log reconstruction plots: {e}")
        
        # Reset storage
        self.originals = []
        self.reconstructions = []
        
    def _create_real_dataset_plots(self, originals, reconstructions, loss_fn):
        """Create plots for real-world datasets"""
        figures = []
        
        if loss_fn is None:
            log.warning("No loss function provided for real dataset plotting")
            return figures
            
        # Calculate loss for each sample
        losses = []
        for i in range(len(originals)):
            loss_val = loss_fn(reconstructions[i].unsqueeze(0), originals[i].unsqueeze(0)).item()
            losses.append(loss_val)
        
        # Get indices of best and worst samples
        losses = np.array(losses)
        sorted_indices = np.argsort(losses)
        worst_indices = sorted_indices[-2:]  # Two worst
        best_indices = sorted_indices[:2]    # Two best
        indices = np.concatenate([worst_indices, best_indices])
        
        # Create plots for selected samples
        for idx in indices:
            orig = originals[idx]
            recon = reconstructions[idx]
            num_channels = orig.shape[0]
            
            # Calculate loss
            loss_val = losses[idx]
            
            # Create a grid of subplots for all channels
            n_cols = min(5, num_channels)  # Max 5 columns
            n_rows = (num_channels + n_cols - 1) // n_cols  # Calculate needed rows
            
            fig, axs = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
            fig.suptitle(f"Sample {idx} - Total Loss: {loss_val:.4f}", fontsize=16)
            
            # Flatten the axs array for easier indexing
            axs = axs.flatten() if n_rows > 1 or n_cols > 1 else [axs]
            
            # Plot each channel in its own subplot
            for c in range(num_channels):
                # Calculate channel-specific loss
                channel_loss = loss_fn(
                    recon[c].unsqueeze(0).unsqueeze(0),
                    orig[c].unsqueeze(0).unsqueeze(0)
                ).item()
                
                axs[c].plot(orig[c], label='Original', alpha=0.7)
                axs[c].plot(recon[c], label='Reconstructed', linestyle='--', alpha=0.7)
                axs[c].set_title(f"Channel {c+1} - Loss: {channel_loss:.4f}", fontsize=10)
                axs[c].set_xlabel("Time", fontsize=8)
                axs[c].set_ylabel("Value", fontsize=8)
                axs[c].legend(fontsize=8)
                axs[c].grid(True)
            
            # Hide any unused subplots
            for c in range(num_channels, len(axs)):
                axs[c].set_visible(False)
            
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for suptitle
            figures.append(fig)
            plt.close(fig)
            
        return figures
    
    def _create_synthetic_dataset_plots(self, originals, reconstructions, loss_fn):
        """Create plots for synthetic datasets"""
        figures = []
        
        # Create plots for random samples
        indices = torch.randperm(len(originals))[:self.num_samples]
        
        for idx in indices:
            orig = originals[idx]
            recon = reconstructions[idx]
            num_channels = orig.shape[0]
            
            # Determine layout based on number of channels
            if num_channels <= 3:
                fig = self._create_simple_synthetic_plot(orig, recon, idx, loss_fn, num_channels)
            else:
                fig = self._create_complex_synthetic_plot(orig, recon, idx, loss_fn, num_channels)
                
            figures.append(fig)
            plt.close(fig)
            
        return figures
    
    def _create_simple_synthetic_plot(self, orig, recon, idx, loss_fn, num_channels):
        """Create plot for synthetic data with few channels (≤3)"""
        fig = plt.figure(figsize=(14, 8))
        
        # Calculate loss for each channel
        channel_losses = []
        if loss_fn is not None:
            for c in range(num_channels):
                channel_loss = loss_fn(
                    recon[c].unsqueeze(0).unsqueeze(0),
                    orig[c].unsqueeze(0).unsqueeze(0)
                ).item()
                channel_losses.append(f"Ch{c+1}: {channel_loss:.4f}")
        
        # Time series plot
        ax1 = plt.subplot(1, 2, 1)
        for c in range(num_channels):
            ax1.plot(orig[c], label=f'Original Ch{c+1}', alpha=0.7, linewidth=2)
            ax1.plot(recon[c], label=f'Reconstructed Ch{c+1}', linestyle='--', alpha=0.7, linewidth=2)
        
        title = f"Time Series (Sample {idx})"
        if channel_losses:
            title += "\n" + ", ".join(channel_losses)
        ax1.set_title(title, fontsize=16)
        ax1.set_xlabel("Time", fontsize=14)
        ax1.set_ylabel("Value", fontsize=14)
        ax1.legend(fontsize=12)
        ax1.grid(True)
        
        # Phase portrait for 2-3 channels
        if num_channels >= 2:
            ax2 = plt.subplot(1, 2, 2, projection='3d' if num_channels == 3 else None)
            
            if num_channels == 2:
                ax2.plot(orig[0], orig[1], 'b-', label='Original Trajectory', linewidth=2)
                ax2.plot(recon[0], recon[1], 'r--', label='Reconstructed Trajectory', linewidth=2)
                ax2.set_xlabel("Channel 1", fontsize=14)
                ax2.set_ylabel("Channel 2", fontsize=14)
            else:  # 3 channels
                ax2.plot(orig[0], orig[1], orig[2], 'b-', label='Original Trajectory', linewidth=2)
                ax2.plot(recon[0], recon[1], recon[2], 'r--', label='Reconstructed Trajectory', linewidth=2)
                ax2.set_xlabel("Channel 1", fontsize=14)
                ax2.set_ylabel("Channel 2", fontsize=14)
                ax2.set_zlabel("Channel 3", fontsize=14)
                
            ax2.set_title(f"Phase Portrait ({num_channels}D)", fontsize=16)
            ax2.legend(fontsize=12)
            ax2.grid(True)
        else:
            fig.delaxes(plt.subplot(1, 2, 2))
        
        plt.tight_layout()
        return fig
    
    def _create_complex_synthetic_plot(self, orig, recon, idx, loss_fn, num_channels):
        """Create plot for synthetic data with many channels (>3)"""
        # Create a grid of subplots
        n_cols = min(4, num_channels)
        n_rows = (num_channels + n_cols - 1) // n_cols
        
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        fig.suptitle(f"Sample {idx} - Multi-Channel Reconstruction", fontsize=16)
        
        # Flatten the axs array for easier indexing
        axs = axs.flatten() if n_rows > 1 or n_cols > 1 else [axs]
        
        # Plot each channel in its own subplot
        for c in range(num_channels):
            # Calculate channel-specific loss if available
            channel_loss = ""
            if loss_fn is not None:
                channel_loss_val = loss_fn(
                    recon[c].unsqueeze(0).unsqueeze(0),
                    orig[c].unsqueeze(0).unsqueeze(0)
                ).item()
                channel_loss = f" - Loss: {channel_loss_val:.4f}"
            
            axs[c].plot(orig[c], label='Original', alpha=0.7)
            axs[c].plot(recon[c], label='Reconstructed', linestyle='--', alpha=0.7)
            axs[c].set_title(f"Channel {c+1}{channel_loss}", fontsize=10)
            axs[c].set_xlabel("Time", fontsize=8)
            axs[c].set_ylabel("Value", fontsize=8)
            axs[c].legend(fontsize=8)
            axs[c].grid(True)
        
        # Hide any unused subplots
        for c in range(num_channels, len(axs)):
            axs[c].set_visible(False)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for suptitle
        return fig
    
    # Explicitly define the required methods from BaseMetric
    def register_batch_input(self, batch_input: torch.Tensor):
        """Register input time series batch"""
        self.batch_input = batch_input
        
    def register_batch_output(self, batch_output: torch.Tensor):
        """Register output/reconstructed time series batch"""
        self.batch_output = batch_output
        
    def register_batch_misc(self, batch_misc: dict):
        """Register additional batch information"""
        self.batch_misc.update(batch_misc)
        
    def step(
        self,
        batch_input: torch.Tensor = None,
        batch_output: torch.Tensor = None,
        batch_misc: dict = None,
    ):
        """Process a batch of data"""
        self.forward(
            batch_input if batch_input is not None else self.batch_input,
            batch_output if batch_output is not None else self.batch_output,
            batch_misc if batch_misc is not None else self.batch_misc,
        )

        # Clear batch data after processing
        self.batch_input = None
        self.batch_output = None
        self.batch_misc = dict()
        
    def precondition(self, conditions: dict):
        """Set preconditions for metric computation"""
        if 'dataset_type' in conditions:
            self.dataset_type = conditions['dataset_type']