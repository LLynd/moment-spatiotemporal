import torch
import wandb
import matplotlib.pyplot as plt
import numpy as np

from .base import BaseMetric

import logging
log = logging.getLogger(__name__)

class ReconstructionPlotMetric(BaseMetric):
    """Plots original vs reconstructed time series including phase portraits"""
    
    def __init__(self, num_samples=5):
        super(ReconstructionPlotMetric, self).__init__()
        self.originals = []
        self.reconstructions = []
        self.loss_fn = None
        self.num_samples = num_samples
        
    def forward(self, batch_input, batch_output, batch_misc=None):
        # Store samples for later plotting
        self.originals.append(batch_input.detach().cpu())
        self.reconstructions.append(batch_output.detach().cpu())
        
        # Store loss function if provided
        if batch_misc is not None and 'loss_fn' in batch_misc and self.loss_fn is None:
            self.loss_fn = batch_misc['loss_fn']
        
    def compute_and_log(self, fabric, log_prefix="", misc=None):
        # Only process on rank 0 to avoid duplication
        if not fabric.is_global_zero:
            return
            
        # Concatenate all batches
        originals = torch.cat(self.originals)
        reconstructions = torch.cat(self.reconstructions)
        
        # Determine dataset type
        dataset_type = 'linear'  # Hardcoded for now, but should use misc if available
        
        if dataset_type == 'hungary_chickenpox':
            # Calculate loss for each sample
            losses = []
            for i in range(len(originals)):
                loss_val = self.loss_fn(reconstructions[i].unsqueeze(0), originals[i].unsqueeze(0)).item()
                losses.append(loss_val)
            
            # Get indices of best and worst samples
            losses = np.array(losses)
            sorted_indices = np.argsort(losses)
            worst_indices = sorted_indices[-2:]  # Two worst
            best_indices = sorted_indices[:2]    # Two best
            indices = np.concatenate([worst_indices, best_indices])
            
            # Create plots for selected samples
            figures = []
            for idx in indices:
                orig = originals[idx]
                recon = reconstructions[idx]
                num_channels = orig.shape[0]
                
                # Calculate loss
                loss_val = losses[idx]
                
                # Create a grid of subplots for all channels
                n_cols = 5  # 5 columns
                n_rows = (num_channels + n_cols - 1) // n_cols  # Calculate needed rows
                
                fig, axs = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
                fig.suptitle(f"Sample {idx} - Total Loss: {loss_val:.4f}", fontsize=16)
                
                # Flatten the axs array for easier indexing
                if n_rows > 1:
                    axs = axs.flatten()
                else:
                    axs = [axs] if n_cols == 1 else axs
                
                # Plot each channel in its own subplot
                for c in range(num_channels):
                    # Calculate channel-specific loss
                    channel_loss = self.loss_fn(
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

        else:  # Default linear dataset case
            # Create plots for random samples
            figures = []
            indices = torch.randperm(len(originals))[:self.num_samples]
            
            for idx in indices:
                fig = plt.figure(figsize=(14, 8))
                orig = originals[idx]
                recon = reconstructions[idx]
                num_channels = orig.shape[0]
                
                # Calculate loss for each channel
                channel_losses = []
                if self.loss_fn is not None:
                    for c in range(num_channels):
                        channel_loss = self.loss_fn(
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
                
                # Phase portrait (only for 2+ channel data)
                if num_channels >= 2:
                    ax2 = plt.subplot(1, 2, 2)
                    ax2.plot(orig[0], orig[1], 'b-', label='Original Trajectory', linewidth=2)
                    ax2.plot(recon[0], recon[1], 'r--', label='Reconstructed Trajectory', linewidth=2)
                    ax2.set_title("Phase Portrait (Channel 1 vs Channel 2)", fontsize=16)
                    ax2.set_xlabel("Channel 1", fontsize=14)
                    ax2.set_ylabel("Channel 2", fontsize=14)
                    ax2.legend(fontsize=12)
                    ax2.grid(True)
                    ax2.set_aspect('equal', 'box')
                else:
                    fig.delaxes(plt.subplot(1, 2, 2))
                
                plt.tight_layout()
                figures.append(fig)
                plt.close(fig)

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
        self.loss_fn = None