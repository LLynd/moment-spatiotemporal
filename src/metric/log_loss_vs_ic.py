import torch
import wandb
import matplotlib.pyplot as plt
import numpy as np
from typing import Literal, Optional, Tuple
from scipy.spatial import KDTree
from scipy.stats import gaussian_kde
import tempfile
import os

from .base import BaseMetric

import logging
log = logging.getLogger(__name__)

class LossVsICDistanceMetric(BaseMetric):
    LOG_TIMING: Literal['epoch', 'train_end', 'step'] = 'train_end'
    
    def __init__(self, loss_type: str = 'mse', font_size: int = 16):
        super(LossVsICDistanceMetric, self).__init__()
        self.val_inputs = []
        self.val_outputs = []
        self.val_initial_conditions = []
        self.train_initial_conditions = None
        self.loss_type = loss_type
        self.loss_fn = None
        self.font_size = font_size
        
        # Set larger font sizes for all plots
        plt.rcParams.update({
            'font.size': font_size,
            'axes.titlesize': font_size + 2,
            'axes.labelsize': font_size,
            'xtick.labelsize': font_size - 2,
            'ytick.labelsize': font_size - 2,
            'legend.fontsize': font_size - 2
        })
        
    def forward(self, batch_input, batch_output, batch_misc=None):
        # Store validation data
        self.val_inputs.append(batch_input.detach().cpu())
        self.val_outputs.append(batch_output.detach().cpu())
        
        # Store initial conditions if provided
        if batch_misc and 'initial_conditions' in batch_misc:
            self.val_initial_conditions.append(batch_misc['initial_conditions'].detach().cpu())
        
        # Store loss function if provided
        if batch_misc and 'loss_fn' in batch_misc and self.loss_fn is None:
            self.loss_fn = batch_misc['loss_fn']
            
    def register_train_initial_conditions(self, train_initial_conditions: torch.Tensor):
        """Register training initial conditions for distance calculation"""
        self.train_initial_conditions = train_initial_conditions.detach().cpu()
        
    def compute_and_log(self, fabric, misc=None, log_prefix=""):
        if not fabric.is_global_zero:
            return
            
        # Check if we have all required data
        if not self._validate_data():
            return
            
        # Get loss function (prefer misc if provided)
        loss_fn = misc.get('loss_fn', self.loss_fn) if misc else self.loss_fn
        if loss_fn is None:
            log.error("No loss function available")
            return
            
        # Concatenate all validation data
        val_inputs = torch.cat(self.val_inputs)
        val_outputs = torch.cat(self.val_outputs)
        val_initial_conditions = torch.cat(self.val_initial_conditions)
        
        # Calculate distances and losses
        distances, losses = self._compute_ic_distances_and_losses(
            val_inputs, val_outputs, val_initial_conditions, loss_fn
        )
        
        # Create and log plots
        figures, plot_data = self._create_plots(distances, losses, val_initial_conditions)
        self._log_to_wandb(figures, distances, losses, plot_data, log_prefix)
        
        # Reset storage
        self._reset_storage()
        
    def _validate_data(self) -> bool:
        """Validate that we have all required data"""
        if not self.val_inputs:
            log.warning("No validation data collected")
            return False
            
        if not self.val_initial_conditions:
            log.warning("No validation initial conditions collected")
            return False
            
        if self.train_initial_conditions is None:
            log.warning("No training initial conditions registered")
            return False
            
        if len(self.val_inputs) != len(self.val_initial_conditions):
            log.warning("Mismatch between validation inputs and initial conditions")
            return False
            
        return True
        
    def _compute_ic_distances_and_losses(self, val_inputs, val_outputs, val_initial_conditions, loss_fn) -> Tuple[np.ndarray, np.ndarray]:
        """Compute distances to nearest training IC and corresponding losses"""
        distances = []
        losses = []
        
        # Convert to numpy for KDTree
        train_ics_np = self.train_initial_conditions.numpy()
        val_ics_np = val_initial_conditions.numpy()
        
        # Build KDTree for efficient nearest neighbor search
        kdtree = KDTree(train_ics_np)
        
        # Process each validation sample
        for i in range(len(val_inputs)):
            val_ic = val_ics_np[i]
            
            # Find distance to nearest training initial condition
            dist, idx = kdtree.query(val_ic, k=1)
            distances.append(dist)
            
            # Calculate loss for this sample
            loss_val = loss_fn(
                val_outputs[i].unsqueeze(0), 
                val_inputs[i].unsqueeze(0)
            ).item()
            losses.append(loss_val)
            
        return np.array(distances), np.array(losses)
        
    def _create_plots(self, distances: np.ndarray, losses: np.ndarray, val_initial_conditions: torch.Tensor):
        """Create visualization plots and return both figures and raw data"""
        figures = []
        plot_data = {}
        
        # Store raw data for numpy export
        plot_data = {
            'distances': distances,
            'losses': losses,
            'val_initial_conditions': val_initial_conditions.numpy(),
            'train_initial_conditions': self.train_initial_conditions.numpy(),
            'loss_type': self.loss_type
        }
        
        # Main scatter plot
        fig1 = plt.figure(figsize=(12, 8))
        plt.scatter(distances, losses, alpha=0.6, s=30)
        plt.xlabel('Distance to Nearest Train Initial Condition', fontsize=self.font_size)
        plt.ylabel(f'{self.loss_type.upper()} Loss', fontsize=self.font_size)
        
        # Calculate and display correlation
        correlation = None
        if len(distances) > 1:
            correlation = np.corrcoef(distances, losses)[0, 1]
            plt.title(f'Loss vs Initial Condition Distance\nCorrelation: {correlation:.3f}', fontsize=self.font_size + 2)
            
            # Add trend line if we have enough points
            if len(distances) > 10:
                z = np.polyfit(distances, losses, 1)
                p = np.poly1d(z)
                plt.plot(distances, p(distances), "r--", alpha=0.8, 
                        label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
                plt.legend()
                
                # Store trend data
                plot_data['trend_slope'] = z[0]
                plot_data['trend_intercept'] = z[1]
        else:
            plt.title('Loss vs Initial Condition Distance', fontsize=self.font_size + 2)
            
        plt.grid(True, alpha=0.3)
        figures.append(fig1)
        
        # Store correlation
        plot_data['correlation'] = correlation
        
        # New plot: Distribution of training vs test initial conditions for each dimension
        fig2 = plt.figure(figsize=(14, 8))
        
        # Convert to numpy
        train_ics_np = self.train_initial_conditions.numpy()
        test_ics_np = val_initial_conditions.numpy()
        
        # Determine number of dimensions
        n_dims = train_ics_np.shape[1]
        
        # Create subplots for each dimension
        for dim in range(n_dims):
            plt.subplot(1, n_dims, dim+1)
            
            # Get data for this dimension
            train_dim_data = train_ics_np[:, dim]
            test_dim_data = test_ics_np[:, dim]
            
            # Create KDE plots for smooth distributions
            train_kde = gaussian_kde(train_dim_data)
            test_kde = gaussian_kde(test_dim_data)
            
            # Create x values for plotting
            x_min = min(train_dim_data.min(), test_dim_data.min())
            x_max = max(train_dim_data.max(), test_dim_data.max())
            x_range = x_max - x_min
            x = np.linspace(x_min - 0.1*x_range, x_max + 0.1*x_range, 200)
            
            # Plot KDE curves
            plt.plot(x, train_kde(x), label='Train ICs', linewidth=2, alpha=0.8)
            plt.plot(x, test_kde(x), label='Test ICs', linewidth=2, alpha=0.8)
            
            # Fill under curves for better visualization
            plt.fill_between(x, train_kde(x), alpha=0.3)
            plt.fill_between(x, test_kde(x), alpha=0.3)
            
            plt.xlabel(f'Dimension {dim+1}', fontsize=self.font_size)
            plt.ylabel('Density', fontsize=self.font_size)
            plt.title(f'Distribution of ICs - Dimension {dim+1}', fontsize=self.font_size + 2)
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        figures.append(fig2)
        
        return figures, plot_data
        
    def _log_to_wandb(self, figures, distances, losses, plot_data, log_prefix):
        """Log results to WandB including numpy files for later reproduction"""
        try:
            log_data = {
                f"{log_prefix}loss_vs_ic_distance": [wandb.Image(fig) for fig in figures]
            }
            
            # Add statistics if we have data
            if len(distances) > 0:
                log_data[f"{log_prefix}ic_distance_stats"] = {
                    "mean_distance": np.mean(distances),
                    "max_distance": np.max(distances),
                    "min_distance": np.min(distances),
                    "median_distance": np.median(distances),
                    "mean_loss": np.mean(losses),
                    "max_loss": np.max(losses),
                    "min_loss": np.min(losses),
                    "median_loss": np.median(losses),
                }
                
                # Add correlation if we have enough points
                if len(distances) > 1:
                    correlation = np.corrcoef(distances, losses)[0, 1]
                    log_data[f"{log_prefix}ic_distance_stats"]["correlation"] = correlation
            
            # Create and log numpy files for later reproduction
            self._log_numpy_files(plot_data, log_prefix)
            
            wandb.log(log_data)
            
            # Close figures to free memory
            for fig in figures:
                plt.close(fig)
        except Exception as e:
            log.error(f"Failed to log Loss vs IC Distance plots: {e}")
    
    def _log_numpy_files(self, plot_data: dict, log_prefix: str):
        """Save numpy files in working directory with run name prefix"""
        try:
            # Get run name from wandb
            run_name = wandb.run.name if wandb.run else "unknown_run"
            
            # Create filename with run name prefix
            if not os.path.isdir(f"numpy_files/{run_name}_{log_prefix}"):
                os.mkdir(f"numpy_files/{run_name}_{log_prefix}")
            filename = f"numpy_files/{run_name}_{log_prefix}loss_vs_ic_distance_data.npz"
            
            # Save all data to npz file
            np.savez(
                filename,
                distances=plot_data['distances'],
                losses=plot_data['losses'],
                val_initial_conditions=plot_data['val_initial_conditions'],
                train_initial_conditions=plot_data['train_initial_conditions'],
                loss_type=plot_data['loss_type'],
                correlation=plot_data.get('correlation', None),
                trend_slope=plot_data.get('trend_slope', None),
                trend_intercept=plot_data.get('trend_intercept', None)
            )
            
            log.info(f"Saved numpy file to: {filename}")
        
        except Exception as e:
            log.error(f"Failed to save numpy file: {e}")
        
    def _reset_storage(self):
        """Reset stored data"""
        self.val_inputs = []
        self.val_outputs = []
        self.val_initial_conditions = []
        
    def precondition(self, conditions: dict):
        """Set preconditions for metric computation"""
        if 'loss_type' in conditions:
            self.loss_type = conditions['loss_type']
            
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