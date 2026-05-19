# metric/log_noise_sensitivity.py
import torch
import wandb
import matplotlib.pyplot as plt
import numpy as np
from typing import Literal, Optional, Tuple, List
from scipy.stats import linregress

from .base import BaseMetric

import logging
log = logging.getLogger(__name__)

class NoiseSensitivityMetric(BaseMetric):
    LOG_TIMING: Literal['epoch', 'train_end', 'step'] = 'train_end'
    
    def __init__(self, loss_type: str = 'mse', font_size: int = 16, 
                 noise_levels: List[float] = None, num_noise_iterations: int = 5):
        """
        Metric to measure model sensitivity to input noise.
        
        Args:
            loss_type: Type of loss to compute ('mse', 'mae', etc.)
            font_size: Font size for plots
            noise_levels: List of noise standard deviations to test
            num_noise_iterations: Number of noise iterations if noise_levels not provided
        """
        super(NoiseSensitivityMetric, self).__init__()
        self.val_inputs = []
        self.val_outputs = []
        self.loss_type = loss_type
        self.loss_fn = None
        self.font_size = font_size
        
        # Set noise levels if not provided
        if noise_levels is None:
            self.noise_levels = np.linspace(0, 0.5, num_noise_iterations).tolist()
        else:
            self.noise_levels = noise_levels
        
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
        
        # Store loss function if provided
        if batch_misc and 'loss_fn' in batch_misc and self.loss_fn is None:
            self.loss_fn = batch_misc['loss_fn']
            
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
        
        # Calculate noise sensitivity
        noise_results = self._compute_noise_sensitivity(val_inputs, val_outputs, loss_fn)
        
        # Create and log plots
        figures = self._create_plots(noise_results)
        self._log_to_wandb(figures, noise_results, log_prefix)
        
        # Reset storage
        self._reset_storage()
        
    def _validate_data(self) -> bool:
        """Validate that we have all required data"""
        if not self.val_inputs:
            log.warning("No validation data collected")
            return False
            
        if not self.val_outputs:
            log.warning("No validation outputs collected")
            return False
            
        return True
        
    def _compute_noise_sensitivity(self, val_inputs, val_outputs, loss_fn):
        """Compute loss at different noise levels"""
        results = {
            'noise_levels': self.noise_levels,
            'mean_losses': [],
            'std_losses': [],
            'all_losses': [],
            'slope': None,
            'intercept': None,
            'r_value': None
        }
        
        # For each noise level
        for noise_std in self.noise_levels:
            level_losses = []
            
            # For each sample in the validation set
            for i in range(len(val_inputs)):
                # Add noise to the input
                noisy_input = val_inputs[i] + torch.randn_like(val_inputs[i]) * noise_std
                
                # Calculate loss
                loss_val = loss_fn(
                    val_outputs[i].unsqueeze(0), 
                    noisy_input.unsqueeze(0)
                ).item()
                level_losses.append(loss_val)
            
            # Store results for this noise level
            results['all_losses'].append(level_losses)
            results['mean_losses'].append(np.mean(level_losses))
            results['std_losses'].append(np.std(level_losses))
        
        # Calculate linear regression to quantify sensitivity
        if len(self.noise_levels) > 1:
            slope, intercept, r_value, _, _ = linregress(self.noise_levels, results['mean_losses'])
            results['slope'] = slope
            results['intercept'] = intercept
            results['r_value'] = r_value
        
        return results
        
    def _create_plots(self, noise_results):
        """Create visualization plots"""
        figures = []
        
        # Main line plot: Mean loss vs noise level
        fig1 = plt.figure(figsize=(12, 8))
        
        # Plot mean loss with error bars
        plt.errorbar(
            noise_results['noise_levels'], 
            noise_results['mean_losses'],
            yerr=noise_results['std_losses'],
            fmt='-o', 
            capsize=5,
            label='Mean Loss ± Std'
        )
        
        # Add trend line if we have enough points
        if noise_results['slope'] is not None:
            x_range = np.array([min(noise_results['noise_levels']), max(noise_results['noise_levels'])])
            trend_line = noise_results['slope'] * x_range + noise_results['intercept']
            plt.plot(
                x_range, trend_line, 'r--',
                label=f'Trend: y={noise_results["slope"]:.3f}x+{noise_results["intercept"]:.3f}\n(R²={noise_results["r_value"]**2:.3f})'
            )
        
        plt.xlabel('Noise Standard Error', fontsize=self.font_size)
        plt.ylabel(f'{self.loss_type.upper()} Loss', fontsize=self.font_size)
        plt.title('Noise Sensitivity: Loss vs Noise Level', fontsize=self.font_size + 2)
        plt.legend()
        plt.grid(True, alpha=0.3)
        figures.append(fig1)
        
        # Box plot: Distribution of losses at each noise level
        fig2 = plt.figure(figsize=(14, 8))
        
        # Create box plot with proper color handling
        box_plot = plt.boxplot(
            noise_results['all_losses'], 
            labels=[f'{level:.2f}' for level in noise_results['noise_levels']],
            patch_artist=True  # Enable filling of boxes
        )
        
        # Customize box plot colors
        for box in box_plot['boxes']:
            box.set_facecolor('lightblue')
            box.set_alpha(0.7)
            box.set_linewidth(2)
        
        for whisker in box_plot['whiskers']:
            whisker.set_color('gray')
            whisker.set_linewidth(2)
            whisker.set_linestyle('--')
        
        for median in box_plot['medians']:
            median.set_color('red')
            median.set_linewidth(2)
        
        for cap in box_plot['caps']:
            cap.set_color('gray')
            cap.set_linewidth(2)
        
        plt.xlabel('Noise Standard Error', fontsize=self.font_size)
        plt.ylabel(f'{self.loss_type.upper()} Loss', fontsize=self.font_size)
        plt.title('Distribution of Losses at Different Noise Levels', fontsize=self.font_size + 2)
        plt.grid(True, alpha=0.3)
        figures.append(fig2)
        
        # Violin plot: Alternative to box plot
        fig3 = plt.figure(figsize=(14, 8))
        
        # Create violin plot
        violin_parts = plt.violinplot(
            noise_results['all_losses'], 
            positions=range(len(noise_results['noise_levels'])),
            showmeans=True,
            showmedians=True
        )
        
        # Customize violin plot colors
        for pc in violin_parts['bodies']:
            pc.set_facecolor('lightblue')
            pc.set_alpha(0.7)
            pc.set_edgecolor('blue')
        
        # Customize other violin plot elements
        violin_parts['cmeans'].set_color('green')
        violin_parts['cmeans'].set_linewidth(2)
        violin_parts['cmins'].set_color('gray')
        violin_parts['cmaxes'].set_color('gray')
        violin_parts['cbars'].set_color('gray')
        violin_parts['cmedians'].set_color('red')
        violin_parts['cmedians'].set_linewidth(2)
        
        plt.xticks(
            range(len(noise_results['noise_levels'])),
            [f'{level:.2f}' for level in noise_results['noise_levels']]
        )
        plt.xlabel('Noise Standard Error', fontsize=self.font_size)
        plt.ylabel(f'{self.loss_type.upper()} Loss', fontsize=self.font_size)
        plt.title('Loss Distribution at Different Noise Levels (Violin Plot)', fontsize=self.font_size + 2)
        plt.grid(True, alpha=0.3)
        figures.append(fig3)
        
        return figures
        
    def _log_to_wandb(self, figures, noise_results, log_prefix):
        """Log results to WandB"""
        try:
            log_data = {
                f"{log_prefix}noise_sensitivity": [wandb.Image(fig) for fig in figures]
            }
            
            # Add statistics if we have data
            if noise_results['mean_losses']:
                log_data[f"{log_prefix}noise_sensitivity_stats"] = {
                    "noise_levels": noise_results['noise_levels'],
                    "mean_losses": noise_results['mean_losses'],
                    "std_losses": noise_results['std_losses'],
                }
                
                # Add regression statistics if available
                if noise_results['slope'] is not None:
                    log_data[f"{log_prefix}noise_sensitivity_stats"].update({
                        "sensitivity_slope": noise_results['slope'],
                        "sensitivity_intercept": noise_results['intercept'],
                        "sensitivity_r_squared": noise_results['r_value']**2
                    })
            
            wandb.log(log_data)
            
            # Close figures to free memory
            for fig in figures:
                plt.close(fig)
        except Exception as e:
            log.error(f"Failed to log Noise Sensitivity plots: {e}")
        
    def _reset_storage(self):
        """Reset stored data"""
        self.val_inputs = []
        self.val_outputs = []
        
    def precondition(self, conditions: dict):
        """Set preconditions for metric computation"""
        if 'loss_type' in conditions:
            self.loss_type = conditions['loss_type']
        if 'noise_levels' in conditions:
            self.noise_levels = conditions['noise_levels']
            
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