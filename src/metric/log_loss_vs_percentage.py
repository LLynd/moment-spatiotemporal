import torch
import wandb
import matplotlib.pyplot as plt
import numpy as np
from typing import Literal, Optional, Tuple, List, Dict
import logging
from scipy import interpolate
import tempfile
import os

from .base import BaseMetric  # Assuming BaseMetric is available

log = logging.getLogger(__name__)

class LossAcceptanceCurveMetric(BaseMetric):
    """Metric that plots acceptance percentage vs loss tolerance threshold"""
    
    LOG_TIMING: Literal['epoch', 'train_end', 'step'] = 'train_end'
    
    def __init__(
        self, 
        percentiles: List[float] = None,
        n_thresholds: int = 100,
        font_size: int = 16
    ):
        super(LossAcceptanceCurveMetric, self).__init__()
        self.val_inputs = []
        self.val_outputs = []
        
        # Define percentiles for cutoff points
        self.percentiles = percentiles or [10, 25, 50, 75, 90, 95, 99]
        self.n_thresholds = n_thresholds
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
        
    def compute_and_log(self, fabric, misc=None, log_prefix=""):
        if not fabric.is_global_zero:
            return
            
        if not self.val_inputs:
            log.warning("No validation data collected")
            return
            
        # Concatenate all validation data
        val_inputs = torch.cat(self.val_inputs)
        val_outputs = torch.cat(self.val_outputs)
        
        # Calculate losses for each sample
        losses = self._compute_sample_losses(val_inputs, val_outputs)
        
        # Create acceptance curve
        figures, stats, plot_data = self._create_acceptance_curve(losses)
        
        # Log to wandb
        self._log_to_wandb(figures, stats, plot_data, log_prefix)
        
        # Reset storage
        self._reset_storage()
        
    def _compute_sample_losses(self, val_inputs: torch.Tensor, val_outputs: torch.Tensor) -> np.ndarray:
        """Compute MSE loss for each sample, averaging across channels"""
        losses = []
        
        for i in range(len(val_inputs)):
            # Calculate MSE and average across all dimensions except batch
            mse = torch.nn.functional.mse_loss(
                val_outputs[i], 
                val_inputs[i], 
                reduction='mean'
            )
            losses.append(mse.item())
            
        return np.array(losses)
    
    def _create_acceptance_curve(self, losses: np.ndarray) -> Tuple[List[plt.Figure], Dict, Dict]:
        """Create acceptance curve and related plots, returning both figures and raw data"""
        figures = []
        stats = {}
        plot_data = {}
        
        if len(losses) == 0:
            return figures, stats, plot_data
            
        # Sort losses for percentile calculations
        sorted_losses = np.sort(losses)
        
        # Calculate percentile cutoffs
        percentile_cutoffs = {
            p: np.percentile(losses, p) 
            for p in self.percentiles
        }
        
        # Create thresholds for smooth curve
        min_loss, max_loss = np.min(losses), np.max(losses)
        thresholds = np.linspace(min_loss, max_loss, self.n_thresholds)
        
        # Calculate acceptance percentages for each threshold
        acceptance_rates = []
        for threshold in thresholds:
            accepted = np.sum(losses <= threshold)
            acceptance_rates.append(100 * accepted / len(losses))
        
        acceptance_rates = np.array(acceptance_rates)
        
        # Store raw data for numpy export
        plot_data = {
            'losses': losses,
            'thresholds': thresholds,
            'acceptance_rates': acceptance_rates,
            'percentile_cutoffs': percentile_cutoffs,
            'percentiles': self.percentiles
        }
        
        # Main acceptance curve
        fig1 = self._plot_acceptance_curve(thresholds, acceptance_rates, percentile_cutoffs)
        figures.append(fig1)
        
        # Loss distribution with percentile markers
        fig2 = self._plot_loss_distribution(losses, percentile_cutoffs)
        figures.append(fig2)
        
        # Enhanced: Acceptance rate at specific percentiles
        fig3 = self._plot_percentile_acceptance(percentile_cutoffs, losses)
        figures.append(fig3)
        
        # Calculate statistics
        stats = {
            'total_samples': len(losses),
            'mean_loss': np.mean(losses),
            'std_loss': np.std(losses),
            'min_loss': min_loss,
            'max_loss': max_loss,
            'percentile_cutoffs': percentile_cutoffs,
            'acceptance_at_percentiles': {
                p: 100 * np.sum(losses <= cutoff) / len(losses)
                for p, cutoff in percentile_cutoffs.items()
            }
        }
        
        return figures, stats, plot_data
    
    def _plot_acceptance_curve(
        self, 
        thresholds: np.ndarray, 
        acceptance_rates: np.ndarray,
        percentile_cutoffs: Dict[float, float]
    ) -> plt.Figure:
        """Plot the main acceptance curve"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Main acceptance curve
        ax.plot(thresholds, acceptance_rates, 'b-', linewidth=3, label='Acceptance Rate')
        
        # Add percentile markers
        colors = plt.cm.viridis(np.linspace(0, 1, len(percentile_cutoffs)))
        for (percentile, cutoff), color in zip(percentile_cutoffs.items(), colors):
            acceptance_at_cutoff = 100 * np.sum(acceptance_rates <= percentile) / len(acceptance_rates)
            ax.axvline(x=cutoff, color=color, linestyle='--', alpha=0.7,
                      label=f'{percentile}th percentile: {cutoff:.4f}')
            
            # Annotate the point
            idx = np.argmin(np.abs(thresholds - cutoff))
            ax.plot(cutoff, acceptance_rates[idx], 'o', color=color, markersize=8)
            ax.annotate(f'{percentile}%', 
                       xy=(cutoff, acceptance_rates[idx]),
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.1),
                       arrowprops=dict(arrowstyle='->', color=color))
        
        ax.set_xlabel('MSE Loss Tolerance Threshold', fontsize=self.font_size)
        ax.set_ylabel('Percentage of Validation Set Accepted (%)', fontsize=self.font_size)
        ax.set_title('Validation Set Acceptance vs Loss Tolerance', fontsize=self.font_size + 2)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add secondary x-axis showing percentiles
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xlabel('Percentile Equivalent', fontsize=self.font_size - 2)
        percentile_ticks = list(percentile_cutoffs.values())
        percentile_labels = [f'{p}%' for p in percentile_cutoffs.keys()]
        ax2.set_xticks(percentile_ticks)
        ax2.set_xticklabels(percentile_labels, fontsize=self.font_size - 3)
        
        plt.tight_layout()
        return fig
    
    def _plot_loss_distribution(self, losses: np.ndarray, percentile_cutoffs: Dict[float, float]) -> plt.Figure:
        """Plot the distribution of losses with percentile markers"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Histogram of losses
        n, bins, patches = ax.hist(losses, bins=50, alpha=0.7, color='skyblue', 
                                  edgecolor='black', density=True)
        
        # Add KDE
        from scipy.stats import gaussian_kde
        if len(losses) > 1:
            kde = gaussian_kde(losses)
            x_range = np.linspace(np.min(losses), np.max(losses), 200)
            ax.plot(x_range, kde(x_range), 'r-', linewidth=2, label='Density Estimate')
        
        # Add percentile lines
        colors = plt.cm.viridis(np.linspace(0, 1, len(percentile_cutoffs)))
        for (percentile, cutoff), color in zip(percentile_cutoffs.items(), colors):
            ax.axvline(x=cutoff, color=color, linestyle='--', linewidth=2,
                      label=f'{percentile}th percentile: {cutoff:.4f}')
        
        ax.set_xlabel('MSE Loss', fontsize=self.font_size)
        ax.set_ylabel('Density', fontsize=self.font_size)
        ax.set_title('Distribution of Validation Sample Losses', fontsize=self.font_size + 2)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def _plot_percentile_acceptance(self, percentile_cutoffs: Dict[float, float], losses: np.ndarray) -> plt.Figure:
        """Plot acceptance rates at specific percentile thresholds"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        percentiles = list(percentile_cutoffs.keys())
        cutoffs = list(percentile_cutoffs.values())
        
        # Calculate what percentage of data is accepted at each percentile cutoff
        acceptance_rates = []
        for cutoff in cutoffs:
            accepted = np.sum(losses <= cutoff)
            acceptance_rates.append(100 * accepted / len(losses))
        
        # Create bar plot
        bars = ax.bar(percentiles, acceptance_rates, color=plt.cm.viridis(np.linspace(0, 1, len(percentiles))), 
                     alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, rate in zip(bars, acceptance_rates):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{rate:.1f}%', ha='center', va='bottom', fontsize=self.font_size - 2)
        
        ax.set_xlabel('Percentile Cutoff', fontsize=self.font_size)
        ax.set_ylabel('Percentage Accepted (%)', fontsize=self.font_size)
        ax.set_title('Acceptance Rate at Different Percentile Cutoffs', fontsize=self.font_size + 2)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        return fig
    
    def _log_to_wandb(self, figures: List[plt.Figure], stats: Dict, plot_data: Dict, log_prefix: str):
        """Log results to WandB including numpy files for later reproduction"""
        try:
            log_data = {
                f"{log_prefix}loss_acceptance_curve": wandb.Image(figures[0]),
                f"{log_prefix}loss_distribution": wandb.Image(figures[1]),
                f"{log_prefix}percentile_acceptance": wandb.Image(figures[2]),
            }
            
            # Add statistics
            log_data[f"{log_prefix}acceptance_stats"] = {
                'total_samples': stats['total_samples'],
                'mean_loss': stats['mean_loss'],
                'std_loss': stats['std_loss'],
                'min_loss': stats['min_loss'],
                'max_loss': stats['max_loss'],
            }
            
            # Add percentile information
            for percentile, cutoff in stats['percentile_cutoffs'].items():
                log_data[f"{log_prefix}acceptance_stats"][f'p{percentile}_cutoff'] = cutoff
                log_data[f"{log_prefix}acceptance_stats"][f'p{percentile}_acceptance_rate'] = \
                    stats['acceptance_at_percentiles'][percentile]
            
            # Create and log numpy files for later reproduction
            self._log_numpy_files(plot_data, stats, log_prefix)
            
            wandb.log(log_data)
            
            # Close figures to free memory
            for fig in figures:
                plt.close(fig)
                
        except Exception as e:
            log.error(f"Failed to log Loss Acceptance Curve plots: {e}")
    
    def _log_numpy_files(self, plot_data: Dict, stats: Dict, log_prefix: str):
        """Save numpy files in working directory with run name prefix"""
        try:
            # Get run name from wandb
            run_name = wandb.run.name if wandb.run else "unknown_run"
            
            # Create filename with run name prefix
            if not os.path.isdir(f"numpy_files/{run_name}_{log_prefix}"):
                os.mkdir(f"numpy_files/{run_name}_{log_prefix}")
            filename = f"numpy_files/{run_name}_{log_prefix}loss_acceptance_data.npz"
            
            # Save all data to npz file
            np.savez(
                filename,
                losses=plot_data['losses'],
                thresholds=plot_data['thresholds'],
                acceptance_rates=plot_data['acceptance_rates'],
                percentiles=plot_data['percentiles'],
                percentile_cutoffs=np.array(list(plot_data['percentile_cutoffs'].items())),
                total_samples=stats['total_samples'],
                mean_loss=stats['mean_loss'],
                std_loss=stats['std_loss'],
                min_loss=stats['min_loss'],
                max_loss=stats['max_loss']
            )
            
            log.info(f"Saved numpy file to: {filename}")
        
        except Exception as e:
            log.error(f"Failed to save numpy file: {e}")
        
    def _reset_storage(self):
        """Reset stored data"""
        self.val_inputs = []
        self.val_outputs = []
        
    def precondition(self, conditions: dict):
        """Set preconditions for metric computation"""
        if 'loss_type' in conditions:
            # Currently only MSE is supported, but we can add this for future compatibility
            pass
            
    # Required methods from BaseMetric (matching the original structure)
    def register_batch_input(self, batch_input: torch.Tensor):
        """Register input time series batch"""
        self.batch_input = batch_input
        
    def register_batch_output(self, batch_output: torch.Tensor):
        """Register output/reconstructed time series batch"""
        self.batch_output = batch_output
        
    def register_batch_misc(self, batch_misc: dict):
        """Register additional batch information"""
        self.batch_misc = batch_misc
        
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

        # Clear batch data after processing (matching original pattern)
        self.batch_input = None
        self.batch_output = None
        self.batch_misc = None