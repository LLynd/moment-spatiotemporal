# experiment/zero_shot_moment_reconstruction.py
import torch
import os
import numpy as np
from omegaconf import DictConfig
from hydra.utils import instantiate
import utils
from metric.base import MetricsList
import logging
import wandb
from tqdm import tqdm
from models.moment_wrapper import MOMENTWrapper
from dataset.linear import time_series_collate_fn
from loss.time_series_mae import TimeSeriesMAELoss
from loss.time_series_mse import TimeSeriesMSELoss

log = logging.getLogger(__name__)
torch.set_float32_matmul_precision("medium")

def get_fabric(config):
    """Instantiate Fabric object"""
    fabric = instantiate(config.fabric)
    fabric.seed_everything(config.exp.seed + fabric.global_rank)
    fabric.launch()
    return fabric

def get_model(config, fabric):
    """Instantiate MOMENT model for zero-shot reconstruction"""
    model = instantiate(config.models)
    return fabric.setup_module(model)

def get_loss_functions(fabric):
    """Instantiate loss functions for evaluation"""
    mse_loss = TimeSeriesMSELoss(reduce_time='mean', reduce_features='mean')
    mae_loss = TimeSeriesMAELoss(reduce_time='mean', reduce_features='mean')
    
    return (
        fabric.setup(mse_loss),
        fabric.setup(mae_loss)
    )

def get_metrics(config, fabric):
    """Instantiate metrics"""
    metrics = []
    for m in config.metric.values():
        metric = instantiate(m)
        metrics.append(metric)
    
    if metrics:
        metrics = MetricsList(metrics)
        metrics = fabric.setup(metrics)
    else:
        metrics = None
    
    return metrics

def get_dataloader(config, fabric):
    """Instantiate test dataloader"""
    # Test dataloader (no shuffling needed)
    test_dataset = instantiate(config.test_dataloader.dataset)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.test_dataloader.batch_size,
        shuffle=False,
        pin_memory=True,
        collate_fn=time_series_collate_fn
    )
    
    # Setup with Fabric
    return fabric.setup_dataloaders(test_dataloader)

def run_zero_shot_evaluation(model, dataloader, mse_loss_fn, mae_loss_fn, metrics, fabric, config):
    """Run zero-shot evaluation on the test dataset"""
    model.eval()
    
    all_inputs = []
    all_reconstructions = []
    all_losses = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Zero-shot Evaluation")):
            # Handle different batch formats
            batch_data = batch.data
            if isinstance(batch_data, (list, tuple)):
                x = batch_data[0]
            else:
                x = batch_data
            
            # Forward pass (zero-shot reconstruction)
            reconstructed = model(x)
            
            # Calculate losses
            mse = mse_loss_fn(reconstructed, x)
            mae = mae_loss_fn(reconstructed, x)
            
            # Store for aggregation
            all_inputs.append(x.cpu())
            all_reconstructions.append(reconstructed.cpu())
            all_losses.append({
                'mse': mse.item(),
                'mae': mae.item()
            })
            
            # Log batch metrics
            if batch_idx % config.logging.interval == 0:
                fabric.log_dict({
                    "eval/batch_mse": mse.item(),
                    "eval/batch_mae": mae.item(),
                    "batch": batch_idx
                })
    
    return all_inputs, all_reconstructions, all_losses

def aggregate_results(all_inputs, all_reconstructions, all_losses, metrics, fabric, config, loss_fn):
    """Aggregate results and compute final metrics"""
    # Concatenate all data
    inputs = torch.cat(all_inputs, dim=0)
    reconstructions = torch.cat(all_reconstructions, dim=0)
    
    # Calculate overall metrics
    total_mse = sum(loss['mse'] for loss in all_losses) / len(all_losses)
    total_mae = sum(loss['mae'] for loss in all_losses) / len(all_losses)
    
    # Log overall metrics
    fabric.log_dict({
        "eval/total_mse": total_mse,
        "eval/total_mae": total_mae
    })
    
    wandb.log({
        "eval/total_mse": total_mse,
        "eval/total_mae": total_mae
    })
    
    # Compute additional metrics if available
    if metrics is not None:
        # Create misc dictionary similar to the training script
        misc = {"dataset_type": "linear"}  # You might want to get this from config
        
        for metric in metrics.metrics:
            if hasattr(metric, 'reset'):
                metric.reset()
            
            # Register the entire dataset
            metric.register_batch_input(inputs)
            metric.register_batch_output(reconstructions)
            metric.register_batch_misc({
                'loss_fn': loss_fn  # Pass the loss function
            })
        
        # Compute and log final metrics - now with misc parameter
        metrics.step()
        metrics.compute_and_log(fabric, log_prefix="final/", misc=misc)
    
    return inputs, reconstructions, total_mse, total_mae

def save_predictions(inputs, reconstructions, config):
    """Save predictions if requested"""
    if config.exp.get('save_predictions', False):
        output_dir = config.exp.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as numpy arrays
        inputs_np = inputs.numpy()
        reconstructions_np = reconstructions.numpy()
        
        np.save(os.path.join(output_dir, 'inputs.npy'), inputs_np)
        np.save(os.path.join(output_dir, 'reconstructions.npy'), reconstructions_np)
        
        log.info(f"Predictions saved to {output_dir}")

def run(config: DictConfig):
    log.info("Running zero-shot MOMENT reconstruction evaluation")
    fabric = get_fabric(config)
    utils.hydra.preprocess_config(config)
    utils.wandb.setup_wandb(config)

    with fabric.init_tensor():
        log.info("Initializing components")
        model = get_model(config, fabric)
        mse_loss_fn, mae_loss_fn = get_loss_functions(fabric)
        metrics = get_metrics(config, fabric)
        log.info("Initializing dataloader")
        test_dataloader = get_dataloader(config, fabric)

        log.info("Starting zero-shot evaluation")
        all_inputs, all_reconstructions, all_losses = run_zero_shot_evaluation(
            model, test_dataloader, mse_loss_fn, mae_loss_fn, metrics, fabric, config
        )

        log.info("Aggregating results")
        # Create a simple loss function for the misc parameter
        simple_loss_fn = TimeSeriesMSELoss(reduce_time='mean', reduce_features='mean')
        
        inputs, reconstructions, total_mse, total_mae = aggregate_results(
            all_inputs, all_reconstructions, all_losses, metrics, fabric, config, simple_loss_fn
        )

        # Save predictions if requested
        save_predictions(inputs, reconstructions, config)

        log.info(f"Zero-shot evaluation completed. MSE: {total_mse:.4f}, MAE: {total_mae:.4f}")