import torch
import os
from omegaconf import DictConfig
from hydra.utils import instantiate
import utils
from functools import partial
from metric.base import MetricsList
import logging
from utils.checkpointing import (
    get_checkpoint_path,
    save_checkpoint,
    load_checkpoint,
)
import torch.multiprocessing as mp
import wandb
from tqdm import tqdm
from models.moment_reconstructor import MOMENTReconstructor
from dataset.linear import time_series_collate_fn
from loss.time_series_mae import TimeSeriesMAELoss  # Import MAE loss

mp.set_start_method("spawn", force=True)
log = logging.getLogger(__name__)
torch.set_float32_matmul_precision("medium")

def get_fabric(config):
    fabric = instantiate(config.fabric)
    fabric.seed_everything(config.exp.seed + fabric.global_rank)
    fabric.launch()
    return fabric

def get_components(config, fabric):
    model = instantiate(config.models)
    model = fabric.setup_module(model)
    
    loss_fn = instantiate(config.loss)
    
    # Add MAE loss for logging
    mae_loss_fn = TimeSeriesMAELoss(
        reduce_time=config.loss.reduce_time,
        reduce_features=config.loss.reduce_features
    )
    mae_loss_fn = fabric.setup(mae_loss_fn)
    
    # Create optimizer for all parameters (since we're fine-tuning)
    optimizer_class = instantiate(config.optimizer)
    optimizer = optimizer_class(model.parameters())
    optimizer = fabric.setup_optimizers(optimizer)
    
    metrics = []
    for m in config.metric.values():
        metric = instantiate(m)
        metrics.append(metric)
    
    if metrics:
        metrics = MetricsList(metrics)
        metrics = fabric.setup(metrics)
    else:
        metrics = None
    
    return model, loss_fn, mae_loss_fn, optimizer, metrics  # Return both loss functions

def get_dataloaders(config, fabric):
    """Instantiate train and test dataloaders"""
    # Create generator on the correct device
    device = fabric.device if hasattr(fabric, 'device') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = torch.Generator(device=device)
    generator.manual_seed(config.exp.seed)
    
    # Train dataloader
    train_dataset = instantiate(config.train_dataloader.dataset)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.train_dataloader.batch_size,
        shuffle=True,
        pin_memory=True,
        collate_fn=time_series_collate_fn,
        generator=generator
    )
    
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
    train_dataloader = fabric.setup_dataloaders(train_dataloader)
    test_dataloader = fabric.setup_dataloaders(test_dataloader)
    
    return train_dataloader, test_dataloader

def run(config: DictConfig):
    log.info("Launching Fabric for MOMENT testing only")
    fabric = get_fabric(config)
    utils.hydra.preprocess_config(config)
    utils.wandb.setup_wandb(config)

    with fabric.init_tensor():
        log.info("Initializing components")
        model, loss_fn, mae_loss_fn, optimizer, metrics = get_components(config, fabric)
        log.info("Initializing dataloaders")
        train_dataloader, test_dataloader = get_dataloaders(config, fabric)

        checkpoint_path = get_checkpoint_path(config)
        
        # Always load checkpoint for testing
        if checkpoint_path:
            checkpoint = load_checkpoint(checkpoint_path, fabric)
            model.load_state_dict(checkpoint['model'])
            log.info(f"Loaded model from checkpoint")
            
            # Get best test loss if available
            best_test_loss = checkpoint.get('best_test_loss', float('inf'))
        else:
            log.error("No checkpoint found for testing")
            return

        # Skip training and go directly to testing
        model.eval()
        test_loss = 0.0
        test_mae = 0.0  # Track test MAE
        test_num_batches = 0
        
        # Create progress bar for testing
        test_pbar = tqdm(test_dataloader, desc="Testing")
        
        with torch.no_grad():
            for batch in test_pbar:
                # Prepare input for evaluation
                batch_x = batch.data
                n_channels = batch_x.shape[1]
                batch_x_reshaped = batch_x.reshape((-1, 1, batch_x.shape[2]))
                
                # Create input mask (all ones for no padding)
                input_mask = torch.ones(batch_x.size(0), batch_x.size(2), device=fabric.device)
                input_mask_reshaped = input_mask.repeat_interleave(n_channels, dim=0)
                
                # Forward pass without masking for evaluation
                reconstructed = model(batch_x_reshaped, input_mask=input_mask_reshaped, mask=None)
                
                loss = loss_fn(reconstructed, batch_x_reshaped)
                mae = mae_loss_fn(reconstructed, batch_x_reshaped)  # Compute test MAE
                test_loss += loss.item()
                test_mae += mae.item()  # Accumulate test MAE
                test_num_batches += 1
                
                # Update progress bar
                test_pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "avg_loss": f"{test_loss/test_num_batches:.4f}",
                    "mae": f"{mae.item():.4f}",
                    "avg_mae": f"{test_mae/test_num_batches:.4f}"
                })

                if metrics is not None:
                    # Reshape back to original for metrics
                    reconstructed_reshaped = reconstructed.reshape(batch_x.shape)
                    metrics.register_batch_input(batch_x)
                    metrics.register_batch_output(reconstructed_reshaped)

        # Test epoch metrics
        test_epoch_loss = test_loss / max(1, test_num_batches)
        test_epoch_mae = test_mae / max(1, test_num_batches)  # Calculate test epoch MAE
        
        log.info(f"Test Results - Loss: {test_epoch_loss:.4f}, MAE: {test_epoch_mae:.4f}")
        
        fabric.log_dict({
            "test/epoch_loss": test_epoch_loss,
            "test/epoch_mae": test_epoch_mae,  # Log test epoch MAE
        })

        if metrics is not None:
            metrics.step()
            metrics.compute_and_log(fabric, log_prefix="test/")
        
        wandb.log({
            "test/epoch_loss": test_epoch_loss,
            "test/epoch_mae": test_epoch_mae,  # Log test MAE to wandb
        })
        
        log.info("Testing completed")