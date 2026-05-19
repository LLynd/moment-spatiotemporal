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
from loss.time_series_mae import TimeSeriesMAELoss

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
    
    return model, loss_fn, mae_loss_fn, optimizer, metrics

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

def fix_state_dict(state_dict):
    """Fix state dict key names to match current model architecture"""
    new_state_dict = {}
    for k, v in state_dict.items():
        # Remove 'moment_model.' prefix from keys
        if k.startswith('moment_model.'):
            new_key = k.replace('moment_model.', 'model.')
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v
    return new_state_dict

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
            
            # Fix the state_dict keys
            fixed_state_dict = fix_state_dict(checkpoint['model'])
            
            # Load the fixed state dict with strict=False to handle any remaining mismatches
            model.load_state_dict(fixed_state_dict, strict=False)
            log.info(f"Loaded model from checkpoint")
            
            # Get best test loss if available
            best_test_loss = checkpoint.get('best_test_loss', float('inf'))
        else:
            log.error("No checkpoint found for testing")
            return

        # Collect training initial conditions for LossVsICDistanceMetric
        train_initial_conditions = []
        log.info("Collecting training initial conditions...")
        for batch in tqdm(train_dataloader, desc="Training ICs"):
            train_initial_conditions.append(batch.initial.cpu())
        
        if train_initial_conditions:
            train_initial_conditions = torch.cat(train_initial_conditions, dim=0)
            log.info(f"Collected {len(train_initial_conditions)} training initial conditions")
            
            # Register training initial conditions with metrics
            if metrics is not None:
                for metric in metrics.metrics:
                    if hasattr(metric, 'register_train_initial_conditions'):
                        log.info(f"Registering training initial conditions with {type(metric).__name__}")
                        metric.register_train_initial_conditions(train_initial_conditions)

        # Initialize lists to accumulate test data
        all_test_inputs = []
        all_test_outputs = []
        all_test_initial_conditions = []
        
        # Skip training and go directly to testing
        model.eval()
        test_loss = 0.0
        test_mae = 0.0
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
                
                # Reshape back to original for metrics
                reconstructed_reshaped = reconstructed.reshape(batch_x.shape)
                
                loss = loss_fn(reconstructed, batch_x_reshaped)
                mae = mae_loss_fn(reconstructed, batch_x_reshaped)
                test_loss += loss.item()
                test_mae += mae.item()
                test_num_batches += 1
                
                # Accumulate test data for final metrics
                all_test_inputs.append(batch_x.cpu())
                all_test_outputs.append(reconstructed_reshaped.cpu())
                all_test_initial_conditions.append(batch.initial.cpu())
                
                # Update progress bar
                test_pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "avg_loss": f"{test_loss/test_num_batches:.4f}",
                    "mae": f"{mae.item():.4f}",
                    "avg_mae": f"{test_mae/test_num_batches:.4f}"
                })

        # Test epoch metrics
        test_epoch_loss = test_loss / max(1, test_num_batches)
        test_epoch_mae = test_mae / max(1, test_num_batches)
        
        log.info(f"Test Results - Loss: {test_epoch_loss:.4f}, MAE: {test_epoch_mae:.4f}")
        
        fabric.log_dict({
            "test/epoch_loss": test_epoch_loss,
            "test/epoch_mae": test_epoch_mae,
        })

        # Compute metrics with accumulated test data
        if all_test_inputs and metrics is not None:
            log.info("Computing metrics with accumulated test data")
            
            # Concatenate all test data
            test_inputs = torch.cat(all_test_inputs, dim=0)
            test_outputs = torch.cat(all_test_outputs, dim=0)
            test_initial_conditions = torch.cat(all_test_initial_conditions, dim=0)
            
            log.info(f"Final test set size: {len(test_inputs)} samples")
            
            # Register the accumulated test data with metrics
            for metric in metrics.metrics:
                if hasattr(metric, 'reset'):
                    metric.reset()
                
                # Register the entire test dataset
                metric.register_batch_input(test_inputs)
                metric.register_batch_output(test_outputs)
                metric.register_batch_misc({
                    'initial_conditions': test_initial_conditions,
                    'loss_fn': loss_fn
                })
            
            # Compute and log metrics
            metrics.step()
            metrics.compute_and_log(fabric, misc=misc, log_prefix="test/")
        
        wandb.log({
            "test/epoch_loss": test_epoch_loss,
            "test/epoch_mae": test_epoch_mae,
        })
        
        log.info("Testing completed")