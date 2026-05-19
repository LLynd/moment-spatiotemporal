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
    calculate_loaded_run_percentage,
)
import torch.multiprocessing as mp
import wandb
from tqdm import tqdm
from models.moment_gcn import MOMENTGCNReconstructor
from dataset.linear import time_series_collate_fn
from loss.time_series_mae import TimeSeriesMAELoss
mp.set_start_method("spawn", force=True)

log = logging.getLogger(__name__)
torch.set_float32_matmul_precision("medium")

fabric = None

def get_fabric(config):
    """Instantiate Fabric object"""
    global fabric
    fabric = instantiate(config.fabric)
    fabric.seed_everything(config.exp.seed + fabric.global_rank)
    fabric.launch()
    return fabric

def get_components(config, fabric):
    """Instantiate model, loss, and optimizer"""
    model = instantiate(config.models)
    model = fabric.setup_module(model)
    
    loss_fn = instantiate(config.loss)
    
    # Add MAE loss for logging
    mae_loss_fn = TimeSeriesMAELoss(
        reduce_time=config.loss.reduce_time,
        reduce_features=config.loss.reduce_features
    )
    mae_loss_fn = fabric.setup(mae_loss_fn)
    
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

def run(config: DictConfig):
    log.info("Launching Fabric")
    fabric = get_fabric(config)
    utils.hydra.preprocess_config(config)
    utils.wandb.setup_wandb(config)

    with fabric.init_tensor():
        log.info("Initializing components")
        model, loss_fn, mae_loss_fn, optimizer, metrics = get_components(config, fabric)
        log.info("Initializing dataloaders")
        train_dataloader, test_dataloader = get_dataloaders(config, fabric)

        checkpoint_path = get_checkpoint_path(config)
        start_epoch = 0
        if checkpoint_path and config.exp.resume_from_checkpoint:
            checkpoint = load_checkpoint(checkpoint_path, fabric)
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch'] + 1
            log.info(f"Resuming from epoch {start_epoch}")

        # Determine dataset type from config
        dataset_type = "linear"
        misc = {"dataset_type": dataset_type}
        
        # Collect all training initial conditions for LossVsICDistanceMetric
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
        
        # Initialize lists to accumulate validation data
        all_val_inputs = []
        all_val_outputs = []
        all_val_initial_conditions = []
        
        log.info("Beginning training loop")
        for epoch in tqdm(range(start_epoch, config.exp.epochs)):
            fabric.call("on_epoch_start")
            
            # Reset metrics at the start of each epoch
            if metrics is not None:
                for metric in metrics.metrics:
                    if hasattr(metric, 'reset'):
                        metric.reset()
            
            # Training phase
            model.train()
            running_loss = 0.0
            running_mae = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(train_dataloader):
                optimizer.zero_grad()
                
                reconstructed = model(batch.data)
                loss = loss_fn(reconstructed, batch.data)
                mae = mae_loss_fn(reconstructed, batch.data)
                
                fabric.backward(loss)
                optimizer.step()
                
                running_loss += loss.item()
                running_mae += mae.item()
                num_batches += 1

                if batch_idx % config.logging.interval == 0:
                    avg_loss = running_loss / num_batches
                    avg_mae = running_mae / num_batches
                    log_dict = {
                        "train/batch_loss": loss.item(),
                        "train/batch_avg_loss": avg_loss,
                        "train/batch_mae": mae.item(),
                        "train/batch_avg_mae": avg_mae,
                        "epoch": epoch,
                        "batch": batch_idx,
                        "lr": optimizer.param_groups[0]['lr']
                    }
                    fabric.log_dict(log_dict)

            # Training epoch metrics
            epoch_loss = running_loss / max(1, num_batches)
            epoch_mae = running_mae / max(1, num_batches)
            fabric.log_dict({
                "train/epoch_loss": epoch_loss,
                "train/epoch_mae": epoch_mae,
                "epoch": epoch
            })

            # Testing phase - accumulate validation data
            model.eval()
            test_loss = 0.0
            test_mae = 0.0
            test_num_batches = 0
            
            with torch.no_grad():
                for batch in test_dataloader:
                    reconstructed = model(batch.data)
                    loss = loss_fn(reconstructed, batch.data)
                    mae = mae_loss_fn(reconstructed, batch.data)
                    test_loss += loss.item()
                    test_mae += mae.item()
                    test_num_batches += 1

                    # Accumulate validation data for final plot
                    if epoch == config.exp.epochs - 1:  # Only in last epoch
                        all_val_inputs.append(batch.data.cpu())
                        all_val_outputs.append(reconstructed.cpu())
                        all_val_initial_conditions.append(batch.initial.cpu())

            # Test epoch metrics
            test_epoch_loss = test_loss / max(1, test_num_batches)
            test_epoch_mae = test_mae / max(1, test_num_batches)
            fabric.log_dict({
                "test/epoch_loss": test_epoch_loss,
                "test/epoch_mae": test_epoch_mae,
                "epoch": epoch
            })

            # Checkpointing
            if epoch % config.exp.checkpoint_freq == 0:
                save_checkpoint(
                    path=checkpoint_path,
                    state={
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'config': config
                    },
                    fabric=fabric
                )
            
            wandb.log({
                "train/epoch_loss": epoch_loss,
                "train/epoch_mae": epoch_mae,
                "test/epoch_loss": test_epoch_loss,
                "test/epoch_mae": test_epoch_mae,
                "epoch": epoch
            })
            fabric.call("on_epoch_end")
        
        # Final metric computation with accumulated validation data
        if all_val_inputs and metrics is not None:
            log.info("Computing final metrics with accumulated validation data")
            
            # Concatenate all validation data
            val_inputs = torch.cat(all_val_inputs, dim=0)
            val_outputs = torch.cat(all_val_outputs, dim=0)
            val_initial_conditions = torch.cat(all_val_initial_conditions, dim=0)
            
            log.info(f"Final validation set size: {len(val_inputs)} samples")
            
            # Register the accumulated validation data with metrics
            for metric in metrics.metrics:
                if hasattr(metric, 'reset'):
                    metric.reset()
                
                # Register the entire validation dataset
                metric.register_batch_input(val_inputs)
                metric.register_batch_output(val_outputs)
                metric.register_batch_misc({
                    'initial_conditions': val_initial_conditions,
                    'loss_fn': loss_fn
                })
            
            # Compute and log final metrics
            metrics.step()
            metrics.compute_and_log(fabric, log_prefix="final/", misc=misc)
        
        log.info("Training completed")