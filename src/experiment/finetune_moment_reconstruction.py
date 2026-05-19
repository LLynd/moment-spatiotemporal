# experiment/finetune_moment_imputation.py
import torch
import os
from omegaconf import DictConfig
from hydra.utils import instantiate
import utils
from metric.base import MetricsList
import logging
from utils.checkpointing import (
    get_checkpoint_path,
    save_checkpoint,
    load_checkpoint,
)
import wandb
from tqdm import tqdm
from dataset.linear import time_series_collate_fn
from loss.time_series_mae import TimeSeriesMAELoss
from momentfm.utils.masking import Masking

log = logging.getLogger(__name__)
torch.set_float32_matmul_precision("medium")

def get_fabric(config):
    """Instantiate Fabric object"""
    fabric = instantiate(config.fabric)
    fabric.seed_everything(config.exp.seed + fabric.global_rank)
    fabric.launch()
    return fabric

def get_model(config, fabric):
    """Instantiate MOMENT model for fine-tuning imputation"""
    model = instantiate(config.models)
    
    # Freeze all parameters if specified
    if config.models.freeze_moment:
        for name, param in model.named_parameters():
            param.requires_grad = False
        log.info("Frozen all MOMENT parameters")
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log.info(f"Trainable parameters: {trainable_params}/{total_params} ({trainable_params/total_params*100:.2f}%)")
    
    return fabric.setup_module(model)

def get_components(config, fabric, model):
    """Instantiate loss functions, optimizer, and mask generator"""
    loss_fn = instantiate(config.loss)
    loss_fn = fabric.setup(loss_fn)
    
    # Add MAE loss for logging
    mae_loss_fn = TimeSeriesMAELoss(
        reduce_time=config.loss.reduce_time,
        reduce_features=config.loss.reduce_features
    )
    mae_loss_fn = fabric.setup(mae_loss_fn)
    
    # Only optimize parameters that require gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    optimizer_class = instantiate(config.optimizer)
    optimizer = optimizer_class(trainable_params, lr=config.optimizer.lr)
    optimizer = fabric.setup_optimizers(optimizer)
    
    # Mask generator for imputation
    mask_generator = Masking(mask_ratio=config.models.mask_ratio)
    
    metrics = []
    for m in config.metric.values():
        metric = instantiate(m)
        metrics.append(metric)
    
    if metrics:
        metrics = MetricsList(metrics)
        metrics = fabric.setup(metrics)
    else:
        metrics = None
    
    return loss_fn, mae_loss_fn, optimizer, mask_generator, metrics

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

def run_training_epoch(model, dataloader, loss_fn, mae_loss_fn, optimizer, mask_generator, fabric, config, epoch, mode="train"):
    """Run a single training or validation epoch for imputation"""
    is_training = mode == "train"
    model.train() if is_training else model.eval()
    
    running_loss = 0.0
    running_mae = 0.0
    num_batches = 0
    
    # For accumulating validation data in the last epoch
    all_inputs = []
    all_outputs = []
    all_initial_conditions = []
    all_masks = []
    
    with torch.set_grad_enabled(is_training):
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"{mode.capitalize()} Epoch {epoch}")):
            if is_training:
                optimizer.zero_grad()
            
            # Get input data
            x = batch.data
            batch_size, n_channels, seq_len = x.shape
            
            # Reshape to [batch_size * n_channels, 1, seq_len]
            x_reshaped = x.reshape((-1, 1, seq_len))
            
            # Create input mask (all ones for fully observed data)
            input_mask = torch.ones(batch_size, seq_len, device=x.device)
            input_mask_reshaped = input_mask.repeat_interleave(n_channels, dim=0)
            
            # Generate random mask for patches
            mask = mask_generator.generate_mask(
                x=x_reshaped, input_mask=input_mask_reshaped
            ).to(x.device).long()
            
            # Forward pass
            reconstructed = model(x_reshaped, input_mask=input_mask_reshaped, mask=mask)
            
            # Calculate loss only on masked patches
            original = x_reshaped
            recon_loss = loss_fn(reconstructed, original)
            
            # Create observed mask (1 for observed, 0 for masked)
            observed_mask = input_mask_reshaped * (1 - mask)
            
            # Calculate masked loss
            masked_loss = observed_mask * recon_loss
            loss = masked_loss.nansum() / (observed_mask.nansum() + 1e-7)
            
            # Calculate MAE for logging
            mae = mae_loss_fn(reconstructed, original)
            masked_mae = (observed_mask * mae).nansum() / (observed_mask.nansum() + 1e-7)
            
            if is_training:
                fabric.backward(loss)
                optimizer.step()
            
            # Update running metrics
            running_loss += loss.item()
            running_mae += masked_mae.item()
            num_batches += 1
            
            # Log batch metrics during training
            if is_training and batch_idx % config.logging.interval == 0:
                avg_loss = running_loss / num_batches
                avg_mae = running_mae / num_batches
                
                log_dict = {
                    f"{mode}/batch_loss": loss.item(),
                    f"{mode}/batch_avg_loss": avg_loss,
                    f"{mode}/batch_mae": masked_mae.item(),
                    f"{mode}/batch_avg_mae": avg_mae,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "lr": optimizer.param_groups[0]['lr'] if is_training else 0
                }
                fabric.log_dict(log_dict)
            
            # Accumulate validation data for final metrics in last epoch
            if not is_training and epoch == config.exp.epochs - 1:
                all_inputs.append(batch.data.cpu())
                all_outputs.append(reconstructed.reshape(batch_size, n_channels, seq_len).cpu())
                all_initial_conditions.append(batch.initial.cpu())
                all_masks.append(mask.reshape(batch_size, n_channels, seq_len).cpu())
    
    # Calculate epoch metrics
    epoch_loss = running_loss / max(1, num_batches)
    epoch_mae = running_mae / max(1, num_batches)
    
    # Return accumulated data for validation in last epoch
    accumulated_data = None
    if not is_training and epoch == config.exp.epochs - 1:
        accumulated_data = {
            "inputs": torch.cat(all_inputs, dim=0) if all_inputs else None,
            "outputs": torch.cat(all_outputs, dim=0) if all_outputs else None,
            "initial_conditions": torch.cat(all_initial_conditions, dim=0) if all_initial_conditions else None,
            "masks": torch.cat(all_masks, dim=0) if all_masks else None
        }
    
    return epoch_loss, epoch_mae, accumulated_data

def run(config: DictConfig):
    log.info("Running MOMENT imputation fine-tuning")
    fabric = get_fabric(config)
    utils.hydra.preprocess_config(config)
    utils.wandb.setup_wandb(config)

    with fabric.init_tensor():
        log.info("Initializing model")
        model = get_model(config, fabric)
        log.info("Initializing components")
        loss_fn, mae_loss_fn, optimizer, mask_generator, metrics = get_components(config, fabric, model)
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
        
        log.info("Beginning training loop")
        for epoch in range(start_epoch, config.exp.epochs):
            fabric.call("on_epoch_start")
            
            # Reset metrics at the start of each epoch
            if metrics is not None:
                for metric in metrics.metrics:
                    if hasattr(metric, 'reset'):
                        metric.reset()
            
            # Training phase
            train_loss, train_mae, _ = run_training_epoch(
                model, train_dataloader, loss_fn, mae_loss_fn, optimizer, mask_generator,
                fabric, config, epoch, mode="train"
            )
            
            # Log training epoch metrics
            fabric.log_dict({
                "train/epoch_loss": train_loss,
                "train/epoch_mae": train_mae,
                "epoch": epoch
            })
            
            # Testing phase
            test_loss, test_mae, accumulated_data = run_training_epoch(
                model, test_dataloader, loss_fn, mae_loss_fn, optimizer, mask_generator,
                fabric, config, epoch, mode="test"
            )
            
            # Log test epoch metrics
            fabric.log_dict({
                "test/epoch_loss": test_loss,
                "test/epoch_mae": test_mae,
                "epoch": epoch
            })
            
            # WandB logging
            wandb.log({
                "train/epoch_loss": train_loss,
                "train/epoch_mae": train_mae,
                "test/epoch_loss": test_loss,
                "test/epoch_mae": test_mae,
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
            
            fabric.call("on_epoch_end")
        
        # Final metric computation with accumulated validation data
        if accumulated_data is not None and metrics is not None:
            log.info("Computing final metrics with accumulated validation data")
            
            val_inputs = accumulated_data["inputs"]
            val_outputs = accumulated_data["outputs"]
            val_initial_conditions = accumulated_data["initial_conditions"]
            val_masks = accumulated_data["masks"]
            
            if val_inputs is not None:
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
                        'loss_fn': loss_fn,
                        'masks': val_masks
                    })
                
                # Compute and log final metrics
                metrics.step()
                metrics.compute_and_log(fabric, log_prefix="final/", misc=misc)
        
        log.info("Fine-tuning completed")