import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, Union
from momentfm import MOMENTPipeline
from momentfm.utils.masking import Masking



class MOMENTWrapper(nn.Module):
    def __init__(
        self,
        pretrained_model: str = "AutonLab/MOMENT-1-large",
        patch_len: int = 8,
        freeze_encoder: bool = False,
        mask_ratio: float = 0.3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        MOMENT wrapper for time series imputation.
        
        Args:
            pretrained_model: Name of pretrained MOMENT model
            patch_len: Length of time series patches
            freeze_encoder: Whether to freeze the encoder weights
            mask_ratio: Ratio of patches to mask during training
            device: Device to run the model on
        """
        super().__init__()
        self.patch_len = patch_len
        self.mask_ratio = mask_ratio
        self.freeze_encoder = freeze_encoder
        self.device = device
        
        # Load MOMENT pipeline for reconstruction
        self.model = MOMENTPipeline.from_pretrained(
            pretrained_model,
            model_kwargs={'task_name': 'reconstruction'}
        )
        self.model.init()
        self.model.to(device)
        
        # Initialize masking
        self.mask_generator = Masking(mask_ratio=mask_ratio)
        
        # Freeze encoder if requested
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False
        
    def forward(
            self, 
            x: torch.Tensor, 
            mask: Optional[torch.Tensor] = None,
            input_mask: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
        """
        Forward pass for imputation.
        
        Args:
            x: Input tensor of shape (batch_size, n_channels, seq_len)
            mask: Boolean mask indicating missing values (1=observed, 0=missing)
            input_mask: Optional mask for valid timesteps
            
        Returns:
            Reconstructed tensor of same shape as input
        """
        batch_size, n_channels, seq_len = x.shape
        
        # Reshape to [batch_size * n_channels, 1, seq_len] for MOMENT
        x_reshaped = x.reshape(-1, 1, seq_len)
        
        # Create input_mask if not provided
        if input_mask is None:
            input_mask = torch.ones(batch_size, seq_len, device=self.device)
        
        # Repeat input_mask for each channel
        input_mask_reshaped = input_mask.repeat_interleave(n_channels, dim=0)
        
        # Generate mask for training or use provided mask
        if mask is None and self.training:
            # Generate random mask for training
            mask_reshaped = self.mask_generator.generate_mask(
                x=x_reshaped, 
                input_mask=input_mask_reshaped
            ).to(self.device).long()
        elif mask is not None:
            # Use provided mask, reshape to match input
            mask_reshaped = mask.reshape(-1, 1, seq_len)
        else:
            # For evaluation without mask, use all ones (no masking)
            mask_reshaped = torch.ones_like(x_reshaped, device=self.device)
        
        # Ensure mask has the correct shape for RevIN
        # RevIN expects mask to be (batch_size, n_channels, seq_len) or (batch_size, seq_len)
        # Since we have reshaped to (batch_size * n_channels, 1, seq_len), we need to adjust
        if mask_reshaped.dim() == 3 and mask_reshaped.size(1) == 1:
            # Squeeze the channel dimension for RevIN compatibility
            mask_for_revin = mask_reshaped.squeeze(1)
        else:
            mask_for_revin = mask_reshaped
        
        # Forward pass through MOMENT with properly shaped mask
        output = self.model(
            x_enc=x_reshaped, 
            input_mask=input_mask_reshaped, 
            mask=mask_for_revin
        )
        
        # Get reconstruction and reshape back to original shape
        reconstruction = output.reconstruction
        reconstruction = reconstruction.reshape(batch_size, n_channels, seq_len)
        
        return reconstruction
    
    def impute(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None,
        input_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Impute missing values in the input time series.
        
        Args:
            x: Input tensor with missing values
            mask: Boolean mask indicating missing values (1=observed, 0=missing)
            input_mask: Optional mask for valid timesteps
            
        Returns:
            Imputed time series
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x, mask, input_mask)
    
    def fit(
        self, 
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        optimizer: torch.optim.Optimizer = None,
        criterion: torch.nn.Module = None,
        epochs: int = 10,
        patience: int = 5,
        verbose: bool = True
    ) -> dict:
        """
        Fine-tune the model on a dataset.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: Optional DataLoader for validation data
            optimizer: Optimizer to use (default: Adam)
            criterion: Loss function (default: MSELoss)
            epochs: Number of training epochs
            patience: Early stopping patience
            verbose: Whether to print progress
            
        Returns:
            Training history
        """
        self.train()
        
        # Default optimizer and loss
        if optimizer is None:
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, self.parameters()), 
                lr=1e-4
            )
        
        if criterion is None:
            criterion = torch.nn.MSELoss()
        
        history = {'train_loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            train_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                
                # Handle different batch formats
                if isinstance(batch, (list, tuple)):
                    x = batch[0]
                else:
                    x = batch
                
                x = x.to(self.device)
                
                # Forward pass with random masking
                reconstructed = self.forward(x)
                
                # Compute loss
                loss = criterion(reconstructed, x)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            history['train_loss'].append(avg_train_loss)
            
            # Validation
            if val_loader is not None:
                val_loss = 0.0
                self.eval()
                with torch.no_grad():
                    for batch in val_loader:
                        if isinstance(batch, (list, tuple)):
                            x = batch[0]
                        else:
                            x = batch
                        
                        x = x.to(self.device)
                        reconstructed = self.forward(x)
                        loss = criterion(reconstructed, x)
                        val_loss += loss.item()
                
                avg_val_loss = val_loss / len(val_loader)
                history['val_loss'].append(avg_val_loss)
                
                # Early stopping
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    # Save best model
                    best_model_state = self.state_dict()
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        # Load best model
                        self.load_state_dict(best_model_state)
                        break
                
                self.train()
            
            if verbose:
                if val_loader is not None:
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}")
        
        return history