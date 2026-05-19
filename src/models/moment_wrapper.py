# models/moment_wrapper.py
import torch
import torch.nn as nn
from momentfm import MOMENTPipeline
from momentfm.utils.masking import Masking
from peft import LoraConfig, get_peft_model, TaskType



class MOMENTWrapper(nn.Module):
    def __init__(
        self,
        pretrained_model: str = "AutonLab/MOMENT-1-large",
        patch_len: int = 8,
        emb_dim: int = 1024,
        freeze_moment: bool = False,
        mode: str = "reconstruction",
        mask_ratio: float = 0.3,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        MOMENT wrapper for easy usage of the MOMENT time series foundation model.
        
        Args:
            pretrained_model: Name of pretrained MOMENT model
            patch_len: Length of time series patches
            emb_dim: Output embedding dimension
            freeze_moment: Whether to freeze MOMENT weights
            mode: Operation mode - "embedding" or "reconstruction"
            mask_ratio: Ratio of patches to mask during reconstruction training
            use_lora: Whether to use LoRA for parameter-efficient fine-tuning
            lora_rank: Rank for LoRA
            lora_alpha: Alpha parameter for LoRA
            lora_dropout: Dropout rate for LoRA
            device: Device to run the model on
        """
        super().__init__()
        self.patch_len = patch_len
        self.mode = mode
        self.mask_ratio = mask_ratio
        self.freeze_moment = freeze_moment
        self.use_lora = use_lora
        self.device = device
        
        # Load MOMENT pipeline with appropriate task
        task_name = "embedding" if mode == "embedding" else "reconstruction"
        self.moment_model = MOMENTPipeline.from_pretrained(
            pretrained_model,
            model_kwargs={'task_name': task_name}
        )
        self.moment_model.init()
        self.moment_model.to(device)
        
        # Apply LoRA if requested
        if use_lora:
            self._apply_lora(lora_rank, lora_alpha, lora_dropout)
        
        # Initialize masking for reconstruction training
        if mode == "reconstruction":
            self.mask_generator = Masking(mask_ratio=mask_ratio)
        
        # Freeze parameters if requested and not using LoRA
        if freeze_moment and not use_lora:
            for param in self.moment_model.parameters():
                param.requires_grad = False
    
    def _apply_lora(self, lora_rank, lora_alpha, lora_dropout):
        """Apply LoRA to the MOMENT model"""
        # Find target modules for LoRA
        target_modules = []
        for name, module in self.moment_model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)):
                target_modules.append(name.split('.')[-1])
        
        # Use unique layer names
        target_modules = list(set(target_modules))
        
        # If no layers found, use common defaults
        if not target_modules:
            target_modules = ["query", "key", "value", "dense", "output", "fc1", "fc2"]
        
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules
        )
        
        self.moment_model = get_peft_model(self.moment_model, lora_config)
        print("Applied LoRA to MOMENT model")
        print(f"Trainable parameters: {self.moment_model.print_trainable_parameters()}")
    
    def forward(self, x, input_mask=None, mask=None):
        """
        Forward pass through MOMENT.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, seq_len)
            input_mask: Optional mask for valid timesteps
            mask: Optional mask for patches during reconstruction
            
        Returns:
            Either embeddings or reconstructed tensor based on mode
        """
        # Create input_mask if not provided
        if input_mask is None:
            input_mask = torch.ones(x.size(0), x.size(2), device=self.device)
        
        # Get MOMENT outputs based on mode
        if self.mode == "embedding":
            outputs = self.moment_model(x_enc=x, input_mask=input_mask, reduction='none')
            return outputs.embeddings
        else:
            # For reconstruction, apply masking if training
            if self.training and mask is None:
                mask = self.mask_generator.generate_mask(
                    x=x, input_mask=input_mask
                ).to(x.device).long()
            
            outputs = self.moment_model(x_enc=x, input_mask=input_mask, mask=mask)
            
            # Return reconstruction
            if hasattr(outputs, 'reconstruction'):
                return outputs.reconstruction
            elif hasattr(outputs, 'reconstructions'):
                return outputs.reconstructions
            elif hasattr(outputs, 'pred'):
                return outputs.pred
            else:
                return outputs

    def impute(self, x, input_mask=None):
        """Impute missing values using MOMENT"""
        self.eval()
        with torch.no_grad():
            return self.forward(x, input_mask=input_mask)
    
    def get_embeddings(self, x, input_mask=None):
        """Get embeddings from MOMENT"""
        original_mode = self.mode
        if original_mode != "embedding":
            self.switch_mode("embedding")
        
        embeddings = self.forward(x, input_mask=input_mask)
        
        if original_mode != "embedding":
            self.switch_mode(original_mode)
        
        return embeddings
    
    def switch_mode(self, new_mode, mask_ratio=0.3, freeze_moment=None, use_lora=None):
        """Switch between embedding and reconstruction modes"""
        self.mode = new_mode
        self.mask_ratio = mask_ratio
        
        if freeze_moment is not None:
            self.freeze_moment = freeze_moment
        
        if use_lora is not None:
            self.use_lora = use_lora
        
        # Reinitialize the model with the new task
        task_name = "embedding" if new_mode == "embedding" else "reconstruction"
        self.moment_model = MOMENTPipeline.from_pretrained(
            self.moment_model.config._name_or_path,
            model_kwargs={'task_name': task_name}
        )
        self.moment_model.init()
        self.moment_model.to(self.device)
        
        # Apply LoRA if requested
        if self.use_lora:
            self._apply_lora(
                self.lora_config.r if hasattr(self, 'lora_config') else 8,
                self.lora_config.lora_alpha if hasattr(self, 'lora_config') else 16,
                self.lora_config.lora_dropout if hasattr(self, 'lora_config') else 0.1
            )
        
        # Set freezing based on mode
        if new_mode == "embedding" or self.freeze_moment:
            for param in self.moment_model.parameters():
                param.requires_grad = False
        else: 
            for param in self.moment_model.parameters():
                param.requires_grad = True
                
        # Initialize masking for reconstruction training
        if new_mode == "reconstruction":
            self.mask_generator = Masking(mask_ratio=mask_ratio)
    
    def fit(self, train_loader, val_loader=None, epochs=10, lr=1e-4, patience=5):
        """Fine-tune MOMENT on custom data"""
        # Set up optimizer - only train parameters that require gradients
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        if not trainable_params:
            print("No trainable parameters - model is frozen")
            return
        
        optimizer = torch.optim.Adam(trainable_params, lr=lr)
        criterion = torch.nn.MSELoss()
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            self.train()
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
                
                # Early stopping
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
            
            # Log progress
            if val_loader is not None:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
            else:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}")