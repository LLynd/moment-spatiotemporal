import torch
import torch.nn as nn
from momentfm import MOMENTPipeline
from momentfm.utils.masking import Masking
from peft import LoraConfig, get_peft_model, TaskType


class MOMENTWrapper(nn.Module):
    def __init__(self, 
                 pretrained_model: str = "AutonLab/MOMENT-1-large", 
                 patch_len: int = 8, 
                 emb_dim: int = 1024):
        super().__init__()
        self.moment_model = MOMENTPipeline.from_pretrained(
            pretrained_model,
            model_kwargs={
                'task_name': 'embedding',
                'n_channels': 2
            }
        )
        self.moment_model.init()
        self.patch_len = patch_len
        self.emb_dim = emb_dim
        
        # Freeze MOMENT weights
        for param in self.moment_model.parameters():
            param.requires_grad = False
    
    def preprocess_batch(self, x):
        # x shape: (batch_size, num_channels, seq_len)
        batch_size, num_channels, seq_len = x.shape
        x_reshaped = x.reshape((-1, 1, seq_len))
        return x_reshaped
     
    def forward(self, x, input_mask=None):
        """
        Args:
            x: Input tensor of shape (batch_size, num_channels, seq_len)
            input_mask: Optional mask for valid timesteps
            
        Returns:
            Embeddings of shape (batch_size, num_patches, emb_dim)
        """
        if input_mask is None:
            input_mask = torch.ones(x.size(0), x.size(2), device=x.device)
        
        outputs = self.moment_model(x_enc=x, input_mask=input_mask)
        return outputs.embeddings
    
    def get_embedding_dim(self):
        return self.moment_model.config.d_model
    
    
    
    
class MOMENTReconstructor(nn.Module):
    def __init__(
        self,
        pretrained_model: str = "AutonLab/MOMENT-1-large",
        patch_len: int = 8,
        emb_dim: int = 1024,
        freeze_moment: bool = False,  # Changed default to False for fine-tuning
        mode: str = "reconstruction",  # Default to reconstruction for fine-tuning
        mask_ratio: float = 0.3  # For reconstruction fine-tuning
    ):
        """
        Initialize the MOMENT reconstructor with two modes.
        
        Args:
            pretrained_model: Name of pretrained MOMENT model
            patch_len: Length of time series patches
            emb_dim: Output embedding dimension
            freeze_moment: Whether to freeze MOMENT weights (for embedding mode)
            mode: Operation mode - "embedding" or "reconstruction"
            mask_ratio: Ratio of patches to mask during reconstruction training
        """
        super().__init__()
        self.patch_len = patch_len
        self.mode = mode
        self.mask_ratio = mask_ratio
        self.freeze_moment = freeze_moment
        
        # Load MOMENT pipeline with appropriate task
        task_name = "embedding" if mode == "embedding" else "reconstruction"
        self.moment_model = MOMENTPipeline.from_pretrained(
            pretrained_model,
            model_kwargs={
                'task_name': task_name,
                'n_channels': 2
            }
        )
        self.moment_model.init()
        
        # Set freezing based on mode and freeze_moment parameter
        if mode == "embedding" or freeze_moment:
            for param in self.moment_model.parameters():
                param.requires_grad = False
        else:
            for param in self.moment_model.parameters():
                param.requires_grad = True
        
        # Initialize masking for reconstruction training
        if mode == "reconstruction":
            self.mask_generator = Masking(mask_ratio=mask_ratio)
        
    def forward(self, x, input_mask=None, mask=None):
        """
        Args:
            x: Input tensor of shape (batch_size, num_channels, seq_len)
            input_mask: Optional mask for valid timesteps
            mask: Optional mask for patches during reconstruction
            
        Returns:
            Either embeddings or reconstructed tensor based on mode
        """
        # Create input_mask if not provided (all ones)
        if input_mask is None:
            input_mask = torch.ones(x.size(0), x.size(2), device=x.device)
        
        # Get MOMENT outputs based on mode
        if self.mode == "embedding":
            outputs = self.moment_model(x_enc=x, input_mask=input_mask)
            return outputs.embeddings
        else:
            # For reconstruction, apply masking if training
            if self.training and mask is None:
                # Generate mask for reconstruction training
                mask = self.mask_generator.generate_mask(
                    x=x, input_mask=input_mask
                ).to(x.device).long()
            
            outputs = self.moment_model(x_enc=x, input_mask=input_mask, mask=mask)
            
            # Debug: Check output structure
            if not hasattr(self, '_debug_printed'):
                print(f"MOMENT output type: {type(outputs)}")
                print(f"MOMENT output attributes: {dir(outputs)}")
                self._debug_printed = True
            
            # Try different possible attribute names for reconstruction output
            if hasattr(outputs, 'reconstruction'):
                return outputs.reconstruction
            elif hasattr(outputs, 'reconstructions'):
                return outputs.reconstructions
            elif hasattr(outputs, 'pred'):
                return outputs.pred
            elif hasattr(outputs, 'preds'):
                return outputs.preds
            elif hasattr(outputs, 'output'):
                return outputs.output
            else:
                # If we can't find the reconstruction, try to access the first element
                try:
                    return outputs[0]
                except (TypeError, IndexError):
                    # As a last resort, return the outputs as-is
                    return outputs

    def switch_mode(self, new_mode: str, mask_ratio: float = 0.3, freeze_moment: bool = None):
        """Switch between embedding and reconstruction modes"""
        self.mode = new_mode
        self.mask_ratio = mask_ratio
        
        if freeze_moment is not None:
            self.freeze_moment = freeze_moment
        
        # Reinitialize the model with the new task
        task_name = "embedding" if new_mode == "embedding" else "reconstruction"
        self.moment_model = MOMENTPipeline.from_pretrained(
            self.moment_model.config._name_or_path,
            model_kwargs={
                'task_name': task_name,
                'n_channels': 2
            }
        )
        self.moment_model.init()
        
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