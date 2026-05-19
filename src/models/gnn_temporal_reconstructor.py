import torch
import torch.nn as nn

class GNNTemporalReconstructor(nn.Module):
    """
    Reconstruction head specifically designed for GNN embeddings.
    Uses temporal convolution to reconstruct time series from patch embeddings.
    """
    def __init__(self, emb_dim=1024, patch_len=8, num_channels=20, 
                 hidden_dims=[512, 256], dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.num_channels = num_channels
        
        # Temporal convolution layers
        layers = []
        prev_dim = emb_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Conv1d(prev_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                # Use InstanceNorm1d instead of LayerNorm for variable-length sequences
                nn.InstanceNorm1d(hidden_dim, affine=True)
            ])
            prev_dim = hidden_dim
            
        # Final reconstruction layer
        layers.append(nn.Conv1d(prev_dim, patch_len, kernel_size=3, padding=1))
        
        self.temporal_conv = nn.Sequential(*layers)
        
    def forward(self, x):
        batch_size, num_channels, num_patches, emb_dim = x.shape
        
        # Process each channel independently
        x_reshaped = x.reshape(-1, num_patches, emb_dim)
        x_reshaped = x_reshaped.transpose(1, 2)
        
        # Apply temporal convolution
        recon_patches = self.temporal_conv(x_reshaped)
        recon_patches = recon_patches.transpose(1, 2)
        
        # Reshape back to original dimensions
        recon_patches = recon_patches.reshape(batch_size, num_channels, num_patches, self.patch_len)
        
        return recon_patches