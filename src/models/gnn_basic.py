import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelGCN(nn.Module):
    def __init__(self, patch_len=8, hidden_dim=128, emb_dim=1024, num_channels=20):
        """
        Graph Neural Network for channel relationships in time series.
        
        Args:
            patch_len: Length of time series patches
            hidden_dim: Hidden dimension size
            emb_dim: Output embedding dimension
            num_channels: Number of channels in the time series
        """
        super().__init__()
        self.num_channels = num_channels
        
        # Node projection
        self.node_proj = nn.Sequential(
            nn.Linear(patch_len, hidden_dim),
            nn.ReLU()
        )
        
        # Learnable adjacency matrix
        self.adjacency = nn.Parameter(
            torch.eye(num_channels) + 0.1 * torch.randn(num_channels, num_channels)
        )
        
        # GCN layers
        self.gcn = nn.Sequential(
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )
        
    def forward(self, x):
        """
        Forward pass through the GNN.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, num_patches, patch_len)
            
        Returns:
            Output tensor of shape (batch_size, num_channels, num_patches, emb_dim)
        """
        batch_size, num_channels, num_patches, patch_len = x.shape
        
        # Reshape to combine batch and patches dimensions
        x_reshaped = x.permute(0, 2, 1, 3).reshape(-1, num_channels, patch_len)
        
        # Project nodes
        x_proj = self.node_proj(x_reshaped)
        
        # Apply learned adjacency matrix
        adj = F.softmax(self.adjacency, dim=-1)
        x_gcn = torch.einsum('ij,bjk->bik', adj, x_proj)
        
        # Apply GCN
        x_out = self.gcn(x_gcn)
        
        # Reshape back to original dimensions
        x_out = x_out.reshape(batch_size, num_patches, num_channels, -1)
        x_out = x_out.permute(0, 2, 1, 3)
        
        return x_out