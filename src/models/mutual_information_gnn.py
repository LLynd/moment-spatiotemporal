import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import entropy

class MutualInformationChannelGCN(nn.Module):
    def __init__(self, patch_len=8, hidden_dim=128, emb_dim=1024, num_channels=20, 
                 mi_temperature=0.1, learnable_edges=True, mi_bins=20):
        """
        Graph Neural Network for channel relationships in time series with mutual information prior.
        
        Args:
            patch_len: Length of time series patches
            hidden_dim: Hidden dimension size
            emb_dim: Output embedding dimension
            num_channels: Number of channels in the time series
            mi_temperature: Temperature for softmax over MI edges
            learnable_edges: Whether to learn adjustments to MI-based edges
            mi_bins: Number of bins for MI calculation (for continuous data)
        """
        super().__init__()
        self.num_channels = num_channels
        self.mi_temperature = mi_temperature
        self.learnable_edges = learnable_edges
        self.mi_bins = mi_bins
        
        # Node projection - projects each patch to hidden dimension
        self.node_proj = nn.Sequential(
            nn.Linear(patch_len, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        # Learnable adjacency matrix adjustment
        if learnable_edges:
            self.edge_adjustment = nn.Parameter(
                0.1 * torch.randn(num_channels, num_channels)
            )
            # Initialize self-connections stronger
            with torch.no_grad():
                self.edge_adjustment += torch.eye(num_channels) * 0.5
        
        # GCN layers
        self.gcn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ) for _ in range(2)
        ])
        
        # Final projection to embedding dimension
        self.final_proj = nn.Linear(hidden_dim, emb_dim)
        
        # Batch norm for stability
        self.batch_norm = nn.BatchNorm1d(num_channels)
        
    def compute_mutual_information(self, x):
        """
        Compute mutual information matrix between channels.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, num_patches, patch_len)
            
        Returns:
            MI_matrix: Mutual information matrix of shape (num_channels, num_channels)
        """
        batch_size, num_channels, num_patches, patch_len = x.shape
        
        # Reshape to (batch_size * num_patches, num_channels, patch_len)
        x_reshaped = x.permute(0, 2, 1, 3).reshape(-1, num_channels, patch_len)
        
        # Compute MI matrix
        MI_matrix = torch.zeros(num_channels, num_channels, device=x.device)
        
        for i in range(num_channels):
            for j in range(num_channels):
                if i == j:
                    # Self-connection - high MI
                    MI_matrix[i, j] = 1.0
                else:
                    # Flatten the patches for channels i and j
                    channel_i = x_reshaped[:, i, :].reshape(-1).detach().cpu().numpy()
                    channel_j = x_reshaped[:, j, :].reshape(-1).detach().cpu().numpy()
                    
                    # Discretize continuous values for MI calculation
                    channel_i_binned = np.digitize(channel_i, np.linspace(channel_i.min(), channel_i.max(), self.mi_bins))
                    channel_j_binned = np.digitize(channel_j, np.linspace(channel_j.min(), channel_j.max(), self.mi_bins))
                    
                    # Compute joint and marginal distributions
                    p_ij, _, _ = np.histogram2d(channel_i_binned, channel_j_binned, bins=self.mi_bins, density=True)
                    p_i = np.sum(p_ij, axis=1)
                    p_j = np.sum(p_ij, axis=0)
                    
                    # Compute mutual information
                    mi_val = 0.0
                    for idx_i in range(self.mi_bins):
                        for idx_j in range(self.mi_bins):
                            if p_ij[idx_i, idx_j] > 0 and p_i[idx_i] > 0 and p_j[idx_j] > 0:
                                mi_val += p_ij[idx_i, idx_j] * np.log(p_ij[idx_i, idx_j] / (p_i[idx_i] * p_j[idx_j]))
                    
                    MI_matrix[i, j] = float(mi_val)
        
        return MI_matrix
    
    def build_adjacency_matrix(self, x):
        """
        Build adjacency matrix using mutual information as prior.
        
        Args:
            x: Input tensor for computing MI
            
        Returns:
            adj: Normalized adjacency matrix of shape (num_channels, num_channels)
        """
        # Compute mutual information matrix
        MI_matrix = self.compute_mutual_information(x)
        
        # Normalize MI matrix to [0, 1]
        if MI_matrix.max() > MI_matrix.min():
            MI_normalized = (MI_matrix - MI_matrix.min()) / (MI_matrix.max() - MI_matrix.min())
        else:
            MI_normalized = MI_matrix
            
        # Apply temperature scaling and softmax
        MI_scaled = MI_normalized / self.mi_temperature
        
        if self.learnable_edges:
            # Combine MI prior with learnable adjustments
            adj_logits = MI_scaled + self.edge_adjustment
        else:
            adj_logits = MI_scaled
            
        # Apply softmax to get normalized attention weights
        adj = F.softmax(adj_logits, dim=-1)
        
        return adj, MI_normalized
    
    def forward(self, x, return_mi=False):
        """
        Forward pass through the GNN.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, num_patches, patch_len)
            return_mi: Whether to return mutual information matrix
            
        Returns:
            x_out: Output tensor of shape (batch_size, num_channels, num_patches, emb_dim)
            mi_matrix: Mutual information matrix (if return_mi=True)
        """
        batch_size, num_channels, num_patches, patch_len = x.shape
        
        # Build adjacency matrix with MI prior
        adj, mi_matrix = self.build_adjacency_matrix(x)
        
        # Reshape to combine batch and patches dimensions
        x_reshaped = x.permute(0, 2, 1, 3).reshape(-1, num_channels, patch_len)
        
        # Project nodes
        x_proj = self.node_proj(x_reshaped)  # (batch*patches, num_channels, hidden_dim)
        
        # Apply graph convolution with MI-based adjacency
        x_gcn = torch.einsum('ij,bjk->bik', adj, x_proj)
        
        # Apply multiple GCN layers with residual connections
        x_residual = x_gcn
        for gcn_layer in self.gcn_layers:
            x_gcn = gcn_layer(x_gcn)
            x_gcn = x_gcn + x_residual  # Residual connection
            x_residual = x_gcn
        
        # Apply batch norm
        x_gcn = self.batch_norm(x_gcn)
        
        # Final projection
        x_out = self.final_proj(x_gcn)
        
        # Reshape back to original dimensions
        x_out = x_out.reshape(batch_size, num_patches, num_channels, -1)
        x_out = x_out.permute(0, 2, 1, 3)
        
        if return_mi:
            return x_out, mi_matrix
        return x_out


class FastMutualInformationChannelGCN(nn.Module):
    """
    Faster version that approximates MI computation and can handle larger channel counts.
    """
    def __init__(self, patch_len=8, hidden_dim=128, emb_dim=1024, num_channels=20,
                 mi_temperature=0.1, learnable_edges=True, mi_approximation=True):
        super().__init__()
        self.num_channels = num_channels
        self.mi_temperature = mi_temperature
        self.learnable_edges = learnable_edges
        self.mi_approximation = mi_approximation
        
        # Node projection
        self.node_proj = nn.Sequential(
            nn.Linear(patch_len, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        # Learnable MI approximation network
        if mi_approximation:
            self.mi_approximator = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()  # Output between 0 and 1
            )
        
        # Learnable adjacency adjustment
        if learnable_edges:
            self.edge_adjustment = nn.Parameter(
                0.1 * torch.randn(num_channels, num_channels)
            )
            with torch.no_grad():
                self.edge_adjustment += torch.eye(num_channels) * 0.5
        
        # GCN layers
        self.gcn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ) for _ in range(2)
        ])
        
        self.final_proj = nn.Linear(hidden_dim, emb_dim)
        self.batch_norm = nn.BatchNorm1d(num_channels)
    
    def approximate_mutual_information(self, x_proj):
        """
        Approximate MI using a neural network instead of exact computation.
        
        Args:
            x_proj: Projected node features of shape (batch*patches, num_channels, hidden_dim)
            
        Returns:
            MI_matrix: Approximated MI matrix of shape (num_channels, num_channels)
        """
        batch_patches, num_channels, hidden_dim = x_proj.shape
        MI_matrix = torch.eye(num_channels, device=x_proj.device)  # Start with self-connections
        
        # Sample a subset of patches for efficiency
        max_samples = min(1000, batch_patches)
        sample_indices = torch.randperm(batch_patches)[:max_samples]
        x_sampled = x_proj[sample_indices]
        
        for i in range(num_channels):
            for j in range(i+1, num_channels):  # Only compute upper triangle
                # Concatenate features from both channels
                pair_features = torch.cat([
                    x_sampled[:, i, :], 
                    x_sampled[:, j, :]
                ], dim=-1)
                
                # Use neural network to approximate MI
                mi_score = self.mi_approximator(pair_features).mean()
                
                MI_matrix[i, j] = mi_score
                MI_matrix[j, i] = mi_score  # Symmetric
        
        return MI_matrix
    
    def build_adjacency_matrix(self, x_proj):
        """Build adjacency matrix using approximated MI."""
        if self.mi_approximation:
            MI_matrix = self.approximate_mutual_information(x_proj)
        else:
            # Fall back to exact computation (slower)
            # This would need the original x tensor
            pass
        
        # Normalize and apply temperature
        MI_normalized = (MI_matrix - MI_matrix.min()) / (MI_matrix.max() - MI_matrix.min() + 1e-8)
        MI_scaled = MI_normalized / self.mi_temperature
        
        if self.learnable_edges:
            adj_logits = MI_scaled + self.edge_adjustment
        else:
            adj_logits = MI_scaled
            
        adj = F.softmax(adj_logits, dim=-1)
        return adj, MI_normalized
    
    def forward(self, x, return_mi=False):
        batch_size, num_channels, num_patches, patch_len = x.shape
        
        # Reshape and project
        x_reshaped = x.permute(0, 2, 1, 3).reshape(-1, num_channels, patch_len)
        x_proj = self.node_proj(x_reshaped)
        
        # Build adjacency
        adj, mi_matrix = self.build_adjacency_matrix(x_proj)
        
        # Apply graph convolution
        x_gcn = torch.einsum('ij,bjk->bik', adj, x_proj)
        
        # GCN layers with residuals
        x_residual = x_gcn
        for gcn_layer in self.gcn_layers:
            x_gcn = gcn_layer(x_gcn)
            x_gcn = x_gcn + x_residual
            x_residual = x_gcn
        
        x_gcn = self.batch_norm(x_gcn)
        x_out = self.final_proj(x_gcn)
        
        # Reshape back
        x_out = x_out.reshape(batch_size, num_patches, num_channels, -1)
        x_out = x_out.permute(0, 2, 1, 3)
        
        if return_mi:
            return x_out, mi_matrix
        return x_out