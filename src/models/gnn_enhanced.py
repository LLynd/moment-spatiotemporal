import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedChannelGNN(nn.Module):
    def __init__(self, emb_dim=1024, num_channels=20, num_layers=4, 
                 hidden_dim=768, dropout=0.1, num_heads=8):
        """
        Enhanced GNN with attention mechanisms for modeling inter-channel relationships.
        """
        super().__init__()
        self.num_channels = num_channels
        self.emb_dim = emb_dim
        
        # Learnable adjacency matrix with residual connection
        self.adjacency = nn.Parameter(
            torch.eye(num_channels) + 0.1 * torch.randn(num_channels, num_channels)
        )
        
        # Multi-head attention for cross-channel relationships
        self.channel_attention = nn.MultiheadAttention(
            embed_dim=emb_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        
        # GNN layers with residual connections
        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = emb_dim if i == 0 else hidden_dim
            out_dim = emb_dim if i == num_layers - 1 else hidden_dim
            
            self.gnn_layers.append(
                EnhancedGNNLayer(in_dim, out_dim, dropout=dropout, residual=(i > 0))
            )
        
        # Layer normalization
        self.ln = nn.LayerNorm(emb_dim)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(emb_dim)
        )
        
    def forward(self, x):
        """
        Forward pass through the enhanced GNN.
        """
        batch_size, num_channels, num_patches, emb_dim = x.shape
        
        # Process each patch independently
        x_reshaped = x.permute(0, 2, 1, 3).reshape(-1, num_channels, emb_dim)
        
        # Apply channel attention
        attn_output, _ = self.channel_attention(x_reshaped, x_reshaped, x_reshaped)
        x_reshaped = x_reshaped + attn_output  # Residual connection
        
        # Normalized adjacency matrix
        adj = F.softmax(self.adjacency, dim=-1)
        
        # Apply GNN layers
        for layer in self.gnn_layers:
            x_reshaped = layer(adj, x_reshaped)
        
        # Apply layer norm and output projection
        x_reshaped = self.ln(x_reshaped)
        x_reshaped = self.output_proj(x_reshaped)
        
        # Reshape back to original dimensions
        x_out = x_reshaped.reshape(batch_size, num_patches, num_channels, -1)
        x_out = x_out.permute(0, 2, 1, 3)
        
        return x_out

class EnhancedGNNLayer(nn.Module):
    """Enhanced GNN layer with gated residual connections."""
    def __init__(self, in_dim, out_dim, dropout=0.1, residual=True):
        super().__init__()
        self.residual = residual and (in_dim == out_dim)
        
        self.linear = nn.Linear(in_dim, out_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)
        
        # Gated residual connection
        if self.residual:
            self.gate = nn.Parameter(torch.zeros(1))
        
    def forward(self, adj, x):
        residual = x if self.residual else 0
        
        # Graph convolution
        x = torch.einsum('ij,bjk->bik', adj, x)
        x = self.linear(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Gated residual connection and layer norm
        if self.residual:
            x = self.gate * x + (1 - self.gate) * residual
        x = self.layer_norm(x)
        
        return x