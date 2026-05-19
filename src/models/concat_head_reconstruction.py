# models/modular_reconstructor.py
import torch
import torch.nn as nn
from omegaconf import DictConfig
from hydra.utils import instantiate

class FusionProjection(nn.Module):
    def __init__(self, input_dim=2048, output_dim=1024, hidden_dim=None, dropout_rate=0.1):
        """
        Fusion projection head for combining embeddings from multiple networks.
        
        Args:
            input_dim: Input dimension (sum of all embedding dimensions)
            output_dim: Output dimension after fusion
            hidden_dim: Optional hidden dimension
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        layers = []
        if hidden_dim is not None:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, output_dim)
            ])
        else:
            layers.extend([
                nn.Linear(input_dim, output_dim),
                nn.ReLU(),
                nn.LayerNorm(output_dim)
            ])
            
        self.proj = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.proj(x)

class ReconstructionMLP(nn.Module):
    def __init__(self, input_dim=1024, output_dim=8, hidden_dims=[512], dropout_rate=0.1):
        """
        MLP for reconstructing time series patches.
        
        Args:
            input_dim: Input dimension
            output_dim: Output dimension (patch length)
            hidden_dims: List of hidden dimensions
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
            
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.mlp(x)

class ModularReconstructor(nn.Module):
    def __init__(
        self,
        networks: DictConfig,
        fusion: DictConfig,
        reconstruction_head: DictConfig,
        patch_len: int = 8,
        use_patching: bool = True,
        use_revin: bool = True,
    ):
        """
        Modular reconstruction head that can work with different subnetworks.
        
        Args:
            networks: Hydra config for instantiating networks
            fusion: Hydra config for instantiating fusion module
            reconstruction_head: Hydra config for instantiating reconstruction head
            patch_len: Length of time series patches
            use_patching: Whether to use patching
            use_revin: Whether to use reversible instance normalization
        """
        super().__init__()
        self.patch_len = patch_len
        self.use_patching = use_patching
        self.use_revin = use_revin
        
        # Instantiate networks
        self.networks = nn.ModuleDict()
        self.network_output_dims = {}
        
        for name, network_config in networks.items():
            # Instantiate the network from its config
            network = network_config
            self.networks[name] = network
            
            # Store output dimensions for fusion
            if hasattr(network, 'get_output_dim'):
                self.network_output_dims[name] = network.get_output_dim()
            else:
                # Default to a reasonable dimension if not specified
                self.network_output_dims[name] = getattr(network_config, 'output_dim', 1024)
        
        # Calculate total input dimension for fusion
        total_input_dim = sum(self.network_output_dims.values())
        
        # Update fusion config with correct input dimension and instantiate
        #fusion_dict = dict(fusion)
        #fusion_dict['input_dim'] = total_input_dim
        #fusion_config = DictConfig(fusion_dict)
        self.fusion = fusion
        
        # Instantiate reconstruction head
        self.reconstruction_head = reconstruction_head
        
        # Learnable scaling factors for each network
        self.network_weights = nn.ParameterDict({
            name: nn.Parameter(torch.ones(1)) for name in networks.keys()
        })
    
    def forward(self, x):
        """
        Forward pass through the modular reconstructor.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, seq_len)
            
        Returns:
            Reconstructed tensor of same shape as input
            reg_loss: Regularization loss from subnetworks
        """
        batch_size, num_channels, seq_len = x.shape
        
        # Normalize input if available and requested
        network_input = x
        if self.use_revin and hasattr(self, 'normalize'):
            network_input = self.normalize(x)
        
        # Create patches if requested
        if self.use_patching:
            # Ensure sequence length is divisible by patch length
            if seq_len % self.patch_len != 0:
                # Truncate or pad to make divisible
                new_seq_len = (seq_len // self.patch_len) * self.patch_len
                network_input = network_input[:, :, :new_seq_len]
                seq_len = new_seq_len
                
            network_input = network_input.unfold(-1, self.patch_len, self.patch_len)
            batch_size, num_channels, num_patches, _ = network_input.shape
        else:
            num_patches = 1
            network_input = network_input.unsqueeze(2)  # Add patch dimension
        
        # Get embeddings from all networks
        embeddings = {}
        total_reg_loss = 0
        
        for name, network in self.networks.items():
            # Get embeddings from network
            if hasattr(network, 'get_embeddings'):
                network_output = network.get_embeddings(x) #moment does its own embeddings and normalization
            else:
                network_output = network(network_input)
            
            # Handle networks that return both output and regularization loss
            if isinstance(network_output, tuple):
                network_emb, reg_loss = network_output
                total_reg_loss += reg_loss * self.network_weights[name]
            else:
                network_emb = network_output
            
            #print(name, network_emb.shape)
            # Reshape embeddings to match patch structure if needed
            if network_emb.dim() == 2:  # (batch_size, emb_dim)
                network_emb = network_emb.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, emb_dim)
                network_emb = network_emb.expand(batch_size, num_channels, num_patches, -1)
            elif network_emb.dim() == 3:  # (batch_size, num_channels, emb_dim)
                network_emb = network_emb.unsqueeze(2)  # (batch_size, num_channels, 1, emb_dim)
                network_emb = network_emb.expand(-1, -1, num_patches, -1)
            elif network_emb.dim() == 4:  # (batch_size, num_channels, num_patches, emb_dim)
                # Already in the correct format
                pass
            else:
                raise ValueError(f"Unexpected embedding shape from network {name}: {network_emb.shape}")
            
            embeddings[name] = network_emb
        
        # Combine embeddings from all networks
        combined = torch.cat(list(embeddings.values()), dim=-1)
        
        # Apply fusion
        fused_emb = self.fusion(combined)
        
        # Reconstruct patches
        recon_patches = self.reconstruction_head(
            fused_emb.reshape(-1, fused_emb.size(-1)))
        recon_patches = recon_patches.view(batch_size, num_channels, num_patches, self.patch_len)
        
        # Reconstruct time series from patches
        if self.use_patching:
            recon_ts = recon_patches.permute(0, 1, 3, 2)
            recon_ts = recon_ts.reshape(batch_size, num_channels, -1)
        else:
            recon_ts = recon_patches.squeeze(2)  # Remove patch dimension
        
        # Denormalize if available and requested
        if self.use_revin and hasattr(self, 'denormalize'):
            recon_ts = self.denormalize(recon_ts)
        
        return recon_ts, total_reg_loss
    
    def add_revin(self, moment_model):
        """Add RevIN normalization from a MOMENT model"""
        if hasattr(moment_model, 'normalize') and hasattr(moment_model, 'denormalize'):
            self.normalize = moment_model.normalize
            self.denormalize = moment_model.denormalize
        else:
            self.use_revin = False
            print("Warning: MOMENT model does not have RevIN, disabling normalization")