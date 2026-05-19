import torch
import torch.nn as nn
import torch.nn.functional as F
from momentfm import MOMENTPipeline
from peft import LoraConfig, get_peft_model, TaskType #use bigger lora rank

class ChannelGCN(nn.Module):
    def __init__(self, patch_len=8, hidden_dim=128, emb_dim=1024, num_channels=20):  # Changed default to 20
        super().__init__()
        self.num_channels = num_channels
        self.node_proj = nn.Sequential(
            nn.Linear(patch_len, hidden_dim),
            nn.ReLU()
        )
        self.adjacency = nn.Parameter(torch.eye(num_channels) + 0.1 * torch.randn(num_channels, num_channels))
        self.gcn = nn.Sequential(
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )
        
    def forward(self, x):
        x = self.node_proj(x)
        adj = F.softmax(self.adjacency, dim=-1)
        x = torch.einsum('ij,bjk->bik', adj, x)
        return self.gcn(x)
    
class FusionProjection(nn.Module):
    def __init__(self, input_dim=2048, output_dim=1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x):
        return self.proj(x)

class ReconstructionMLP(nn.Module):
    def __init__(self, input_dim=1024, output_dim=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
        
    def forward(self, x):
        return self.mlp(x)

class MOMENTGCNReconstructor(nn.Module):
    def __init__(
        self,
        pretrained_model: str = "AutonLab/MOMENT-1-large",
        patch_len: int = 8,
        gcn_hidden_dim: int = 128,
        gcn_emb_dim: int = 1024,
        fusion_dim: int = 1024,
        freeze_moment: bool = True,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.freeze_moment = freeze_moment
        self.use_lora = use_lora
        
        # Load MOMENT pipeline
        self.moment_model = MOMENTPipeline.from_pretrained(
            pretrained_model,
            model_kwargs={
                'task_name': 'embedding',
                'n_channels': 2
            }
        )
        self.moment_model.init()
        
        # Get the actual transformer model from the pipeline
        # This is the key change - directly access the model attribute
        # Get the actual transformer model from the pipeline
        transformer_model = None
        model_attr_name = None

        # Check common attribute names
        for attr_name in ['model', 'transformer', '_model']:
            if hasattr(self.moment_model, attr_name):
                attr_value = getattr(self.moment_model, attr_name)
                if hasattr(attr_value, 'parameters'):
                    transformer_model = attr_value
                    model_attr_name = attr_name
                    print(f"Found model at attribute: {attr_name}")
                    break

        if transformer_model is None:
            transformer_model = self.moment_model
            print("Using MOMENT pipeline as model")

        # Apply LoRA if requested
        if use_lora:
            # First, try to identify available linear layers
            linear_layer_names = []
            for name, module in transformer_model.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)):
                    linear_layer_names.append(name.split('.')[-1])
            
            # Use unique layer names
            target_modules = list(set(linear_layer_names))
            print(f"Found target modules: {target_modules}")
            
            # If no layers found, use common defaults
            if not target_modules:
                target_modules = ["query", "key", "value", "dense", "output", "fc1", "fc2"]
                print(f"Using default target modules: {target_modules}")
            
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules
            )
            
            transformer_model = get_peft_model(transformer_model, lora_config)
            
            # Put the LoRA model back into the pipeline if we found it as an attribute
            if model_attr_name:
                setattr(self.moment_model, model_attr_name, transformer_model)
            
            print("Applied LoRA to MOMENT model")
            print(f"Trainable parameters: {transformer_model.print_trainable_parameters()}")
        # Get embedding dimension from MOMENT
        self.moment_emb_dim = self.moment_model.config.d_model
        
        # Freeze MOMENT parameters if requested and not using LoRA
        if freeze_moment and not use_lora:
            for param in self.moment_model.parameters():
                param.requires_grad = False
                
        # Rest of the initialization remains the same...
        # GCN components
        self.gcn = ChannelGCN(
            patch_len=patch_len,
            hidden_dim=gcn_hidden_dim,
            emb_dim=gcn_emb_dim,
            num_channels=2
        )
        
        self.fusion = FusionProjection(
            input_dim=self.moment_emb_dim + gcn_emb_dim,
            output_dim=fusion_dim
        )
        
        self.recon_head = ReconstructionMLP(
            input_dim=fusion_dim,
            output_dim=patch_len
        )
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_channels, seq_len)
            
        Returns:
            Reconstructed tensor of same shape as input
        """
        # Normalize input using MOMENT's RevIN if available
        if hasattr(self.moment_model, 'normalize'):
            normalized_x = self.moment_model.normalize(x)
        else:
            normalized_x = x
        
        # Create patches: (batch_size, num_channels, num_patches, patch_len)
        patches = normalized_x.unfold(-1, self.patch_len, self.patch_len)
        batch_size, num_channels, num_patches, _ = patches.shape
        
        # Get MOMENT embeddings - use x_enc parameter as shown in the working example
        with torch.set_grad_enabled(not self.freeze_moment):
            outputs = self.moment_model(x_enc=x)  # Use keyword argument x_enc
            moment_emb = outputs.embeddings
        
        # Reshape MOMENT embeddings to match our expected format
        # The embeddings might need to be reshaped to (batch_size, num_channels, num_patches, emb_dim)
        if moment_emb.dim() == 2:  # (batch_size, emb_dim)
            # Expand to match patch structure
            moment_emb = moment_emb.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, emb_dim)
            moment_emb = moment_emb.expand(batch_size, num_channels, num_patches, -1)
        
        # Prepare GCN input: group by patch index
        gcn_input = patches.permute(0, 2, 1, 3)  # (batch_size, num_patches, num_channels, patch_len)
        gcn_input = gcn_input.reshape(-1, num_channels, self.patch_len)  # (batch_size*num_patches, num_channels, patch_len)
        
        # Process through GCN
        gcn_emb = self.gcn(gcn_input)  # (batch_size*num_patches, num_channels, gcn_emb_dim)
        
        # Reshape GCN embeddings to match MOMENT format
        gcn_emb = gcn_emb.view(batch_size, num_patches, num_channels, -1)
        gcn_emb = gcn_emb.permute(0, 2, 1, 3)  # (batch_size, num_channels, num_patches, gcn_emb_dim)
        
        # Combine MOMENT and GCN embeddings
        combined = torch.cat([moment_emb, gcn_emb], dim=-1)  # (batch_size, num_channels, num_patches, moment_emb_dim + gcn_emb_dim)
        
        # Project to fusion dimension
        fused_emb = self.fusion(combined)  # (batch_size, num_channels, num_patches, fusion_dim)
        
        # Reconstruct patches
        recon_patches = self.recon_head(
            fused_emb.reshape(-1, fused_emb.size(-1)))  # (batch_size*num_channels*num_patches, patch_len)
        recon_patches = recon_patches.view(batch_size, num_channels, num_patches, self.patch_len)
        
        # Reconstruct time series from patches
        recon_ts = recon_patches.permute(0, 1, 3, 2)  # (batch_size, num_channels, patch_len, num_patches)
        recon_ts = recon_ts.reshape(batch_size, num_channels, -1)  # (batch_size, num_channels, seq_len)
        
        # Denormalize using MOMENT's RevIN if available
        if hasattr(self.moment_model, 'denormalize'):
            return self.moment_model.denormalize(recon_ts)
        else:
            return recon_ts