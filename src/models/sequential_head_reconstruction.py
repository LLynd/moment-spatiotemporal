import torch
import torch.nn as nn

class SeqGNNMomentReconstruction(nn.Module):
    """
    Complete model that combines frozen MOMENT with trainable GNN and reconstructor.
    Handles patching and reshaping of MOMENT embeddings.
    """
    def __init__(self, moment_model, gnn_model, reconstructor, patch_len=8, use_revin=True):
        super().__init__()
        self.moment_model = moment_model
        self.gnn_model = gnn_model
        self.reconstructor = reconstructor
        self.patch_len = patch_len
        self.use_revin = use_revin
        
        # Freeze MOMENT parameters
        for param in self.moment_model.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        batch_size, num_channels, seq_len = x.shape
        
        # Store original length for reconstruction
        original_seq_len = seq_len
        
        # Create patches if needed
        if seq_len % self.patch_len != 0:
            # Truncate to make divisible by patch length
            new_seq_len = (seq_len // self.patch_len) * self.patch_len
            x = x[:, :, :new_seq_len]
            seq_len = new_seq_len
        
        # Create patches
        x_patched = x.unfold(-1, self.patch_len, self.patch_len)
        num_patches = x_patched.size(-2)
        
        # Reshape for MOMENT: (batch_size, num_channels, num_patches, patch_len) -> (batch_size * num_channels * num_patches, patch_len)
        #x_reshaped = x_patched.permute(0, 1, 3, 2).reshape(-1, self.patch_len)
        
        # Get embeddings from MOMENT
        #print(x.shape)#, x_reshaped.shape)
        with torch.no_grad():
            #x_m = x.reshape(batch_size * num_channels, seq_len)
            #print(x_m.shape)
            moment_emb = self.moment_model.get_embeddings(x)#_m, input_mask = torch.ones(x_m.size(0), x_m.size(1)))#, input_mask = torch.ones(x_m.size(0), x_m.size(1)))
        #print(moment_emb.shape)
        # Reshape back to (batch_size, num_channels, num_patches, emb_dim)
        emb_dim = moment_emb.size(-1)
        #moment_emb = moment_emb.unsqueeze(1).unsqueeze(2)
        
        #moment_emb = moment_emb.expand(batch_size, num_channels, num_patches, -1)
        #moment_emb = moment_emb.reshape(batch_size, num_channels, num_patches, emb_dim)
        #print(moment_emb.shape)
        # Process with GNN
        gnn_emb = self.gnn_model(moment_emb)
        
        # Reconstruct
        reconstructed = self.reconstructor(gnn_emb)
        
        # Reshape back to time series format
        reconstructed = reconstructed.permute(0, 1, 3, 2).reshape(batch_size, num_channels, -1)
        
        # Pad back to original length if needed
        if reconstructed.size(-1) < original_seq_len:
            pad_size = original_seq_len - reconstructed.size(-1)
            reconstructed = F.pad(reconstructed, (0, pad_size))
        
        return reconstructed
    
    def add_revin(self, moment_model):
        """Add RevIN normalization from a MOMENT model"""
        if hasattr(moment_model, 'normalize') and hasattr(moment_model, 'denormalize'):
            self.normalize = moment_model.normalize
            self.denormalize = moment_model.denormalize
        else:
            self.use_revin = False
            print("Warning: MOMENT model does not have RevIN, disabling normalization")