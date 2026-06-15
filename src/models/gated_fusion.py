"""Gated residual fusion: MOMENT + graph, with zero-initialised gate.

Architecture
------------
    h_moment  = MOMENT(x)                      # (B, C, P, d_model)
    h_gcn     = ChannelGCN(patches, A)         # (B, C, P, gcn_dim)
    h_fused   = h_moment + gate * Proj(h_gcn)  # gate ∈ ℝ, init 0
    recon     = ReconstructionMLP(h_fused)     # (B, C, P, patch_len)

With gate=0 at init the model is identical to MOMENT-only, so training starts
from the frozen pre-trained representation and gradually opens the gate when the
graph branch is genuinely helpful.

The gate scalar is logged to ``diagnostics/gate_magnitude`` every epoch —
that is the primary diagnostic for whether graph information is being used.

Graph adjacency
---------------
Pass ``adjacency`` to __init__ to use a precomputed prior (Pearson / MI /
Granger / ground-truth).  If None, falls back to the learned
``ChannelGCN.adjacency`` (eye + 0.1*randn, softmax-normalised).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from momentfm import MOMENTPipeline
from peft import LoraConfig, get_peft_model, TaskType


class ChannelGCN(nn.Module):
    """Treat channels as graph nodes; adjacency is either learned or fixed prior.

    Parameters
    ----------
    patch_len:
        Length of each time-series patch (node feature dimension).
    hidden_dim:
        Intermediate projection dimension.
    emb_dim:
        GCN output dimension — must match ``d_model`` of the MOMENT backbone
        if you want a parameter-free residual add (no extra projection).
    num_channels:
        Number of channels (graph nodes).
    adjacency:
        Optional fixed adjacency matrix of shape ``(num_channels, num_channels)``.
        When provided, this is used instead of the learned parameter and is
        *not* registered as a parameter (i.e. not updated by the optimiser).
    """

    def __init__(
        self,
        patch_len: int = 8,
        hidden_dim: int = 128,
        emb_dim: int = 1024,
        num_channels: int = 2,
        adjacency: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_channels = num_channels

        self.node_proj = nn.Sequential(
            nn.Linear(patch_len, hidden_dim),
            nn.ReLU(),
        )
        self.gcn = nn.Sequential(
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        if adjacency is not None:
            assert adjacency.shape == (num_channels, num_channels), (
                f"Expected adjacency ({num_channels}, {num_channels}), "
                f"got {adjacency.shape}"
            )
            # Fixed prior — register as buffer so it moves with .to(device)
            self.register_buffer("fixed_adjacency", adjacency.float())
            self.learned_adjacency = None
        else:
            self.fixed_adjacency = None
            # Learned adjacency: start near identity, softmax-normalised
            self.learned_adjacency = nn.Parameter(
                torch.eye(num_channels) + 0.1 * torch.randn(num_channels, num_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B*P, C, patch_len)

        Returns
        -------
        (B*P, C, emb_dim)
        """
        h = self.node_proj(x)  # (B*P, C, hidden_dim)

        if self.fixed_adjacency is not None:
            adj = self.fixed_adjacency
        else:
            adj = F.softmax(self.learned_adjacency, dim=-1)

        h = torch.einsum("ij,bjk->bik", adj, h)  # message passing
        return self.gcn(h)  # (B*P, C, emb_dim)


class GatedResidualReconstructor(nn.Module):
    """MOMENT + graph with zero-init gated residual fusion.

    Parameters
    ----------
    pretrained_model:
        HuggingFace model id for MOMENT.
    patch_len:
        Patch length.  Must divide the input sequence length evenly.
    gcn_hidden_dim:
        ChannelGCN hidden dimension.
    gcn_emb_dim:
        ChannelGCN output dimension.  Projected to ``d_model`` before the
        residual add when they differ.
    num_channels:
        Number of input channels.
    freeze_moment:
        If True, MOMENT parameters are frozen (LoRA can still be active).
    use_lora:
        Apply LoRA to the MOMENT backbone.
    lora_rank / lora_alpha / lora_dropout:
        LoRA hyperparameters.
    adjacency:
        Optional precomputed graph prior passed to ChannelGCN.
    """

    def __init__(
        self,
        pretrained_model: str = "AutonLab/MOMENT-1-large",
        patch_len: int = 8,
        gcn_hidden_dim: int = 128,
        gcn_emb_dim: int = 1024,
        num_channels: int = 2,
        freeze_moment: bool = True,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        adjacency: torch.Tensor | None = None,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.freeze_moment = freeze_moment

        # ------------------------------------------------------------------
        # Load MOMENT
        # ------------------------------------------------------------------
        self.moment_model = MOMENTPipeline.from_pretrained(
            pretrained_model,
            model_kwargs={"task_name": "embedding", "n_channels": num_channels},
        )
        self.moment_model.init()

        transformer_model = None
        model_attr_name = None
        for attr_name in ["model", "transformer", "_model"]:
            if hasattr(self.moment_model, attr_name):
                attr_value = getattr(self.moment_model, attr_name)
                if hasattr(attr_value, "parameters"):
                    transformer_model = attr_value
                    model_attr_name = attr_name
                    break
        if transformer_model is None:
            transformer_model = self.moment_model

        if use_lora:
            linear_names = list(
                {
                    name.split(".")[-1]
                    for name, module in transformer_model.named_modules()
                    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d))
                }
            ) or ["query", "key", "value", "dense"]

            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=linear_names,
            )
            transformer_model = get_peft_model(transformer_model, lora_cfg)
            if model_attr_name:
                setattr(self.moment_model, model_attr_name, transformer_model)

        self.moment_emb_dim: int = self.moment_model.config.d_model

        if freeze_moment and not use_lora:
            for param in self.moment_model.parameters():
                param.requires_grad = False

        # ------------------------------------------------------------------
        # Graph branch
        # ------------------------------------------------------------------
        self.gcn = ChannelGCN(
            patch_len=patch_len,
            hidden_dim=gcn_hidden_dim,
            emb_dim=gcn_emb_dim,
            num_channels=num_channels,
            adjacency=adjacency,
        )

        # Project GCN output to MOMENT embedding dim for the residual add
        self.gcn_proj = (
            nn.Linear(gcn_emb_dim, self.moment_emb_dim)
            if gcn_emb_dim != self.moment_emb_dim
            else nn.Identity()
        )

        # ------------------------------------------------------------------
        # Zero-init gate: training opens this when the graph is helpful
        # ------------------------------------------------------------------
        self.gate = nn.Parameter(torch.zeros(1))

        # ------------------------------------------------------------------
        # Reconstruction head (operates on moment_emb_dim)
        # ------------------------------------------------------------------
        self.recon_head = nn.Sequential(
            nn.Linear(self.moment_emb_dim, self.moment_emb_dim // 2),
            nn.ReLU(),
            nn.Linear(self.moment_emb_dim // 2, patch_len),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_moment_embeddings(
        self, x: torch.Tensor, num_patches: int
    ) -> tuple[torch.Tensor, int, int]:
        """Run MOMENT and return (embeddings, batch_size, num_patches).

        Parameters
        ----------
        x : (B, C, T)  — already truncated to patch-divisible length.
        num_patches : expected patch count, used for shape assertion.

        Returns
        -------
        embeddings : (B, C, P, d_model)  — expanded if MOMENT pools globally.
        batch_size, num_patches : ints for downstream reshaping.
        """
        batch_size, num_channels, _ = x.shape

        with torch.set_grad_enabled(not self.freeze_moment):
            outputs = self.moment_model(x_enc=x)
            emb = outputs.embeddings

        if emb.dim() == 2:
            # MOMENT returned a globally pooled (B, d_model) vector.
            # This broadcasts the same vector to every patch — a known limitation
            # documented in B5 of the project review. Per-patch embeddings require
            # switching MOMENT to reconstruction mode and extracting encoder tokens.
            emb = emb.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, d_model)
            emb = emb.expand(batch_size, num_channels, num_patches, -1)
        elif emb.dim() == 3:
            # (B, P, d_model) — expand across channels
            emb = emb.unsqueeze(1).expand(batch_size, num_channels, -1, -1)
        # dim==4 is already (B, C, P, d_model) — use as-is

        assert emb.shape == (batch_size, num_channels, num_patches, self.moment_emb_dim), (
            f"Unexpected MOMENT embedding shape {emb.shape}. "
            f"Expected (B={batch_size}, C={num_channels}, P={num_patches}, d={self.moment_emb_dim})."
        )
        return emb, batch_size, num_patches

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C, T)  input time series

        Returns
        -------
        recon : (B, C, T)  reconstructed time series
        """
        batch_size, num_channels, seq_len = x.shape

        # Truncate to patch-divisible length (same slice fed to both branches)
        usable_len = (seq_len // self.patch_len) * self.patch_len
        x_trunc = x[..., :usable_len]

        # Normalise once; MOMENT and GCN both see the same representation
        if hasattr(self.moment_model, "normalize"):
            x_norm = self.moment_model.normalize(x_trunc)
        else:
            x_norm = x_trunc

        # Patches: (B, C, P, patch_len)
        patches = x_norm.unfold(-1, self.patch_len, self.patch_len)
        batch_size, num_channels, num_patches, _ = patches.shape

        # ---- MOMENT branch (receives the same truncated + normalised input) ----
        h_moment, _, _ = self._get_moment_embeddings(x_norm, num_patches)  # (B, C, P, d_model)

        # ---- GCN branch ----
        # Group by patch index: (B*P, C, patch_len)
        gcn_input = patches.permute(0, 2, 1, 3).reshape(
            batch_size * num_patches, num_channels, self.patch_len
        )
        h_gcn = self.gcn(gcn_input)  # (B*P, C, gcn_emb_dim)
        h_gcn = h_gcn.view(batch_size, num_patches, num_channels, -1)
        h_gcn = h_gcn.permute(0, 2, 1, 3)  # (B, C, P, gcn_emb_dim)

        # ---- Gated residual ----
        h_fused = h_moment + self.gate * self.gcn_proj(h_gcn)  # (B, C, P, d_model)

        # ---- Reconstruct ----
        recon_patches = self.recon_head(
            h_fused.reshape(-1, self.moment_emb_dim)
        )  # (B*C*P, patch_len)
        recon_patches = recon_patches.view(batch_size, num_channels, num_patches, self.patch_len)

        # Fold patches back into a time series: (B, C, T)
        recon_ts = recon_patches.permute(0, 1, 3, 2).reshape(batch_size, num_channels, -1)

        if hasattr(self.moment_model, "denormalize"):
            recon_ts = self.moment_model.denormalize(recon_ts)

        return recon_ts

    def gate_magnitude(self) -> float:
        """Return the current gate value — log this every epoch."""
        return self.gate.abs().item()
