"""
Two jet taggers, built from the same attention primitive.

A jet is a set of particles -- there's no inherent order, so the natural
graph is "fully connected" (every particle can influence every other one)
and the natural sequence model has no positional encoding. Once you make
those two choices, a GNN that updates each node with multi-head attention
over its neighbours and a transformer encoder layer become the same
computation. `AttentionUpdateBlock` below is implemented once; `GNNBlock`
and `TransformerBlock` are the same class under two names. See README.md.
"""
import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention over a set of particles."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, dim) particle features. mask: (B, N) bool, True = real particle.
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, N, N)
        key_mask = mask[:, None, None, :]  # padded particles can be attended *from* but not *to*
        scores = scores.masked_fill(~key_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        out = (weights @ v).transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class AttentionUpdateBlock(nn.Module):
    """
    One round of communication between all particles in a jet.

    `use_residual` and `use_layer_norm` default to True, which is what makes
    this identical to a transformer encoder layer. Turning them off lets you
    ablate away those transformer-specific tricks and see how much of a
    plain attention-based GNN's performance actually depends on them --
    classic message-passing GNNs (GCN, GAT, ...) typically have neither.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ff_dim: int,
        use_residual: bool = True,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.attn = MultiHeadAttention(dim, n_heads)
        self.norm1 = nn.LayerNorm(dim) if use_layer_norm else nn.Identity()
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim))
        self.norm2 = nn.LayerNorm(dim) if use_layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn(x, mask)
        x = self.norm1(x + attn_out if self.use_residual else attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out if self.use_residual else ff_out)
        return x


class GNNBlock(AttentionUpdateBlock):
    """Multi-head-attention message passing on a fully connected particle graph."""


class TransformerBlock(AttentionUpdateBlock):
    """Transformer encoder layer over the particle sequence."""


class JetTagger(nn.Module):
    """Embed particles, exchange information through `n_layers` blocks, pool to a jet, classify."""

    def __init__(
        self,
        block_cls,
        n_features: int,
        n_classes: int = 3,
        dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_dim: int = None,
        use_residual: bool = True,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        ff_dim = ff_dim or 4 * dim
        self.embed = nn.Linear(n_features, dim)
        self.blocks = nn.ModuleList(
            [block_cls(dim, n_heads, ff_dim, use_residual, use_layer_norm) for _ in range(n_layers)]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, n_classes)
        )

    def forward(self, tracks: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(tracks)
        for block in self.blocks:
            x = block(x, mask)

        # Permutation-invariant readout: mean over real particles only.
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.classifier(pooled)


class GNNJetTagger(JetTagger):
    def __init__(self, n_features: int, **kwargs):
        super().__init__(GNNBlock, n_features, **kwargs)


class TransformerJetTagger(JetTagger):
    def __init__(self, n_features: int, **kwargs):
        super().__init__(TransformerBlock, n_features, **kwargs)
