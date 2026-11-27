import torch
import torch.nn as nn

class SpectralViT(nn.Module):
    """Transformer encoder where each token is one (pooled) spectral slice."""
    def __init__(self, token_dim, max_tokens=64, embed=128, depth=2, heads=4):
        super().__init__()
        self.proj = nn.Linear(token_dim, embed)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed))
        self.pos = nn.Parameter(torch.zeros(1, max_tokens + 1, embed))
        layer = nn.TransformerEncoderLayer(embed, heads, embed * 2, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(embed)
        self.embed = embed

    def forward(self, tokens):                 # (B, T, token_dim)
        x = self.proj(tokens)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        x = x + self.pos[:, : x.size(1)]
        return self.norm(self.encoder(x))[:, 0]
