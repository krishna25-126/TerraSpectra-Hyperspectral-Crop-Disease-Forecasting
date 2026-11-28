import torch.nn as nn
from .cnn3d import CNN3DBackbone
from .vit import SpectralViT

class HybridCNNViT(nn.Module):
    """3D-CNN extracts spatial-spectral features; ViT models cross-band correlations."""
    def __init__(self, bands=30, patch=9, n_classes=2):
        super().__init__()
        self.backbone = CNN3DBackbone()
        tokens = bands // 2
        token_dim = self.backbone.out_channels * patch * patch
        self.vit = SpectralViT(token_dim, max_tokens=tokens)
        self.head = nn.Linear(self.vit.embed, n_classes)

    def forward(self, x):                      # (B,1,D,H,W)
        f = self.backbone(x)                   # (B,C,D/2,H,W)
        B, C, D, H, W = f.shape
        tokens = f.permute(0, 2, 1, 3, 4).reshape(B, D, C * H * W)
        return self.head(self.vit(tokens))
