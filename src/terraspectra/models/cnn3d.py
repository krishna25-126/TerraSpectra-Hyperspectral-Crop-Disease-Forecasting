import torch.nn as nn

class CNN3DBackbone(nn.Module):
    """3D convs over (spectral, H, W). Input (B,1,D,H,W) -> (B,C,D//2,H,W)."""
    def __init__(self, channels=(8, 16, 32)):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers += [nn.Conv3d(c_in, c, 3, padding=1), nn.BatchNorm3d(c), nn.ReLU(inplace=True)]
            c_in = c
        layers.append(nn.MaxPool3d((2, 1, 1)))   # halve spectral depth only
        self.net = nn.Sequential(*layers)
        self.out_channels = c_in

    def forward(self, x):
        return self.net(x)

class CNN3DClassifier(nn.Module):
    """Baseline: 3D-CNN + global pool + linear head."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.backbone = CNN3DBackbone()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(self.backbone.out_channels, n_classes)

    def forward(self, x):
        return self.head(self.pool(self.backbone(x)).flatten(1))
