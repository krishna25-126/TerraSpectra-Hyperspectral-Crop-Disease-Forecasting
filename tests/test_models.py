import torch
from terraspectra.models.hybrid import HybridCNNViT
from terraspectra.models.cnn3d import CNN3DClassifier

def test_forward_shapes():
    x = torch.randn(2, 1, 30, 9, 9)
    assert HybridCNNViT(30)(x).shape == (2, 2)
    assert CNN3DClassifier()(x).shape == (2, 2)
