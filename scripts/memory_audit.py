"""Mid-project audit: peak memory of 3D tensor batches (hybrid model)."""
import os
import psutil
import torch
from terraspectra.models.hybrid import HybridCNNViT

def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

def main():
    model = HybridCNNViT(30)
    print(f"model loaded: {rss_mb():.0f} MB")
    for bs in (8, 32, 64, 128):
        x = torch.randn(bs, 1, 30, 9, 9)
        model(x).sum().backward()
        print(f"batch={bs:3d}  input={x.numel() * 4 / 1e6:.2f} MB  process RSS ~ {rss_mb():.0f} MB")

if __name__ == "__main__":
    main()