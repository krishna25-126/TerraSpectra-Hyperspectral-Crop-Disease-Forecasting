import argparse, os
import numpy as np, torch, joblib
from torch.utils.data import DataLoader, random_split
from .data.io import load_cube
from .data.preprocessing import normalize, fit_pca, apply_pca
from .data.dataset import PatchDataset
from .models.cnn3d import CNN3DClassifier
from .models.hybrid import HybridCNNViT

@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); correct = total = 0
    for x, y in loader:
        pred = model(x.to(dev)).argmax(1).cpu()
        correct += (pred == y).sum().item(); total += len(y)
    return correct / total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn3d", "hybrid"], default="hybrid")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bands", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    cube, _ = load_cube("data/mock_cube.tif")
    labels = np.load("data/mock_labels.npy")
    cube = normalize(cube)
    pca = fit_pca(cube, a.bands)
    cube = apply_pca(cube, pca)

    ds = PatchDataset(cube, labels)
    n_val = len(ds) // 5
    tr, va = random_split(ds, [len(ds) - n_val, n_val])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (HybridCNNViT(a.bands) if a.model == "hybrid" else CNN3DClassifier()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for ep in range(a.epochs):
        model.train()
        for x, y in DataLoader(tr, a.batch, shuffle=True):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
        print(f"epoch {ep+1}: val_acc={evaluate(model, DataLoader(va, 64), dev):.3f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"model": model.state_dict(), "bands": a.bands, "type": a.model}, "checkpoints/model.pt")
    joblib.dump(pca, "checkpoints/pca.joblib")

if __name__ == "__main__":
    main()
