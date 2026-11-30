import numpy as np, torch
from .tiling import tile_windows, stitch

@torch.no_grad()
def predict_raster(model, cube, patch=9, tile=64, overlap=8, batch=512, device="cpu"):
    """cube: (bands,H,W) already PCA-reduced. Returns stress-probability map (H,W)."""
    B, H, W = cube.shape
    pad = patch // 2
    padded = np.pad(cube, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    model.eval(); results = []
    for (y0, y1, x0, x1) in tile_windows(H, W, tile, overlap):
        coords = [(y, x) for y in range(y0, y1) for x in range(x0, x1)]
        probs = []
        for i in range(0, len(coords), batch):
            chunk = coords[i:i + batch]
            xb = np.stack([padded[:, y:y + patch, x:x + patch] for y, x in chunk])[:, None]
            p = torch.softmax(model(torch.from_numpy(xb).to(device)), 1)[:, 1].cpu().numpy()
            probs.append(p)
        results.append(((y0, y1, x0, x1), np.concatenate(probs).reshape(y1 - y0, x1 - x0)))
    return stitch((H, W), results)
