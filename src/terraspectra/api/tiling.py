import numpy as np

def tile_windows(h, w, tile=64, overlap=8):
    """Yield (y0, y1, x0, x1) windows covering the raster with overlap."""
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h: ys.append(h - tile)
    if xs[-1] + tile < w: xs.append(w - tile)
    for y in ys:
        for x in xs:
            yield y, min(y + tile, h), x, min(x + tile, w)

def stitch(shape, results):
    """results: iterable of ((y0,y1,x0,x1), prob_map). Overlaps are averaged."""
    acc = np.zeros(shape, np.float32); cnt = np.zeros(shape, np.float32)
    for (y0, y1, x0, x1), m in results:
        acc[y0:y1, x0:x1] += m; cnt[y0:y1, x0:x1] += 1
    return acc / np.maximum(cnt, 1)
