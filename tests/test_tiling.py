import numpy as np
from terraspectra.api.tiling import tile_windows, stitch

def test_full_coverage_and_identity():
    h, w = 130, 100
    out = stitch((h, w), [((a, b, c, d), np.ones((b - a, d - c))) for a, b, c, d in tile_windows(h, w, 64, 8)])
    assert np.allclose(out, 1.0)
