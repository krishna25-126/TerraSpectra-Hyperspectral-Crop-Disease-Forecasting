// Mock backend response (same schema as /predict/mock) for offline UI work.
export function makeMock(step = 0) {
  const cells = [], n = 64, size = 0.0004;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const lon = 75.8 + j * size, lat = 26.95 - i * size;
    const d1 = Math.hypot(i - 18 - step * 2, j - 20), d2 = Math.hypot(i - 45, j - 42);
    const risk = Math.max(0, 1 - d1 / 9) + Math.max(0, 1 - d2 / (7 + step));
    cells.push({ lon, lat, risk: Math.min(1, risk) });
  }
  const hit = cells.filter(c => c.risk > 0.5).length;
  return { cells, cell_size_deg: size, at_risk_pixels: hit, at_risk_acres: hit * 0.4, mean_risk: 0.1 };
}
