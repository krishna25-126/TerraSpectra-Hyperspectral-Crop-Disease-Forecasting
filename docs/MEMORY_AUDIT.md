# Mid-Project Extraction Audit
Run `PYTHONPATH=src python scripts/memory_audit.py` to measure peak memory of 3D tensor batches.
Mitigations: windowed Rasterio reads, PCA 200->30 bands, patch-based training, tiled inference.
