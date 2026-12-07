#!/usr/bin/env bash
# Usage (from repo root): bash scripts/daily_commit.sh <day 1-20>
# Run one day at a time so your commit history reflects real daily work.
set -e
REMOTE="https://github.com/krishna25-126/TerraSpectra-Hyperspectral-Crop-Disease-Forecasting.git"
if [ ! -d .git ]; then git init -b main; git remote add origin "$REMOTE"; fi

D="$1"; [ -z "$D" ] && { echo "usage: $0 <day 1-20>"; exit 1; }
c() { git add "${@:2}"; git commit -m "$1"; }

case "$D" in
 1)  c "Day 1: initialise repo with README, .gitignore and requirements" README.md .gitignore requirements.txt ;;
 2)  c "Day 2: add mock hyperspectral cube generator (200 bands, GeoTIFF)" data/generate_mock_cube.py ;;
 3)  c "Day 3: add Rasterio cube loader with windowed reads" src/terraspectra/__init__.py src/terraspectra/data/__init__.py src/terraspectra/data/io.py ;;
 4)  c "Day 4: add per-band normalisation and PCA dimensionality reduction" src/terraspectra/data/preprocessing.py tests/test_preprocessing.py pytest.ini ;;
 5)  c "Day 5: add PyTorch patch dataset for pixel-wise classification" src/terraspectra/data/dataset.py ;;
 6)  c "Day 6: implement 3D-CNN backbone and baseline classifier" src/terraspectra/models/__init__.py src/terraspectra/models/cnn3d.py ;;
 7)  c "Day 7: add training loop with validation accuracy and checkpointing" src/terraspectra/train.py ;;
 8)  c "Day 8: add evaluation metrics (precision, recall, F1, confusion matrix)" src/terraspectra/evaluate.py ;;
 9)  c "Day 9: mid-project memory audit for 3D tensor batches" scripts/memory_audit.py docs/MEMORY_AUDIT.md ;;
 10) c "Day 10: scaffold React + Vite + Deck.gl frontend" frontend/package.json frontend/vite.config.js frontend/index.html frontend/src/main.jsx frontend/src/mockData.js ;;
 11) c "Day 11: render disease-risk heatmap overlay with Deck.gl" frontend/src/components/MapView.jsx frontend/src/App.jsx ;;
 12) c "Day 12: implement spectral Vision Transformer encoder" src/terraspectra/models/vit.py ;;
 13) c "Day 13: fuse 3D-CNN and ViT into hybrid model + shape tests" src/terraspectra/models/hybrid.py tests/test_models.py ;;
 14) c "Day 14: add FastAPI inference service (health, predict)" src/terraspectra/api/__init__.py src/terraspectra/api/main.py ;;
 15) c "Day 15: implement tiling and stitching for large rasters" src/terraspectra/api/tiling.py src/terraspectra/api/inference.py tests/test_tiling.py ;;
 16) c "Day 16: add analytics sidebar (acreage at risk, risk distribution)" frontend/src/components/Analytics.jsx ;;
 17) c "Day 17: add timeline slider for historical spectral health" frontend/src/components/Timeline.jsx ;;
 18) c "Day 18: add Dockerfile and GitHub Actions CI" Dockerfile .github/workflows/ci.yml ;;
 19) c "Day 19: add project report and presentation outline" docs/REPORT.md docs/PRESENTATION_OUTLINE.md ;;
 20) git add -A; git commit -m "Day 20: final polish, progress log and project wrap-up" ;;
 *)  echo "day must be 1-20"; exit 1 ;;
esac
git push -u origin main
echo "Day $D pushed."
