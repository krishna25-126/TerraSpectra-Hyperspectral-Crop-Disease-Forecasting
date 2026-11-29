import tempfile
import torch, joblib
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ..data.io import load_cube
from ..data.preprocessing import normalize, apply_pca
from ..models.hybrid import HybridCNNViT
from .inference import predict_raster

app = FastAPI(title="TerraSpectra API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
STATE = {}
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def _load():
    if "model" not in STATE:
        ck = torch.load("checkpoints/model.pt", map_location=DEV)
        m = HybridCNNViT(ck["bands"]).to(DEV); m.load_state_dict(ck["model"])
        STATE.update(model=m, pca=joblib.load("checkpoints/pca.joblib"))
    return STATE

def to_payload(prob, profile, threshold=0.5, stride=4):
    t = profile["transform"]; px = abs(t.a)
    cells = [{"lon": t.c + x * t.a, "lat": t.f + y * t.e,
              "risk": float(prob[y:y + stride, x:x + stride].mean())}
             for y in range(0, prob.shape[0], stride) for x in range(0, prob.shape[1], stride)]
    at_risk_px = int((prob > threshold).sum())
    area_ha = at_risk_px * (px * 111_320) ** 2 / 10_000          # rough deg->m
    return {"cells": cells, "cell_size_deg": px * stride, "at_risk_pixels": at_risk_px,
            "at_risk_acres": area_ha * 2.471, "mean_risk": float(prob.mean())}

@app.get("/health")
def health():
    return {"status": "ok", "device": DEV}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    s = _load()
    with tempfile.NamedTemporaryFile(suffix=".tif") as tmp:
        tmp.write(await file.read()); tmp.flush()
        cube, profile = load_cube(tmp.name)
    cube = apply_pca(normalize(cube), s["pca"])
    return to_payload(predict_raster(s["model"], cube, device=DEV), profile)

@app.get("/predict/mock")
def predict_mock():
    s = _load()
    cube, profile = load_cube("data/mock_cube.tif")
    cube = apply_pca(normalize(cube), s["pca"])
    return to_payload(predict_raster(s["model"], cube, device=DEV), profile)
