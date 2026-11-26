"""FactoryGuard — FastAPI inference service.

Endpoints
---------
GET  /health          liveness + loaded model info
GET  /bank-info       memory bank statistics (size, dim, compression)
POST /predict-defect  multipart image upload -> score, verdict, heatmap (base64 PNG)
POST /predict-defect/base64  same, but the image arrives as a JSON data-URL

Start:
    uvicorn api:app --host 0.0.0.0 --port 8000
Interactive docs: http://localhost:8000/docs

The service loads the bank saved by ``src/evaluate.py`` (``artifacts/*_bank.npz``).
If none exists it will build one on first boot from the training split.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import get_dataset  # noqa: E402
from detector import PatchCoreDetector  # noqa: E402
from feature_extractor import PatchFeatureExtractor, extract_all  # noqa: E402
from memory_bank import MemoryBank, build_memory_bank  # noqa: E402

ARTIFACT_DIR = Path(os.environ.get("FACTORYGUARD_ARTIFACTS", "artifacts"))
DATA_ROOT = os.environ.get("FACTORYGUARD_DATA", "data")
CLASS_NAME = os.environ.get("FACTORYGUARD_CLASS", "capsule")
IMAGE_SIZE = int(os.environ.get("FACTORYGUARD_IMAGE_SIZE", "224"))
RETENTION = float(os.environ.get("FACTORYGUARD_RETENTION", "0.10"))
USE_CORESET = os.environ.get("FACTORYGUARD_USE_CORESET", "1") != "0"


# --------------------------------------------------------------------------------------
# Model state
# --------------------------------------------------------------------------------------


class ModelState:
    """Loaded extractor, bank, and detector; built once at startup."""

    def __init__(self) -> None:
        self.extractor: Optional[PatchFeatureExtractor] = None
        self.bank: Optional[MemoryBank] = None
        self.detector: Optional[PatchCoreDetector] = None
        self.class_name: str = CLASS_NAME
        self.source: str = "unknown"
        self.load_time_s: float = 0.0
        self.threshold: float = 0.0

    def load(self) -> None:
        t0 = time.perf_counter()
        self.extractor = PatchFeatureExtractor(image_size=IMAGE_SIZE)

        bank_file = ARTIFACT_DIR / f"{CLASS_NAME}_bank.npz"
        meta: Dict[str, Any] = {}
        if bank_file.exists():
            data = np.load(bank_file, allow_pickle=False)
            grid = tuple(int(v) for v in data["grid"])
            if "meta" in data:
                try:
                    meta = json.loads(str(data["meta"]))
                except (json.JSONDecodeError, TypeError):
                    meta = {}
            self.bank = MemoryBank(
                full_vectors=data["full"],
                coreset_vectors=data["coreset"],
                grid=grid,  # type: ignore[arg-type]
                class_name=CLASS_NAME,
            )
            self.source = "artifact"
        else:
            # cold start: build the bank from the training split, holding out a
            # calibration slice so the threshold is estimated on unseen normals
            bundle = get_dataset(DATA_ROOT, CLASS_NAME, IMAGE_SIZE, verbose=False)
            self.class_name = bundle.class_name
            self.source = bundle.source
            n_cal = max(4, len(bundle.train) // 5)
            n_cal = min(n_cal, max(1, len(bundle.train) - 4))
            bank_samples = bundle.train[:-n_cal]
            emb, grid = extract_all(
                self.extractor, [s.image for s in bank_samples], batch_size=16, progress=False
            )
            self.bank = build_memory_bank(
                emb, grid, bundle.class_name, RETENTION, verbose=False
            )

        self.detector = PatchCoreDetector(
            self.bank, self.extractor, use_coreset=USE_CORESET, topk=9
        )

        # Prefer the threshold measured during evaluation (calibrated on held-out
        # normals). Fall back to calibrating on normals that are NOT in the bank.
        saved_thr = meta.get("threshold")
        if isinstance(saved_thr, (int, float)) and saved_thr > 0:
            self.threshold = float(saved_thr)
            self.threshold_source = "evaluation artifact (held-out normals, MAD k=2.5)"
        else:
            self.threshold = self._calibrate()
            self.threshold_source = "runtime calibration (held-out normals, MAD k=2.5)"

        self.detector.threshold = self.threshold
        if not bank_file.exists():
            ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
            self.bank.save(ARTIFACT_DIR, meta={"threshold": self.threshold})
        self.load_time_s = time.perf_counter() - t0

    def _calibrate(self, k: float = 2.5) -> float:
        """Robust threshold from normals excluded from the bank (never members)."""
        try:
            bundle = get_dataset(DATA_ROOT, CLASS_NAME, IMAGE_SIZE, verbose=False)
        except Exception:
            return 0.0
        n_cal = max(4, len(bundle.train) // 5)
        n_cal = min(n_cal, max(1, len(bundle.train) - 4))
        cal = bundle.train[-n_cal:]
        if not cal or self.detector is None:
            return 0.0
        return float(
            self.detector.calibrate_threshold([s.image for s in cal], method="mad", k=k)
        )

    @property
    def ready(self) -> bool:
        return self.detector is not None and self.bank is not None


state = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state.load()
    except Exception as exc:  # keep the server up so /health can report the problem
        print(f"[api] WARNING model load failed: {exc}")
    yield


app = FastAPI(
    title="FactoryGuard — PatchCore Anomaly Detection",
    version="1.0.0",
    description=(
        "Unsupervised industrial anomaly detection via PatchCore patch-vector "
        "memory search. Scores an uploaded image, returns an image-level anomaly "
        "score, a pass/fail verdict, and a Gaussian-smoothed anomaly heatmap."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------------------


class PredictResponse(BaseModel):
    is_defect: bool = Field(..., description="True when score exceeds the threshold")
    anomaly_score: float = Field(..., description="Image-level anomaly score (cosine distance)")
    threshold: float
    confidence: float = Field(..., description="score / threshold, clamped to [0, 1]")
    heatmap_png_base64: str = Field(..., description="Overlay heatmap, base64 PNG")
    score_map_png_base64: str = Field(..., description="Raw score map, base64 PNG")
    patch_grid: List[int] = Field(..., description="[height, width] of the patch grid")
    max_patch_score: float
    mean_patch_score: float
    latency_ms: float
    bank: Dict[str, Any]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _decode_image(data: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"cannot decode image: {exc}") from exc
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8).copy()


def _png_b64(arr_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise HTTPException(status_code=500, detail="PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _gray_png_b64(m: np.ndarray) -> str:
    norm = m - m.min()
    norm = norm / (norm.max() + 1e-12)
    ok, buf = cv2.imencode(".png", (norm * 255).astype(np.uint8))
    if not ok:
        raise HTTPException(status_code=500, detail="PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _predict(image: np.ndarray, threshold: Optional[float]) -> PredictResponse:
    if not state.ready:
        raise HTTPException(status_code=503, detail="model not loaded")
    assert state.detector and state.bank

    res = state.detector.predict(image, threshold=threshold, render=True)
    thr = res.threshold if res.threshold > 0 else 1e-6
    return PredictResponse(
        is_defect=res.is_defect,
        anomaly_score=round(float(res.image_score), 6),
        threshold=round(float(res.threshold), 6),
        confidence=round(float(min(1.0, res.image_score / thr)), 6),
        heatmap_png_base64=_png_b64(res.heatmap_rgb),
        score_map_png_base64=_gray_png_b64(res.score_map),
        patch_grid=[int(v) for v in res.patch_scores.shape],
        max_patch_score=round(float(res.patch_scores.max()), 6),
        mean_patch_score=round(float(res.patch_scores.mean()), 6),
        latency_ms=round(res.latency_ms, 2),
        bank={
            "class_name": state.bank.class_name,
            "vectors": state.bank.coreset_index.n_vectors if USE_CORESET else state.bank.full_index.n_vectors,
            "full_vectors": state.bank.full_index.n_vectors,
            "dim": state.bank.full_index.dim,
            "memory_mb": round(state.bank.coreset_index.size_mb if USE_CORESET else state.bank.full_index.size_mb, 2),
            "coreset": USE_CORESET,
            "device": state.bank.full_index.device.type,
        },
    )


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok" if state.ready else "degraded",
        "model_loaded": state.ready,
        "class_name": state.class_name,
        "source": state.source,
        "device": state.extractor.device.type if state.extractor else None,
        "use_coreset": USE_CORESET,
        "bank_vectors": state.bank.coreset_index.n_vectors if state.bank and USE_CORESET
        else (state.bank.full_index.n_vectors if state.bank else 0),
        "load_time_s": round(state.load_time_s, 2),
        "threshold": round(state.threshold, 6),
        "image_size": IMAGE_SIZE,
    }


@app.get("/bank-info")
def bank_info() -> Dict[str, Any]:
    if not state.bank:
        raise HTTPException(status_code=503, detail="bank not loaded")
    b = state.bank
    out: Dict[str, Any] = {
        "class_name": b.class_name,
        "grid": list(b.grid),
        "dim": b.full_index.dim,
        "full_bank": {"vectors": b.full_index.n_vectors, "memory_mb": round(b.full_index.size_mb, 2)},
        "coreset_bank": {"vectors": b.coreset_index.n_vectors, "memory_mb": round(b.coreset_index.size_mb, 2)},
        "latency": {
            "full_ms_per_image": round(b.full_index.benchmark(b.grid[0] * b.grid[1]).per_image_ms, 2),
            "coreset_ms_per_image": round(b.coreset_index.benchmark(b.grid[0] * b.grid[1]).per_image_ms, 2),
        },
    }
    if b.stats:
        out["coreset_stats"] = b.stats.as_dict()
    return out


@app.post("/predict-defect", response_model=PredictResponse)
async def predict_defect(
    file: UploadFile = File(..., description="image file (PNG/JPG)"),
    threshold: Optional[float] = Query(None, description="override decision threshold"),
) -> PredictResponse:
    """Score one uploaded image and return verdict + heatmap."""
    if not (file.content_type or "").startswith("image/"):
        # be permissive: some clients send application/octet-stream
        pass
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    return _predict(_decode_image(data), threshold)


@app.post("/predict-defect/base64", response_model=PredictResponse)
async def predict_defect_base64(payload: Dict[str, Any]) -> PredictResponse:
    """Score an image supplied as ``{"image_base64": "data:image/png;base64,..."}``."""
    raw = payload.get("image_base64") or payload.get("image")
    if not raw:
        raise HTTPException(status_code=400, detail="missing image_base64 field")
    if "," in raw and raw.strip().lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid base64: {exc}") from exc
    thr = payload.get("threshold")
    return _predict(_decode_image(data), thr)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
