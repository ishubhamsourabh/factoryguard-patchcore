"""Generate a static demo site with REAL prediction outputs.

Runs the actual trained memory bank over a handful of held-out MVTec AD test
images and writes, for each: the input, the anomaly heatmap overlay, and the
ground-truth mask. Those images plus the measured metrics are baked into a
self-contained static site under ``docs/``.

Why static: PyTorch's wheels exceed Vercel's 250 MB serverless bundle limit, so
a live inference endpoint cannot be hosted there. A static site showing real
measurements from a real run is honest and actually deployable; a fake "live
demo" would not be.

Usage::

    python scripts/build_demo_site.py --root data --class capsule
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from data_loader import get_dataset  # noqa: E402
from detector import PatchCoreDetector, render_overlay  # noqa: E402
from feature_extractor import PatchFeatureExtractor  # noqa: E402
from memory_bank import MemoryBank  # noqa: E402


def _png_data_uri(arr_rgb: np.ndarray) -> str:
    """Encode an RGB array as a base64 PNG data URI (no file dependencies)."""
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _mask_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw the ground-truth defect boundary in cyan on the original image."""
    import cv2

    out = image.copy()
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--class", dest="cls", default="capsule")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--per-defect", type=int, default=1, help="examples per defect type")
    ap.add_argument("--n-normal", type=int, default=2)
    args = ap.parse_args(argv)

    docs = REPO / args.out
    docs.mkdir(parents=True, exist_ok=True)

    # ---- load the bank produced by evaluate.py -------------------------------
    bank_path = REPO / "artifacts" / f"{args.cls}_bank.npz"
    if not bank_path.exists():
        print(f"[demo] no bank at {bank_path}; run src/evaluate.py first")
        return 1
    d = np.load(bank_path, allow_pickle=False)
    grid = tuple(int(v) for v in d["grid"])
    bank = MemoryBank(
        full_vectors=d["full"], coreset_vectors=d["coreset"], grid=grid, class_name=args.cls
    )
    meta = json.loads(str(d["meta"])) if "meta" in d else {}
    threshold = float(meta.get("threshold") or 0.2435)

    extractor = PatchFeatureExtractor(image_size=224)
    det = PatchCoreDetector(bank, extractor, use_coreset=True, threshold=threshold)

    # ---- measured metrics ----------------------------------------------------
    metrics_path = REPO / "eval_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    bundle = get_dataset(args.root, args.cls, 224, verbose=False)

    # ---- pick examples: each defect family once, plus normals ----------------
    chosen, seen = [], set()
    for s in bundle.test:
        if s.label == 0 and len([c for c in chosen if c["label"] == 0]) < args.n_normal:
            chosen.append({"sample": s, "label": 0})
        elif s.label == 1:
            fam = s.name.split("/")[0]
            if fam not in seen:
                seen.add(fam)
                chosen.append({"sample": s, "label": 1})

    cards = []
    for item in chosen:
        s = item["sample"]
        res = det.predict(s.image, render=True)
        cards.append(
            {
                "name": s.name,
                "is_defect": bool(res.is_defect),
                "ground_truth": "defect" if s.label else "normal",
                "score": round(float(res.image_score), 4),
                "correct": (s.label == 1) == res.is_defect,
                "original": _png_data_uri(s.image),
                "heatmap": _png_data_uri(res.heatmap_rgb),
                "mask": _png_data_uri(_mask_overlay(s.image, s.mask)) if s.label else None,
            }
        )
        print(f"  {s.name:34} score={res.image_score:.4f} verdict={'DEFECT' if res.is_defect else 'PASS'}")

    payload = {
        "class_name": args.cls,
        "source": bundle.source,
        "threshold": round(threshold, 4),
        "metrics": metrics,
        "cards": cards,
        "bank": {
            "full_vectors": int(bank.full_index.n_vectors),
            "coreset_vectors": int(bank.coreset_index.n_vectors),
            "dim": int(bank.full_index.dim),
            "grid": list(grid),
            "full_mb": round(bank.full_index.size_mb, 2),
            "coreset_mb": round(bank.coreset_index.size_mb, 2),
        },
    }
    (docs / "demo_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[demo] wrote {docs / 'demo_data.json'} ({len(cards)} cards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
