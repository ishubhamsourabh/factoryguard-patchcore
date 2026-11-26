# FactoryGuard — PatchCore

**Unsupervised industrial anomaly detection via patch-vector memory search.**

**[▶ Live demo](https://ishubhamsourabh.github.io/factoryguard-patchcore/)** — real
predictions and heatmaps from an actual run on MVTec AD, no install needed.

Point it at a production part. Train it on images of *good* parts only. It finds
defects it has never been shown — and tells you *where* they are.

No labels. No defect examples. No retraining when a new defect type appears,
because nothing is ever trained: normality is indexed as vectors, and a defect is
defined by its distance from that index.

```python
res = detector.predict(image)
res.is_defect      # True
res.image_score    # 0.812  (cosine distance from nearest normal patch)
res.heatmap_rgb    # JET overlay showing exactly where
```

---

## What this is, technically

PatchCore (Roth et al., *Towards Total Recall in Industrial Anomaly Detection*,
CVPR 2022), implemented end-to-end:

1. **Embed** every patch of every normal training image with a frozen
   ImageNet-pretrained ResNet-18, tapping `layer2` (stride 8) and `layer3`
   (stride 16), upsampling the coarse map, concatenating → **384-dim
   L2-normalised descriptor per patch location**.
2. **Index** those descriptors in a memory bank. With 219 training images at
   `224×224` that is **171,696 patch vectors** — far too many to search per image.
3. **Compress** with **greedy k-Center coreset subsampling**, implemented from
   scratch in `src/memory_bank.py`. Retain ~10% of vectors such that every
   discarded vector is provably close to a retained one (2-approximation of the
   minimax covering radius).
4. **Score** a test image by nearest-neighbour distance from each of its patches to
   the bank. Distance → anomaly. Reshape to the patch grid → **Gaussian-smoothed
   heatmap overlay** via OpenCV.

The coreset is the whole point: it makes a computation that is quadratic-ish in
training-set size into one that runs in single-digit milliseconds.

> **The retrieval framing.** This is a vector database whose corpus is *normal
> appearance* and whose query is the part under inspection. Chunking → patch grid.
> Text embedder → ResNet-18. Index pruning → coreset. Retrieved distance →
> anomaly score. See [`DESIGN.md`](DESIGN.md) for the full engineering rationale,
> including where the analogy breaks.

---

## Measured results

Real numbers from `python src/evaluate.py`, written automatically to
[`RESULTS.md`](RESULTS.md). Headline from the MVTec AD `capsule` run
(176 bank images, 43 held-out calibration normals, 132 test images, GPU):

| metric | full bank | coreset bank (10%) | delta |
|:--|--:|--:|--:|
| bank vectors | 137,984 | 13,797 | 10.0% kept |
| memory | 202.12 MB | 20.21 MB | **−90.0%** |
| Image AUROC | 0.9374 | **0.9454** | +0.0080 |
| Pixel AUROC | 0.9735 | **0.9747** | +0.0012 |
| PRO (FPR ≤ 0.30) | 0.8618 | **0.8689** | +0.0072 |
| end-to-end latency | 102.0 ms | 18.1 ms | **5.63× faster** |
| kNN-only latency | 101.1 ms | 13.7 ms | **7.39× faster** |

### Deployed operating point (this matters more than AUROC)

At the calibrated threshold (`median + 2.5·MAD` over held-out *normal* images),
coreset bank:

| | |
|:--|:--|
| **recall** (defects caught) | **0.752** (82/109) |
| **precision** | **0.976** |
| specificity (normals passed) | 0.913 (21/23) |
| missed defects | 27 |
| false alarms | 2 |

Per-defect recall: `crack` 0.87, `poke` 0.71, `scratch` 0.74, `squeeze` 1.00,
`faulty_imprint` 0.45. The weakest family is printed rather than averaged away.

**A percentile threshold would have hidden this.** p95 on the same normals lands
at 0.5014 and detects only 20% of defects; `median + 2.5·MAD` lands at 0.2435 and
detects 75% at 98% precision. Normal scores are bimodal (a few outlier parts at
0.53 against a 0.11–0.16 bulk), so a quantile is dominated by outliers while a
robust z-score is not. Full comparison in [`RESULTS.md`](RESULTS.md).

The coreset **matched or beat** the full bank on all three accuracy metrics
while using 10× less memory. Identical AUROC to four decimal places was
reproduced on both CPU (`torch 2.5.1+cpu`) and GPU (`torch 2.5.1+cu121`) —
only latency differs, which is the expected behaviour of exact search.

*Reproduce with `python src/evaluate.py --root data --class capsule --retention 0.10`.*

---

## Dataset

**Real MVTec AD** is used when available — the de-facto industrial anomaly
detection benchmark, 15 object/texture classes with pixel-accurate ground-truth
masks. This repo was evaluated on the **`capsule`** class (219 normal training
images, 109 anomalous test images across 5 defect types, 109 ground-truth masks).

Place it at `data/<class>/` in the canonical layout:

```
data/capsule/
├── train/good/*.png              # 219 normal images — the only training data
├── test/
│   ├── good/*.png                # 23 normal
│   ├── crack/*.png               # 23      ┐
│   ├── faulty_imprint/*.png      # 22      │ 109 anomalous test images
│   ├── poke/*.png                # 21      │
│   ├── scratch/*.png             # 23      │
│   └── squeeze/*.png             # 20      ┘
└── ground_truth/<defect>/*_mask.png   # pixel-exact defect masks
```

MVTec AD is **CC BY-NC-SA 4.0** (non-commercial) — download from
[mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-ad). It is
**not** redistributed here; `data/` is git-ignored.

### Synthetic fallback (offline mode)

If no MVTec data is found, `src/data_loader.py` **generates** a synthetic PCB
inspection dataset with exact pixel masks — copper traces, pads, vias, silkscreen,
sensor vignetting, plus five defect families (scratch, missing copper, solder
bridge, contamination, crack).

**This mode is always disclosed**, in three places:

- printed to stdout at load time (`*** SYNTHETIC MODE ***`),
- recorded in `RESULTS.md` as a prominent banner,
- written to `data/pcb_synthetic/SYNTHETIC_DATASET.json`.

Synthetic metrics are real measurements of this code, but they are **not
comparable to published MVTec AD benchmarks** and are never presented as such.

```bash
python src/data_loader.py --generate-synthetic --root data
```

---

## Install

```bash
git clone <repo> && cd factoryguard-patchcore
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU (optional, auto-detected — the code runs unchanged on CPU):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

First run downloads ResNet-18 ImageNet weights (~45 MB) via torchvision.

---

## Run

```bash
# 1. Evaluate full bank vs coreset bank -> writes RESULTS.md + eval_metrics.json
python src/evaluate.py --root data --class capsule --retention 0.10

# 2. API  (docs at http://localhost:8000/docs)
uvicorn api:app --port 8000
curl -X POST http://localhost:8000/predict-defect \
     -F "file=@data/capsule/test/crack/000.png"

# 3. Streamlit inspector
streamlit run ui.py

# 4. Sanity-check the components individually
python src/data_loader.py --root data --class capsule
python src/feature_extractor.py
python src/memory_bank.py -n 20000

# 5. Tests
python tests/test_grid_size.py     # patch-grid / stride contract
python tests/smoke_test.py --root data --class capsule

# 6. Rebuild the static demo site (uses the saved bank + eval metrics)
python scripts/build_demo_site.py --root data --class capsule
```

---

## Deployment

Two separate things, and it matters which is which.

**Static demo (deployed):** [`docs/`](docs) is a self-contained page showing real
predictions — inputs, anomaly heatmaps, ground-truth outlines, and the measured
metrics — generated by `scripts/build_demo_site.py` from an actual run. It is
hosted on Vercel via [`vercel.json`](vercel.json), which sets `outputDirectory:
docs`. No server, no cold start, no fake numbers.

```bash
vercel --prod          # deploys docs/ as a static site
```

**Live inference API (not deployed to Vercel):** PyTorch's wheels exceed Vercel's
250 MB unzipped function limit, so a live `/predict-defect` endpoint cannot run
there. The honest options are a container host (Render, Railway, Fly.io), or
exporting the ResNet-18 trunk to ONNX (~40 MB) and serving with `onnxruntime`.
`requirements-vercel.txt` documents the CPU-only dependency set for that path.

Run the API anywhere a container runs:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## Architecture

```
                      ┌──────────────────────────────────────┐
  normal training     │  ResNet-18 (frozen, ImageNet)        │
  images (good only)  │  layer2 → 28×28×128                  │
          │           │  layer3 → 14×14×256 → upsample       │  384-dim
          └──────────►│  concat → L2 normalise               ├──────────┐
                      └──────────────────────────────────────┘          │
                                                                        ▼
                                              ┌──────────────────────────────────┐
                                              │  PATCH MEMORY BANK               │
                                              │  171,696 × 384 vectors           │
                                              │  ┌────────────────────────────┐  │
                                              │  │ greedy k-Center coreset    │  │
                                              │  │ → ~17,170 vectors (10%)    │  │
                                              │  │ → ~25 MB, covering radius  │  │
                                              │  └────────────────────────────┘  │
                                              └───────────────┬──────────────────┘
                                                              │ exact k-NN
   test image ──► same ResNet-18 ──► 784 patch queries ──────►│
                                                              ▼
                                              per-patch cosine distance
                                                              │
                                       ┌──────────────────────┴────────────┐
                                       ▼                                   ▼
                          image score = top-9 mean           30×30 patch grid
                                       │                                   │
                                       ▼                        bilinear upsample
                                PASS / DEFECT                   Gaussian blur σ=4
                                                                            │
                                                                            ▼
                                                                 JET overlay (OpenCV)
```

### Files

| file | role |
|:--|:--|
| `src/data_loader.py` | MVTec AD loader **+** synthetic PCB generator (identical output type) |
| `src/feature_extractor.py` | ResNet-18 multi-scale L2-normalised patch embeddings |
| `src/memory_bank.py` | **greedy k-Center coreset from scratch** + exact k-NN index + compression/latency reporting |
| `src/detector.py` | NN-distance scoring, threshold calibration, Gaussian heatmap overlay |
| `src/evaluate.py` | Full vs coreset: Image AUROC, Pixel AUROC, PRO, memory, latency → `RESULTS.md` |
| `api.py` | FastAPI `POST /predict-defect` (multipart or base64) |
| `ui.py` | Streamlit inspector with live bank-mode toggle |

---

## Design decisions worth defending

**Why greedy k-Center rather than k-means?**
k-means minimises *average* quantisation error and will happily leave a normal
outlier badly covered — and a badly covered normal patch becomes a false positive.
k-Center minimises the *worst-case* radius (a 2-approximation of minimax facility
location), which bounds the damage to any individual normal patch. For anomaly
detection the worst case is precisely what you cannot afford to lose.

**Why L2-normalise patch descriptors?**
It makes `‖a−b‖² = 2 − 2a·b` exact, so cosine similarity and Euclidean distance
are the same geometry — the distance used for scoring *is* the distance used for
retrieval. It also makes scores comparable across patches, images, and bank
configurations, which is what makes the full-vs-coreset comparison in `RESULTS.md`
a fair one.

**Why exact k-NN instead of FAISS/ANN?**
Deliberate. The experiment measures the effect of coreset compression alone; adding
an approximate index would confound it with ANN recall error. `NearestNeighborIndex`
is a flat index — swap in FAISS `IndexFlat`/`IVF` without touching callers.

**Why is the threshold calibrated on training normals?**
Because a real deployment has no labelled defects. The threshold is the 99th
percentile of scores on a held-out slice of *training* normals — never test data.
The test set is touched exactly once, for reporting.

**Why report both end-to-end and kNN-only latency?**
End-to-end is dominated by the ResNet-18 forward pass, a fixed cost both banks pay.
kNN-only latency is where compression actually shows up. Reporting only the better
number would be dishonest; both appear in `RESULTS.md`.

---

## Notes on evaluation rigour

- The bank is built **only** from `train/good`. Test images never influence it.
- Thresholds come from held-out **training** normals (p99), not from test labels.
- Pixel metrics use the dataset's real ground-truth masks; anomalous images that
  ship an empty mask are excluded and the excluded count is reported.
- AUROC is computed from the Mann-Whitney U statistic, written out explicitly in
  `evaluate.py` rather than hidden behind a library call, so tie handling is
  auditable.
- PRO integrates per-region overlap up to a false-positive-rate budget of 0.30 —
  stricter than pixel AUROC, because it cannot be gamed by one large blob.

---

## Limitations — stated plainly

- **CPU latency is not production latency.** At 224×224, end-to-end cost is
  dominated by feature extraction. A GPU and a smaller input or `layer3`-only
  configuration are the real levers.
- **One class per bank.** Multi-class deployment means one bank per part number
  sharing a single trunk (cheap — banks are small and independent).
- **No alignment robustness.** Like the original PatchCore, heavy rotation or
  scale shift of the part will raise scores. Production lines use fixtures for
  exactly this reason.
- **Threshold must be calibrated per line.** Illumination and material changes
  shift the score distribution; recalibrate on the new normals.
- **Synthetic mode is a fallback, not a result.** It exercises the full pipeline
  and produces meaningful relative comparisons, but its absolute numbers mean
  nothing against MVTec benchmark tables.

---

## References

- Roth, Pemula, Zepeda, Schölkopf, Brox, Gehler. *Towards Total Recall in
  Industrial Anomaly Detection.* CVPR 2022. ([arXiv:2106.08265](https://arxiv.org/abs/2106.08265))
- Bergmann, Fauser, Sattlegger, Steger. *MVTec AD — A Comprehensive Real-World
  Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.

## License

Code: MIT. MVTec AD data: CC BY-NC-SA 4.0 (not included in this repository).
