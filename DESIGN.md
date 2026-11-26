# Design Notes — Why This Is a Retrieval System

This document explains the engineering rationale behind FactoryGuard. It is the
technical companion to `README.md`: not *what* the code does, but *why* it is
built this way and what the alternatives would cost.

For measured results, see [`RESULTS.md`](RESULTS.md). For how the patch memory
bank relates to vector search in general, see the last section.

---

## 1. The core reframing: anomaly detection as retrieval

PatchCore does not learn what a defect looks like. It learns what **normal** looks
like, stores that as vectors, and asks of any new patch: *how far is this from
anything I have seen?*

That single sentence determines almost every design decision in this repo:

| Question | Consequence |
|:--|:--|
| What do we index? | Patch descriptors of normal images, nothing else |
| What is the query? | Patches of the image under inspection |
| What is the score? | Distance to the nearest normal patch |
| How do we speed it up? | Compress the index, not the model |
| What happens with a new defect type? | It works — defects are defined by absence from the index |

The important consequence is at the bottom: **no retraining** when a new defect
family appears, because nothing was ever trained on defects.

## 2. Multi-scale patch embeddings

Each image becomes a grid of patch tokens. The token at grid position `(i, j)` is
the concatenation of the `layer2` and `layer3` feature vectors at that spatial
location, with the coarser `layer3` map bilinearly upsampled to the `layer2` grid.

| Layer | Stride | Grid at 224² | Channels | Character |
|:--|--:|--:|--:|:--|
| `layer1` | 4 | 56×56 | 64 | texture, too fine, noisy |
| **`layer2`** | **8** | **28×28** | **128** | **local structure — used** |
| **`layer3`** | **16** | **14×14** | **256** | **semantics — used** |
| `layer4` | 32 | 7×7 | 512 | too coarse to localise |

`layer2` + `layer3` → **384-dim** tokens on a **28×28** grid (**784 per image**).

The grid size is derived from the stride, not guessed: the trunk downsamples by
exactly 8, so the grid is `ceil(size / 8)`. This matters — an earlier revision
rounded the input up to a multiple of 32 and silently mismatched the reshape for
non-multiples (a 200px image produced 25×25, not 28×28). `grid_shape()` is now
stride-derived and covered by a test across nine input sizes.

Every token is L2-normalised. That makes cosine similarity and Euclidean distance
the same geometry (`‖a−b‖² = 2 − 2a·b`), so the distance used for scoring is
exactly the distance used for retrieval, and scores are comparable across patches,
images, and bank configurations.

## 3. Greedy k-Center coreset — the coverage argument

The full bank is large: 176 normal images × 784 patches = **137,984 vectors**.
Querying that per image is slow and memory-hungry. Random subsampling is the
obvious fix and the wrong one — it leaves regions of feature space uncovered by
chance, and an uncovered normal patch becomes a **false positive**.

Greedy k-Center instead solves a coverage problem:

```
d_i = ∞ for all i
repeat k times:
    c = argmax_i d_i          # the worst-covered vector becomes a new centre
    d_i = min(d_i, dist(i, c))  # update coverage
```

Each iteration attacks the current worst case. The resulting set has a covering
radius at most **twice** the optimal (a 2-approximation of minimax facility
location). The practical guarantee: *every discarded vector is within a bounded
distance of a retained one*, which is exactly the property random subsampling
lacks.

Measured at 10% retention: covering radius **0.1013** cosine distance, memory
**202 MB → 20 MB**, and image AUROC **improved** slightly (0.9374 → 0.9454) —
the coreset drops redundant near-duplicate patches that were diluting the
nearest-neighbour distance.

## 4. Scoring and the decision threshold

Per-patch anomaly score = cosine distance to the nearest coreset vector. The image
score aggregates the grid with a top-k mean (`k=9`), which is robust to a single
stray patch while remaining sensitive to small localised defects.

The **decision threshold** turned out to be the hardest part, and the naive
approach fails here:

| Method | Threshold | Recall | Precision |
|:--|--:|--:|--:|
| percentile p99 | 0.5200 | 0.202 | 1.000 |
| percentile p95 | 0.5014 | 0.202 | 1.000 |
| **median + 2.5·MAD** | **0.2435** | **0.752** | **0.976** |
| median + 2.0·MAD | 0.2244 | 0.817 | 0.913 |

Normal-image scores are **bimodal**: 43 held-out normals sit between 0.11 and
0.16, with a handful of outlier parts reaching 0.53. A percentile is therefore
controlled by those few outliers and lands far above the bulk of real defects —
detecting only 20% of them. A robust z-score (`median + k·MAD`) is not swayed by
outliers and moves the threshold into the gap between the normal bulk and the
defect distribution.

`k` is the deployment knob: lower to catch more defects, raise to reduce false
alarms. Calibration always uses **held-out training normals**, never test data.

## 5. Evaluation protocol

Four metrics, because each answers a different question and they can disagree:

| Metric | Question it answers |
|:--|:--|
| Image AUROC | Can we rank good vs bad parts correctly? (threshold-free) |
| Pixel AUROC | Does the heatmap land on the actual defect pixels? |
| PRO | Is each *individual* defect region found, or just the easy large ones? |
| Recall / precision @ threshold | What does the product actually do? |

Protocol rules that keep the numbers honest:

- The bank is built **only** from `train/good`.
- Thresholds come from held-out **training** normals, never from test labels.
- Pixel metrics use the dataset's real ground-truth masks; anomalous images with
  empty masks are excluded and the count is reported.
- AUROC is computed from the Mann-Whitney U statistic, written out in
  `evaluate.py` rather than hidden behind a library call.
- PRO pools background pixels across images into one global FPR scale — the naive
  per-image min/max normalisation makes FPR incomparable between images.

## 6. Why exact search instead of FAISS

Deliberate. The experiment measures the effect of coreset compression *alone*;
adding an approximate index would confound it with ANN recall error. A coreset
plus HNSW would mix two independent sources of recall loss.

`NearestNeighborIndex` is a flat, chunked-matmuls exact index. Swapping in FAISS
`IndexFlat` or `IVF` is a drop-in change for production, and the coreset remains
useful on top of it as a way to shrink the index before building.

## 7. Relationship to vector search / RAG indexing

The structure is the same object as a retrieval index, which is why the design
transfers so directly:

| Retrieval / RAG | FactoryGuard |
|:--|:--|
| Document corpus | Normal training images |
| Chunking | Spatial patch grid |
| Text embedding model | Frozen ResNet-18 (layer2+layer3) |
| Chunk vector | L2-normalised 384-dim patch descriptor |
| Vector index | Patch memory bank |
| Index compression (PQ / IVF / pruning) | Greedy k-Center coreset |
| Query embedding | Patches of the inspected image |
| Top-k retrieval | Nearest-neighbour search |
| Distance / similarity score | Anomaly score |

Two differences worth knowing: queries are **dense** (one image is 784
simultaneous queries, so batched matmul throughput dominates), and ground truth is
**spatial** (hence pixel AUROC and PRO, not recall@k).

In both systems the engineering problem is identical: the index is large, every
query pays for it, and the answer is to keep a representative subset that
preserves coverage.

## 8. Known limitations

- **Single class benchmark.** All numbers are MVTec AD `capsule`. Multi-class
  claims would need per-class runs.
- **No rotation/scale invariance.** Same as upstream PatchCore; production lines
  use fixtures.
- **Threshold is per-line.** Illumination or material changes shift the score
  distribution and require recalibration.
- **Synthetic fallback is not a benchmark.** Its metrics are real measurements of
  this code but are not comparable to MVTec results.
- **CPU latency is slow.** GPU is the intended path; both are reported.

## References

- Roth, Pemula, Zepeda, Schölkopf, Brox, Gehler. *Towards Total Recall in
  Industrial Anomaly Detection.* CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
- Bergmann, Fauser, Sattlegger, Steger. *MVTec AD — A Comprehensive Real-World
  Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
