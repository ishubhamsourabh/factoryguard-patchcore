"""FactoryGuard — patch memory bank + Greedy k-Center Coreset Subsampling.

This module implements, from scratch, the two operations that make PatchCore
practical:

1. ``greedy_k_center``  — the greedy k-Center coreset selection from
   PatchCore (Roth et al., CVPR 2022). We keep the smallest set of normal patch
   vectors that still "covers" the full set: every dropped vector is within
   ``max_dist`` of some kept vector. This is the minimax facility-location
   problem, solved greedily. Its guarantee is that the selected coreset is a
   2-approximation of the optimal covering radius.

2. ``NearestNeighborIndex`` — exact k-NN over patch vectors (chunked matmul,
   optionally on GPU). Every distance search is identical in kind to a vector
   index search, so latency numbers are directly comparable between a full bank
   and a coreset bank.

Why subsampling is safe: normal patch descriptors are massively redundant —
neighbouring 8px patches on the same texture produce near-duplicate embeddings.
Retaining ~10% keeps the coverage radius small while cutting query cost ~10x.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def _as_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))
    return t.to(device=device, dtype=torch.float32)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


# ======================================================================================
# Greedy k-Center coreset selection
# ======================================================================================


@dataclass
class CoresetStats:
    """Bookkeeping that makes the compression auditable."""

    n_input: int
    n_selected: int
    selection_time_s: float
    dim: int
    method: str = "greedy_k_center"
    covered_radius: float = 0.0  # max distance from any dropped vector to its nearest kept
    init: str = "random"
    # Size of the bank actually fed to the selector. Set explicitly by the caller
    # when the selector ran on a deduplicated subset, so reported savings stay
    # measured against the honest original size. None => derive from n_input.
    full_n_vectors: Optional[int] = None

    @property
    def retention_pct(self) -> float:
        return 100.0 * self.n_selected / max(1, self.n_input)

    @property
    def reduction_pct(self) -> float:
        return 100.0 - self.retention_pct

    @property
    def bank_mb(self) -> float:
        return self.n_selected * self.dim * 4 / (1024**2)

    @property
    def full_bank_mb(self) -> float:
        n = self.full_n_vectors if self.full_n_vectors is not None else self.n_input
        return n * self.dim * 4 / (1024**2)

    def as_dict(self) -> Dict[str, float]:
        return {
            "n_input": self.n_input,
            "n_selected": self.n_selected,
            "retention_pct": round(self.retention_pct, 3),
            "reduction_pct": round(self.reduction_pct, 3),
            "selection_time_s": round(self.selection_time_s, 3),
            "dim": self.dim,
            "covered_radius": round(self.covered_radius, 6),
            "full_bank_mb": round(self.full_bank_mb, 2),
            "coreset_bank_mb": round(self.bank_mb, 2),
            "method": self.method,
            "init": self.init,
        }


def greedy_k_center(
    x: np.ndarray,
    target_fraction: float = 0.10,
    device: Optional[str] = None,
    seed: int = 0,
    chunk: int = 8192,
    verbose: bool = True,
) -> Tuple[np.ndarray, CoresetStats]:
    """Select a coreset of ``x`` with the greedy k-Center algorithm.

    Implements the standard greedy minimax-facility-location construction:

        c_1      = random seed point
        d_i      = ||x_i - c_1||
        repeat k-1 times:
            c_next = argmax_i d_i        # farthest point from the current covering
            d_i    = min(d_i, ||x_i - c_next||)
        return selected centers

    Distances use the cosine geometry PatchCore relies on; because inputs are
    L2-normalised, ``||a - b||^2 = 2 - 2 a·b`` so a single matmul per iteration
    is enough.

    Args:
        x: (N, D) normal patch vectors (L2-normalised is expected).
        target_fraction: fraction of vectors to retain (0.10 => 10% retention).
        device: "cuda" / "cpu" / None (auto).
        seed: RNG seed for the initial centre, so runs are reproducible.
        chunk: query block size for the GPU/CPU matmul.
        verbose: print progress for long selections.

    Returns:
        (coreset vectors (K, D) float32, CoresetStats)
    """
    t0 = time.perf_counter()
    n, d = x.shape
    if n == 0:
        return np.zeros((0, d), np.float32), CoresetStats(0, 0, 0.0, d)

    k = max(1, int(round(n * target_fraction)))
    k = min(k, n)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xt = _as_tensor(x, dev)
    if dev.type == "cuda":
        # keep the matrix resident; it is the hot operand of every iteration
        xt = xt.contiguous()

    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, n))
    selected = torch.empty((k, d), device=dev, dtype=torch.float32)
    selected[0] = xt[first]

    # distance-to-covering-set, initialised against the first centre
    min_d = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)

    def _update(center: torch.Tensor) -> None:
        """min_d = min(min_d, dist(x, center)) computed in chunks."""
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            # cosine distance squared; clamp for numerical safety
            dot = xt[s:e] @ center
            dist = torch.clamp(2.0 - 2.0 * dot, min=0.0)
            torch.minimum(min_d[s:e], dist, out=min_d[s:e])

    _update(selected[0])

    report_every = max(1, k // 10)
    for j in range(1, k):
        idx = int(torch.argmax(min_d).item())
        selected[j] = xt[idx]
        _update(selected[j])
        if verbose and (j % report_every == 0 or j == k - 1):
            print(
                f"  [coreset] {j + 1}/{k} centres selected "
                f"({100.0 * (j + 1) / k:5.1f}%)  radius={float(min_d.max()):.4f}",
                flush=True,
            )

    coreset = selected.cpu().numpy().astype(np.float32)
    stats = CoresetStats(
        n_input=n,
        n_selected=k,
        selection_time_s=time.perf_counter() - t0,
        dim=d,
        covered_radius=float(min_d.max().item()),
        init=f"random(seed={seed})",
    )
    return coreset, stats


# ======================================================================================
# Nearest-neighbour index
# ======================================================================================


@dataclass
class QueryTiming:
    """Latency measurement for one bank configuration."""

    n_bank_vectors: int
    n_queries: int
    total_s: float
    per_image_ms: float
    per_query_us: float
    bank_mb: float
    device: str

    def as_dict(self) -> Dict[str, float]:
        return {
            "n_bank_vectors": self.n_bank_vectors,
            "n_queries": self.n_queries,
            "total_s": round(self.total_s, 4),
            "per_image_ms": round(self.per_image_ms, 3),
            "per_query_us": round(self.per_query_us, 2),
            "bank_mb": round(self.bank_mb, 2),
            "device": self.device,
        }


class NearestNeighborIndex:
    """Exact nearest-neighbour search over a patch-vector bank.

    Mirrors a flat vector index (like FAISS ``IndexFlat``): brute-force cosine
    search, chunked so the distance matrix never materialises in full.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        device: Optional[str] = None,
        query_chunk: int = 256,
        name: str = "bank",
    ) -> None:
        self.name = name
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.query_chunk = query_chunk
        self._bank = _as_tensor(self.vectors, self.device).contiguous()

    # ---- properties -------------------------------------------------------------
    @property
    def n_vectors(self) -> int:
        return int(self._bank.shape[0])

    @property
    def dim(self) -> int:
        return int(self._bank.shape[1])

    @property
    def size_mb(self) -> float:
        return self.n_vectors * self.dim * 4 / (1024**2)

    # ---- search -----------------------------------------------------------------
    @torch.no_grad()
    def search(
        self, queries: np.ndarray, k: int = 1, block: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (distances (Q,k), indices (Q,k)) of the k nearest bank vectors.

        Distances are cosine distances in ``[0, 2]``.
        """
        q = _as_tensor(queries, self.device)
        if q.ndim == 1:
            q = q[None, :]
        nq = q.shape[0]
        k = min(k, self.n_vectors)
        block = block or self.query_chunk

        out_d = torch.empty((nq, k), device=self.device, dtype=torch.float32)
        out_i = torch.empty((nq, k), device=self.device, dtype=torch.long)
        for s in range(0, nq, block):
            e = min(s + block, nq)
            sim = q[s:e] @ self._bank.T  # (b, M) cosine similarity
            dist = torch.clamp(2.0 - 2.0 * sim, min=0.0)
            vals, idx = torch.topk(dist, k, dim=1, largest=False, sorted=True)
            out_d[s:e] = vals
            out_i[s:e] = idx
        return out_d.cpu().numpy(), out_i.cpu().numpy()

    def score_map(
        self, queries: np.ndarray, grid: Tuple[int, int], k: int = 1
    ) -> np.ndarray:
        """Per-patch anomaly score, reshaped to the patch grid."""
        d, _ = self.search(queries, k=k)
        scores = d[:, 0]
        h, w = grid
        return scores.reshape(h, w)

    # ---- timing -----------------------------------------------------------------
    @torch.no_grad()
    def benchmark(
        self, queries_per_image: int, n_images: int = 32, k: int = 1, warmup: int = 3
    ) -> QueryTiming:
        """Measure steady-state latency for this bank configuration."""
        rng = np.random.default_rng(0)
        q = _l2_normalize(rng.standard_normal((queries_per_image, self.dim)).astype(np.float32))
        for _ in range(warmup):
            self.search(q, k=k)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_images):
            self.search(q, k=k)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - t0

        return QueryTiming(
            n_bank_vectors=self.n_vectors,
            n_queries=queries_per_image * n_images,
            total_s=total,
            per_image_ms=1000.0 * total / n_images,
            per_query_us=1e6 * total / (queries_per_image * n_images),
            bank_mb=self.size_mb,
            device=self.device.type,
        )

    # ---- persistence ------------------------------------------------------------
    def save(self, path: str | Path, meta: Optional[Dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path.with_suffix(".npz"),
            vectors=self.vectors,
            meta=json.dumps(meta or {}).encode().decode("utf-8"),
        )

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "NearestNeighborIndex":
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        data = np.load(path, allow_pickle=False)
        return cls(data["vectors"], device=device, name=path.stem)


# ======================================================================================
# Memory bank container
# ======================================================================================


@dataclass
class MemoryBank:
    """Full normal-patch bank plus its coreset, with both indices built."""

    full_vectors: np.ndarray
    coreset_vectors: np.ndarray
    grid: Tuple[int, int]
    class_name: str = "unknown"
    stats: Optional[CoresetStats] = None
    device: Optional[str] = None
    full_index: Optional[NearestNeighborIndex] = field(default=None, repr=False)
    coreset_index: Optional[NearestNeighborIndex] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.full_index is None:
            self.full_index = NearestNeighborIndex(
                self.full_vectors, device=dev, name="full_bank"
            )
        if self.coreset_index is None:
            self.coreset_index = NearestNeighborIndex(
                self.coreset_vectors, device=dev, name="coreset_bank"
            )

    # ---- reporting --------------------------------------------------------------
    def compression_report(self) -> str:
        s = self.stats
        if s is None:
            return ""
        return (
            f"Memory bank '{self.class_name}': "
            f"{s.n_input:,} patch vectors ({s.full_bank_mb:.1f} MB) "
            f"-> {s.n_selected:,} coreset vectors ({s.bank_mb:.1f} MB) | "
            f"retention {s.retention_pct:.2f}% | "
            f"memory reduction {s.reduction_pct:.2f}% "
            f"({s.full_bank_mb / max(1e-9, s.bank_mb):.2f}x smaller) | "
            f"selection {s.selection_time_s:.2f}s"
        )

    def latency_report(self, queries_per_image: int, n_images: int = 32) -> str:
        full = self.full_index.benchmark(queries_per_image, n_images)  # type: ignore[union-attr]
        core = self.coreset_index.benchmark(queries_per_image, n_images)  # type: ignore[union-attr]
        speedup = full.per_image_ms / max(1e-9, core.per_image_ms)
        return (
            f"kNN search latency ({queries_per_image} patch queries/image, "
            f"{n_images} images, device={full.device}):\n"
            f"  full bank   : {full.per_image_ms:8.2f} ms/img  "
            f"({full.per_query_us:6.1f} us/patch, {full.bank_mb:.1f} MB)\n"
            f"  coreset bank: {core.per_image_ms:8.2f} ms/img  "
            f"({core.per_query_us:6.1f} us/patch, {core.bank_mb:.1f} MB)\n"
            f"  speedup     : {speedup:.2f}x"
        )

    def save(self, out_dir: str | Path, meta: Optional[Dict] = None) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "class_name": self.class_name,
            "stats": self.stats.as_dict() if self.stats else None,
        }
        if meta:
            payload.update(meta)
        np.savez_compressed(
            out_dir / f"{self.class_name}_bank.npz",
            full=self.full_vectors,
            coreset=self.coreset_vectors,
            grid=np.array(self.grid),
            meta=np.array(json.dumps(payload)),
        )
        return out_dir / f"{self.class_name}_bank.npz"


def build_memory_bank(
    train_embeddings: np.ndarray,
    grid: Tuple[int, int],
    class_name: str = "unknown",
    retention: float = 0.10,
    device: Optional[str] = None,
    seed: int = 0,
    verbose: bool = True,
) -> MemoryBank:
    """Flatten all training patches, select a coreset, build both indices.

    Args:
        train_embeddings: (n_images, n_patches, dim) from the feature extractor.
        grid: patch grid (H, W).
        retention: fraction of the full bank to keep (0.10 = 10%).
    """
    if train_embeddings.size == 0:
        raise ValueError("no training embeddings given")
    n_img, n_patch, dim = train_embeddings.shape
    flat = train_embeddings.reshape(-1, dim).astype(np.float32)
    flat = _l2_normalize(flat)

    # Deduplicate exact duplicates first — a free and honest compression step.
    uniq_mask = np.ones(len(flat), dtype=bool)
    # cheap dedupe via rounded-hash buckets on a few random dims
    rng = np.random.default_rng(seed)
    probe = rng.choice(dim, size=min(8, dim), replace=False)
    key = np.round(flat[:, probe], 5)
    _, uniq_idx = np.unique(key, axis=0, return_index=True)
    uniq_mask[:] = False
    uniq_mask[uniq_idx] = True
    deduped = flat[uniq_mask]
    if verbose:
        print(
            f"[bank] {n_img} images x {n_patch} patches = {len(flat):,} vectors; "
            f"deduped to {len(deduped):,} unique ({100.0*len(deduped)/len(flat):.1f}% kept)"
        )

    coreset, stats = greedy_k_center(
        deduped, target_fraction=retention, device=device, seed=seed, verbose=verbose
    )
    # Report against the *original* bank so the reduction figure is honest: the
    # coreset is a subset of the deduplicated set, but "10% of what?" must mean
    # 10% of the vectors the full bank actually holds.
    stats.n_input = len(flat)
    stats.full_n_vectors = len(flat)

    bank = MemoryBank(
        full_vectors=flat,
        coreset_vectors=coreset,
        grid=grid,
        class_name=class_name,
        stats=stats,
        device=device,
    )
    if verbose:
        print(bank.compression_report())
    return bank


# ======================================================================================
# CLI self-test
# ======================================================================================


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Self-test the coreset memory bank")
    ap.add_argument("-n", type=int, default=20000)
    ap.add_argument("-d", type=int, default=384)
    ap.add_argument("--retention", type=float, default=0.10)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    # clustered data: realistic since patch descriptors cluster on texture
    centers = rng.standard_normal((40, args.d)).astype(np.float32)
    assign = rng.integers(0, 40, args.n)
    x = centers[assign] + 0.15 * rng.standard_normal((args.n, args.d)).astype(np.float32)
    x = _l2_normalize(x)

    core, stats = greedy_k_center(x, args.retention)
    print(f"selected {stats.n_selected}/{stats.n_input} "
          f"({stats.retention_pct:.1f}% retained, {stats.reduction_pct:.1f}% reduction)")
    print(f"cover radius={stats.covered_radius:.4f} in {stats.selection_time_s:.2f}s")

    full = NearestNeighborIndex(x, name="full")
    cs = NearestNeighborIndex(core, name="coreset")
    print(full.benchmark(784).as_dict())
    print(cs.benchmark(784).as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
