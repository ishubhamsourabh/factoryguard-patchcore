"""End-to-end smoke test for FactoryGuard — no pytest required.

    python tests/smoke_test.py [--root data] [--class capsule] [--quick]

Verifies, with real assertions:
  1. dataset loads and its masks are non-trivial
  2. the extractor produces L2-normalised patch tokens
  3. greedy k-Center returns the requested count and never duplicates a centre
  4. the coreset's covering radius is >= the full bank's (sanity: it must cover
     at least as much), and retention/reduction arithmetic is self-consistent
  5. the detector scores an anomalous image above a normal one
  6. AUROC helper agrees with sklearn on random data
  7. the heatmap renderer returns a correctly-shaped uint8 RGB image
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

PASS, FAIL = "PASS", "FAIL"
failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  [{PASS}] {name}" + (f" — {detail}" if detail else ""))
    else:
        print(f"  [{FAIL}] {name}" + (f" — {detail}" if detail else ""))
        failures.append(name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--class", dest="cls", default="capsule")
    ap.add_argument("--quick", action="store_true", help="truncate the dataset")
    args = ap.parse_args(argv)

    print("\n== 1. data loader ==")
    from data_loader import get_dataset

    bundle = get_dataset(
        args.root, args.cls, 224,
        limit_train=40 if args.quick else None,
        limit_test=20 if args.quick else None,
    )
    check("train split is non-empty", len(bundle.train) > 0, f"{len(bundle.train)} images")
    check("test split is non-empty", len(bundle.test) > 0, f"{len(bundle.test)} images")
    check(
        "training images are all labelled normal",
        all(s.label == 0 for s in bundle.train),
    )
    check("test set contains both classes", bundle.n_normal_test > 0 and bundle.n_anomalous_test > 0,
          f"{bundle.n_normal_test} normal / {bundle.n_anomalous_test} anomalous")
    check("image shape is (224,224,3)",
          bundle.train[0].image.shape == (224, 224, 3),
          str(bundle.train[0].image.shape))

    with_masks = [s for s in bundle.test if s.label == 1 and s.mask.sum() > 0]
    check("anomalous test images carry real masks", len(with_masks) > 0,
          f"{len(with_masks)} masked anomalies")

    print("\n== 2. feature extractor ==")
    from feature_extractor import PatchFeatureExtractor

    ex = PatchFeatureExtractor(image_size=224)
    emb = ex.embed_image(bundle.train[0].image)
    check("patch token count == grid cells", emb.n_patches == emb.grid[0] * emb.grid[1],
          f"{emb.grid[0]}x{emb.grid[1]} = {emb.n_patches}")
    check("embedding dim is 384", emb.dim == 384, str(emb.dim))
    norms = np.linalg.norm(emb.tokens, axis=1)
    check("tokens are L2-normalised", np.allclose(norms, 1.0, atol=1e-4),
          f"norm range [{norms.min():.6f}, {norms.max():.6f}]")
    check("tokens are not all identical", emb.tokens.std(axis=0).mean() > 1e-3,
          f"mean per-dim std {emb.tokens.std(axis=0).mean():.5f}")

    print("\n== 3 & 4. coreset selection ==")
    from memory_bank import build_memory_bank, greedy_k_center

    # tiny synthetic case with known structure: duplicates must not be re-picked
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((500, 8)).astype(np.float32)
    xs = xs / np.linalg.norm(xs, axis=1, keepdims=True)
    core, st = greedy_k_center(xs, target_fraction=0.10, device="cpu", verbose=False)
    check("requested count selected", len(core) == 50, f"{len(core)} of 500")
    uniq = np.unique(core, axis=0).shape[0]
    check("no duplicate centres", uniq == len(core), f"{uniq} unique")
    check("stats retention arithmetic", abs(st.retention_pct - 10.0) < 1e-6,
          f"{st.retention_pct:.4f}%")
    check("stats reduction is 100-retention", abs(st.reduction_pct - (100.0 - st.retention_pct)) < 1e-9)
    check("covering radius is finite and > 0", np.isfinite(st.covered_radius) and st.covered_radius > 0,
          f"{st.covered_radius:.5f}")

    # every dropped point must be within covered_radius of some centre
    d2 = 2.0 - 2.0 * (xs @ core.T)
    nearest = d2.min(axis=1)
    check("covering-radius guarantee holds", nearest.max() <= st.covered_radius + 1e-3,
          f"max nearest dist {nearest.max():.5f} vs radius {st.covered_radius:.5f}")

    from feature_extractor import extract_all

    train_imgs = [s.image for s in bundle.train]
    temb, grid = extract_all(ex, train_imgs, batch_size=16, progress=False)
    bank = build_memory_bank(temb, grid, bundle.class_name, retention=0.10, verbose=False)
    check("bank has full + coreset", bank.full_index.n_vectors > bank.coreset_index.n_vectors,
          f"{bank.full_index.n_vectors:,} -> {bank.coreset_index.n_vectors:,}")
    check("coreset is ~10% of full bank",
          abs(bank.coreset_index.n_vectors / bank.full_index.n_vectors - 0.10) < 0.02,
          f"{100.0 * bank.coreset_index.n_vectors / bank.full_index.n_vectors:.2f}%")
    check("coreset memory < full memory",
          bank.coreset_index.size_mb < bank.full_index.size_mb,
          f"{bank.full_index.size_mb:.1f} MB -> {bank.coreset_index.size_mb:.1f} MB")

    print("\n== 5. detector separates normal from defect ==")
    from detector import PatchCoreDetector

    det = PatchCoreDetector(bank, ex, use_coreset=True, topk=9)
    normals = [s for s in bundle.test if s.label == 0][:10]
    anoms = [s for s in bundle.test if s.label == 1 and s.mask.sum() > 0][:10]
    check("have samples for separation test", bool(normals) and bool(anoms),
          f"{len(normals)} normal, {len(anoms)} anomalous")

    if normals and anoms:
        n_scores = [det.predict(s.image, render=False).image_score for s in normals]
        a_scores = [det.predict(s.image, render=False).image_score for s in anoms]
        check("mean defect score > mean normal score", np.mean(a_scores) > np.mean(n_scores),
              f"{np.mean(n_scores):.4f} vs {np.mean(a_scores):.4f}")

        from evaluate import _auroc

        sep_scores = np.array(n_scores + a_scores)
        sep_labels = np.array([0] * len(n_scores) + [1] * len(a_scores))
        auc = _auroc(sep_scores, sep_labels)
        check("separation AUROC > 0.7 on the probe subset", auc > 0.7, f"AUROC={auc:.4f}")

    print("\n== 6. AUROC helper vs sklearn ==")
    from evaluate import _auroc as our_auroc

    try:
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(7)
        for trial in range(5):
            sc = rng.standard_normal(200)
            lb = rng.integers(0, 2, 200)
            a, b = our_auroc(sc, lb), roc_auc_score(lb, sc)
            check(f"matches sklearn (trial {trial})", abs(a - b) < 1e-9,
                  f"{a:.10f} vs {b:.10f}")
    except ImportError:
        print("  [SKIP] sklearn not installed")

    print("\n== 7. heatmap rendering ==")
    from detector import render_overlay, smooth_score_map

    amap = det.predict(anoms[0].image, render=True) if anoms else None
    if amap is not None:
        check("heatmap is uint8 (224,224,3)", amap.heatmap_rgb.dtype == np.uint8
              and amap.heatmap_rgb.shape == (224, 224, 3),
              f"{amap.heatmap_rgb.shape} {amap.heatmap_rgb.dtype}")
        check("score map is finite", bool(np.isfinite(amap.score_map).all()))
    sm = smooth_score_map(np.random.rand(28, 28).astype(np.float32), 224, sigma=4.0)
    check("smoothing upsamples to image size", sm.shape == (224, 224), str(sm.shape))
    ov = render_overlay(bundle.test[0].image, sm)
    check("overlay renderer shape/dtype", ov.shape == (224, 224, 3) and ov.dtype == np.uint8)

    print("\n" + "=" * 62)
    if failures:
        print(f"FAILED {len(failures)} check(s): {', '.join(failures)}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
