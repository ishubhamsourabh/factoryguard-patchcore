"""Regression tests for the patch grid size.

The trunk downsamples by exactly 8, so an input of S pixels yields a
``ceil(S/8) x ceil(S/8)`` grid. An earlier revision rounded S up to a multiple
of 32 and declared 28x28 for a 200px input, while the network actually produced
25x25 — which silently broke the reshape in evaluation.

These tests pin the contract: the *declared* grid must always equal the grid the
network actually emits.

    python tests/test_grid_size.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def main() -> int:
    from feature_extractor import PatchFeatureExtractor

    print("\n== declared grid follows the stride ==")
    ex = PatchFeatureExtractor(image_size=224)
    # ceil(S/8) for a spread of sizes, including non-multiples of 32
    for size, expect in [(160, 20), (192, 24), (200, 25), (224, 28),
                         (250, 32), (256, 32), (288, 36), (320, 40)]:
        got = ex.grid_shape(size)[0]
        check(f"grid_shape({size}) == {expect}", got == expect, f"got {got}")

    print("\n== declared grid matches the network's actual output ==")
    # The real bug: verify against an actual forward pass, not just arithmetic.
    for size in (200, 224, 250):
        e = PatchFeatureExtractor(image_size=size)
        img = (np.random.default_rng(0).random((1, size, size, 3)) * 255).astype(np.uint8)
        out = e.embed_batch(img)
        n_tokens = out.shape[1]
        declared = e.grid_shape(size)
        check(
            f"{size}px -> declared {declared[0]}x{declared[1]} == {n_tokens} tokens",
            n_tokens == declared[0] * declared[1],
            f"{n_tokens} tokens vs {declared[0] * declared[1]} declared cells",
        )

    print("\n== token count and dim are stable at the benchmark size ==")
    e = PatchFeatureExtractor(image_size=224)
    emb = e.embed_image((np.random.default_rng(1).random((224, 224, 3)) * 255).astype(np.uint8))
    check("224px gives 784 patches", emb.n_patches == 784, f"{emb.n_patches}")
    check("embedding dim is 384", emb.dim == 384, f"{emb.dim}")
    norms = np.linalg.norm(emb.tokens, axis=1)
    check("tokens are L2-normalised", np.allclose(norms, 1.0, atol=1e-4),
          f"[{norms.min():.6f}, {norms.max():.6f}]")

    print("\n" + "=" * 62)
    if FAILED:
        print(f"FAILED {len(FAILED)}: {', '.join(FAILED)}")
        return 1
    print("ALL GRID-SIZE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
