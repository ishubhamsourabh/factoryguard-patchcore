"""FactoryGuard — dataset loading.

Two modes, both producing an identical in-memory structure:

1. ``mvtec``      — reads a real MVTec AD class from the canonical on-disk layout
                    (``<root>/<class>/train/good``, ``test/<defect>``, ``ground_truth/...``).
2. ``synthetic``  — if no MVTec data is present, generates a deterministic,
                    clearly-labelled synthetic PCB inspect dataset with exact
                    pixel ground truth. Synthetic mode is always disclosed in the
                    bundle metadata and printed to stdout.

The synthetic generator is NOT a toy placeholder: it renders PCB-like surfaces
(copper traces, pads, vias, silkscreen) and injects five physically-plausible
defect families with pixel-accurate masks, so that image- and pixel-level metrics
are meaningful and comparable to the real dataset.

Run as a CLI to materialise the synthetic dataset on disk::

    python src/data_loader.py --generate-synthetic --out data
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------

DEFECT_TYPES = ("scratch", "missing_copper", "solder_bridge", "contamination", "crack")


@dataclass
class Sample:
    """One image + its pixel-exact anomaly mask."""

    image: np.ndarray  # (H, W, 3) uint8 RGB
    mask: np.ndarray  # (H, W) uint8 in {0, 1}
    label: int  # 0 = normal, 1 = anomalous
    name: str

    @property
    def is_anomalous(self) -> bool:
        return self.label == 1


@dataclass
class DatasetBundle:
    """A complete train/test split for one object class."""

    class_name: str
    train: List[Sample] = field(default_factory=list)  # normal-only by construction
    test: List[Sample] = field(default_factory=list)
    source: str = "unknown"  # "mvtec" | "synthetic"
    image_size: int = 224
    root: Optional[str] = None

    # ---- convenience -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.train) + len(self.test)

    @property
    def n_normal_test(self) -> int:
        return sum(1 for s in self.test if s.label == 0)

    @property
    def n_anomalous_test(self) -> int:
        return sum(1 for s in self.test if s.label == 1)

    def fingerprint(self) -> str:
        """Stable content hash used to cache feature banks."""
        import hashlib

        h = hashlib.sha256()
        h.update(f"{self.class_name}|{self.source}|{self.image_size}|".encode())
        for s in self.train:
            h.update(s.name.encode())
            h.update(str(int(s.image[:, :, 0].sum())).encode())
        for s in self.test:
            h.update(s.name.encode())
            h.update(str(int(s.image[:, :, 0].sum())).encode())
        return h.hexdigest()[:16]

    def summary(self) -> str:
        lines = [
            f"class_name : {self.class_name}",
            f"source     : {self.source}"
            + ("   [SYNTHETIC — not real MVTec AD imagery]" if self.source == "synthetic" else ""),
            f"image_size : {self.image_size}x{self.image_size}",
            f"train      : {len(self.train)} normal images",
            f"test       : {len(self.test)} images "
            f"({self.n_normal_test} normal, {self.n_anomalous_test} anomalous)",
        ]
        if self.n_anomalous_test:
            by_type: Dict[str, int] = {}
            for s in self.test:
                if s.label == 1:
                    key = s.name.split("/")[0] if "/" in s.name else "anomaly"
                    by_type[key] = by_type.get(key, 0) + 1
            lines.append("defects    : " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Image IO helpers
# --------------------------------------------------------------------------------------


def _read_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8).copy()


def _read_mask(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L")
        if im.size != (size, size):
            im = im.resize((size, size), Image.NEAREST)
        return (np.asarray(im) > 127).astype(np.uint8)


# --------------------------------------------------------------------------------------
# MVTec AD
# --------------------------------------------------------------------------------------


SYNTHETIC_MARKER = "SYNTHETIC_DATASET.json"


def is_synthetic_dir(d: Path) -> bool:
    """True if ``d`` is a synthetic class directory written by this module.

    Synthetic data deliberately uses the same ``train/good`` layout as MVTec AD so
    one loader can read both. That means layout alone cannot tell them apart — the
    marker file is the only reliable provenance signal, and trusting it is what
    stops synthetic data being silently reported as real MVTec AD.
    """
    return (Path(d) / SYNTHETIC_MARKER).is_file()


def find_mvtec_root(path: str | Path) -> Optional[Path]:
    """Walk upward looking for a directory that contains ``<class>/train/good``.

    Synthetic class directories are excluded: they share the MVTec layout but are
    procedurally generated, so a run on them must never claim MVTec provenance.
    """
    p = Path(path).expanduser().resolve()
    if p.is_file():
        p = p.parent
    for candidate in [p, *p.parents]:
        try:
            for child in candidate.iterdir():
                if (
                    child.is_dir()
                    and (child / "train" / "good").is_dir()
                    and not is_synthetic_dir(child)
                ):
                    return candidate
        except (PermissionError, OSError):
            continue
        if len(candidate.parts) <= 1:
            break
    return None


def available_classes(root: str | Path) -> List[str]:
    """Real MVTec AD class names under ``root`` (synthetic classes excluded)."""
    root = Path(root)
    out = []
    for child in sorted(root.iterdir()):
        if (
            child.is_dir()
            and (child / "train" / "good").is_dir()
            and not is_synthetic_dir(child)
        ):
            out.append(child.name)
    return out


def load_mvtec_class(
    root: str | Path,
    class_name: str,
    image_size: int = 224,
    limit_train: Optional[int] = None,
    limit_test: Optional[int] = None,
) -> DatasetBundle:
    """Load one MVTec AD class into a :class:`DatasetBundle`."""
    root = Path(root)
    cdir = root / class_name
    if not (cdir / "train" / "good").is_dir():
        raise FileNotFoundError(f"no MVTec class directory at {cdir}")

    bundle = DatasetBundle(
        class_name=class_name, source="mvtec", image_size=image_size, root=str(root)
    )

    train_files = sorted((cdir / "train" / "good").glob("*.png"))
    if limit_train:
        train_files = train_files[:limit_train]
    for f in train_files:
        bundle.train.append(
            Sample(
                image=_read_image(f, image_size),
                mask=np.zeros((image_size, image_size), np.uint8),
                label=0,
                name=f"good/{f.name}",
            )
        )

    test_dir = cdir / "test"
    test_entries: List[Tuple[Path, str, int]] = []
    for d in sorted(test_dir.iterdir()):
        if not d.is_dir():
            continue
        label = 0 if d.name == "good" else 1
        for f in sorted(d.glob("*.png")):
            test_entries.append((f, d.name, label))
    if limit_test:
        # keep both classes represented when truncating
        normals = [e for e in test_entries if e[2] == 0]
        anomalies = [e for e in test_entries if e[2] == 1]
        half = max(1, limit_test // 2)
        test_entries = normals[:half] + anomalies[: limit_test - min(half, len(normals))]

    zero_mask = np.zeros((image_size, image_size), np.uint8)
    for f, defect, label in test_entries:
        if label == 1:
            mask_path = cdir / "ground_truth" / defect / f"{f.stem}_mask.png"
            mask = _read_mask(mask_path, image_size) if mask_path.exists() else zero_mask.copy()
        else:
            mask = zero_mask.copy()
        bundle.test.append(
            Sample(
                image=_read_image(f, image_size),
                mask=mask,
                label=label,
                name=f"{defect}/{f.name}",
            )
        )
    return bundle


# --------------------------------------------------------------------------------------
# Synthetic PCB generator
# --------------------------------------------------------------------------------------

_BG = np.array([24, 56, 43], dtype=np.float32)  # solder-mask green
_COPPER = (198, 158, 94)
_COPPER_DARK = (150, 114, 62)
_SILK = (232, 232, 224)


def _draw_pcb_surface(rng: np.random.Generator, size: int) -> Image.Image:
    """Render a defect-free PCB-ish surface: substrate, traces, pads, vias, silkscreen."""
    img = np.tile(_BG, (size, size, 1))
    # fibre texture + faint weave
    img += rng.normal(0.0, 5.0, (size, size, 1)).astype(np.float32)
    weave = 4.0 * np.sin(np.linspace(0, 40 * math.pi, size))[:, None, None]
    img += weave
    img = np.clip(img, 0, 255).astype(np.uint8)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)

    # --- copper traces (random-walk polylines) ---
    for _ in range(int(rng.integers(7, 12))):
        x = float(rng.integers(12, size - 12))
        y = float(rng.integers(12, size - 12))
        ang = float(rng.uniform(0, 2 * math.pi))
        pts = [(x, y)]
        for _ in range(int(rng.integers(2, 5))):
            ang += float(rng.uniform(-math.pi / 2.4, math.pi / 2.4))
            step = float(rng.integers(18, max(22, size // 4)))
            x = float(np.clip(x + step * math.cos(ang), 8, size - 8))
            y = float(np.clip(y + step * math.sin(ang), 8, size - 8))
            pts.append((x, y))
        w = int(rng.integers(2, 5))
        draw.line(pts, fill=_COPPER, width=w, joint="curve")
        draw.line(pts, fill=_COPPER_DARK, width=max(1, w - 2), joint="curve")

    # --- pads (circular copper lands) ---
    for _ in range(int(rng.integers(6, 12))):
        cx, cy = float(rng.integers(14, size - 14)), float(rng.integers(14, size - 14))
        r = float(rng.integers(3, 8))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_COPPER, outline=_COPPER_DARK)
        draw.ellipse([cx - r / 2.2, cy - r / 2.2, cx + r / 2.2, cy + r / 2.2], fill=(20, 26, 24))

    # --- vias (drilled holes in pads) ---
    for _ in range(int(rng.integers(3, 7))):
        cx, cy = float(rng.integers(16, size - 16)), float(rng.integers(16, size - 16))
        r = float(rng.integers(2, 4))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=_COPPER, width=2)

    # --- silkscreen reference marks ---
    for _ in range(int(rng.integers(3, 7))):
        x = float(rng.integers(10, size - 40))
        y = float(rng.integers(10, size - 10))
        w = float(rng.integers(8, 28))
        draw.line([(x, y), (x + w, y)], fill=_SILK, width=1)
        draw.line([(x, y - 3), (x, y + 3)], fill=_SILK, width=1)

    # --- soft lighting falloff (sensor vignette) ---
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size / 2, size / 2
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2)
    gain = 1.06 - 0.18 * rad**2
    arr = np.asarray(pil).astype(np.float32) * gain[:, :, None]
    arr += rng.normal(0.0, 2.5, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _apply_defect(
    base: Image.Image, rng: np.random.Generator, defect: str, size: int
) -> Tuple[Image.Image, np.ndarray]:
    """Inject one defect; return the corrupted image and its ground-truth mask."""
    img = base.copy()
    draw = ImageDraw.Draw(img)
    mask_img = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask_img)

    cx = int(rng.integers(size // 5, size - size // 5))
    cy = int(rng.integers(size // 5, size - size // 5))
    scale = size / 256.0

    if defect == "scratch":
        # bright gouge across the surface
        ang = float(rng.uniform(0, math.pi))
        L = int(rng.integers(int(35 * scale), int(70 * scale)))
        x2 = int(cx + L * math.cos(ang))
        y2 = int(cy + L * math.sin(ang))
        w = int(max(2, rng.integers(2, 4) * scale))
        draw.line([(cx, cy), (x2, y2)], fill=(236, 232, 220), width=w)
        mdraw.line([(cx, cy), (x2, y2)], fill=255, width=w + 2)

    elif defect == "missing_copper":
        # a rectangular bite taken out of the conductive layer
        w = int(rng.integers(int(18 * scale), int(34 * scale)))
        h = int(rng.integers(int(12 * scale), int(26 * scale)))
        box = [cx, cy, cx + w, cy + h]
        draw.rectangle(box, fill=tuple(int(v) for v in _BG))
        mdraw.rectangle(box, fill=255)

    elif defect == "solder_bridge":
        # excess solder shorting two adjacent features
        rw = int(rng.integers(int(10 * scale), int(18 * scale)))
        rh = int(rng.integers(int(6 * scale), int(12 * scale)))
        box = [cx, cy, cx + rw, cy + rh]
        draw.ellipse(box, fill=(226, 222, 208), outline=(178, 174, 160))
        mdraw.ellipse(box, fill=255)

    elif defect == "contamination":
        # irregular foreign blob
        pts = []
        n = int(rng.integers(7, 11))
        r0 = float(rng.integers(int(9 * scale), int(16 * scale)))
        for i in range(n):
            a = 2 * math.pi * i / n
            r = r0 * float(rng.uniform(0.6, 1.35))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        draw.polygon(pts, fill=(96, 62, 38), outline=(64, 40, 24))
        mdraw.polygon(pts, fill=255)

    elif defect == "crack":
        # hairline crack: thin zig-zag
        x, y = float(cx), float(cy)
        ang = float(rng.uniform(0, 2 * math.pi))
        pts = [(x, y)]
        for _ in range(int(rng.integers(4, 8))):
            ang += float(rng.uniform(-0.9, 0.9))
            step = float(rng.integers(int(6 * scale), int(12 * scale)))
            x = float(np.clip(x + step * math.cos(ang), 2, size - 3))
            y = float(np.clip(y + step * math.sin(ang), 2, size - 3))
            pts.append((x, y))
        draw.line(pts, fill=(18, 18, 20), width=max(1, int(1.6 * scale)))
        mdraw.line(pts, fill=255, width=max(2, int(3 * scale)))
    else:
        raise ValueError(f"unknown defect type: {defect}")

    mask = np.asarray(mask_img, dtype=np.uint8)
    mask = (mask > 127).astype(np.uint8)
    return img, mask


def generate_synthetic_dataset(
    out_root: str | Path,
    n_train: int = 160,
    n_test: int = 90,
    image_size: int = 256,
    seed: int = 1337,
    overwrite: bool = False,
) -> Path:
    """Write a synthetic PCB dataset in MVTec AD layout so the same loader reads it.

    Layout::

        <out_root>/pcb_synthetic/train/good/000.png
        <out_root>/pcb_synthetic/test/good/000.png
        <out_root>/pcb_synthetic/test/<defect>/000.png
        <out_root>/pcb_synthetic/ground_truth/<defect>/000_mask.png
    """
    root = Path(out_root) / "pcb_synthetic"
    if root.exists() and not overwrite:
        return root

    rng = np.random.default_rng(seed)
    dirs = {
        "train": root / "train" / "good",
        "test_good": root / "test" / "good",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for dt in DEFECT_TYPES:
        (root / "test" / dt).mkdir(parents=True, exist_ok=True)
        (root / "ground_truth" / dt).mkdir(parents=True, exist_ok=True)

    # ---- train: normal surfaces only ----
    for i in range(n_train):
        _draw_pcb_surface(rng, image_size).save(dirs["train"] / f"{i:04d}.png")

    # ---- test: split between normal and the five defect families ----
    n_anom = int(round(n_test * 0.62))
    n_normal = n_test - n_anom
    for i in range(n_normal):
        _draw_pcb_surface(rng, image_size).save(dirs["test_good"] / f"{i:04d}.png")

    per_type = n_anom // len(DEFECT_TYPES)
    idx = 0
    for dt in DEFECT_TYPES:
        for _ in range(per_type):
            base = _draw_pcb_surface(rng, image_size)
            img, mask = _apply_defect(base, rng, dt, image_size)
            img.save(root / "test" / dt / f"{idx:04d}.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                root / "ground_truth" / dt / f"{idx:04d}_mask.png"
            )
            idx += 1

    meta = {
        "class": "pcb_synthetic",
        "generator": "factoryguard.data_loader.generate_synthetic_dataset",
        "seed": seed,
        "image_size": image_size,
        "n_train": n_train,
        "n_test": n_normal + per_type * len(DEFECT_TYPES),
        "defect_types": list(DEFECT_TYPES),
        "disclosure": "SYNTHETIC imagery — generated procedurally, not MVTec AD.",
    }
    (root / "SYNTHETIC_DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root


def load_synthetic_class(
    root: str | Path,
    class_name: str = "pcb_synthetic",
    image_size: int = 224,
    limit_train: Optional[int] = None,
    limit_test: Optional[int] = None,
) -> DatasetBundle:
    """Load a previously generated synthetic dataset from disk."""
    root = Path(root)
    cdir = root / class_name if (root / class_name).is_dir() else root
    if not (cdir / "train" / "good").is_dir():
        raise FileNotFoundError(f"no synthetic dataset at {cdir}")

    bundle = DatasetBundle(
        class_name=cdir.name, source="synthetic", image_size=image_size, root=str(cdir)
    )
    train_files = sorted((cdir / "train" / "good").glob("*.png"))
    if limit_train:
        train_files = train_files[:limit_train]
    zero = np.zeros((image_size, image_size), np.uint8)
    for f in train_files:
        bundle.train.append(
            Sample(_read_image(f, image_size), zero.copy(), 0, f"good/{f.name}")
        )

    entries: List[Tuple[Path, str, int]] = []
    for d in sorted((cdir / "test").iterdir()):
        if d.is_dir():
            label = 0 if d.name == "good" else 1
            for f in sorted(d.glob("*.png")):
                entries.append((f, d.name, label))
    if limit_test:
        entries = entries[:limit_test]

    for f, defect, label in entries:
        if label:
            mp = cdir / "ground_truth" / defect / f"{f.stem}_mask.png"
            mask = _read_mask(mp, image_size) if mp.exists() else zero.copy()
        else:
            mask = zero.copy()
        bundle.test.append(Sample(_read_image(f, image_size), mask, label, f"{defect}/{f.name}"))
    return bundle


# --------------------------------------------------------------------------------------
# Unified entry point
# --------------------------------------------------------------------------------------


def get_dataset(
    data_root: str | Path | None = None,
    class_name: str | None = None,
    image_size: int = 224,
    limit_train: Optional[int] = None,
    limit_test: Optional[int] = None,
    allow_synthetic: bool = True,
    verbose: bool = True,
) -> DatasetBundle:
    """Load real MVTec AD if available, else fall back to the synthetic PCB set."""
    roots = [data_root] if data_root else ["data", ".", "datasets", "~/mvtec"]
    mvtec_root = None
    for r in roots:
        if r is None:
            continue
        try:
            found = find_mvtec_root(r)
        except (OSError, FileNotFoundError):
            found = None
        if found is not None:
            mvtec_root = found
            break

    if mvtec_root is not None:
        classes = available_classes(mvtec_root)
        cls = class_name or ("capsule" if "capsule" in classes else classes[0])
        if cls not in classes:
            raise FileNotFoundError(f"class {cls!r} not in {classes}")
        bundle = load_mvtec_class(mvtec_root, cls, image_size, limit_train, limit_test)
        if verbose:
            print(f"[data] loaded REAL MVTec AD from {mvtec_root}")
        return bundle

    if not allow_synthetic:
        raise FileNotFoundError("no MVTec AD dataset found and synthetic mode disabled")

    # try a previously generated synthetic set
    syn_root = Path(data_root or "data")
    candidate = syn_root / "pcb_synthetic"
    if not (candidate / "train" / "good").is_dir():
        if verbose:
            print("[data] no MVTec AD found -> generating synthetic PCB dataset")
        candidate = generate_synthetic_dataset(syn_root, image_size=256, seed=1337)
    if verbose:
        print("[data] *** SYNTHETIC MODE *** procedural PCB imagery, not real MVTec AD")
    return load_synthetic_class(candidate, "pcb_synthetic", image_size, limit_train, limit_test)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect or generate FactoryGuard datasets")
    ap.add_argument("--root", default="data", help="dataset root (default: data)")
    ap.add_argument("--class", dest="cls", default=None, help="MVTec class, e.g. capsule")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--generate-synthetic", action="store_true")
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-test", type=int, default=90)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    if args.generate_synthetic:
        out = generate_synthetic_dataset(
            args.root, args.n_train, args.n_test, 256, args.seed, overwrite=True
        )
        print(f"[data] synthetic dataset written to {out}")
        return 0

    bundle = get_dataset(
        args.root, args.cls, args.image_size, args.limit_train, args.limit_test
    )
    print(bundle.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
