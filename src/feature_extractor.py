"""FactoryGuard — multi-scale patch embedding extractor.

Backbone: ImageNet-pretrained ResNet-18 (torchvision), used as a fixed feature
extractor. Following PatchCore (Roth et al., CVPR 2022) we read the intermediate
feature maps at two scales (``layer2`` -> stride 8, ``layer3`` -> stride 16),
adaptively average-pool the coarse map up to the fine grid, concatenate the two
descriptors per spatial location, then L2-normalise every patch vector.

Each spatial location becomes one "patch token": a local-neighbourhood descriptor
with a receptive field far larger than its stride. These tokens are the vectors
that get indexed in the memory bank — exactly analogous to chunk embeddings in a
retrieval index.

Output for an image of size S:
    layer2 : S/8  x S/8  x 128
    layer3 : S/16 x S/16 x 256  -> upsampled to S/8 x S/8
    concat : S/8  x S/8  x 384  -> L2-normalised per location

At S=224 that yields 28x28 = 784 patch tokens per image.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet18_Weights


@dataclass
class PatchEmbedding:
    """Patch tokens for one image, plus the spatial grid they live on."""

    tokens: np.ndarray  # (N, D) float32, L2-normalised rows
    grid: Tuple[int, int]  # (H, W) of the patch grid
    image_size: int

    @property
    def n_patches(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def dim(self) -> int:
        return int(self.tokens.shape[1])

    def to_map(self) -> np.ndarray:
        """Reshape tokens to a (H, W, D) map."""
        h, w = self.grid
        return self.tokens.reshape(h, w, self.dim)


class PatchFeatureExtractor:
    """ResNet-18 multi-scale patch embedder (frozen, eval mode)."""

    def __init__(
        self,
        device: Optional[str] = None,
        image_size: int = 224,
        layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
    ) -> None:
        self.image_size = image_size
        self.layers = tuple(layers)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Identity()
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net.to(self.device)

        # ImageNet normalisation constants
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        self._dims = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}
        self.out_dim = sum(self._dims[l] for l in self.layers)

    # ---- internals ---------------------------------------------------------------
    @torch.no_grad()
    def _forward_maps(self, batch: torch.Tensor) -> List[torch.Tensor]:
        """Run the trunk once, collect the requested intermediate feature maps."""
        x = (batch - self.mean) / self.std
        wanted = {l: i for i, l in enumerate(self.layers)}
        out: List[torch.Tensor] = [None] * len(self.layers)  # type: ignore

        x = self.net.conv1(x)
        x = self.net.bn1(x)
        x = self.net.relu(x)
        x = self.net.maxpool(x)
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = getattr(self.net, name)(x)
            if name in wanted:
                out[wanted[name]] = x
        return out  # type: ignore

    @torch.no_grad()
    def embed_batch(self, images: np.ndarray | torch.Tensor) -> np.ndarray:
        """images: (B, H, W, 3) uint8 or (B, 3, H, W) float -> (B, N, D) tokens."""
        if isinstance(images, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
            if t.dtype == torch.uint8:
                t = t.float().div_(255.0)
            if t.ndim == 4 and t.shape[-1] == 3:
                t = t.permute(0, 3, 1, 2)
        else:
            t = images.to(self.device)
            if t.dtype == torch.uint8:
                t = t.float().div_(255.0)

        maps = self._forward_maps(t)
        # Use the finest participating map as the target grid
        target_h, target_w = maps[0].shape[-2:]
        feats = []
        for m in maps:
            if m.shape[-2:] != (target_h, target_w):
                m = F.interpolate(m, size=(target_h, target_w), mode="bilinear", align_corners=False)
            feats.append(m)

        stacked = torch.cat(feats, dim=1)  # (B, D, H, W)
        b, d, h, w = stacked.shape
        tokens = stacked.permute(0, 2, 3, 1).reshape(b, h * w, d)
        tokens = F.normalize(tokens, p=2.0, dim=-1)  # L2-normalise each patch
        return tokens.cpu().numpy().astype(np.float32)

    def embed_image(self, image: np.ndarray) -> PatchEmbedding:
        tokens = self.embed_batch(image[None, ...])[0]
        h, w = self.grid_shape(self.image_size)
        return PatchEmbedding(tokens=tokens, grid=(h, w), image_size=self.image_size)

    def embed_many(
        self,
        images: Iterable[np.ndarray],
        batch_size: int = 16,
        progress: bool = False,
    ) -> np.ndarray:
        """Stack embeddings for a stream of images into one (M, D) matrix."""
        chunks: List[np.ndarray] = []
        buf: List[np.ndarray] = []
        n = 0
        iterator = images
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(images, desc="embed", leave=False)
            except ImportError:
                pass
        for im in iterator:
            buf.append(im)
            n += 1
            if len(buf) == batch_size:
                emb = self.embed_batch(np.stack(buf))
                chunks.append(emb.reshape(-1, emb.shape[-1]))
                buf = []
        if buf:
            emb = self.embed_batch(np.stack(buf))
            chunks.append(emb.reshape(-1, emb.shape[-1]))
        if not chunks:
            h, w = self.grid_shape(self.image_size)
            return np.zeros((0, h * w, self.out_dim), np.float32)
        return np.concatenate(chunks, axis=0)

    def grid_shape(self, image_size: int) -> Tuple[int, int]:
        """Patch grid the trunk actually produces for a square input.

        The trunk downsamples by a factor of 8 (conv1 stride 2 -> maxpool stride 2
        -> layer2 stride 2), with *no* padding-induced size rounding beyond the
        initial conv, so the grid is ``ceil(size / 8)`` — not ``size // 8`` on a
        32-pixel multiple. Getting this wrong silently mismatches the reshape
        (e.g. 200px -> 25x25, not 28x28), so it is derived directly from the
        stride rather than guessed.
        """
        g = int(math.ceil(image_size / 8.0))
        return g, g

    def describe(self) -> str:
        return (
            f"PatchFeatureExtractor(resnet18, layers={self.layers}, "
            f"dim={self.out_dim}, image_size={self.image_size}, device={self.device.type})"
        )


def extract_all(
    extractor: PatchFeatureExtractor,
    images: Sequence[np.ndarray],
    batch_size: int = 16,
    progress: bool = True,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Embed a list of images -> (n_images, n_patches, dim) float32."""
    if not images:
        h, w = extractor.grid_shape(extractor.image_size)
        return np.zeros((0, h * w, extractor.out_dim), np.float32), (h, w)
    flat = extractor.embed_many(images, batch_size=batch_size, progress=progress)
    h, w = extractor.grid_shape(extractor.image_size)
    n_img = len(images)
    return flat.reshape(n_img, h * w, extractor.out_dim), (h, w)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sanity-check the patch embedder")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args(argv)

    ex = PatchFeatureExtractor(image_size=args.image_size)
    print(ex.describe())
    dummy = (np.random.rand(args.batch, args.image_size, args.image_size, 3) * 255).astype(np.uint8)
    t0 = time.perf_counter()
    emb = ex.embed_batch(dummy)
    dt = (time.perf_counter() - t0) * 1000
    print(f"batch={args.batch} -> {emb.shape} in {dt:.1f} ms ({dt/args.batch:.1f} ms/img)")
    norms = np.linalg.norm(emb[0], axis=-1)
    print(f"per-patch L2 norms: min={norms.min():.6f} max={norms.max():.6f} (expect ~1.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
