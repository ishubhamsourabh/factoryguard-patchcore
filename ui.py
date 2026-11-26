"""FactoryGuard — Streamlit inspection UI.

Run:
    streamlit run ui.py

Upload a part image, or pick one from the loaded test set, and the app shows the
anomaly score against the decision threshold, the Gaussian-smoothed heatmap
overlay, and the patch-score map. It also displays the measured coreset
compression statistics so the memory/speed trade-off is visible in the product
rather than buried in a results file.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import get_dataset  # noqa: E402
from detector import PatchCoreDetector, render_overlay  # noqa: E402
from feature_extractor import PatchFeatureExtractor, extract_all  # noqa: E402
from memory_bank import MemoryBank, build_memory_bank  # noqa: E402

DATA_ROOT = "data"
CLASS_NAME = "capsule"
IMAGE_SIZE = 224
ARTIFACT_DIR = Path("artifacts")

st.set_page_config(
    page_title="FactoryGuard — PatchCore Inspector",
    page_icon="🔍",
    layout="wide",
)


# --------------------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading ResNet-18 backbone…")
def load_extractor():
    return PatchFeatureExtractor(image_size=IMAGE_SIZE)


@st.cache_resource(show_spinner="Building patch memory bank…")
def load_bank(_extractor, class_name: str, retention: float, use_saved: bool = True):
    if use_saved:
        f = ARTIFACT_DIR / f"{class_name}_bank.npz"
        if f.exists():
            d = np.load(f, allow_pickle=False)
            return MemoryBank(
                full_vectors=d["full"],
                coreset_vectors=d["coreset"],
                grid=tuple(int(v) for v in d["grid"]),  # type: ignore[arg-type]
                class_name=class_name,
            ), "saved artifact"
    bundle = get_dataset(DATA_ROOT, class_name, IMAGE_SIZE, verbose=False)
    emb, grid = extract_all(_extractor, [s.image for s in bundle.train], batch_size=16, progress=False)
    bank = build_memory_bank(emb, grid, bundle.class_name, retention, verbose=False)
    return bank, bundle.source


@st.cache_resource(show_spinner="Loading test split…")
def load_test_split(class_name: str):
    bundle = get_dataset(DATA_ROOT, class_name, IMAGE_SIZE, verbose=False)
    return bundle


def main() -> None:
    st.title("🔍 FactoryGuard — PatchCore Anomaly Inspector")
    st.caption(
        "Unsupervised industrial defect detection · ResNet-18 patch embeddings · "
        "greedy k-Center coreset vector memory"
    )

    # ---------------- sidebar -------------------------------------------------
    with st.sidebar:
        st.header("Configuration")
        bank_mode = st.radio(
            "Memory bank",
            ["Coreset (10%)", "Full bank"],
            index=0,
            help="Compare compression vs accuracy directly.",
        )
        use_coreset = bank_mode.startswith("Coreset")
        # Default matches the threshold measured by src/evaluate.py on held-out
        # normals (median + 2.5*MAD). Overridable per inspection line.
        threshold = st.slider(
            "Decision threshold", 0.0, 1.0, 0.2435, 0.005,
            help=(
                "Score above this => defect. Default is median + 2.5·MAD of held-out "
                "normal scores (measured: recall 0.75, precision 0.98 on the capsule split)."
            ),
        )
        st.divider()
        st.caption("Bank is built from training normals only — never from test data.")

    extractor = load_extractor()
    retention = 0.10
    bank, source = load_bank(extractor, CLASS_NAME, retention)

    det = PatchCoreDetector(
        bank, extractor, use_coreset=use_coreset, topk=9, threshold=threshold
    )

    # ---------------- metrics row --------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bank vectors", f"{det.index.n_vectors:,}",
              delta=f"{(det.index.n_vectors/max(1,bank.full_index.n_vectors)-1)*100:+.0f}% vs full")
    c2.metric("Memory", f"{det.index.size_mb:.2f} MB",
              delta=f"{det.index.size_mb - bank.full_index.size_mb:+.2f} MB")
    c3.metric("Patch grid", f"{bank.grid[0]}×{bank.grid[1]}")
    c4.metric("Data source", "SYNTHETIC" if source == "synthetic" else "MVTec AD")

    if source == "synthetic":
        st.warning(
            "**Synthetic data mode** — procedural PCB imagery is in use because no "
            "MVTec AD dataset was found. Results are not comparable to published benchmarks.",
            icon="⚠️",
        )

    st.divider()

    # ---------------- input ---------------------------------------------------
    tab_upload, tab_gallery = st.tabs(["📤 Upload image", "🖼️ Pick from test set"])

    image: Optional[np.ndarray] = None
    true_label = None

    with tab_upload:
        up = st.file_uploader("Part image", type=["png", "jpg", "jpeg", "bmp"])
        if up is not None:
            from PIL import Image

            pil = Image.open(io.BytesIO(up.read())).convert("RGB")
            pil = pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
            image = np.asarray(pil, dtype=np.uint8)

    with tab_gallery:
        bundle = load_test_split(CLASS_NAME)
        options = list(range(len(bundle.test)))
        labels = [
            f"{'DEFECT' if s.label else 'normal':>6} · {s.name}" for s in bundle.test
        ]
        pick = st.selectbox("Test image", options, format_func=lambda i: labels[i])
        if st.button("Load selected", type="primary"):
            st.session_state["picked"] = pick
        if "picked" in st.session_state:
            s = bundle.test[st.session_state["picked"]]
            image = s.image
            true_label = s.label

    # ---------------- predict -------------------------------------------------
    if image is not None:
        t0 = time.perf_counter()
        res = det.predict(image, threshold=threshold, render=True)
        dt = (time.perf_counter() - t0) * 1000

        left, mid, right = st.columns(3)
        left.image(image, caption="Input", width="stretch")
        mid.image(res.heatmap_rgb, caption="Anomaly heatmap overlay", width="stretch")

        norm = res.score_map - res.score_map.min()
        norm = norm / (norm.max() + 1e-12)
        right.image(
            (norm * 255).astype(np.uint8),
            caption=f"Score map ({bank.grid[0]}×{bank.grid[1]} patches, smoothed)",
            width="stretch",
            clamp=True,
        )

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        verdict = "🔴 DEFECT" if res.is_defect else "🟢 PASS"
        m1.metric("Verdict", verdict)
        m2.metric("Anomaly score", f"{res.image_score:.4f}",
                  delta=f"{res.image_score - threshold:+.4f} vs threshold")
        m3.metric("Max patch score", f"{float(res.patch_scores.max()):.4f}")
        m4.metric("Latency", f"{dt:.1f} ms")

        if true_label is not None:
            correct = (true_label == 1) == res.is_defect
            (st.success if correct else st.error)(
                f"Ground truth: {'DEFECT' if true_label else 'normal'} · "
                f"prediction {'correct' if correct else 'INCORRECT'}"
            )

        with st.expander("Per-patch score distribution"):
            # Rendered with a native histogram rather than pandas: pandas' binary
            # wheels can be blocked by host Application Control policies, and a
            # diagnostics panel must never take the whole app down.
            vals = np.sort(res.patch_scores.ravel())[::-1]
            top = vals[:50]
            st.caption("Top 50 patch scores (descending)")
            st.bar_chart(
                {"rank": list(range(1, len(top) + 1)), "score": top.tolist()},
                x="rank",
                y="score",
                height=200,
            )
            st.caption(
                f"mean={res.patch_scores.mean():.4f} · "
                f"p95={np.percentile(res.patch_scores, 95):.4f} · "
                f"max={res.patch_scores.max():.4f}"
            )
    else:
        st.info("Upload a part image or pick one from the test set to begin.")

    # ---------------- footer stats -------------------------------------------
    with st.expander("📊 Memory bank statistics"):
        if bank.stats:
            s = bank.stats
            st.write(
                {
                    "full bank vectors": s.n_input,
                    "coreset vectors": s.n_selected,
                    "retention %": round(s.retention_pct, 2),
                    "memory reduction %": round(s.reduction_pct, 2),
                    "full bank MB": round(s.full_bank_mb, 2),
                    "coreset MB": round(s.bank_mb, 2),
                    "covering radius": round(s.covered_radius, 4),
                    "selection time (s)": round(s.selection_time_s, 2),
                }
            )
        st.caption("Latency measured by exact kNN over the selected bank.")


if __name__ == "__main__":
    main()
