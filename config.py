"""
Central configuration for the FRAME replication package.

Every runnable script imports its paths and parameters from here so that a
reviewer can configure the whole pipeline in ONE place instead of editing
individual source files. All paths are resolved relative to this file's
directory (the repo root), so scripts work regardless of the current working
directory.

Override any value with an environment variable of the same name, e.g.:

    EMBEDDINGS_CSV=/data/my_embeddings.csv python3 embeddingsimilarity.py
"""

import os
from pathlib import Path

# Repo root == directory containing this file.
ROOT = Path(__file__).resolve().parent


def _path(env_name, default_relpath):
    """Return an absolute path, overridable via environment variable."""
    val = os.environ.get(env_name)
    if val:
        return str(Path(val).expanduser().resolve())
    return str((ROOT / default_relpath).resolve())


def _val(env_name, default):
    raw = os.environ.get(env_name)
    return type(default)(raw) if raw is not None else default


# ---------------------------------------------------------------------------
# Datasets (committed in-repo under data/)
# ---------------------------------------------------------------------------
# Root directory holding all datasets and index files.
DATA_DIR = _path("DATA_DIR", "data")

# Per-dataset roots. Point each at where that dataset's screenshots live.
# Defaults assume an in-repo layout: data/<Dataset>/...
RICO_DATA_DIR = _path("RICO_DATA_DIR", "data/RICO")
AVGUST_DATA_DIR = _path("AVGUST_DATA_DIR", "data/Avgust")
AURORA_DATA_DIR = _path("AURORA_DATA_DIR", "data/AURORA")
LABELED_DATA_DIR = _path("LABELED_DATA_DIR", "data/Labeled")

# Path remapping for the precomputed rips_*.csv dumps.
# Those dumps store ABSOLUTE image paths from the machine that generated them
# (e.g. /Users/.../LabeledDataset/LabeledRICO/Settings screen/foo.jpg), and the
# retrieval evaluation re-opens each image. utils.remap_dataset_path() rewrites
# such a stored path to a local dataset root: it finds the first matching path
# SEGMENT below and re-roots everything AFTER that segment under the given root.
#
# Ordered — first match wins. Adjust the segment strings to match the exact
# directory names that appear in YOUR dumps.
DATASET_PATH_MAP = [
    ("LabeledRICO", RICO_DATA_DIR),
    ("avgust", AVGUST_DATA_DIR),
    ("AURORA", AURORA_DATA_DIR),
    ("Labeled", LABELED_DATA_DIR),
]

# ---------------------------------------------------------------------------
# FrameData — bulk-embedding datasets (UI_Embedding_main.py --bulk-process)
# ---------------------------------------------------------------------------
# FrameData/<Dataset>/ holds the raw screenshots; the *_LABELS_CSV files hold
# two columns (File Path, Label), with File Path relative to FRAME_DATA_DIR.
FRAME_DATA_DIR = _path("FRAME_DATA_DIR", "FrameData")
AURORA_LABELS_CSV = _path("AURORA_LABELS_CSV", "FrameData/aurora_labels.csv")
AVGUST_LABELS_CSV = _path("AVGUST_LABELS_CSV", "FrameData/avgust_labels.csv")
ENRICO_LABELS_CSV = _path("ENRICO_LABELS_CSV", "FrameData/enrico_labels.csv")

# --cluster-embeddings reads FrameData/<dataset>_embeddings.csv (written by
# --bulk-process) and writes FrameData/<dataset>_cluster_results.csv +
# FrameData/<dataset>_cluster_metrics.csv.
CLUSTER_N_CLUSTERS = _val("CLUSTER_N_CLUSTERS", 0)  # 0 => one cluster per unique label

# ---------------------------------------------------------------------------
# UIED element detector
# ---------------------------------------------------------------------------
# Directory where the vendored UIED tool writes its per-screen detection output
# (bounding-box JSON + annotated image). Consumed by UIEDComp.runUIED().
UIED_OUTPUT_DIR = _path(
    "UIED_OUTPUT_DIR", "detectors/Visual/UIED-master/data/output/ip"
)

# ---------------------------------------------------------------------------
# Single-screenshot demo (UI_Embedding_main.py)
# ---------------------------------------------------------------------------
# A screenshot to embed when running `python3 UI_Embedding_main.py` directly.
INPUT_SCREENSHOT = _path("INPUT_SCREENSHOT", "screenshots/1531.jpg")

# ---------------------------------------------------------------------------
# Batch embedding generation (makeCSV.py)
# ---------------------------------------------------------------------------
# Input index CSV listing screenshots to embed. Expected columns:
#   [file_path, directory_name, testing(label), train/test split]
# NOTE: this index (and the screenshots it references) is dataset-specific and
# is NOT bundled in the repo — point it at your own RICO index. See DATA.md.
EMBEDDING_INDEX_CSV = _path("EMBEDDING_INDEX_CSV", "data/screenshot_index.csv")

# Where makeCSV.py writes the generated per-screen embeddings.
EMBEDDINGS_OUTPUT_CSV = _path("EMBEDDINGS_OUTPUT_CSV", "rips_avgustdata.csv")

# ---------------------------------------------------------------------------
# Retrieval evaluation (embeddingsimilarity.py)
# ---------------------------------------------------------------------------
# Precomputed embeddings CSV consumed by getEverything(). Not bundled in the
# repo — point this at your own dump (see DATA.md for how to regenerate one).
EMBEDDINGS_CSV = _path("EMBEDDINGS_CSV", "rips_bigclipbw_ricodata.csv")

# Per-screen retrieval results (MRR / Hits@K rows) written by getEverything().
RESULTS_OUTPUT_CSV = _path("RESULTS_OUTPUT_CSV", "results/retrieval_results.csv")

# Number of PCA components retained before computing similarities.
# (Paper sweep found 109, 116, 117 best; 116 used for the reported results.)
PCA_COMPONENTS = _val("PCA_COMPONENTS", 116)

# PCA is fit ONCE on the training split of the 1,792-dim embeddings (per the
# paper) and its transformation matrix + mean are persisted here, so future
# embeddings are reduced via a dot product instead of refitting PCA.
# `embeddingsimilarity.fit_and_save_pca` (re)writes both files on each run of
# `getEverything()`; `dimensionReduction` reads them to transform new embeddings.
PCA_MATRIX_PATH = _path("PCA_MATRIX_PATH", "pca_transformation_matrix.npy")
PCA_MEAN_PATH = _path("PCA_MEAN_PATH", "pca_mean.npy")

# ---------------------------------------------------------------------------
# Metric aggregation (CaseStudyCreate.py)
# ---------------------------------------------------------------------------
# Reads per-screen results and writes averaged metrics per screen type.
METRICS_INPUT_CSV = _path("METRICS_INPUT_CSV", "results/retrieval_results.csv")
METRICS_OUTPUT_CSV = _path("METRICS_OUTPUT_CSV", "results/metrics_by_screen_type.csv")

# ---------------------------------------------------------------------------
# Significance testing (t_test.py)
# ---------------------------------------------------------------------------
# Two per-screen result CSVs (e.g. baseline vs. FRAME) compared with a paired
# t-test across MRR / Hits@{1,5,10}.
TTEST_SOURCE_CSV = _path("TTEST_SOURCE_CSV", "results/retrieval_results.csv")
TTEST_TEST_CSV = _path("TTEST_TEST_CSV", "results/retrieval_results_baseline.csv")
