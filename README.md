# FRAME — Replication Package

Replication package for the **FRAME** paper (ICSME 2026). FRAME turns a mobile UI
screenshot into a single embedding by fusing three signals:

- **Visual** — [CLIP](https://github.com/openai/CLIP) `ViT-B/32` on the full screen
  and on each detected UI element.
- **Textual** — on-screen text via [Tesseract](https://github.com/tesseract-ocr/tesseract)
  OCR, embedded with **BERT** (`bert-base-uncased`).
- **Structural** — a NetworkX graph of UI elements (edges by on-screen distance)
  with embedding propagation over 1-/2-hop neighborhoods.

The fused embedding is evaluated on **screen retrieval** (MRR / Hits@K).

---

## Repository layout

```
config.py                 # ← single place to set all paths & parameters
utils.py                  # shared helpers
UI_Embedding_main.py      # core pipeline; makeEmbedding() + graph propagation
UIEDComp.py               # UIED element detection wrapper
imageEmbedding.py         # CLIP embeddings (full-screen + per-element)
textEmbedding.py          # Tesseract OCR -> BERT text embeddings
graphCreation.py          # build element graph, extract edges
embeddingConsolidation.py # Rips-complex / centroid consolidation
makeCSV.py                # batch: dataset index -> per-screen embeddings CSV
embeddingsimilarity.py    # retrieval evaluation (MRR / Hits@K)
clusterEmbeddings.py      # KMeans-cluster a FrameData embeddings CSV vs. ground truth
baselineEmbeddings.py     # CLIP / BERT / BLIP baseline embedders (non-FRAME)
retrievalEval.py          # leave-one-out MRR / Hits@K over a FrameData embeddings CSV
CaseStudyCreate.py        # aggregate metrics by screen type
t_test.py                 # paired significance testing
DimensionReduction.py     # PCA / LLE experiments
screenshots/              # 3 sample screenshots for the smoke test
detectors/Visual/UIED-master/  # vendored UIED detector (third-party, own LICENSE)
run_all.sh                # end-to-end smoke test on the bundled screenshots
Dockerfile                # CPU-only, self-contained reproducible image
```

Not committed (see `.gitignore`) — populated locally per **[DATA.md](DATA.md)**:
`FrameData/` (bulk-processing datasets + generated embedding/cluster/retrieval
CSVs), `pca_transformation_matrix.npy` / `pca_mean.npy` (fitted PCA transform),
and any `rips_*.csv` / `bigrips_*.csv` dumps you generate yourself.

See **[DATA.md](DATA.md)** for the embedding CSV schemas and dataset details.

---

## Option A — Docker (recommended)

Fully self-contained; no manual dependency setup. Requires only Docker.

```bash
docker build -t frame .
docker run --rm frame          # runs the smoke test (run_all.sh)
docker run --rm -it frame bash # interactive shell to run individual scripts
```

The image bundles the code, data, and pre-downloaded CLIP + BERT weights, so it
runs offline. It targets **linux/amd64** (some pinned dependencies have no arm64
wheels for Python 3.9); on Apple Silicon it builds and runs under emulation.

## Option B — Local install

### Prerequisites
- **Python 3.9.13** (pip 23.3.2)
- **Tesseract OCR** system binary — required by `pytesseract`:
  - macOS: `brew install tesseract`
  - Debian/Ubuntu: `sudo apt-get install tesseract-ocr`
- **git** — the CLIP dependency is installed from source (see `requirements.txt`).
- Network access on first run: `clip.load("ViT-B/32")` and `bert-base-uncased`
  download model weights (~1 GB total) and cache them.

### Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Configure
All paths and parameters live in **`config.py`** — edit it once (or override any
value via an environment variable of the same name, e.g.
`EMBEDDINGS_CSV=/data/x.csv python3 embeddingsimilarity.py`). Defaults point at
the bundled sample data so the smoke test runs with zero edits.

### Smoke test
```bash
./run_all.sh
```
Embeds each screenshot in `screenshots/` end-to-end and prints the embedding
dimensionality. This does **not** require the labeled dataset.

### Embed a single screenshot
```bash
python3 UI_Embedding_main.py --image path/to/screenshot.jpg
```
Prints the embedding's dimensionality (1,792 raw) and wall-clock time.

Flags:
- `--image PATH` — screenshot to embed (default: `config.INPUT_SCREENSHOT`).
- `--pca` — additionally reduce the embedding to `config.PCA_COMPONENTS` (116)
  dims using the fixed PCA transform at `config.PCA_MATRIX_PATH` /
  `PCA_MEAN_PATH` (fit once on a training split by
  `embeddingsimilarity.fit_and_save_pca`, then reused via a dot product per the
  paper — see DATA.md).
- `--output PATH` — write the embedding as a JSON list of floats.

### Bulk-process a dataset (FrameData/)

For running FRAME (and baselines) over a whole labeled dataset instead of one
screenshot at a time. All of this lives under a local `FrameData/` directory,
which is **not committed** to the repo (see `.gitignore`) — you populate it
yourself.

**1. Place your data.** Create `FrameData/` at the repo root with one
subfolder of images and one labels CSV per dataset:

```
FrameData/
├── AURORA/                 # screenshots (any nesting is fine)
│   └── *.jpg
├── aurora_labels.csv       # header: File Path,Label
├── Avgust/
│   └── *.jpg
├── avgust_labels.csv
├── Enrico/
│   └── *.jpg
└── enrico_labels.csv
```

Each `*_labels.csv` has exactly two columns, `File Path` and `Label`, where
`File Path` is **relative to `FrameData/`** (e.g. `AURORA/foo.jpg`), so the
CSVs stay portable across machines. `config.py`'s `FRAME_DATA_DIR` and
`AURORA_LABELS_CSV` / `AVGUST_LABELS_CSV` / `ENRICO_LABELS_CSV` point at these
by default — override them (path or env var) if your data lives elsewhere or
under different dataset names. See **[DATA.md](DATA.md)** for dataset details
and provenance.

**2. Generate embeddings** for one or more datasets with `--bulk-process`.
Runs FRAME's full pipeline (CLIP + OCR/BERT + graph propagation + Rips-complex
consolidation) on every row of a dataset's labels CSV:
```bash
python3 UI_Embedding_main.py --bulk-process aurora
python3 UI_Embedding_main.py --bulk-process aurora avgust enrico   # multiple at once
python3 UI_Embedding_main.py --bulk-process aurora --pca           # also PCA-reduce
```
Writes `FrameData/<dataset>_embeddings.csv` (`File Path, Label, embedding`).
Skips (and logs) any image that fails to embed rather than aborting the run.

**3. Generate baseline embeddings** for the paper's retrieval baselines (CLIP,
BERT-on-OCR-text, BLIP — full-screen, no FRAME preprocessing) with
`--baseline-process DATASETS ALGOS`. Both arguments are comma-separated lists;
every dataset is run against every algorithm:
```bash
python3 UI_Embedding_main.py --baseline-process aurora bert
python3 UI_Embedding_main.py --baseline-process aurora,enrico bert,clip,blip
```
Writes `FrameData/<dataset>_<algo>_baseline_embeddings.csv` (`File Path, Label,
embedding`) per dataset/algo combination.

**4. Cluster embeddings** against ground-truth labels with
`--cluster-embeddings`. Requires `--bulk-process` to have already been run for
that dataset (reads its `_embeddings.csv`):
```bash
python3 UI_Embedding_main.py --cluster-embeddings aurora avgust enrico
```
KMeans-clusters the embeddings (k = number of unique labels by default,
override via `config.CLUSTER_N_CLUSTERS`) and prints/writes external metrics
(clustering accuracy, ARI, NMI, AMI, Fowlkes-Mallows, homogeneity,
completeness, V-measure, purity) and internal metrics (SSE, silhouette,
Davies-Bouldin, Calinski-Harabasz). Writes
`FrameData/<dataset>_cluster_results.csv` (per-image cluster assignment) and
`FrameData/<dataset>_cluster_metrics.csv` (the metrics above).

**5. Evaluate retrieval (MRR / Hits@K)** on any embeddings CSV — FRAME's own
(`--bulk-process` output) or a baseline's (`--baseline-process` output) — with
`--retrieval-evals`:
```bash
python3 UI_Embedding_main.py --retrieval-evals FrameData/aurora_embeddings.csv
python3 UI_Embedding_main.py --retrieval-evals FrameData/aurora_bert_baseline_embeddings.csv
```
Since these CSVs have no train/test split column, this does a leave-one-out
evaluation: each screen is used once as the query against every other screen
in the file, scored by cosine similarity, and checked for a same-label match.
Prints MRR and Hits@{1,5,10} and writes `<path>_retrieval_results.csv`
(per-query rows) and `<path>_retrieval_metrics.csv` (summary) next to the
input file.

---

## Reproducing the paper

The retrieval results run as a pipeline against your own local dataset copy —
no embedding dumps are committed to the repo (see **[DATA.md](DATA.md)**).

1. **Generate embeddings** from a dataset index CSV
   (`config.EMBEDDING_INDEX_CSV` → `config.EMBEDDINGS_OUTPUT_CSV`):
   ```bash
   python3 makeCSV.py
   ```
   Or use the `FrameData/` workflow instead: `--bulk-process` /
   `--baseline-process` (see above and **[DATA.md](DATA.md)**).

2. **Run retrieval evaluation** (`config.EMBEDDINGS_CSV` →
   `config.RESULTS_OUTPUT_CSV`); prints MRR and Hits@{1,5,10}:
   ```bash
   python3 embeddingsimilarity.py
   ```
   Or, for a `FrameData/*_embeddings.csv` (no train/test split column):
   ```bash
   python3 UI_Embedding_main.py --retrieval-evals FrameData/aurora_embeddings.csv
   ```

3. **Aggregate metrics by screen type** (`config.METRICS_INPUT_CSV` →
   `config.METRICS_OUTPUT_CSV`):
   ```bash
   python3 CaseStudyCreate.py
   ```

4. **Significance testing** between two result CSVs (paired t-test over
   MRR / Hits@K):
   ```bash
   python3 t_test.py
   ```

---

## Data
Dataset layout and CSV schemas (both the `FrameData/` workflow and the legacy
`rips_*.csv` format) are documented in **[DATA.md](DATA.md)**. RICO:
<https://interactionmining.org/rico>.

## License & citation
- Code: MIT (see [LICENSE](LICENSE)). The vendored UIED detector under
  `detectors/Visual/UIED-master/` keeps its own third-party license.
- Please cite the paper — see [CITATION.cff](CITATION.cff).
