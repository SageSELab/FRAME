# Data Dictionary

## Current workflow: FrameData/

The active dataset workflow is `FrameData/`, populated locally (not committed —
see `.gitignore`) with three sub-folders and matching label CSVs:

```
FrameData/
├── AURORA/               screenshots
├── aurora_labels.csv     File Path, Label (path relative to FrameData/)
├── Avgust/
├── avgust_labels.csv
├── Enrico/
└── enrico_labels.csv
```

Point `config.py`'s `FRAME_DATA_DIR` / `*_LABELS_CSV` vars at your own copy if
it lives elsewhere. From there:

- `python3 UI_Embedding_main.py --bulk-process {aurora,avgust,enrico}` — FRAME
  embeddings for every screen in a dataset → `FrameData/<dataset>_embeddings.csv`
  (`File Path, Label, embedding`).
- `python3 UI_Embedding_main.py --baseline-process <datasets> <algos>` — CLIP /
  BERT / BLIP baseline embeddings (comma-separated dataset and algo lists) →
  `FrameData/<dataset>_<algo>_baseline_embeddings.csv`.
- `python3 UI_Embedding_main.py --cluster-embeddings {aurora,avgust,enrico}` —
  KMeans-cluster a dataset's `_embeddings.csv` against ground truth →
  `FrameData/<dataset>_cluster_results.csv` + `_cluster_metrics.csv`.
- `python3 UI_Embedding_main.py --retrieval-evals <path/to/_embeddings.csv>` —
  MRR + Hits@{1,5,10} via leave-one-out cosine-similarity retrieval over the
  whole file → `<path>_retrieval_results.csv` + `_retrieval_metrics.csv`.

## Datasets

- **RICO / AURORA (LabeledRICO)** — 1369 screens across 21 screen types
  (`Catalog screen`, `Pop up menu`, `Settings screen`, `Onboarding screen`,
  `Home menu screen`, …). RICO project: <https://interactionmining.org/rico>
- **Avgust** — mobile app usage-scenario screens used as a cross-dataset check.
  <!-- TODO: add the Avgust dataset citation / URL. -->
- **Enrico** — screens labeled by UI design topic (`design_topics.csv`).
  <!-- TODO: add the Enrico dataset citation / URL. -->

## Legacy rips_*.csv dumps (removed from the repo)

Earlier versions of this repo shipped four precomputed embedding dumps
(`rips_ricodata.csv`, `rips_bigclipbw_ricodata.csv`, `bigrips_ricodata.csv`,
`rips_avgustdata.csv`) plus a fitted `pca_transformation_matrix.npy`/
`pca_mean.npy`. These predated the pipeline being aligned with the paper's
described algorithm (Rips-complex/ATE weighting, 300px Manhattan-distance graph
edges, 48x48px minimum component size, cleaned OCR text, 2x greyscale contrast
— see git history for `graphCreation.py`, `UIEDComp.py`, `textEmbedding.py`,
`imageEmbedding.py`, `embeddingConsolidation.py`, `embeddingsimilarity.py`) and
stored absolute paths from the machine that generated them. They've been moved
out of the repo to keep it lean; regenerate paper-exact embeddings via
`--bulk-process` (FrameData workflow above) or `makeCSV.py`/`embeddingsimilarity.py`
(legacy `config.EMBEDDING_INDEX_CSV` / `config.EMBEDDINGS_CSV` workflow, still
present for reference) against your own dataset copy.

The single-screenshot demo (`UI_Embedding_main.py`) and the `run_all.sh` smoke
test do **not** need any dataset — they run on the bundled `screenshots/`.

## PCA transform

Per the paper (Sec. II-E), PCA is fit **once** on the training split of a
dataset's 1,792-dim embeddings, and that fitted transform is reused (via a dot
product) to reduce any future embedding to 116 dims without refitting PCA.
`embeddingsimilarity.getEverything()` does this: it calls `fit_and_save_pca()`
on the train split, which writes `pca_transformation_matrix.npy` (components)
and `pca_mean.npy` (mean) at the paths in `config.PCA_MATRIX_PATH` /
`config.PCA_MEAN_PATH`. `UI_Embedding_main.py --image ... --pca` and
`embeddingsimilarity.dimensionReduction()` both read those files to project new
embeddings into the same 116-dim space. These files are regenerated locally
(not committed) — run `embeddingsimilarity.py` against your own dataset to
produce them before using `--pca`.
