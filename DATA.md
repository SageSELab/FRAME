# Data Dictionary

This package ships four precomputed embedding dumps at the repo root. Each is a
CSV with **one row per UI screenshot** and the following columns:

| Col | Header           | Description                                                        |
|-----|------------------|--------------------------------------------------------------------|
| 0   | `File Path`      | Absolute path to the source screenshot (see caveat below).         |
| 1   | `Directory Name` | Ground-truth screen-type label (e.g. `Settings screen`).           |
| 2   | `Testing`        | Split for retrieval evaluation: `train` or `test`.                 |
| 3   | `embedding`      | The screen embedding, serialized as a stringified list of floats.  |

## The dumps

| File                          | Size | Rows | Dataset | Variant / notes |
|-------------------------------|------|------|---------|-----------------|
| `rips_ricodata.csv`           | 44 MB | 1369 | RICO (LabeledRICO) | Base FRAME embedding. |
| `rips_bigclipbw_ricodata.csv` | 44 MB | 1369 | RICO (LabeledRICO) | "big-CLIP, black/white" full-screen variant. **Default** input for the retrieval evaluation (`config.EMBEDDINGS_CSV`). |
| `bigrips_ricodata.csv`        | 71 MB | 1369 | RICO (LabeledRICO) | Larger / higher-dimensional embedding variant. |
| `rips_avgustdata.csv`         | 64 MB | 1006 | Avgust | Cross-dataset generalization set. |

> **TODO (authors):** confirm exactly which dump backs which table/figure in the
> paper, and spell out how the three RICO variants differ (embedding dimensions,
> preprocessing) so reviewers can map each result.

## Datasets

- **RICO** — the labeled RICO screen-type subset. 1369 screens across 21 screen
  types (`Catalog screen`, `Pop up menu`, `Settings screen`, `Onboarding screen`,
  `Home menu screen`, …), split 1225 train / 144 test.
  RICO project: <https://interactionmining.org/rico>
- **Avgust** — mobile app usage-scenario screens used as a cross-dataset check.
  <!-- TODO: add the Avgust dataset citation / URL. -->
- **AURORA** — <!-- TODO: describe AURORA and add its citation / URL. -->

Datasets live in-repo under `data/` — see [data/README.md](data/README.md) for
the expected layout and the `config.py` roots
(`RICO_DATA_DIR`, `AVGUST_DATA_DIR`, `AURORA_DATA_DIR`, `LABELED_DATA_DIR`).

## Absolute paths in the dumps — handled via remap

The `File Path` column contains **absolute paths from the machine that generated
the dumps** (e.g. `/Users/<author>/.../LabeledRICO/...`), and
`embeddingsimilarity.py` re-opens each image at evaluation time
(`bigImageEmbedding` overwrites the first 512 dims of the stored embedding). To
make this portable, the evaluation now rewrites those stored paths onto the local
dataset roots via `utils.remap_dataset_path()` and `config.DATASET_PATH_MAP`.

**To reproduce the retrieval numbers:**
1. Put each dataset under `data/` (or point the `*_DATA_DIR` config vars
   elsewhere).
2. Make sure the segment strings in `config.DATASET_PATH_MAP` match the directory
   names as they appear in the dumps (e.g. `LabeledRICO`, `avgust`, `AURORA`).
3. Run `python3 embeddingsimilarity.py`.

Alternatively, regenerate the dumps from your own index with `makeCSV.py` so the
`File Path` values are already local (this also removes the leaked author prefix
from the data).

The single-screenshot demo (`UI_Embedding_main.py`) and the `run_all.sh` smoke
test do **not** need the datasets — they run on the bundled `screenshots/`.
