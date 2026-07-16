# Datasets

Place the datasets here. The expected layout (matching the defaults in
`config.py`) is:

```
data/
├── RICO/                 # RICO_DATA_DIR     — labeled RICO screenshots
├── Avgust/               # AVGUST_DATA_DIR   — Avgust screenshots
├── AURORA/               # AURORA_DATA_DIR   — AURORA screenshots
├── Labeled/              # LABELED_DATA_DIR  — labeled set
└── screenshot_index.csv  # EMBEDDING_INDEX_CSV — input to makeCSV.py
```

Override any location via `config.py` or an environment variable of the same
name (e.g. `RICO_DATA_DIR=/mnt/rico`).

## How the datasets connect to the code

- **Evaluation (`embeddingsimilarity.py`).** The precomputed `rips_*.csv` dumps
  (repo root) store the ABSOLUTE image path each embedding came from, and the
  evaluation re-opens that image. `utils.remap_dataset_path()` rewrites those
  stored paths onto the roots above using `config.DATASET_PATH_MAP`. Adjust the
  segment strings in that map to match the directory names in your dumps — the
  helper re-roots everything *after* a matched segment. For example, a stored
  path `.../LabeledDataset/LabeledRICO/Settings screen/foo.jpg` with the rule
  `("LabeledRICO", RICO_DATA_DIR)` resolves to
  `data/RICO/Settings screen/foo.jpg`.

- **Embedding generation (`makeCSV.py`).** Reads `screenshot_index.csv`
  (`config.EMBEDDING_INDEX_CSV`) to know which screenshots to embed. Expected
  columns: `file_path, directory_name(label), testing(label), train/test`.

## Notes
- These directories are committed to the repo (and baked into the Docker image),
  so keep only what you intend to distribute here.
- If you'd rather not store absolute paths at all, regenerate the dumps with
  `makeCSV.py` using an index whose `file_path` values are already local.
