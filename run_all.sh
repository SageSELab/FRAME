#!/usr/bin/env bash
#
# FRAME end-to-end smoke test.
#
# Embeds each bundled screenshot with the full FRAME pipeline (UIED element
# detection -> CLIP + BERT/OCR -> graph propagation -> consolidation) and prints
# the resulting embedding dimensionality. This exercises the whole embedding
# path end-to-end WITHOUT needing the labeled RICO/Avgust datasets.
#
# Full retrieval reproduction (MRR / Hits@K) additionally requires the source
# dataset images — see README.md "Reproducing the paper" and DATA.md.
#
# Usage:
#   ./run_all.sh                       # run on every image in screenshots/
#   INPUT_SCREENSHOT=path ./run_all.sh # run on a specific screenshot
set -euo pipefail

cd "$(dirname "$0")"

# Activate a local virtualenv if one exists (created per README).
if [[ -d venv ]]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

echo "===== FRAME smoke test ====="
python3 - <<'PY'
import glob
import config
from UI_Embedding_main import makeEmbedding

# If the user pinned INPUT_SCREENSHOT, honor it; otherwise sweep screenshots/.
import os
pinned = os.environ.get("INPUT_SCREENSHOT")
images = [config.INPUT_SCREENSHOT] if pinned else sorted(glob.glob("screenshots/*.jpg"))

if not images:
    raise SystemExit("No screenshots found to embed.")

for img in images:
    emb = makeEmbedding(img, "regular")
    print(f"[ok] {img} -> embedding dim = {len(emb)}")

print("===== done =====")
PY
