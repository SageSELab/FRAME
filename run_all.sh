#!/usr/bin/env bash
#
# FRAME end-to-end smoke test.
#
# Embeds each bundled screenshot with the full FRAME pipeline (UIED element
# detection -> CLIP + BERT/OCR -> graph propagation -> Rips-complex/ATE
# consolidation) and prints the resulting embedding dimensionality. This
# exercises the whole embedding path end-to-end WITHOUT needing the labeled
# RICO/Avgust datasets.
#
# Full retrieval reproduction (MRR / Hits@K) additionally requires the source
# dataset images — see README.md "Reproducing the paper" and DATA.md.
#
# Usage:
#   ./run_all.sh                       # run on every image in screenshots/
#   INPUT_SCREENSHOT=path ./run_all.sh # run on a specific screenshot
#
# To embed a single screenshot directly, use UI_Embedding_main.py's CLI:
#   python3 UI_Embedding_main.py --image screenshots/1531.jpg
set -euo pipefail

cd "$(dirname "$0")"

# Activate a local virtualenv if one exists (created per README).
if [[ -d venv ]]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

echo "===== FRAME smoke test ====="
if [[ -n "${INPUT_SCREENSHOT:-}" ]]; then
  python3 UI_Embedding_main.py --image "$INPUT_SCREENSHOT"
else
  for img in screenshots/*.jpg; do
    python3 UI_Embedding_main.py --image "$img"
  done
fi
echo "===== done ====="
