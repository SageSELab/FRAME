"""Screen-retrieval evaluation (MRR / Hits@K) for a FRAME (or baseline)
embeddings CSV, as reported in the paper (Sec. III).

Works on any `File Path, Label, embedding` CSV -- the ones written by
`UI_Embedding_main.py --bulk-process` (FRAME embeddings) or
`--baseline-process` (CLIP/BERT/BLIP baselines) -- via
`UI_Embedding_main.py --retrieval-evals <path-to-csv>`.

Retrieval is leave-one-out over the whole file: each screenshot is used once
as the query against every other screenshot in the file (the "corpus"), and
we check whether same-label screens are ranked highly by cosine similarity.
"""

import ast
import csv
import os

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

K_VALUES = (1, 5, 10)


def load_embeddings(embeddings_csv):
    """Read a `File Path, Label, embedding` CSV."""
    file_paths, labels, embeddings = [], [], []
    with open(embeddings_csv, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            file_path, label, embedding_str = row
            file_paths.append(file_path)
            labels.append(label)
            embeddings.append(ast.literal_eval(embedding_str))
    return file_paths, labels, np.array(embeddings)


def avg(values):
    return float(sum(values) / len(values)) if values else 0.0


def run_retrieval_eval(embeddings_csv):
    """Leave-one-out retrieval eval: for each screen, rank every other screen
    in the file by cosine similarity and score MRR + Hits@{1,5,10} against
    the ground-truth label. Writes:
      - <embeddings_csv>_retrieval_results.csv (per-query rows)
      - <embeddings_csv>_retrieval_metrics.csv (summary)
    Returns the summary metrics dict.
    """
    if not os.path.exists(embeddings_csv):
        raise FileNotFoundError(f"{embeddings_csv} not found.")

    file_paths, labels, embeddings = load_embeddings(embeddings_csv)
    if len(embeddings) < 2:
        raise ValueError(
            f"{embeddings_csv} has only {len(embeddings)} row(s); need at "
            "least 2 to evaluate retrieval."
        )

    similarity_matrix = cosine_similarity(embeddings)

    hits_at_k = {k: [] for k in K_VALUES}
    reciprocal_ranks = []
    per_query_rows = []

    for i in range(len(embeddings)):
        query_label = labels[i]
        similarities = [
            (similarity_matrix[i][j], labels[j], file_paths[j])
            for j in range(len(embeddings))
            if j != i
        ]
        similarities.sort(key=lambda x: x[0], reverse=True)

        reciprocal_rank = 0.0
        for rank, (_, corpus_label, _) in enumerate(similarities):
            if corpus_label == query_label:
                reciprocal_rank = 1 / (rank + 1)
                break
        reciprocal_ranks.append(reciprocal_rank)

        row = [file_paths[i], query_label, reciprocal_rank]
        for k in K_VALUES:
            top_k = similarities[:k]
            correct = sum(1 for _, corpus_label, _ in top_k if corpus_label == query_label)
            precision_at_k = correct / k
            hits_at_k[k].append(precision_at_k)
            row.append(precision_at_k)
        per_query_rows.append(row)

    metrics = {"MRR": avg(reciprocal_ranks)}
    for k in K_VALUES:
        metrics[f"Hits@{k}"] = avg(hits_at_k[k])

    base, _ = os.path.splitext(embeddings_csv)
    results_csv = f"{base}_retrieval_results.csv"
    metrics_csv = f"{base}_retrieval_metrics.csv"

    with open(results_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File Path", "Label", "reciprocal_rank"] + [f"hits@{k}" for k in K_VALUES])
        writer.writerows(per_query_rows)

    with open(metrics_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])

    print(f"\n{'='*60}")
    print(f"RETRIEVAL RESULTS: {embeddings_csv}")
    print(f"{'='*60}\n")
    print(f"  {'MRR':10s}: {metrics['MRR']:.4f}")
    for k in K_VALUES:
        print(f"  {'Hits@' + str(k):10s}: {metrics['Hits@' + str(k)]:.4f}")
    print(f"\nWrote {results_csv}")
    print(f"Wrote {metrics_csv}")

    return metrics
