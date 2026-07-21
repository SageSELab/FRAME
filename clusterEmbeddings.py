"""Cluster FRAME embeddings produced by `UI_Embedding_main.py --bulk-process`
and score the clusters against ground-truth labels.

Adapted from the external validation metrics used by the VLM clustering
baselines (gptclustering.py / VLM_Clustering_eval.py) so FRAME's own
embeddings can be compared against them on the same metrics.
"""

import ast
import csv
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    fowlkes_mallows_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.metrics.cluster import contingency_matrix
from scipy.optimize import linear_sum_assignment

import config


def load_embeddings(embeddings_csv):
    """Read a `File Path, Label, embedding` CSV written by --bulk-process."""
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


def calculate_purity(y_true, y_pred):
    contingency = contingency_matrix(y_true, y_pred)
    return np.sum(np.amax(contingency, axis=0)) / np.sum(contingency)


def calculate_clustering_accuracy(y_true, y_pred):
    """Best-match accuracy between predicted clusters and true labels via the
    Hungarian algorithm."""
    confusion = contingency_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-confusion)
    return confusion[row_ind, col_ind].sum() / confusion.sum()


def calculate_metrics(y_true, y_pred, embeddings, kmeans_model):
    metrics = {
        "clustering_accuracy": calculate_clustering_accuracy(y_true, y_pred),
        "adjusted_rand_index": adjusted_rand_score(y_true, y_pred),
        "normalized_mutual_info": normalized_mutual_info_score(y_true, y_pred),
        "adjusted_mutual_info": adjusted_mutual_info_score(y_true, y_pred),
        "fowlkes_mallows_index": fowlkes_mallows_score(y_true, y_pred),
        "homogeneity": homogeneity_score(y_true, y_pred),
        "completeness": completeness_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "purity": calculate_purity(y_true, y_pred),
        "silhouette_score": silhouette_score(embeddings, y_pred),
        "davies_bouldin_score": davies_bouldin_score(embeddings, y_pred),
        "calinski_harabasz_score": calinski_harabasz_score(embeddings, y_pred),
        "sse": kmeans_model.inertia_,
    }
    return metrics


def print_metrics(metrics, dataset_name):
    print(f"\n{'='*60}")
    print(f"CLUSTERING RESULTS: {dataset_name}")
    print(f"{'='*60}\n")
    print("External validation metrics (require ground truth):")
    for key in ("clustering_accuracy", "adjusted_rand_index", "normalized_mutual_info",
                "adjusted_mutual_info", "fowlkes_mallows_index", "homogeneity",
                "completeness", "v_measure", "purity"):
        print(f"  {key:30s}: {metrics[key]:.4f}")
    print("\nInternal validation metrics (no ground truth needed):")
    for key in ("sse", "silhouette_score", "davies_bouldin_score", "calinski_harabasz_score"):
        print(f"  {key:30s}: {metrics[key]:.4f}")
    print()


def cluster_embeddings(dataset_name, n_clusters=None):
    """Load FrameData/<dataset>_embeddings.csv, KMeans-cluster it, score
    against ground truth, and write:
      - FrameData/<dataset>_cluster_results.csv (File Path, Label, cluster)
      - FrameData/<dataset>_cluster_metrics.csv (metric, value)
    """
    embeddings_csv = os.path.join(config.FRAME_DATA_DIR, f"{dataset_name}_embeddings.csv")
    if not os.path.exists(embeddings_csv):
        raise FileNotFoundError(
            f"{embeddings_csv} not found — run "
            f"`python3 UI_Embedding_main.py --bulk-process {dataset_name}` first."
        )

    file_paths, labels, embeddings = load_embeddings(embeddings_csv)

    unique_labels = sorted(set(labels))
    k = n_clusters or config.CLUSTER_N_CLUSTERS or len(unique_labels)
    k = min(k, len(embeddings))

    print(f"[{dataset_name}] clustering {len(embeddings)} embeddings into k={k} clusters")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    y_true = [label_to_idx[label] for label in labels]

    metrics = calculate_metrics(y_true, cluster_labels, embeddings, kmeans)
    print_metrics(metrics, dataset_name)

    results_csv = os.path.join(config.FRAME_DATA_DIR, f"{dataset_name}_cluster_results.csv")
    with open(results_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File Path", "Label", "cluster"])
        for file_path, label, cluster in zip(file_paths, labels, cluster_labels):
            writer.writerow([file_path, label, int(cluster)])

    metrics_csv = os.path.join(config.FRAME_DATA_DIR, f"{dataset_name}_cluster_metrics.csv")
    with open(metrics_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])

    print(f"[{dataset_name}] wrote {results_csv}")
    print(f"[{dataset_name}] wrote {metrics_csv}")
