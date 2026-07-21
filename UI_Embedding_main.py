import time
from PIL import Image
import os
import csv
import importlib
import clip
import numpy as np
import torch
from PIL import Image
# Use birth_death_pairs to create an embedding, for example, using t-SNE
import warnings

foobar = importlib.import_module("detectors.Visual.UIED-master.run_single")
pre = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.ip_preprocessing")
draw = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.ip_draw")
det = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.ip_detection")
file = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.file_utils")
Compo = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.Component")
ip = importlib.import_module("detectors.Visual.UIED-master.detect_compo.ip_region_proposal")
Congfig = importlib.import_module("detectors.Visual.UIED-master.config.CONFIG_UIED")

from UIEDComp import runUIED
from imageEmbedding import bigImageEmbedding, get_midpoint
from textEmbedding import makeTextEmbedding
from graphCreation import makeGraph, getConnections
from embeddingConsolidation import makePoints, compute_centroid, concatenate_embeddings, average_lists
import config

warnings.filterwarnings("ignore")


def get_degree (adj):
    degree = np.sum (adj, axis = 1)
    for i in range(len(degree)):
        if degree[i]:
            degree[i] = 1 / np.sqrt(degree[i])  
    return degree

def get_noralimized_adjacency(src_nodes, trgt_nodes, corpus_size, weight):
    adj = np.zeros ([corpus_size, corpus_size])
    adj_sec = np.zeros ([corpus_size, corpus_size])
    for i in range(corpus_size):
        direct_nebr, second_nebr = set(), set()
        for j in range(len(src_nodes)):
            if i == src_nodes[j]:
                adj[i][trgt_nodes[j]] = 1
                direct_nebr.add(trgt_nodes[j])
            if i == trgt_nodes[j]:
                adj[i][src_nodes[j]] = 1  
                direct_nebr.add(src_nodes[j])                  
        for j in range(len(src_nodes)):
            for k in direct_nebr:
                if k == src_nodes[j] and not adj[i][trgt_nodes[j]]:
                    adj_sec[i][trgt_nodes[j]] = 1
                    second_nebr.add(trgt_nodes[j])
                if k == trgt_nodes[j] and not adj[i][src_nodes[j]]:
                    adj_sec[i][src_nodes[j]] = 1
                    second_nebr.add(src_nodes[j])
        adj[i][i] = 0
        adj_sec[i][i] = 0

    degree, degree_sec = get_degree(adj), get_degree(adj_sec)
    adj = np.matmul(np.matmul(np.diag(degree), adj * weight), np.diag(degree)) + np.identity(corpus_size)
    adj_sec = adj + np.matmul(np.matmul(np.diag(degree_sec), adj_sec * weight), np.diag(degree_sec))  

    return adj, adj_sec

def augment_embeddings(images, texts, src, tgt, weights, option):
    node_size = len(images)
    adj, adj_sec = get_noralimized_adjacency(src, tgt, node_size, weights)
    if option == 1:
        return np.matmul(adj, images), np.matmul(adj, texts)
    else:
        return np.matmul(adj_sec, images), np.matmul(adj_sec, texts)

def makeEmbedding(image, embeddingType):
    big_image = image
    image = image
    textImage = image
    big_image_embedding = bigImageEmbedding(big_image)
    uiedResult = runUIED(image)
    allBoxes = uiedResult[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
   
    imagePath = uiedResult[2]
    jsonPath = uiedResult[1]
    print(jsonPath)
    points = []

    midpoints = []
    textEmbeddings = []
    image = Image.open(big_image)
    for i in allBoxes:
        # Load and preprocess the image
        cropped = image.crop(i)
        cropTextEmbed = makeTextEmbedding(textImage)
        image_input = preprocess(cropped).unsqueeze(0).to(device)
        with torch.no_grad():
            image_features = model.encode_image(image_input)
            #text_features = model.encode_text(text_inputs)
        image_embedding = image_features[0].cpu().numpy()
        points.append(tuple(image_embedding))
        midpoints.append(get_midpoint(i))
        textEmbeddings.append(cropTextEmbed)
    if jsonPath != "" and imagePath != "":  
        #print("deleted images") 
        os.remove(jsonPath)
        os.remove(imagePath)

    big_textEmbedding = makeTextEmbedding(textImage)
    GRAPH = makeGraph(points, midpoints, textEmbeddings)
    nodes, images, texts, src, tgt, weights = getConnections(GRAPH)
    # print(texts[1])
    # print(len(images), len(texts), len(src), len(tgt))
    # print(type(images[0]), type(texts[0]), type(src), type(tgt))
    aug_images, aug_texts = augment_embeddings(images, texts, src, tgt, weights = 0.9, option = 1)
    points = makePoints(aug_images, aug_texts)
    # Geometric Embedding Weighting (paper Sec. II-D): weight propagated node
    # embeddings by 2-simplex (triangle) area in their Vietoris-Rips complex
    # (ATE method), rather than a plain unweighted mean. Falls back to a plain
    # mean only if the graph is too sparse to form any triangles.
    finalCentroid = compute_centroid(points)
    if len(finalCentroid) == 0:
        finalCentroid = average_lists(points)
    withBigClip = concatenate_embeddings(big_image_embedding, finalCentroid)
    return(withBigClip)


# FrameData/<Dataset> dirs + their (File Path, Label) CSVs, keyed by the name
# passed to --bulk-process (see FrameData/README or config.py).
BULK_DATASETS = {
    "aurora": config.AURORA_LABELS_CSV,
    "avgust": config.AVGUST_LABELS_CSV,
    "enrico": config.ENRICO_LABELS_CSV,
}


def bulk_process(dataset_name, use_pca):
    """Embed every screenshot listed in a FrameData/<dataset>_labels.csv and
    write File Path, Label, embedding to FrameData/<dataset>_embeddings.csv.
    """
    labels_csv = BULK_DATASETS[dataset_name]
    output_csv = os.path.join(config.FRAME_DATA_DIR, f"{dataset_name}_embeddings.csv")

    if use_pca:
        from embeddingsimilarity import dimensionReduction

    with open(labels_csv, newline="") as infile, \
         open(output_csv, "w", newline="") as outfile:
        reader = csv.reader(infile)
        header = next(reader)
        rows = list(reader)

        writer = csv.writer(outfile)
        writer.writerow(["File Path", "Label", "embedding"])

        for i, (relative_path, label) in enumerate(rows):
            image_path = os.path.join(config.FRAME_DATA_DIR, relative_path)
            try:
                embedding = makeEmbedding(image_path, 'regular')
                if use_pca:
                    embedding = dimensionReduction([embedding])[0]
            except Exception as exc:
                print(f"[{dataset_name}] skipping {relative_path}: {exc}")
                continue
            writer.writerow([relative_path, label, list(map(float, embedding))])
            print(f"[{dataset_name}] {i + 1}/{len(rows)}: {relative_path} -> dim {len(embedding)}")

    print(f"Wrote embeddings to {output_csv}")


def baseline_process(dataset_name, algo_name):
    """Embed every screenshot listed in a FrameData/<dataset>_labels.csv with
    a baseline (non-FRAME) technique and write File Path, Label, embedding to
    FrameData/<dataset>_<algo>_baseline_embeddings.csv.
    """
    from baselineEmbeddings import BASELINE_ALGOS

    labels_csv = BULK_DATASETS[dataset_name]
    embed_fn = BASELINE_ALGOS[algo_name]
    output_csv = os.path.join(
        config.FRAME_DATA_DIR, f"{dataset_name}_{algo_name}_baseline_embeddings.csv"
    )

    with open(labels_csv, newline="") as infile, \
         open(output_csv, "w", newline="") as outfile:
        reader = csv.reader(infile)
        header = next(reader)
        rows = list(reader)

        writer = csv.writer(outfile)
        writer.writerow(["File Path", "Label", "embedding"])

        for i, (relative_path, label) in enumerate(rows):
            image_path = os.path.join(config.FRAME_DATA_DIR, relative_path)
            try:
                embedding = embed_fn(image_path)
            except Exception as exc:
                print(f"[{dataset_name}/{algo_name}] skipping {relative_path}: {exc}")
                continue
            writer.writerow([relative_path, label, list(map(float, embedding))])
            print(f"[{dataset_name}/{algo_name}] {i + 1}/{len(rows)}: {relative_path} -> dim {len(embedding)}")

    print(f"Wrote baseline embeddings to {output_csv}")


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate a FRAME embedding for a single UI screenshot."
    )
    parser.add_argument(
        "--image",
        default=config.INPUT_SCREENSHOT,
        help="Path to the screenshot to embed (default: config.INPUT_SCREENSHOT).",
    )
    parser.add_argument(
        "--bulk-process",
        nargs="+",
        choices=sorted(BULK_DATASETS),
        default=None,
        metavar="{aurora,avgust,enrico}",
        help=(
            "Instead of embedding a single --image, embed every screenshot "
            "listed in FrameData/<dataset>_labels.csv for each named dataset "
            "and write FrameData/<dataset>_embeddings.csv (File Path, Label, "
            "embedding). Accepts one or more dataset names."
        ),
    )
    parser.add_argument(
        "--cluster-embeddings",
        nargs="+",
        choices=sorted(BULK_DATASETS),
        default=None,
        metavar="{aurora,avgust,enrico}",
        help=(
            "For each named dataset, load FrameData/<dataset>_embeddings.csv "
            "(written by --bulk-process), KMeans-cluster it, score the "
            "clusters against ground-truth labels, and write "
            "FrameData/<dataset>_cluster_results.csv and "
            "FrameData/<dataset>_cluster_metrics.csv. Requires "
            "--bulk-process to have been run first for that dataset."
        ),
    )
    parser.add_argument(
        "--baseline-process",
        nargs=2,
        default=None,
        metavar=("DATASETS", "ALGOS"),
        help=(
            "Generate baseline (non-FRAME) embeddings for the paper's "
            "retrieval/MRR baseline comparisons. Takes 2 args: a "
            "comma-separated list of datasets from {aurora,avgust,enrico} "
            "and a comma-separated list of algorithms from {bert,clip,blip} "
            "-- every dataset is run against every algorithm. Example: "
            "--baseline-process aurora,enrico bert,clip,blip . Writes "
            "FrameData/<dataset>_<algo>_baseline_embeddings.csv (File Path, "
            "Label, embedding) per combination."
        ),
    )
    parser.add_argument(
        "--retrieval-evals",
        default=None,
        metavar="EMBEDDINGS_CSV",
        help=(
            "Score a `File Path, Label, embedding` CSV (as written by "
            "--bulk-process or --baseline-process) on the paper's retrieval "
            "metrics: MRR and Hits@{1,5,10}, via leave-one-out cosine-"
            "similarity retrieval. Writes <path>_retrieval_results.csv and "
            "<path>_retrieval_metrics.csv next to the input file."
        ),
    )
    parser.add_argument(
        "--pca",
        action="store_true",
        help=(
            "Reduce the raw 1,792-dim embedding to config.PCA_COMPONENTS dims "
            "using the fixed PCA transform at config.PCA_MATRIX_PATH/"
            "PCA_MEAN_PATH (produced by embeddingsimilarity.fit_and_save_pca)."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the embedding as JSON (a list of floats).",
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.bulk_process:
        start_time = time.time()
        for dataset_name in args.bulk_process:
            bulk_process(dataset_name, args.pca)
        print(f"Time Elapsed: {time.time() - start_time} seconds")

    if args.cluster_embeddings:
        from clusterEmbeddings import cluster_embeddings
        for dataset_name in args.cluster_embeddings:
            cluster_embeddings(dataset_name)

    if args.baseline_process:
        from baselineEmbeddings import BASELINE_ALGOS
        datasets_arg, algos_arg = args.baseline_process
        dataset_names = datasets_arg.split(",")
        algo_names = algos_arg.split(",")
        for name in dataset_names:
            if name not in BULK_DATASETS:
                raise SystemExit(
                    f"--baseline-process: unknown dataset '{name}' "
                    f"(choices: {sorted(BULK_DATASETS)})"
                )
        for name in algo_names:
            if name not in BASELINE_ALGOS:
                raise SystemExit(
                    f"--baseline-process: unknown algo '{name}' "
                    f"(choices: {sorted(BASELINE_ALGOS)})"
                )
        start_time = time.time()
        for dataset_name in dataset_names:
            for algo_name in algo_names:
                baseline_process(dataset_name, algo_name)
        print(f"Time Elapsed: {time.time() - start_time} seconds")

    if args.retrieval_evals:
        from retrievalEval import run_retrieval_eval
        run_retrieval_eval(args.retrieval_evals)

    if (
        not args.bulk_process
        and not args.cluster_embeddings
        and not args.baseline_process
        and not args.retrieval_evals
    ):
        start_time = time.time()
        embedding = makeEmbedding(args.image, 'regular')

        if args.pca:
            from embeddingsimilarity import dimensionReduction
            embedding = dimensionReduction([embedding])[0]

        elapsed_time = time.time() - start_time
        print(f"Embedding dim: {len(embedding)}")
        print(f"Time Elapsed: {elapsed_time} seconds")

        if args.output:
            import json
            with open(args.output, "w") as f:
                json.dump(list(map(float, embedding)), f)
            print(f"Wrote embedding to {args.output}")



