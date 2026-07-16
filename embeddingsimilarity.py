import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import csv
import os
import random
import clip
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from PIL import ImageEnhance
from PIL import Image, ImageEnhance, ImageOps, ImageFilter

import config
from utils import makeList, remap_dataset_path

def normalize_embedding(embedding_list):
    from sklearn.preprocessing import normalize
    normalized_embeddings = normalize([embedding_list], norm='l1')[0]
    return normalized_embeddings.tolist()

def feature_scaling(embedding):
    mean = sum(embedding) / len(embedding)
    std_dev = (sum((x - mean) ** 2 for x in embedding) / len(embedding)) ** 0.5
    
    # Perform feature scaling
    scaled_embedding = [(x - mean) / std_dev for x in embedding]
    
    return scaled_embedding

def softmax(logits):
    exp_logits = np.exp(logits)
    softmax_probs = exp_logits / np.sum(exp_logits)
    return softmax_probs

def min_max_scaling(data):
    min_val = min(data)
    max_val = max(data)
    scaled_data = [(x - min_val) / (max_val - min_val) for x in data]
    return scaled_data

def getSimilarity(l1,l2):
    # Define your two lists as numpy arrays
    list1 = np.array(l1)
    list2 = np.array(l2)
    # Reshape the arrays to be 2D (required by cosine_similarity)
    list1 = list1.reshape(1, -1)
    list2 = list2.reshape(1, -1)
    # Compute the cosine similarity
    cosine_sim = cosine_similarity(list1, list2)
    # The result will be a 2D array; you can extract the similarity score like this:
    similarity_score = cosine_sim[0][0]
    return similarity_score

def manhattan_distance(embedding1, embedding2):

    if len(embedding1) != len(embedding2):
        raise ValueError("Embeddings must have the same dimensionality.")
    
    distance = 0.0
    for i in range(len(embedding1)):
        distance += abs(embedding1[i] - embedding2[i])

    return distance

def euclidean_distance(embedding1, embedding2):
    import math
    if len(embedding1) != len(embedding2):
        raise ValueError("Embeddings must have the same dimensionality.")
    
    squared_distance = 0.0
    for i in range(len(embedding1)):
        squared_distance += (embedding1[i] - embedding2[i]) ** 2

    return math.sqrt(squared_distance)

def spearman_rank_correlation(embedding1, embedding2):
    from scipy.stats import spearmanr
    if len(embedding1) != len(embedding2):
        raise ValueError("Embeddings must have the same dimensionality.")
    
    # Calculate Spearman Rank Correlation
    correlation, _ = spearmanr(embedding1, embedding2)
    
    return correlation

def avgVal(lst):
    # Calculate the sum of all numbers in the list
    total_sum = sum(lst)

    # Calculate the average by dividing the sum by the count of numbers
    average = float(total_sum / len(lst))
    return average

def dimensionReduction(inList):
    transformation_matrix_list = np.load(config.PCA_MATRIX_PATH)

    #we need 140 rows, 1792 columns
    X_new = np.array(inList)
    # print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    # print(len(transformation_matrix_list))
    # print(len(transformation_matrix_list[0]))
    # print(len(inList))
    # print(len(X_new))
    X_transformed = np.dot(X_new, np.array(transformation_matrix_list).T)
    return X_transformed

def kernel_pca(embeddings, n_components=2):
    from sklearn.decomposition import KernelPCA
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # Perform Kernel PCA
    kpca = KernelPCA(kernel='rbf', n_components=n_components)
    embeddings_kpca = kpca.fit_transform(embeddings_scaled)
    return embeddings_kpca

def normalPCA(allEmbeddings, components):
    print(len(allEmbeddings[0]))
    from sklearn.decomposition import PCA
    print(len(allEmbeddings))
    X_original = np.array(allEmbeddings)

    # Perform PCA on the original embeddings
    pca = PCA(n_components=components, svd_solver='full', power_iteration_normalizer = "QR")  # Choose the number of components you want to reduce to

    resulting = pca.fit_transform(X_original)
    return resulting

def mds_transform(data, n_components=2):

    from sklearn.manifold import MDS
    # Convert input data to numpy array
    data_array = np.array(data)
    
    # Initialize MDS with desired number of dimensions
    mds = MDS(n_components=n_components)
    
    # Fit and transform the data to the lower-dimensional space
    data_mds = mds.fit_transform(data_array)
    
    return data_mds

def lle(allEmbeddings, components):
    from sklearn.manifold import LocallyLinearEmbedding
    # Example embeddings (original data)
    print(len(allEmbeddings))
    X_original = np.array(allEmbeddings)
    lle = LocallyLinearEmbedding(n_components=components, n_neighbors=15, method='standard')
    embedding_lle = lle.fit_transform(X_original)
    print(len(lle.embedding_))
    return(lle.embedding_)

def replace_embedding(embedding, replacement_embedding):
    # Check if both embeddings have at least 512 elements
    if len(embedding) < 512 or len(replacement_embedding) < 512:
        raise ValueError("Both embeddings must have at least 512 elements.")
    # Replace the first 512 elements of the embedding with the replacement_embedding
    embedding[:512] = replacement_embedding[:512]
    return embedding

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def bigImageEmbedding(image):
    bigimage = Image.open(image)
    
    # Enhance contrast
    enhancer = ImageEnhance.Contrast(bigimage)
    enhanced_image = enhancer.enhance(2.625)
    
    # Convert to grayscale
    #grayscale_image = ImageOps.grayscale(enhanced_image)
    #inverted_img = ImageOps.invert(grayscale_image)
    
    # hist = grayscale_image.histogram()
    # most_common_color_index = np.argmax(hist)
    
    # # Get the most common color value
    # most_common_color_value = most_common_color_index // 256
    
    # # Create a mask identifying pixels with the most common color
    # mask = np.array(grayscale_image) == most_common_color_value
    
    # # Apply the mask to the original image to delete those pixels
    # img_array = np.array(bigimage)
    # img_array[mask] = [57, 255, 20] 

    # Convert the modified array back to an image
    #modified_img = Image.fromarray(img_array)

    # Apply Gaussian blur

    #smoothed_image = grayscale_image.filter(ImageFilter.SMOOTH)

    #rank_filtered_image = grayscale_image.filter(ImageFilter.RankFilter(size=3, rank=3))
    
    with torch.no_grad():
        big_image_features = model.encode_image(preprocess(enhanced_image).unsqueeze(0).to(device))
    
    big_image_embedding = big_image_features[0].cpu().numpy()
    
    return big_image_embedding

def spectralEmbedding(embeddings, componenets):
    from sklearn.manifold import SpectralEmbedding
    embedding = SpectralEmbedding(n_components=componenets, affinity="rbf")
    X_transformed = embedding.fit_transform(np.array(embeddings))
    return X_transformed.tolist()

def getEverything(pcaNumber):
    testEmbeds = []
    trainEmbeds = []
    csv_file_path = config.EMBEDDINGS_CSV

    allEmbeds = []
    allEmbedstt = []
    allEmbedsfp = []
    allEmbedslabel = []
    with open(csv_file_path, mode='r', newline='') as file:
        # Create a CSV reader
        csv_reader = csv.reader(file)
        rowCount = 0
        # Loop through each row in the CSV file
        for row in csv_reader:
            if rowCount > 0:
                # Check if the row has at least two columns (file path and label)
                
                if len(row) >= 0 and "larg" not in row[2] and len(row[3]) > 20:
                    # Extract the file path and label
                    file_path = row[0]

                    label = row[1]
                    train = row[2]
                    embed = row[3]
                    newEmbed = makeList(embed)
                    #newEmbed = min_max_scaling(newEmbed)
                    # The dumps store absolute paths from the original machine;
                    # remap them to the local dataset roots (see config).
                    local_image = remap_dataset_path(file_path, config.DATASET_PATH_MAP)
                    bigImage = bigImageEmbedding(local_image)
                    newEmbed = replace_embedding(newEmbed, bigImage)
                    allEmbedsfp.append(file_path)
                    allEmbedslabel.append(label)
                    allEmbedstt.append(train)
                    allEmbeds.append(newEmbed)
            rowCount += 1
    components = pcaNumber
    allEmbeds = [inner_list[512:] for inner_list in allEmbeds]
    #allEmbeds = [inner_list[:512] + [0.45 * value for value in inner_list[512:1024]]  + inner_list[-768:] for inner_list in allEmbeds]
    allEmbeds = normalPCA(allEmbeds, components)
    print(len(allEmbeds[0]))
    print("Components PCA: ", components)
    for i in range(len(allEmbeds)):
        #newEmbed = dimensionReduction(newEmbed)  
        if len(allEmbeds[i]) == 0:
            print(file_path)
        if allEmbedstt[i] == "test":
            testEmbeds.append([allEmbedsfp[i],allEmbeds[i], allEmbedslabel[i]])
        elif allEmbedstt[i] == "train":
            trainEmbeds.append([allEmbedsfp[i],allEmbeds[i], allEmbedslabel[i]])
            
        #break

    k_values = [1, 5, 10]
    k1 = []
    k5 = []
    k10 = []
    MRR = []
    count = 0
    CSVCreate = []
    for i in testEmbeds:
        allSimilarities = []
        labelCheck = i[2]
        addCSV = i
        for j in trainEmbeds:
            if len(i[1]) != len(j[1]):
                count += 1
            else:
                similarity = getSimilarity(i[1], j[1])
                allSimilarities.append([similarity, j[2], j[0]])
        sortedSimilarities = sorted(allSimilarities, key=lambda x: x[0], reverse=True)
        
        for i in range(len(sortedSimilarities)):
            if sortedSimilarities[i][1] == labelCheck:
                reciprocal_rank = 1 / (i+1)
                addCSV.append(reciprocal_rank)
                MRR.append(reciprocal_rank)
                break 
        for k in k_values:
            top_k_indices = sortedSimilarities[:k]
            correct_count = 0    
            # Check if the correct item is in the top-k results.
            for g in top_k_indices:
                if labelCheck == g[1]:
                    correct_count += 1
            precision_at_k = float(correct_count / k)
            if k == k_values[0]:
                k1.append(precision_at_k)
                addCSV.append(precision_at_k)
            elif k == k_values[1]:
                k5.append(precision_at_k)
                addCSV.append(precision_at_k)
            elif k == k_values[2]:
                k10.append(precision_at_k)
                addCSV.append(precision_at_k)
        # print(len(k1))
        # print(len(k5))
        # print(len(k10))
        CSVCreate.append(addCSV)
        count += 1
        if count % 10 == 0:
            print(count)        

    print("HITS@K: 1,5,10")
    print(avgVal(k1))
    print(avgVal(k5))
    print(avgVal(k10))
    print("MRR:")
    print(avgVal(MRR))

    os.makedirs(os.path.dirname(config.RESULTS_OUTPUT_CSV), exist_ok=True)
    with open(config.RESULTS_OUTPUT_CSV, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerows(CSVCreate)

getEverything(config.PCA_COMPONENTS)
# for i in range(115,125):
#     getEverything(i)
# Best 109, 116, 117. 
# # Calculate cosine similarity between each test and train embedding
# cosine_similarities = cosine_similarity(test_embeddings, train_embeddings)

# # Print the cosine similarities
# for i, test_row in enumerate(test_rows.iterrows()):
#     for j, train_row in enumerate(train_rows.iterrows()):
#         similarity = cosine_similarities[i][j]
#         print(f"Test image: {test_row[1]['File Path']}, Train image: {train_row[1]['File Path']}, Cosine Similarity: {similarity:.4f}")
















































