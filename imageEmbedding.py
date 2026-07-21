import xml.etree.ElementTree as ET
import xml.dom.minidom
import cv2
from PIL import Image
import os
import pytesseract
import importlib
import json
import clip
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models
from torchvision.transforms.functional import crop
from scipy.spatial import Delaunay, ConvexHull, Voronoi
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import gudhi as gd
# Use birth_death_pairs to create an embedding, for example, using t-SNE
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
import networkx as nx
import matplotlib.pyplot as plt
from node2vec import Node2Vec
from sklearn.manifold import spectral_embedding
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from transformers import BertModel, BertTokenizer
import warnings
from PIL import ImageEnhance

from PIL import Image, ImageEnhance, ImageOps, ImageFilter

foobar = importlib.import_module("detectors.Visual.UIED-master.run_single")
pre = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.ip_preprocessing")
draw = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.ip_draw")
det = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.ip_detection")
file = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.file_utils")
Compo = importlib.import_module("detectors.Visual.UIED-master.detect_compo.lib_ip.Component")
ip = importlib.import_module("detectors.Visual.UIED-master.detect_compo.ip_region_proposal")
Congfig = importlib.import_module("detectors.Visual.UIED-master.config.CONFIG_UIED")

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def bigImageEmbedding(image):
    bigimage = Image.open(image)

    # Convert to greyscale, then enhance contrast 2x (paper Sec. II-A) to
    # emphasize structural boundaries while suppressing stylistic variation
    # (color palettes, icon/font styling) that would otherwise dominate CLIP.
    grayscale_image = ImageOps.grayscale(bigimage)
    enhancer = ImageEnhance.Contrast(grayscale_image)
    enhanced_image = enhancer.enhance(2.0)

    with torch.no_grad():
        big_image_features = model.encode_image(preprocess(enhanced_image).unsqueeze(0).to(device))

    big_image_embedding = big_image_features[0].cpu().numpy()

    return big_image_embedding
    

def get_midpoint(bounding_box):
    x_min, y_min, x_max, y_max = bounding_box
    mid_x = (x_min + x_max) / 2
    mid_y = (y_min + y_max) / 2
    return (mid_x, mid_y)





















