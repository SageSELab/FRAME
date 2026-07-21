"""Baseline (non-FRAME) embeddings for the retrieval/MRR comparisons in the
paper (Sec. III-B): CLIP, BERT, and BLIP full-screen embeddings, generated
the same way FRAME's own embeddings are (via
`UI_Embedding_main.py --baseline-process <dataset> <algo>`), so they can be
plugged into the same retrieval evaluation as a baseline.

Each embedder is a plain, un-modified encoder over the full screenshot --
unlike FRAME's own `imageEmbedding.bigImageEmbedding`, these do NOT apply
FRAME's greyscale/contrast preprocessing, since the point is to measure the
baseline technique on its own.
"""

import re

import torch
from PIL import Image

import clip as clip_lib

_clip_model = None
_clip_preprocess = None
_bert_tokenizer = None
_bert_model = None
_blip_processor = None
_blip_model = None

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _get_clip():
    global _clip_model, _clip_preprocess
    if _clip_model is None:
        _clip_model, _clip_preprocess = clip_lib.load("ViT-B/32", device=_DEVICE)
    return _clip_model, _clip_preprocess


def _get_bert():
    global _bert_tokenizer, _bert_model
    if _bert_model is None:
        from transformers import BertModel, BertTokenizer
        _bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        _bert_model = BertModel.from_pretrained("bert-base-uncased")
    return _bert_tokenizer, _bert_model


def _get_blip():
    global _blip_processor, _blip_model
    if _blip_model is None:
        from transformers import BlipProcessor, BlipModel
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model = BlipModel.from_pretrained("Salesforce/blip-image-captioning-base").to(_DEVICE)
    return _blip_processor, _blip_model


def embed_clip(image_path):
    """Standard CLIP ViT-B/32 image embedding (512-dim), no FRAME preprocessing."""
    model, preprocess = _get_clip()
    image = Image.open(image_path).convert("RGB")
    image_input = preprocess(image).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        features = model.encode_image(image_input)
    return features[0].cpu().numpy()


def embed_bert(image_path):
    """OCR the full screen, then embed the extracted text with BERT (768-dim)."""
    import pytesseract

    tokenizer, model = _get_bert()
    text = pytesseract.image_to_string(Image.open(image_path))
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text).strip()
    if len(text) < 5:
        text = "NO-TEXT"
    text = text[:511]

    tokens = tokenizer.encode(text, add_special_tokens=True)
    input_ids = torch.tensor(tokens).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_ids)
    pooled = torch.mean(outputs.last_hidden_state, dim=1)
    return pooled[0].cpu().numpy()


def embed_blip(image_path):
    """BLIP image-encoder embedding of the full screen."""
    processor, model = _get_blip()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(_DEVICE)
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    return features[0].cpu().numpy()


BASELINE_ALGOS = {
    "clip": embed_clip,
    "bert": embed_bert,
    "blip": embed_blip,
}
