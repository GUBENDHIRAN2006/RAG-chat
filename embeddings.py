"""Local, free embedding models."""
import os
import threading
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from PIL import Image

import config

_model_lock = threading.Lock()


@lru_cache(maxsize=None)
def _load_model(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def _model(name):
    with _model_lock:
        return _load_model(name)


def embed_texts(texts):
    return _model(config.TEXT_MODEL).encode(texts, normalize_embeddings=True).tolist()


def embed_images(paths):
    images = [Image.open(p).convert("RGB") for p in paths]
    return _model(config.CLIP_MODEL).encode(images, normalize_embeddings=True).tolist()


def embed_image_query(text):
    """CLIP puts text and pictures in one space, so words can find images."""
    return _model(config.CLIP_MODEL).encode([text[:200]], normalize_embeddings=True)[0].tolist()
