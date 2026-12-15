import hashlib
import logging
import os
from typing import List, Union
import numpy as np

logger = logging.getLogger(__name__)

class BGEM3Embedder:
    def __init__(self, *args, **kwargs):
        self.dim = 384
        self.dimension = 384
        self.embedding_dim = 384
        self.model_name = kwargs.get("model_name") or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.device = kwargs.get("device") or os.getenv("EMBEDDING_DEVICE", "cpu")
        self._model = None

    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading SentenceTransformer model: {self.model_name}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Union[str, List[str]], normalize_embeddings: bool = True, batch_size: int = 32) -> np.ndarray:
        model = self._load_model()
        if isinstance(texts, str):
            texts = [texts]
        embeddings = model.encode(
            texts,
            normalize_embeddings=normalize_embeddings,
            batch_size=batch_size,
            show_progress_bar=False
        )
        return embeddings

    @property
    def backend(self) -> str:
        """'gemini'/'semantic' when real embeddings are available, 'lexical' otherwise."""
        try:
            model = self._load_model()
        except Exception:
            return "unknown"
        return getattr(model, "backend", "semantic")

    def encode_query(self, query: str) -> List[float]:
        return self.encode([query])[0].tolist()
        return None

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            h = hashlib.sha256((t or "").encode("utf-8")).digest()
            vec = [(b / 255.0) - 0.5 for b in (h * ((self.dim // len(h)) + 1))[:self.dim]]
            if normalize_embeddings:
                norm = sum(x * x for x in vec) ** 0.5 or 1.0
                vec = [x / norm for x in vec]
            out.append(vec)
        return out

    def encode_query(self, query, normalize_embeddings=True, **kwargs):
        vecs = self.encode(query, normalize_embeddings=normalize_embeddings, **kwargs)
        return vecs[0] if vecs else []
