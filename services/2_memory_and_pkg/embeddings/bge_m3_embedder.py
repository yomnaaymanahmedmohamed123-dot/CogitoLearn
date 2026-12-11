import hashlib


class BGEM3Embedder:
    def __init__(self, *args, **kwargs):
        self.dim = 384
        self.dimension = 384
        self.embedding_dim = 384

    def _load_model(self):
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
