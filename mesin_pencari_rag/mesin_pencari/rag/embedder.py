"""Pembungkus model embedding.

backend "st"  : sentence-transformers (model neural, direkomendasikan untuk hasil jurnal).
backend "lsa" : TF-IDF + SVD (Latent Semantic Analysis). Hanya CADANGAN agar pipeline tetap
                bisa jalan tanpa unduhan model; BUKAN neural embedding, jangan diklaim
                sebagai embedding neural di jurnal.

Pilihan lewat environment variable:
  EMBED_BACKEND = auto | st | lsa     (default auto: coba st, jatuh ke lsa bila gagal)
  EMBED_MODEL   = nama model HuggingFace (default: paraphrase-multilingual-MiniLM-L12-v2)
                  contoh Indonesia: firqaaa/indo-sentence-bert-base
                  contoh multibahasa: intfloat/multilingual-e5-small
"""
import os
import pickle

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _normalize(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype("float32")


class Embedder:
    def __init__(self, backend=None, model_name=None, cache_dir=None):
        self.cache_dir = cache_dir
        self.model_name = model_name or os.environ.get("EMBED_MODEL", DEFAULT_MODEL)
        want = (backend or os.environ.get("EMBED_BACKEND", "auto")).lower()
        self.backend, self.model, self.dim, self.note = None, None, None, ""
        self._vec = self._svd = None
        if want in ("auto", "st"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.model_name)
                self.dim = int(self.model.get_sentence_embedding_dimension())
                self.backend = "st"
            except Exception as e:  # paket/model tidak tersedia
                if want == "st":
                    raise
                self.note = f"sentence-transformers tidak bisa dipakai ({type(e).__name__}); memakai LSA"
        if self.backend is None:
            self.backend = "lsa"
            self.model_name = "TF-IDF + TruncatedSVD (LSA)"
            self._load_lsa()

    # ---- LSA ----
    def _lsa_path(self):
        return os.path.join(self.cache_dir, "lsa.pkl") if self.cache_dir else None

    def _load_lsa(self):
        p = self._lsa_path()
        if p and os.path.exists(p):
            with open(p, "rb") as f:
                self._vec, self._svd = pickle.load(f)
            self.dim = self._svd.n_components

    @property
    def is_neural(self):
        return self.backend == "st"

    def fit(self, texts, n_components=128):
        """Hanya untuk backend LSA: latih TF-IDF + SVD pada korpus."""
        if self.backend != "lsa":
            return
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=1)
        X = self._vec.fit_transform(texts)
        k = max(2, min(n_components, X.shape[0] - 1, X.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=42)
        self._svd.fit(X)
        self.dim = k
        p = self._lsa_path()
        if p:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(p, "wb") as f:
                pickle.dump((self._vec, self._svd), f)

    def _prefix(self, texts, kind):
        if self.backend == "st" and "e5" in self.model_name.lower():
            return [("query: " if kind == "query" else "passage: ") + t for t in texts]
        return texts

    def encode(self, texts, kind="passage", batch_size=64):
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim or 1), dtype="float32")
        if self.backend == "st":
            emb = self.model.encode(self._prefix(texts, kind), batch_size=batch_size,
                                    show_progress_bar=len(texts) > 500,
                                    normalize_embeddings=True)
            return np.asarray(emb, dtype="float32")
        if self._svd is None:
            raise RuntimeError("Embedder LSA belum dilatih: panggil fit(korpus) dulu.")
        return _normalize(self._svd.transform(self._vec.transform(texts)))

    def describe(self):
        return {"backend": self.backend, "model": self.model_name, "dim": self.dim,
                "neural": self.is_neural, "catatan": self.note}
