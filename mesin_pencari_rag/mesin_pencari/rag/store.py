"""Penyimpanan vektor chunk: Milvus (utama) dengan cadangan numpy.

MILVUS_URI menentukan mode:
  * path file, mis. ./.cache/milvus_rag.db  -> Milvus Lite (hanya Linux/macOS)
  * http://localhost:19530                  -> Milvus Standalone (Docker, juga untuk Windows)
  * https://...  (+ MILVUS_TOKEN)           -> Zilliz Cloud / server remote
Jika Milvus tidak bisa dipakai, otomatis memakai NumpyStore dan statusnya TAMPIL jelas di UI
(supaya tidak salah menyebut "Milvus" di laporan bila yang jalan sebenarnya cadangan).
"""
import json
import os

import numpy as np


class NumpyStore:
    """Cadangan sederhana: brute-force cosine di memori (vektor sudah ternormalisasi)."""
    kind = "numpy (cadangan, BUKAN Milvus)"

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.data = {}   # name -> (matrix, meta list)

    def _paths(self, name):
        return (os.path.join(self.cache_dir, f"np_{name}.npy"),
                os.path.join(self.cache_dir, f"np_{name}.json"))

    def has(self, name):
        if name in self.data:
            return True
        a, b = self._paths(name)
        return os.path.exists(a) and os.path.exists(b)

    def create(self, name, dim):
        self.data[name] = (np.zeros((0, dim), dtype="float32"), [])

    def insert(self, name, vectors, metas):
        m, meta = self.data[name]
        self.data[name] = (np.vstack([m, vectors]), meta + list(metas))

    def flush(self, name):
        m, meta = self.data[name]
        a, b = self._paths(name)
        os.makedirs(self.cache_dir, exist_ok=True)
        np.save(a, m)
        with open(b, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    def _load(self, name):
        if name not in self.data:
            a, b = self._paths(name)
            with open(b, encoding="utf-8") as f:
                self.data[name] = (np.load(a), json.load(f))
        return self.data[name]

    def count(self, name):
        return len(self._load(name)[1])

    def search(self, name, qvec, limit=10):
        m, meta = self._load(name)
        if not len(meta):
            return []
        sims = m @ qvec
        top = np.argsort(-sims)[:limit]
        return [dict(meta[i], score=float(sims[i])) for i in top]

    def drop(self, name):
        self.data.pop(name, None)
        for p in self._paths(name):
            if os.path.exists(p):
                os.remove(p)


class MilvusStore:
    kind = "Milvus"

    def __init__(self, uri, token=None):
        from pymilvus import MilvusClient
        self.uri = uri
        self.client = MilvusClient(uri=uri, token=token) if token else MilvusClient(uri=uri)
        self.kind = "Milvus Lite" if not uri.startswith(("http://", "https://", "tcp://")) \
            else "Milvus Server"

    def has(self, name):
        return self.client.has_collection(name)

    def create(self, name, dim):
        if self.client.has_collection(name):
            self.client.drop_collection(name)
        self.client.create_collection(
            collection_name=name, dimension=dim, metric_type="COSINE",
            primary_field_name="id", id_type="int", vector_field_name="vector",
            auto_id=True)

    def insert(self, name, vectors, metas):
        rows = [dict(meta, vector=v.tolist()) for v, meta in zip(vectors, metas)]
        for i in range(0, len(rows), 500):
            self.client.insert(collection_name=name, data=rows[i:i + 500])

    def flush(self, name):
        try:
            self.client.flush(name)
        except Exception:
            pass

    def count(self, name):
        try:
            return int(self.client.get_collection_stats(name)["row_count"])
        except Exception:
            return -1

    def search(self, name, qvec, limit=10):
        res = self.client.search(
            collection_name=name, data=[qvec.tolist()], limit=limit,
            output_fields=["doc_idx", "chunk_no", "text", "n_words"],
            search_params={"metric_type": "COSINE"})
        out = []
        for hit in res[0]:
            ent = hit.get("entity", {})
            out.append(dict(ent, score=float(hit["distance"])))
        return out

    def drop(self, name):
        if self.client.has_collection(name):
            self.client.drop_collection(name)


def open_store(cache_dir):
    """Coba Milvus, jatuh ke NumpyStore bila tidak bisa. Mengembalikan (store, catatan)."""
    uri = os.environ.get("MILVUS_URI") or os.path.join(cache_dir, "milvus_rag.db")
    token = os.environ.get("MILVUS_TOKEN")
    if os.environ.get("RAG_STORE", "").lower() == "numpy":
        return NumpyStore(cache_dir), "RAG_STORE=numpy: sengaja memakai penyimpanan numpy"
    try:
        os.makedirs(cache_dir, exist_ok=True)
        return MilvusStore(uri, token), ""
    except Exception as e:
        msg = f"Milvus tidak bisa dipakai ({type(e).__name__}: {str(e)[:160]}); memakai NumpyStore. "
        if os.name == "nt":
            msg += ("Di Windows, Milvus Lite tidak didukung: jalankan Milvus Standalone via Docker "
                    "lalu set MILVUS_URI=http://localhost:19530 (lihat README_RAG.md).")
        return NumpyStore(cache_dir), msg
