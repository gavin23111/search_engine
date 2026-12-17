"""Pipeline RAG: ingest -> chunking (fixed vs semantic) -> embedding -> Milvus -> retrieve -> jawab."""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict

import numpy as np

from .chunking import fixed_chunks, semantic_chunks, split_sentences
from .embedder import Embedder
from .store import open_store

STRATEGIES = ("fixed", "semantic")
STRATEGY_LABEL = {"fixed": "Fixed-size chunking", "semantic": "Adaptive semantic chunking"}


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def default_params():
    return {
        "fixed_size": _env_int("FIXED_SIZE", 120),
        "fixed_overlap": _env_int("FIXED_OVERLAP", 20),
        "sem_percentile": _env_int("SEM_PERCENTILE", 75),
        "sem_min_words": _env_int("SEM_MIN_WORDS", 40),
        "sem_max_words": _env_int("SEM_MAX_WORDS", 220),
        "sem_window": _env_int("SEM_WINDOW", 1),
    }


class RAGPipeline:
    def __init__(self, docs, csv_path, cache_dir, fulltext_dir):
        self.docs = docs
        self.csv_path = csv_path
        self.cache_dir = cache_dir
        self.fulltext_dir = fulltext_dir
        self.params = default_params()
        self.embedder = Embedder(cache_dir=cache_dir)
        self.store, self.store_note = open_store(cache_dir)
        self.stats = {}
        self.ready = False
        self.meta_path = os.path.join(cache_dir, "rag_meta.json")

    # ---- teks sumber ---------------------------------------------------
    def has_fulltext(self, idx):
        return os.path.exists(os.path.join(self.fulltext_dir, f"{idx}.txt"))

    def doc_text(self, idx):
        """Teks lengkap bila ada (hasil ingest_fulltext.py), kalau tidak: judul + abstrak/snippet."""
        p = os.path.join(self.fulltext_dir, f"{idx}.txt")
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="ignore") as f:
                t = f.read().strip()
            if t:
                return t
        d = self.docs[idx]
        return " ".join(x for x in (d["title"], d["content"], d["keywords"]) if x)

    def _signature(self):
        ft = []
        if os.path.isdir(self.fulltext_dir):
            for n in sorted(os.listdir(self.fulltext_dir)):
                if n.endswith(".txt"):
                    ft.append((n, os.path.getsize(os.path.join(self.fulltext_dir, n))))
        return hashlib.md5(json.dumps({
            "csv": os.path.getmtime(self.csv_path), "n": len(self.docs), "params": self.params,
            "emb": [self.embedder.backend, self.embedder.model_name], "store": self.store.kind, "ft": ft,
        }, sort_keys=True, default=str).encode()).hexdigest()

    @staticmethod
    def _cname(strategy):
        return f"chunks_{strategy}"

    # ---- membangun indeks ----------------------------------------------
    def build(self, force=False, verbose=True):
        sig = self._signature()
        if not force and os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("sig") == sig and all(self.store.has(self._cname(s)) for s in STRATEGIES):
                    self.stats = meta["stats"]
                    self.stats["dari_cache"] = True
                    self.ready = True
                    return self
            except Exception:
                pass
        log = print if verbose else (lambda *a, **k: None)
        t0 = time.perf_counter()
        p = self.params
        texts = [self.doc_text(i) for i in range(len(self.docs))]
        sents = [split_sentences(t) for t in texts]
        flat = [s for ss in sents for s in ss]
        log(f"[RAG] {len(texts)} dokumen, {len(flat)} kalimat, embedder: {self.embedder.describe()}")
        if self.embedder.backend == "lsa":
            self.embedder.fit(flat + texts)
        t_emb = time.perf_counter()
        flat_emb = self.embedder.encode(flat)
        pos = 0
        per_doc_emb = []
        for ss in sents:
            per_doc_emb.append(flat_emb[pos:pos + len(ss)])
            pos += len(ss)

        stats = {"strategi": {}}
        for strat in STRATEGIES:
            chunks, owners = [], []
            for i, (txt, ss, se) in enumerate(zip(texts, sents, per_doc_emb)):
                if strat == "fixed":
                    cs = fixed_chunks(txt, p["fixed_size"], p["fixed_overlap"])
                else:
                    cs, _ = semantic_chunks(ss, se, p["sem_percentile"], p["sem_min_words"],
                                            p["sem_max_words"], p["sem_window"])
                for n, c in enumerate(cs):
                    chunks.append(c)
                    owners.append((i, n))
            vecs = self.embedder.encode(chunks)
            name = self._cname(strat)
            self.store.create(name, vecs.shape[1])
            metas = [{"doc_idx": i, "chunk_no": n, "text": c, "n_words": len(c.split())}
                     for c, (i, n) in zip(chunks, owners)]
            self.store.insert(name, vecs, metas)
            self.store.flush(name)
            wl = np.array([m["n_words"] for m in metas]) if metas else np.array([0])
            stats["strategi"][strat] = {
                "jumlah_chunk": len(chunks), "rata_kata": round(float(wl.mean()), 1),
                "median_kata": float(np.median(wl)), "std_kata": round(float(wl.std()), 1),
                "min_kata": int(wl.min()), "maks_kata": int(wl.max()),
            }
            log(f"[RAG] {STRATEGY_LABEL[strat]}: {len(chunks)} chunk, rata-rata {wl.mean():.1f} kata")
        stats.update({
            "jumlah_dokumen": len(self.docs),
            "dokumen_fulltext": sum(1 for i in range(len(self.docs)) if self.has_fulltext(i)),
            "jumlah_kalimat": len(flat),
            "waktu_bangun_dtk": round(time.perf_counter() - t0, 2),
            "waktu_embedding_dtk": round(time.perf_counter() - t_emb, 2),
            "embedder": self.embedder.describe(),
            "penyimpanan": self.store.kind,
            "catatan_penyimpanan": self.store_note,
            "parameter": p, "dari_cache": False,
        })
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump({"sig": sig, "stats": stats}, f, ensure_ascii=False, indent=1)
        self.stats = stats
        self.ready = True
        return self

    # ---- pencarian -----------------------------------------------------
    def search_chunks(self, query, strategy, limit=10):
        qv = self.embedder.encode([query], kind="query")[0]
        return self.store.search(self._cname(strategy), qv, limit=limit)

    def rank_docs(self, query, strategy, pool=60):
        """Ranking tingkat dokumen: skor dokumen = skor chunk terbaiknya."""
        best = defaultdict(float)
        for h in self.search_chunks(query, strategy, limit=pool):
            i = int(h["doc_idx"])
            best[i] = max(best[i], h["score"])
        return sorted(best.items(), key=lambda x: -x[1])

    def retrieve(self, query, strategy, k=5):
        t0 = time.perf_counter()
        hits = self.search_chunks(query, strategy, limit=k)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        out = []
        for r, h in enumerate(hits, 1):
            i = int(h["doc_idx"])
            out.append({"rank": r, "score": h["score"], "doc_idx": i, "chunk_no": h["chunk_no"],
                        "text": h["text"], "n_words": h.get("n_words", len(h["text"].split())),
                        "title": self.docs[i]["title"], "url": self.docs[i]["url"]})
        return out, ms

    def ask(self, question, strategy, k=5):
        chunks, ms = self.retrieve(question, strategy, k)
        ans = generate_answer(question, chunks)
        return {"strategy": strategy, "label": STRATEGY_LABEL[strategy], "chunks": chunks,
                "retrieval_ms": ms, "answer": ans}


# --------------------------------------------------------------------------
# Generasi jawaban
# --------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "Kamu asisten pencarian jurnal ilmiah. Jawab pertanyaan HANYA berdasarkan konteks yang "
    "diberikan. Tulis dalam bahasa Indonesia yang ringkas, dan sebut sumber dengan nomor "
    "seperti [1], [2]. Jika konteks tidak memuat jawabannya, katakan dengan jujur bahwa "
    "informasi tidak ditemukan pada dokumen yang tersedia. Jangan menambah fakta di luar konteks."
)


def build_prompt(question, chunks):
    ctx = "\n\n".join(f"[{c['rank']}] ({c['title']})\n{c['text']}" for c in chunks)
    return f"Konteks:\n{ctx}\n\nPertanyaan: {question}\n\nJawaban:"


def _post_json(url, headers, payload, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _extractive(question, chunks, n=3):
    """Tanpa LLM: ambil kalimat paling relevan (tumpang-tindih kata dengan pertanyaan)."""
    qt = set(re.findall(r"[a-z]{3,}", question.lower()))
    picks = []
    for c in chunks[:n]:
        sents = split_sentences(c["text"]) or [c["text"]]
        best = max(sents, key=lambda s: len(qt & set(re.findall(r"[a-z]{3,}", s.lower()))))
        picks.append(f"{best} [{c['rank']}]")
    return " ".join(picks)


def generate_answer(question, chunks):
    """Kembalikan dict(text, mode, error). Mode: anthropic | gemini | ekstraktif."""
    if not chunks:
        return {"text": "Tidak ada konteks yang ditemukan.", "mode": "kosong", "error": ""}
    pref = os.environ.get("RAG_LLM", "auto").lower()
    a_key = os.environ.get("ANTHROPIC_API_KEY")
    g_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    prompt = build_prompt(question, chunks)
    err = ""
    try:
        if pref in ("auto", "anthropic") and a_key:
            model = os.environ.get("RAG_LLM_MODEL", "claude-sonnet-5-5")
            r = _post_json("https://api.anthropic.com/v1/messages",
                           {"x-api-key": a_key, "anthropic-version": "2023-06-01"},
                           {"model": model, "max_tokens": 700, "system": SYSTEM_PROMPT,
                            "messages": [{"role": "user", "content": prompt}]})
            return {"text": r["content"][0]["text"].strip(), "mode": f"Claude ({model})", "error": ""}
        if pref in ("auto", "gemini") and g_key:
            model = os.environ.get("RAG_LLM_MODEL", "gemini-2.5-flash")
            r = _post_json(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                {"x-goog-api-key": g_key},
                {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                 "contents": [{"role": "user", "parts": [{"text": prompt}]}]})
            return {"text": r["candidates"][0]["content"]["parts"][0]["text"].strip(),
                    "mode": f"Gemini ({model})", "error": ""}
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as e:
        err = f"Pemanggilan LLM gagal ({type(e).__name__}: {str(e)[:120]}); memakai mode ekstraktif."
    return {"text": _extractive(question, chunks), "mode": "ekstraktif (tanpa LLM)", "error": err}
