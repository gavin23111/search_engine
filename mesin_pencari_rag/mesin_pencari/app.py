"""Aplikasi web mesin pencari VSM + TF-IDF (Flask)."""
import math
import os
import threading

from flask import Flask, abort, jsonify, render_template, request

from engine import SearchEngine, preprocess_steps

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get("DATASET", os.path.join(BASE, "dataset.csv"))
PER_PAGE = 10

app = Flask(__name__)
engine = SearchEngine()

if not os.path.exists(DATASET):
    raise SystemExit(
        f"Dataset tidak ditemukan: {DATASET}\n"
        "Letakkan file CSV dari asisten praktikum sebagai 'dataset.csv' di folder ini,\n"
        "atau jalankan 'python generate_sample_dataset.py' untuk membuat data contoh."
    )
engine.build(DATASET, cache_dir=os.path.join(BASE, ".cache"))


app.jinja_env.filters["zip"] = lambda a, b: zip(a, b)

# ---- RAG (adaptive semantic chunking + Milvus) --------------------------------
# Dibangun saat pertama dibutuhkan (atau lewat `python build_rag_index.py` agar start cepat).
# Bila paket RAG belum terpasang, halaman /rag menampilkan pesan, VSM tetap berjalan normal.
_rag = {"obj": None, "error": None}
_rag_lock = threading.Lock()


def get_rag():
    with _rag_lock:
        if _rag["obj"] is None and _rag["error"] is None:
            try:
                from rag.pipeline import RAGPipeline
                p = RAGPipeline(engine.docs, DATASET, os.path.join(BASE, ".cache"),
                                os.path.join(BASE, "fulltext"))
                p.build(verbose=True)
                _rag["obj"] = p
            except Exception as e:  # paket belum terpasang, dsb.
                _rag["error"] = f"{type(e).__name__}: {e}"
        return _rag["obj"], _rag["error"]


if os.environ.get("RAG_PRELOAD") == "1":
    get_rag()


@app.context_processor
def inject_globals():
    return {"stats": engine.stats}


# ---- Fitur 1: Dashboard ---------------------------------------------------
@app.route("/")
def index():
    contoh = ["teknologi kecerdasan buatan", "timnas sepak bola", "harga pangan inflasi",
              "kesehatan jantung", "kurikulum sekolah", "wisata pantai"]
    return render_template("index.html", contoh=contoh, top_terms=engine.top_terms(12),
                           columns=engine.columns)


# ---- Fitur 2: Demo pra-proses ----------------------------------------------
@app.route("/preprocessing", methods=["GET", "POST"])
def preprocessing():
    text = request.form.get("text", "").strip() if request.method == "POST" else ""
    if not text and engine.docs:
        text = engine.docs[0]["content"][:300]
    return render_template("preprocessing.html", text=text, steps=preprocess_steps(text))


@app.route("/api/preprocess")
def api_preprocess():
    return jsonify(preprocess_steps(request.args.get("text", "")))


# ---- Fitur 3 + 4: Pencarian & hasil ------------------------------------------
@app.route("/search")
def search():
    q = request.args.get("q", "").strip()
    page = max(1, request.args.get("page", 1, type=int))
    if not q:
        return render_template("results.html", q="", results=[], total=0, page=1, pages=1,
                               info=None)
    ranked, info = engine.search(q)
    total = len(ranked)
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(page, pages)
    start = (page - 1) * PER_PAGE
    results = []
    for offset, (score, i) in enumerate(ranked[start:start + PER_PAGE]):
        d = engine.docs[i]
        results.append({
            "rank": start + offset + 1,
            "score": score,
            "doc": d,
            "snippet": engine.snippet(i, info["terms"]),
            "explain": engine.explain(i, info["terms"]),
        })
    return render_template("results.html", q=q, results=results, total=total, page=page,
                           pages=pages, info=info, steps=preprocess_steps(q))


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    limit = request.args.get("limit", 10, type=int)
    ranked, info = engine.search(q)
    return jsonify({
        "query": q, "terms": info["terms"], "total": len(ranked), "waktu_ms": info["waktu_ms"],
        "hasil": [{"rank": r + 1, "score": round(s, 6), "id": engine.docs[i]["id"],
                   "judul": engine.docs[i]["title"]}
                  for r, (s, i) in enumerate(ranked[:limit])],
    })


# ---- Fitur 5: RAG (jawaban berbasis dokumen) -----------------------------------
@app.route("/rag")
def rag_page():
    q = request.args.get("q", "").strip()
    k = min(10, max(1, request.args.get("k", 4, type=int)))
    pipe, err = get_rag()
    if pipe is None:
        return render_template("rag.html", q=q, k=k, error=err, runs=[], rstats=None)
    runs = [pipe.ask(q, s, k) for s in ("fixed", "semantic")] if q else []
    return render_template("rag.html", q=q, k=k, error=None, runs=runs, rstats=pipe.stats,
                           store_note=pipe.store_note)


@app.route("/api/rag")
def api_rag():
    q = request.args.get("q", "").strip()
    k = min(10, max(1, request.args.get("k", 4, type=int)))
    strategy = request.args.get("strategy", "semantic")
    if strategy not in ("fixed", "semantic"):
        abort(400)
    pipe, err = get_rag()
    if pipe is None:
        return jsonify({"error": err}), 503
    r = pipe.ask(q, strategy, k)
    return jsonify({"query": q, "strategy": strategy, "answer": r["answer"],
                    "retrieval_ms": r["retrieval_ms"], "chunks": r["chunks"]})


@app.route("/doc/<int:idx>")
def doc(idx):
    if not 0 <= idx < engine.N:
        abort(404)
    q = request.args.get("q", "")
    terms = preprocess_steps(q)["stemming"] if q else []
    d = engine.docs[idx]
    return render_template("doc.html", d=d, q=q, body=engine.highlight_full(idx, terms),
                           explain=engine.explain(idx, terms))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
