"""Evaluasi: VSM TF-IDF (baseline proyek) vs RAG fixed-size chunking vs RAG adaptive semantic chunking.

Kueri + label relevansi ada di eval/queries.csv (kolom):
    query            teks kueri
    relevan_id       ID dokumen relevan (nomor "ID" yang tampil di web = nomor baris dataset, mulai 1),
                     pisahkan dengan titik koma, mis. 12;45;201
    kunci_jawaban    (opsional) kata/frasa yang HARUS ada di konteks hasil retrieval agar jawaban bisa
                     disusun, pisahkan dengan titik koma. Dipakai untuk metrik Context Hit@k
                     (mengukur langsung apakah chunk yang diambil memuat bukti, inti dari kualitas chunking).

Menyusun label itu pekerjaan manual dan WAJIB dilakukan kelompok (idealnya 20-30 kueri, dinilai
oleh >= 2 orang). Opsi --auto membuat kueri tiruan "known-item" dari judul sebagai pembanding
cadangan saja; hasilnya bukan evaluasi relevansi yang sesungguhnya dan harus disebut begitu di jurnal.

    python evaluate.py                       # pakai eval/queries.csv
    python evaluate.py --auto 80             # buat 80 kueri known-item dari judul, lalu evaluasi
    python evaluate.py --k 1 3 5 10
"""
import argparse
import csv
import json
import math
import os
import random
import re
import time

from engine import SearchEngine, preprocess, read_csv
from rag.pipeline import RAGPipeline, STRATEGIES, STRATEGY_LABEL

BASE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE, "eval")


def load_queries(path):
    qs = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            q = (r.get("query") or "").strip()
            if not q or q.startswith("[CONTOH]"):
                continue
            rel = {x.strip() for x in (r.get("relevan_id") or "").split(";") if x.strip()}
            keys = [x.strip().lower() for x in (r.get("kunci_jawaban") or "").split(";") if x.strip()]
            if rel:
                qs.append({"query": q, "rel": rel, "keys": keys})
    return qs


def auto_queries(docs, n, seed=42):
    """Kueri known-item tiruan: 4-7 kata isi dari judul (tanpa stopword). Bukan penilaian manusia."""
    rnd = random.Random(seed)
    cand = list(range(len(docs)))
    rnd.shuffle(cand)
    out = []
    for i in cand:
        words = [w for w in re.findall(r"[A-Za-z]{4,}", docs[i]["title"])]
        words = [w for w in words if len(preprocess(w)) > 0]
        if len(words) >= 4:
            out.append({"query": " ".join(words[:7]).lower(), "rel": {docs[i]["id"]}, "keys": []})
        if len(out) >= n:
            break
    return out


def metrics_for(ranked_ids, rel, ks):
    """ranked_ids: daftar id dokumen (urut). Mengembalikan metrik tiap k + RR + AP."""
    res = {}
    for k in ks:
        top = ranked_ids[:k]
        hits = sum(1 for d in top if d in rel)
        dcg = sum(1.0 / math.log2(r + 2) for r, d in enumerate(top) if d in rel)
        idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(rel), k)))
        res[f"P@{k}"] = hits / k
        res[f"R@{k}"] = hits / len(rel)
        res[f"nDCG@{k}"] = dcg / idcg if idcg else 0.0
        res[f"Hit@{k}"] = 1.0 if hits else 0.0
    rr, ap, found = 0.0, 0.0, 0
    for r, d in enumerate(ranked_ids, 1):
        if d in rel:
            if not rr:
                rr = 1.0 / r
            found += 1
            ap += found / r
    res["MRR"] = rr
    res["AP"] = ap / len(rel)
    return res


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=os.path.join(EVAL_DIR, "queries.csv"))
    ap.add_argument("--auto", type=int, default=0)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--force-build", action="store_true")
    a = ap.parse_args()

    csv_path = os.environ.get("DATASET", os.path.join(BASE, "dataset.csv"))
    docs, _ = read_csv(csv_path)
    cache = os.path.join(BASE, ".cache")
    os.makedirs(EVAL_DIR, exist_ok=True)

    mode = "manual"
    if a.auto:
        queries, mode = auto_queries(docs, a.auto), "auto_known_item"
        print(f"[!] Mode --auto: {len(queries)} kueri known-item dari judul. Ini PROXY, bukan label manusia.")
    else:
        if not os.path.exists(a.queries):
            raise SystemExit(f"{a.queries} tidak ada. Buat dari eval/queries_template.csv, atau pakai --auto N.")
        queries = load_queries(a.queries)
    if not queries:
        raise SystemExit("Tidak ada kueri valid (kolom query + relevan_id harus terisi).")
    id2idx = {d["id"]: d["idx"] for d in docs}
    bad = {x for q in queries for x in q["rel"]} - set(id2idx)
    if bad:
        raise SystemExit(f"relevan_id tidak dikenal di dataset: {sorted(bad)[:10]}")

    # baseline VSM TF-IDF (engine.py proyek)
    base_engine = SearchEngine().build(csv_path, cache_dir=cache)
    rag = RAGPipeline(docs, csv_path, cache, os.path.join(BASE, "fulltext")).build(force=a.force_build)

    methods = ["VSM TF-IDF (baseline)"] + [f"RAG {STRATEGY_LABEL[s]}" for s in STRATEGIES]
    per_query = {m: [] for m in methods}
    lat = {m: [] for m in methods}
    ctx_hit = {s: {k: [] for k in a.k} for s in STRATEGIES}

    for q in queries:
        t0 = time.perf_counter()
        ranked, _ = base_engine.search(q["query"])
        lat[methods[0]].append((time.perf_counter() - t0) * 1000)
        per_query[methods[0]].append(metrics_for([docs[i]["id"] for _, i in ranked], q["rel"], a.k))
        for s in STRATEGIES:
            m = f"RAG {STRATEGY_LABEL[s]}"
            t0 = time.perf_counter()
            r = rag.rank_docs(q["query"], s)
            lat[m].append((time.perf_counter() - t0) * 1000)
            per_query[m].append(metrics_for([docs[i]["id"] for i, _ in r], q["rel"], a.k))
            if q["keys"]:
                for k in a.k:
                    chunks, _ = rag.retrieve(q["query"], s, k)
                    blob = " ".join(c["text"].lower() for c in chunks)
                    ctx_hit[s][k].append(1.0 if any(key in blob for key in q["keys"]) else 0.0)

    names = list(per_query[methods[0]][0].keys())
    summary = []
    for m in methods:
        row = {"metode": m, "n_kueri": len(queries)}
        for n in names:
            row[n] = round(mean([x[n] for x in per_query[m]]), 4)
        row["latensi_ms"] = round(mean(lat[m]), 2)
        summary.append(row)
    for s in STRATEGIES:
        row = next(r for r in summary if r["metode"] == f"RAG {STRATEGY_LABEL[s]}")
        for k in a.k:
            v = ctx_hit[s][k]
            row[f"ContextHit@{k}"] = round(mean(v), 4) if v else ""

    # uji signifikansi berpasangan semantic vs fixed (Wilcoxon), bila scipy tersedia
    sig = {}
    try:
        from scipy.stats import wilcoxon
        ms, mf = methods[2], methods[1]
        for n in ("MRR", f"nDCG@{a.k[-1]}", "AP"):
            x = [p[n] for p in per_query[ms]]
            y = [p[n] for p in per_query[mf]]
            diff = [i - j for i, j in zip(x, y)]
            if len(queries) >= 10 and any(d != 0 for d in diff):
                sig[n] = round(float(wilcoxon(x, y).pvalue), 4)
    except Exception:
        pass

    fields = list(summary[0].keys()) + [c for r in summary for c in r if c not in summary[0]]
    fields = list(dict.fromkeys(fields))
    with open(os.path.join(EVAL_DIR, "hasil_evaluasi.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(EVAL_DIR, "hasil_per_kueri.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "metode"] + names)
        for qi, q in enumerate(queries):
            for m in methods:
                w.writerow([q["query"], m] + [round(per_query[m][qi][n], 4) for n in names])
    with open(os.path.join(EVAL_DIR, "hasil_evaluasi.json"), "w", encoding="utf-8") as f:
        json.dump({"mode_kueri": mode, "n_kueri": len(queries), "ringkasan": summary,
                   "wilcoxon_semantic_vs_fixed_p": sig, "statistik_chunk": rag.stats.get("strategi"),
                   "embedder": rag.stats.get("embedder"), "penyimpanan": rag.stats.get("penyimpanan"),
                   "dokumen_fulltext": rag.stats.get("dokumen_fulltext"),
                   "jumlah_dokumen": rag.stats.get("jumlah_dokumen"), "parameter": rag.stats.get("parameter")},
                  f, indent=1, ensure_ascii=False)

    show = ["metode", "MRR", f"nDCG@{a.k[-1]}", f"P@{a.k[1] if len(a.k) > 1 else a.k[0]}",
            f"R@{a.k[-1]}", "latensi_ms"]
    print("\n| " + " | ".join(show) + " |\n|" + "---|" * len(show))
    for r in summary:
        print("| " + " | ".join(str(r.get(c, "")) for c in show) + " |")
    print("\nStatistik chunk:", json.dumps(rag.stats.get("strategi"), ensure_ascii=False))
    print("Embedder:", rag.stats.get("embedder"), "| Penyimpanan:", rag.stats.get("penyimpanan"),
          "| Dokumen dengan teks lengkap:", rag.stats.get("dokumen_fulltext"), "/", rag.stats.get("jumlah_dokumen"))
    if sig:
        print("Wilcoxon (semantic vs fixed), p-value:", sig)
    if not rag.embedder.is_neural:
        print("\n[!] Embedder BUKAN neural (cadangan LSA). Jangan laporkan hasil ini sebagai neural embedding.")
    if rag.stats.get("dokumen_fulltext", 0) == 0:
        print("[!] Belum ada teks lengkap (jalankan ingest_fulltext.py): fixed dan semantic akan hampir identik.")
    print("File hasil ada di folder eval/")


if __name__ == "__main__":
    main()
