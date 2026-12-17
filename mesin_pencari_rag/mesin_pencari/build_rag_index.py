"""Bangun indeks RAG (chunking + embedding + Milvus). Jalankan sekali sebelum app.py, atau setelah
dataset / fulltext / parameter berubah.

    python build_rag_index.py            # pakai cache bila tidak ada perubahan
    python build_rag_index.py --force    # bangun ulang
"""
import argparse
import json
import os

from engine import read_csv
from rag.pipeline import RAGPipeline

BASE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    csv_path = os.environ.get("DATASET", os.path.join(BASE, "dataset.csv"))
    docs, _ = read_csv(csv_path)
    p = RAGPipeline(docs, csv_path, os.path.join(BASE, ".cache"), os.path.join(BASE, "fulltext"))
    p.build(force=a.force)
    print(json.dumps(p.stats, indent=1, ensure_ascii=False))
    if p.store_note:
        print("\nCATATAN:", p.store_note)
