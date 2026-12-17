"""Strategi pemotongan teks (chunking) untuk RAG.

Dua strategi dibandingkan:
  1. fixed    : potong per N kata dengan overlap, TANPA memperhatikan batas kalimat/topik
                (baseline yang umum dipakai).
  2. semantic : adaptive semantic chunking. Teks dipecah jadi kalimat, tiap kalimat di-embed,
                lalu batas chunk diletakkan di titik di mana kemiripan antar kalimat
                berdekatan turun tajam. Ambang (threshold) dihitung ADAPTIF per dokumen dari
                distribusi jarak kosinus dokumen itu sendiri (persentil), bukan konstanta global.
"""
import re

import numpy as np

# Singkatan yang titiknya BUKAN akhir kalimat
_ABBR = {
    "dkk", "dll", "dsb", "dst", "yg", "dr", "prof", "no", "gb", "tab", "hal", "vol", "al",
    "fig", "vs", "mis", "sd", "jl", "ir", "hj", "ed", "eds", "cf", "bpk", "ibu", "sdr", "tbk",
    "e.g", "i.e", "et", "approx", "dgn", "spt", "tsb", "ttg", "pt", "cv", "st", "mr", "mrs",
}


def split_sentences(text):
    """Pecah teks menjadi kalimat (aturan sederhana, menangani singkatan umum dan '…')."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    # batas kandidat: akhir kalimat + spasi + huruf besar/angka/tanda kutip, atau elipsis '…'
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])|(?<=…)\s+", text)
    merged = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if merged:
            prev = merged[-1]
            last_tok = prev.rstrip(".").split(" ")[-1].lower().rstrip(".")
            too_short = len(prev.split()) < 4
            if (prev.endswith(".") and last_tok in _ABBR) or too_short:
                merged[-1] = prev + " " + p
                continue
        merged.append(p)
    return merged


def _wc(s):
    return len(s.split())


# --------------------------------------------------------------------------
# 1. Fixed-size chunking (baseline)
# --------------------------------------------------------------------------
def fixed_chunks(text, size=120, overlap=20):
    """Potong per `size` kata dengan `overlap` kata, mengabaikan batas kalimat."""
    words = (text or "").split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) < max(10, overlap):      # sisa terlalu pendek: sudah tercakup overlap
            break
        out.append(" ".join(piece))
        if start + size >= len(words):
            break
    return out


# --------------------------------------------------------------------------
# 2. Adaptive semantic chunking
# --------------------------------------------------------------------------
def adjacent_distances(sent_emb, window=1):
    """Jarak kosinus antar kalimat berdekatan, setelah embedding dihaluskan dengan jendela
    +-`window` kalimat (mengurangi noise dari satu kalimat pendek)."""
    n = len(sent_emb)
    sm = np.zeros_like(sent_emb)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        v = sent_emb[lo:hi].mean(axis=0)
        nv = np.linalg.norm(v)
        sm[i] = v / nv if nv > 0 else v
    return np.array([1.0 - float(sm[i] @ sm[i + 1]) for i in range(n - 1)])


def semantic_chunks(sentences, sent_emb, percentile=75, min_words=40, max_words=220, window=1):
    """Adaptive semantic chunking.

    Batas dipasang setelah kalimat i bila jarak(i, i+1) >= persentil ke-`percentile` dari
    seluruh jarak di dokumen yang sama (ambang adaptif per dokumen). Chunk dijaga agar tidak
    lebih pendek dari `min_words` dan tidak lebih panjang dari `max_words`.
    Mengembalikan (daftar chunk, daftar indeks kalimat awal tiap chunk).
    """
    n = len(sentences)
    if n == 0:
        return [], []
    if n <= 2 or sum(_wc(s) for s in sentences) <= min_words:
        return [" ".join(sentences)], [0]
    dist = adjacent_distances(sent_emb, window)
    thr = float(np.percentile(dist, percentile))
    breaks = {i for i, d in enumerate(dist) if d >= thr}

    chunks, starts = [], []
    cur, cur_w, cur_start = [], 0, 0

    def flush():
        nonlocal cur, cur_w
        if cur:
            chunks.append(" ".join(cur))
            starts.append(cur_start)
        cur, cur_w = [], 0

    for i, s in enumerate(sentences):
        w = _wc(s)
        if cur and cur_w + w > max_words:
            flush()
        if not cur:
            cur_start = i
        cur.append(s)
        cur_w += w
        if i in breaks and cur_w >= min_words:
            flush()
    flush()
    # chunk terakhir yang terlalu pendek digabung ke sebelumnya
    if len(chunks) >= 2 and _wc(chunks[-1]) < min_words // 2:
        last = chunks.pop()
        chunks[-1] = chunks[-1] + " " + last
        starts.pop()
    return chunks, starts
