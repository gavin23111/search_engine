"""Ambil TEKS LENGKAP jurnal dari kolom FullTextURL (PDF) agar chunking punya bahan yang cukup.

Kenapa perlu: kolom Abstract di dataset.csv hanyalah cuplikan Google Scholar (~170 karakter),
terlalu pendek untuk dipotong. Dengan teks lengkap, perbedaan fixed vs semantic chunking baru
bermakna.

Pemakaian:
    python ingest_fulltext.py                 # semua dokumen yang punya FullTextURL
    python ingest_fulltext.py --limit 60      # coba 60 dokumen dulu
    python ingest_fulltext.py --delay 1.5     # jeda antar unduhan (detik), jaga sopan santun server

Hasil: fulltext/<idx>.txt (idx = nomor baris dokumen, mulai 0) + fulltext/_laporan.csv.
Dokumen yang gagal diunduh tetap dipakai dengan teks abstrak/snippet-nya.
Butuh internet dan paket pypdf. Hanya unduh jurnal yang memang terbuka (open access).
"""
import argparse
import csv
import io
import os
import re
import time
import urllib.request

from engine import read_csv

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "fulltext")
UA = "Mozilla/5.0 (tugas-kuliah STKI; contact: mahasiswa) PythonUrllib"


def clean_pdf_text(t):
    t = t.replace("\x00", " ")
    t = re.sub(r"-\n(?=[a-z])", "", t)            # sambung kata yang terpotong di akhir baris
    t = re.sub(r"\n{2,}", "\n\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    # gabungkan baris tunggal dalam paragraf menjadi satu kalimat berkesinambungan
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
    return t.strip()


def cut_references(t):
    """Buang daftar pustaka (menimbulkan chunk berisi sitasi saja)."""
    m = list(re.finditer(r"\n\s*(DAFTAR PUSTAKA|REFERENCES|REFERENSI|Daftar Pustaka|References)\s*\n", t))
    return t[:m[-1].start()] if m and m[-1].start() > len(t) * 0.4 else t


def fetch(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(BASE, "dataset.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--min-words", type=int, default=300, help="abaikan hasil yang lebih pendek")
    a = ap.parse_args()
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SystemExit("Pasang dulu: pip install pypdf")
    docs, _ = read_csv(a.csv)
    os.makedirs(OUT, exist_ok=True)
    report, done = [], 0
    for d in docs:
        url = d["extra"].get("FullTextURL", "")
        if not url.startswith("http"):
            continue
        dest = os.path.join(OUT, f"{d['idx']}.txt")
        if os.path.exists(dest):
            report.append((d["idx"], url, "sudah ada", 0))
            continue
        if a.limit and done >= a.limit:
            break
        done += 1
        status, words = "gagal", 0
        try:
            raw, ctype = fetch(url)
            if raw[:4] == b"%PDF":
                reader = PdfReader(io.BytesIO(raw))
                txt = "\n".join((p.extract_text() or "") for p in reader.pages)
                txt = cut_references(clean_pdf_text(txt))
                words = len(txt.split())
                if words >= a.min_words:
                    with open(dest, "w", encoding="utf-8") as f:
                        f.write(txt)
                    status = "ok"
                else:
                    status = f"teks terlalu pendek ({words} kata; mungkin PDF hasil scan)"
            else:
                status = f"bukan PDF ({ctype.split(';')[0]})"
        except Exception as e:
            status = f"error: {type(e).__name__}: {str(e)[:80]}"
        print(f"[{d['idx']:>4}] {status:<45} {d['title'][:50]}")
        report.append((d["idx"], url, status, words))
        time.sleep(a.delay)
    with open(os.path.join(OUT, "_laporan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "url", "status", "jumlah_kata"])
        w.writerows(report)
    ok = sum(1 for r in report if r[2] in ("ok", "sudah ada"))
    print(f"\nSelesai. {ok} dokumen punya teks lengkap di folder fulltext/. Laporan: fulltext/_laporan.csv")


if __name__ == "__main__":
    main()
