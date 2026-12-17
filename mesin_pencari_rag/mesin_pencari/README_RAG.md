# Tambahan RAG: Adaptive Semantic Chunking + Milvus

Judul: *Implementasi Retrieval-Augmented Generation (RAG) Berbasis Adaptive Semantic Chunking
dan Milvus DB untuk Temu Kembali Jurnal Ilmiah*.

Mesin pencari VSM + TF-IDF yang lama TIDAK diubah (`engine.py` utuh) dan dipakai sebagai
**baseline** pembanding. Semua tambahan ada di folder `rag/` dan beberapa file baru.

## Isi tambahan
| File | Fungsi |
|---|---|
| `rag/chunking.py` | `fixed_chunks` (baseline) dan `semantic_chunks` (adaptive semantic chunking) |
| `rag/embedder.py` | Embedding: sentence-transformers (neural) / LSA (cadangan) |
| `rag/store.py` | Penyimpanan vektor di Milvus (Lite / Server), cadangan numpy |
| `rag/pipeline.py` | Ingest -> chunking -> embedding -> Milvus -> retrieve -> jawaban (LLM) |
| `ingest_fulltext.py` | Unduh dan ekstrak teks lengkap PDF dari kolom `FullTextURL` |
| `build_rag_index.py` | Bangun indeks RAG |
| `evaluate.py` | Bandingkan VSM vs RAG-fixed vs RAG-semantic (P@k, R@k, nDCG, MRR, MAP, Context Hit@k) |
| `templates/rag.html`, rute `/rag`, `/api/rag` | Halaman web "Tanya Jurnal" (dua strategi berdampingan) |

## Cara kerja adaptive semantic chunking
1. Teks dipecah menjadi kalimat, tiap kalimat di-embed.
2. Embedding dihaluskan dengan jendela +-1 kalimat, lalu dihitung jarak kosinus antar kalimat berdekatan.
3. Ambang batas = persentil ke-P (default 75) dari jarak di **dokumen itu sendiri**, jadi ambang
   menyesuaikan tiap dokumen (adaptif), bukan konstanta global.
4. Batas chunk dipasang di titik jarak >= ambang, dengan batas panjang minimum 40 dan maksimum 220 kata.
Pembanding: fixed-size 120 kata, overlap 20 kata, tanpa memperhatikan batas kalimat.
Parameter diubah lewat environment variable: `FIXED_SIZE`, `FIXED_OVERLAP`, `SEM_PERCENTILE`,
`SEM_MIN_WORDS`, `SEM_MAX_WORDS`, `SEM_WINDOW`.

## Langkah menjalankan
```bash
pip install -r requirements.txt

# 1) (PENTING) ambil teks lengkap jurnal. Tanpa ini, fixed dan semantic hampir identik
python ingest_fulltext.py --limit 30      # coba dulu 30, lalu jalankan tanpa --limit
#    lihat fulltext/_laporan.csv untuk yang berhasil/gagal

# 2) bangun indeks RAG
python build_rag_index.py

# 3) jalankan web
python app.py                              # buka http://localhost:5000/rag
```
Pertama kali, sentence-transformers mengunduh model (butuh internet, sekitar ratusan MB).

### Milvus
* **Linux / macOS**: otomatis memakai Milvus Lite (file `.cache/milvus_rag.db`), tidak perlu apa-apa.
* **Windows**: Milvus Lite tidak tersedia. Pakai Milvus Standalone lewat Docker Desktop
  (PowerShell):
  ```powershell
  Invoke-WebRequest https://raw.githubusercontent.com/milvus-io/milvus/refs/heads/master/scripts/standalone_embed.bat -OutFile standalone.bat
  .\standalone.bat start
  $env:MILVUS_URI = "http://localhost:19530"
  python build_rag_index.py
  ```
  (alternatif: jalankan seluruh proyek di WSL 2 atau Google Colab)
* Jika Milvus tidak terjangkau, aplikasi memakai penyimpanan numpy dan MENAMPILKAN peringatan di
  halaman `/rag` dan di output skrip. Jangan menulis "Milvus" di laporan bila yang aktif numpy.

### Model embedding
Default `paraphrase-multilingual-MiniLM-L12-v2` (multibahasa, mendukung Indonesia).
Ganti dengan `EMBED_MODEL`, mis. `firqaaa/indo-sentence-bert-base`. Jika
sentence-transformers tidak terpasang, otomatis jatuh ke LSA (BUKAN neural) dan ada peringatan.

### Jawaban LLM (opsional)
Set salah satu: `ANTHROPIC_API_KEY` atau `GEMINI_API_KEY` (pilihan model: `RAG_LLM_MODEL`).
Tanpa kunci, halaman `/rag` memakai ringkasan ekstraktif (kalimat paling relevan dari chunk).
Pemanggilan LLM belum diuji dari sisi pengembang; bila gagal, otomatis kembali ke mode ekstraktif.

## Evaluasi (untuk bab Hasil dan Pembahasan jurnal)
1. Salin `eval/queries_template.csv` menjadi `eval/queries.csv`, isi 20-30 kueri nyata.
   * `relevan_id` = nomor **ID** yang tampil di web (nomor baris dataset, mulai 1), pisahkan dengan `;`.
   * `kunci_jawaban` (opsional) = frasa yang harus ada di konteks. Dipakai untuk **Context Hit@k**,
     metrik yang paling langsung menilai kualitas chunking.
   * Label sebaiknya dinilai oleh minimal 2 anggota kelompok, tulis kesepakatannya di metode.
2. `python evaluate.py` -> hasil di `eval/hasil_evaluasi.csv`, `hasil_per_kueri.csv`, `hasil_evaluasi.json`.
3. `python evaluate.py --auto 80` hanya membuat kueri tiruan dari judul (proxy). Jangan dipakai sebagai
   satu-satunya evaluasi.

## Catatan kejujuran data
* `dataset.csv` saat ini berisi cuplikan Google Scholar (~170 karakter), bukan abstrak penuh.
  Pada data seperti itu tiap dokumen hanya menjadi 1 chunk, sehingga fixed = semantic. Karena itu
  `ingest_fulltext.py` dibuat.
* Jangan menyalin angka dari uji coba dengan teks sintetis atau embedder LSA ke jurnal.
  Laporkan hanya angka dari run asli: teks lengkap + model neural + label manual.
* Halaman web tidak mengukur halusinasi. Bila ingin klaim "mengurangi halusinasi", tambahkan
  penilaian manual atas jawaban (faithfulness) pada sampel kueri, dan jelaskan caranya.
