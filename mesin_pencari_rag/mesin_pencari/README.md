# Mesin Pencari Sederhana (VSM + TF-IDF)

Aplikasi web pencarian dokumen mandiri: pra-proses teks, indeksasi, pembobotan TF-IDF,
dan perangkingan cosine similarity. Semua perhitungan ditulis sendiri (tanpa scikit-learn).

## Menjalankan
```bash
pip install -r requirements.txt      # Flask + PySastrawi (stemmer Indonesia, opsional)
# Letakkan CSV dari asisten sebagai dataset.csv di folder ini
# (atau: python generate_sample_dataset.py  -> 1.000 dokumen contoh)
python app.py                        # buka http://localhost:5000
# dataset lain:  DATASET=/path/data.csv python app.py
```
Kolom CSV dikenali otomatis: id, judul/title, isi/konten/content/teks/abstrak
(jika tidak ada, kolom dengan teks terpanjang dipakai). Kolom lain tampil sebagai label.
Pemisah (`,` `;` tab) terdeteksi otomatis. Indeks di-cache di `.cache/` dan dibangun ulang
bila CSV berubah.

## Memakai CSV jurnal sendiri
1. Simpan CSV Anda sebagai `dataset.csv` di folder ini (atau `DATASET=/path/jurnal.csv python app.py`).
2. Kolom dikenali otomatis dari nama header (huruf besar/kecil dan spasi diabaikan):

| Peran | Nama header yang dikenali |
|---|---|
| Judul | Title, Article Title, Judul, Judul Artikel |
| Isi (abstrak) | Abstract, Abstrak, Isi, Konten, Content, Text |
| Kata kunci (ikut diindeks) | Keywords, Author Keywords, Kata Kunci |
| ID | ID, No, Nomor, EID |
| Tautan jurnal (klik judul membuka jurnal asli) | URL, Link, Tautan, atau DOI (DOI otomatis menjadi https://doi.org/...) |
| Label di hasil | Year/Tahun, Source title/Journal/Jurnal, Authors/Penulis |

   Kolom lain (DOI, afiliasi, dst.) tampil di halaman detail dokumen. Contoh format ada di folder `contoh_format/`
   (isinya data tiruan, hanya untuk melihat bentuk kolom).
3. Teks yang diindeks = judul + abstrak + kata kunci. Pemisah (`,` `;` tab) dan encoding (UTF-8 / Windows-1252) terdeteksi otomatis.
4. Bahasa (Indonesia atau Inggris) dideteksi dari isi koleksi: Inggris memakai stemmer Porter, Indonesia memakai
   Sastrawi (jika terpasang) atau stemmer bawaan. Paksa dengan `SEARCH_LANG=en` atau `SEARCH_LANG=id`.
   Koleksi campuran memakai bahasa yang dominan.
5. Jika memakai Excel, ekspor sebagai "CSV UTF-8". Dari Scopus/WoS/Google Scholar, ekspor CSV lalu simpan apa adanya.

Fitur tambahan: saran ejaan ("Mungkin maksud Anda") bila kata tidak ada di indeks, dan pesan bila kata terlalu umum (idf 0).

## Fitur
| Fitur | Lokasi |
|---|---|
| 1. Dashboard pencarian | `/` (kotak cari, statistik indeks, contoh kueri, term populer) |
| 2. Pra-proses teks | `engine.py` (`preprocess`), demo tiap tahap di `/preprocessing` |
| 3. Mesin VSM & ranking | `engine.py` (`SearchEngine`), API: `/api/search?q=...` |
| 4. Hasil pencarian | `/search?q=...` (ranking, skor, snippet + highlight, paginasi, detail bobot) |

## Rumus
- Pra-proses: case folding -> pembersihan -> tokenisasi -> stopword removal -> stemming
- `w(t,d) = (1 + log10 tf(t,d)) * idf(t)`, `idf(t) = log10(N / df(t))`
- Kueri diproses dengan pipeline dan pembobotan yang sama
- `skor(q,d) = (q . d) / (|q| * |d|)` (cosine similarity), diurutkan menurun

Catatan: term yang muncul di semua dokumen punya idf = 0 sehingga tidak berpengaruh.
Bila rumus praktikum Anda berbeda (mis. tf mentah, idf = log(N/df)+1), ubah di
`SearchEngine.build`, `search`, dan `explain` pada `engine.py`.

## Catatan
- Tanpa Sastrawi, aplikasi memakai stemmer bawaan yang konservatif (kurang akurat,
  tetapi konsisten untuk dokumen dan kueri). Pasang Sastrawi untuk hasil terbaik.
- `dataset.csv` di folder ini hanyalah DATA CONTOH buatan, bukan dataset praktikum.

## Tambahan: RAG (adaptive semantic chunking + Milvus)
Lihat `README_RAG.md`. Halaman baru: `/rag` ("Tanya Jurnal"). Mesin VSM di atas tetap menjadi baseline.
