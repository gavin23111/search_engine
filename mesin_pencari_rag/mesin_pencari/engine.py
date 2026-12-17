"""
Mesin pencari sederhana berbasis Vector Space Model (VSM) + TF-IDF.

Alur:
  1. Pra-proses teks  : case folding -> pembersihan -> tokenisasi -> stopword removal -> stemming
  2. Indeksasi        : inverted index (term -> daftar dokumen + bobot)
  3. Pembobotan       : w(t,d) = (1 + log10 tf) * idf ,  idf = log10(N / df)
  4. Perangkingan     : cosine similarity antara vektor kueri dan vektor dokumen
"""
import csv
import difflib
import io
import math
import os
import pickle
import re
import time
from urllib.parse import quote_plus
from collections import Counter, defaultdict

from markupsafe import Markup, escape

# --------------------------------------------------------------------------
# 1. PRA-PROSES TEKS
# --------------------------------------------------------------------------
_ID_STOP = set("""
yang di dan ini itu dengan untuk dari dalam akan pada juga saya ke karena
tersebut bisa ada mereka lebih sudah atau oleh sebagai kita adalah dia kami
anda tidak tak bukan belum telah sedang masih harus dapat para sebuah suatu
seorang antara sehingga namun tetapi tapi serta jika bila apabila agar supaya
hingga sampai setelah sebelum ketika saat selama sambil seperti bagi terhadap
tentang atas bawah luar kepada pun lah kah nya ku mu hanya sangat amat sekali
lagi pula saja bahkan malah justru yaitu yakni ialah merupakan menjadi
menjadikan adanya ada-ada apa siapa mana kapan bagaimana mengapa kenapa
berapa dimana kemana darimana si sang sebab olehnya itulah inilah begitu
begini demikian sini situ sana semua setiap tiap beberapa banyak sedikit
lain lainnya masing-masing sendiri sama dll dsb dst yg dgn utk dr dlm pd
tsb krn jg sdh blm tdk
""".split())

_EN_STOP = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers him his how i if
in into is it its itself just me more most my no nor not of off on once only or
other our out over own same she should so some such than that the their theirs
them then there these they this those through to too under until up very was we
were what when where which while who whom why will with would you your et al
""".split())

# Dokumen bisa berbahasa Indonesia atau Inggris (jurnal), jadi keduanya dibuang.
STOPWORDS = _ID_STOP | _EN_STOP
_ID_ONLY = _ID_STOP - _EN_STOP
_EN_ONLY = _EN_STOP - _ID_STOP

_SPLIT_RE = re.compile(r"[a-z]+")


def case_folding(text):
    return text.lower()


def cleaning(text):
    """Hapus URL, angka, tanda baca; sisakan huruf dan spasi."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenizing(text):
    return text.split()


def stopword_removal(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


# --- Stemmer ----------------------------------------------------------------
try:  # Sastrawi dipakai bila terpasang (lebih akurat)
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    _sastrawi = StemmerFactory().create_stemmer()
except Exception:  # pragma: no cover
    _sastrawi = None

_stem_cache = {}
_VOWELS = "aiueo"


def _strip_prefix(w):
    """Hapus satu awalan dengan aturan peluluhan sederhana; kembalikan w bila tidak cocok."""
    for p in ("meng", "peng"):
        if w.startswith(p) and len(w) - len(p) >= 4 and w[len(p)] in _VOWELS + "ghkq":
            return w[len(p):]
    for p in ("meny", "peny"):
        if w.startswith(p) and len(w) - len(p) >= 3 and w[len(p)] in _VOWELS:
            return "s" + w[len(p):]
    for p in ("mem", "pem"):
        if w.startswith(p) and len(w) - len(p) >= 4 and w[len(p)] in "bpfv":
            return w[len(p):]
    for p in ("men", "pen"):
        if w.startswith(p) and len(w) - len(p) >= 4 and w[len(p)] in "cdjtz":
            return w[len(p):]
    for p in ("ber", "per", "ter"):
        if w.startswith(p) and len(w) - len(p) >= 4:
            return w[len(p):]
    return w


def _fallback_stem(word):
    """Stemmer Indonesia konservatif (cadangan jika Sastrawi tidak terpasang).

    Sengaja hanya memotong imbuhan yang aman agar kata seperti 'digital',
    'pemerintah' atau 'teknologi' tidak rusak. Pasang Sastrawi untuk hasil terbaik.
    """
    w = word
    for s in ("lah", "kah"):
        if w.endswith(s) and len(w) - len(s) >= 4:
            w = w[: -len(s)]
            break
    if w.endswith("nya") and len(w) - 3 >= 4:
        w = w[:-3]
    for s in ("kan", "an"):
        if w.endswith(s) and len(w) - len(s) >= 4:
            w = w[: -len(s)]
            break
    for _ in range(2):
        n = _strip_prefix(w)
        if n == w:
            break
        w = n
    return w


# --- Stemmer Inggris: algoritma Porter (1980), tanpa dependensi ------------------
def _cons(w, i):
    c = w[i]
    if c in "aeiou":
        return False
    if c == "y":
        return i == 0 or not _cons(w, i - 1)
    return True


def _measure(stem):
    n, i, L = 0, 0, len(stem)
    while i < L and _cons(stem, i):
        i += 1
    while i < L:
        while i < L and not _cons(stem, i):
            i += 1
        if i >= L:
            break
        n += 1
        while i < L and _cons(stem, i):
            i += 1
    return n


def _has_vowel(stem):
    return any(not _cons(stem, i) for i in range(len(stem)))


def _double_cons(w):
    return len(w) >= 2 and w[-1] == w[-2] and _cons(w, len(w) - 1)


def _cvc(w):
    if len(w) < 3:
        return False
    i = len(w) - 1
    return _cons(w, i) and not _cons(w, i - 1) and _cons(w, i - 2) and w[i] not in "wxy"


_P2 = [("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"),
       ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"),
       ("ization", "ize"), ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
       ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble")]
_P3 = [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")]
_P4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou",
       "ism", "ate", "iti", "ous", "ive", "ize"]


def _porter(word):
    w = word
    if len(w) <= 2:
        return w
    # 1a
    if w.endswith("sses") or w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # 1b
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    else:
        hit = False
        for suf in ("ed", "ing"):
            if w.endswith(suf) and _has_vowel(w[: -len(suf)]):
                w = w[: -len(suf)]
                hit = True
                break
        if hit:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif _double_cons(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif _measure(w) == 1 and _cvc(w):
                w += "e"
    # 1c
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"
    # 2 dan 3
    for table in (_P2, _P3):
        for suf, rep in sorted(table, key=lambda x: -len(x[0])):
            if w.endswith(suf):
                if _measure(w[: -len(suf)]) > 0:
                    w = w[: -len(suf)] + rep
                break
    # 4
    for suf in sorted(_P4, key=len, reverse=True):
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _measure(stem) > 1 and (suf != "ion" or stem.endswith(("s", "t"))):
                w = stem
            break
    # 5
    if w.endswith("e"):
        stem = w[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _cvc(stem)):
            w = stem
    if _measure(w) > 1 and _double_cons(w) and w.endswith("l"):
        w = w[:-1]
    return w


# --- Pemilihan bahasa -------------------------------------------------------
_LANG = "id"


def set_language(lang):
    global _LANG
    if lang != _LANG:
        _stem_cache.clear()
    _LANG = lang


def get_language():
    return _LANG


def detect_language(texts, sample=300):
    """Tebak bahasa dominan koleksi dari frekuensi stopword khas tiap bahasa."""
    idn = eng = 0
    for t in texts[:sample]:
        for w in cleaning(case_folding(t)).split()[:200]:
            if w in _ID_ONLY:
                idn += 1
            elif w in _EN_ONLY:
                eng += 1
    return "en" if eng > idn else "id"


def stem_word(word):
    if word in _stem_cache:
        return _stem_cache[word]
    if _LANG == "en":
        s = _porter(word)
    else:
        s = _sastrawi.stem(word) if _sastrawi else _fallback_stem(word)
    _stem_cache[word] = s
    return s


def stemming(tokens):
    return [stem_word(t) for t in tokens]


def stemmer_name():
    if _LANG == "en":
        return "Porter (Inggris)"
    return "Sastrawi" if _sastrawi else "Stemmer sederhana (bawaan)"


def language_name():
    return "Inggris" if _LANG == "en" else "Indonesia"


def preprocess(text):
    """Pipeline lengkap -> daftar term siap indeks."""
    return stemming(stopword_removal(tokenizing(cleaning(case_folding(text)))))


def preprocess_steps(text):
    """Pipeline yang mengembalikan hasil tiap tahap (untuk ditampilkan di UI)."""
    s1 = case_folding(text)
    s2 = cleaning(s1)
    s3 = tokenizing(s2)
    s4 = stopword_removal(s3)
    s5 = stemming(s4)
    removed = [t for t in s3 if t not in s4]
    return {
        "asli": text,
        "case_folding": s1,
        "cleaning": s2,
        "tokenizing": s3,
        "stopword": s4,
        "stopword_dibuang": removed,
        "stemming": s5,
        "stemmer": stemmer_name(),
        "bahasa": language_name(),
    }


# --------------------------------------------------------------------------
# 2-4. INDEKS, PEMBOBOTAN, PERANGKINGAN
# --------------------------------------------------------------------------
TITLE_KEYS = ("judul", "title", "articletitle", "documenttitle", "judulartikel", "headline", "nama")
TEXT_KEYS = ("abstrak", "abstract", "isi", "konten", "content", "teks", "text", "deskripsi",
             "description", "berita", "artikel", "body")
KEYWORD_KEYS = ("katakunci", "keywords", "keyword", "authorkeywords", "indexkeywords", "kunci", "tags")
ID_KEYS = ("id", "no", "nomor", "docid", "eid")
AUTHOR_KEYS = ("authors", "author", "penulis", "pengarang")
YEAR_KEYS = ("year", "tahun", "publicationyear", "pubyear")
URL_KEYS = ("articleurl", "url", "link", "tautan", "linkurl", "sourceurl", "linkjurnal", "urljurnal")
FULL_KEYS = ("fulltexturl", "pdf", "pdflink", "fulltext")
DOI_KEYS = ("doi",)
JOURNAL_KEYS = ("sourcetitle", "journaltitle", "journal", "jurnal", "publication", "sumber", "source")


def _norm(h):
    return re.sub(r"[^a-z]", "", (h or "").lower())


def _find_col(headers, keys, contains=()):
    by = {_norm(h): h for h in headers}
    for k in keys:
        if _norm(k) in by:
            return by[_norm(k)]
    for h in headers:
        n = _norm(h)
        if any(c in n for c in contains):
            return h
    return None


def make_url(*values):
    """Ambil alamat jurnal dari kolom URL atau DOI. Hanya http(s); DOI diubah ke https://doi.org/..."""
    for v in values:
        v = re.split(r"[;\s]+", (v or "").strip())[0] if (v or "").strip() else ""
        if not v:
            continue
        if re.match(r"^https?://", v, re.I):
            return v
        d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", v, flags=re.I)
        if re.match(r"^10\.\d{4,9}/\S+", d):
            return "https://doi.org/" + d
        if re.match(r"^www\.", v, re.I):
            return "https://" + v
    return ""


def _cell(row, col):
    if not col:
        return ""
    v = row.get(col)
    if isinstance(v, list):
        v = " ".join(v)
    return (v or "").strip()


def _detect_delimiter(first_line):
    best, n = ",", -1
    for d in (",", ";", "\t", "|"):
        quoted, count = False, 0
        for ch in first_line:
            if ch == '"':
                quoted = not quoted
            elif ch == d and not quoted:
                count += 1
        if count > n:
            best, n = d, count
    return best


def read_csv(path):
    """Baca CSV (utf-8 atau cp1252, pemisah otomatis) menjadi daftar dokumen."""
    csv.field_size_limit(10 ** 8)
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    first_line = text.split("\n", 1)[0]
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=_detect_delimiter(first_line)))
    if not rows:
        raise ValueError("File CSV kosong.")
    headers = [h for h in rows[0].keys() if h is not None]
    title_col = _find_col(headers, TITLE_KEYS, ("title", "judul"))
    text_col = _find_col(headers, TEXT_KEYS, ("abstra", "konten", "content"))
    kw_col = _find_col(headers, KEYWORD_KEYS, ("keyword", "katakunci"))
    id_col = _find_col(headers, ID_KEYS)
    author_col = _find_col(headers, AUTHOR_KEYS)
    year_col = _find_col(headers, YEAR_KEYS)
    journal_col = _find_col(headers, JOURNAL_KEYS)
    url_col = _find_col(headers, URL_KEYS)
    doi_col = _find_col(headers, DOI_KEYS)
    full_col = _find_col(headers, FULL_KEYS)
    if text_col is None:  # fallback: kolom (selain judul) dengan teks terpanjang
        cands = [h for h in headers if h != title_col] or headers
        text_col = max(cands, key=lambda h: sum(len(_cell(r, h)) for r in rows))
    used = {title_col, text_col, kw_col, id_col}
    docs = []
    for i, r in enumerate(rows):
        content = _cell(r, text_col)
        title = _cell(r, title_col)
        keywords = _cell(r, kw_col)
        if not title:
            title = (content[:70] + "...") if len(content) > 70 else content
        extra = {k: _cell(r, k) for k in headers if k not in used and _cell(r, k)}
        if keywords:
            extra = {kw_col: keywords, **extra}
        direct_url = make_url(_cell(r, url_col), _cell(r, doi_col), _cell(r, full_col))
        tags = []
        for col in (year_col, journal_col, author_col):
            if col and extra.get(col):
                v = extra[col]
                tags.append(v if len(v) <= 50 else v[:47] + "...")
        if not tags:
            tags = [v for k, v in extra.items() if k != kw_col and len(v) <= 40][:2]
        docs.append({
            "idx": i,
            "id": _cell(r, id_col) or str(i + 1),
            "title": title,
            "content": content,
            "keywords": keywords,
            "url": direct_url or ("https://scholar.google.com/scholar?q=" + quote_plus(title) if title else ""),
            "url_kind": "langsung" if direct_url else "scholar",
            "index_text": " ".join(x for x in (title, content, keywords) if x),
            "extra": extra,
            "tags": tags,
        })
    return docs, {"id": id_col, "title": title_col, "content": text_col, "keywords": kw_col,
                  "url": " > ".join(c for c in (url_col, doi_col, full_col) if c)}


class SearchEngine:
    def __init__(self):
        self.docs = []
        self.columns = {}
        self.index = {}        # term -> list[(doc_idx, bobot)]
        self.df = {}           # term -> document frequency
        self.idf = {}          # term -> idf
        self.doc_norm = []     # panjang vektor dokumen
        self.doc_tf = []       # Counter term-frequency per dokumen
        self.N = 0
        self.stats = {}
        self.lang = "id"

    # ---- indeksasi ----------------------------------------------------
    def build(self, csv_path, cache_dir=None):
        cache = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache = os.path.join(cache_dir, "index.pkl")
            mtime = os.path.getmtime(csv_path)
            forced = os.environ.get("SEARCH_LANG", "auto").lower()
            if os.path.exists(cache):
                try:
                    with open(cache, "rb") as f:
                        data = pickle.load(f)
                    if data.get("mtime") == mtime and data.get("src") == os.path.abspath(csv_path) and data.get("forced") == forced and data.get("version") == 6:
                        self.__dict__.update(data["state"])
                        set_language(self.lang)
                        self.stats["dari_cache"] = True
                        return self
                except Exception:
                    pass

        t0 = time.perf_counter()
        self.docs, self.columns = read_csv(csv_path)
        self.N = len(self.docs)
        forced = os.environ.get("SEARCH_LANG", "auto").lower()
        self.lang = forced if forced in ("id", "en") else detect_language([d["index_text"] for d in self.docs])
        set_language(self.lang)

        self.doc_tf = []
        df = Counter()
        for d in self.docs:
            terms = preprocess(d["index_text"])
            tf = Counter(terms)
            self.doc_tf.append(tf)
            df.update(tf.keys())
        self.df = dict(df)
        self.idf = {t: math.log10(self.N / n) for t, n in self.df.items()}

        postings = defaultdict(list)
        sq = [0.0] * self.N
        for i, tf in enumerate(self.doc_tf):
            for t, f in tf.items():
                w = (1 + math.log10(f)) * self.idf[t]
                postings[t].append((i, w))
                sq[i] += w * w
        self.index = dict(postings)
        self.doc_norm = [math.sqrt(s) for s in sq]
        self.stats = {
            "jumlah_dokumen": self.N,
            "jumlah_term": len(self.index),
            "total_token": sum(sum(tf.values()) for tf in self.doc_tf),
            "waktu_indeks": round(time.perf_counter() - t0, 2),
            "stemmer": stemmer_name(),
            "bahasa": language_name(),
            "jumlah_url": sum(1 for d in self.docs if d["url_kind"] == "langsung"),
            "dari_cache": False,
        }
        if cache:
            with open(cache, "wb") as f:
                pickle.dump({"mtime": os.path.getmtime(csv_path),
                             "src": os.path.abspath(csv_path), "forced": forced, "version": 6,
                             "state": {k: v for k, v in self.__dict__.items()}}, f)
        return self

    # ---- pencarian ----------------------------------------------------
    def search(self, query):
        """Kembalikan (hasil terurut, info kueri)."""
        t0 = time.perf_counter()
        q_terms = preprocess(query)
        q_tf = Counter(q_terms)
        q_w = {}
        unknown = []
        for t, f in q_tf.items():
            if t in self.idf:
                q_w[t] = (1 + math.log10(f)) * self.idf[t]
            else:
                unknown.append(t)
        q_norm = math.sqrt(sum(w * w for w in q_w.values()))

        scores = defaultdict(float)
        if q_norm > 0:
            for t, wq in q_w.items():
                for i, wd in self.index[t]:
                    scores[i] += wq * wd
        ranked = []
        for i, dot in scores.items():
            if self.doc_norm[i] > 0:
                ranked.append((dot / (q_norm * self.doc_norm[i]), i))
        ranked.sort(key=lambda x: (-x[0], x[1]))

        zero_idf = [t for t in q_w if self.idf[t] == 0]
        info = {
            "terms": q_terms,
            "unknown": unknown,
            "zero_idf": zero_idf,
            "saran": self._suggest(q_terms, unknown),
            "bobot": [{"term": t, "tf": q_tf[t], "df": self.df[t], "idf": self.idf[t], "w": w}
                      for t, w in q_w.items()],
            "waktu_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        return ranked, info

    def _suggest(self, q_terms, unknown):
        """Saran koreksi ejaan: ganti term yang tidak ada di indeks dengan term terdekat."""
        if not unknown:
            return None
        fixed, changed = list(q_terms), False
        for u in unknown:
            cands = [t for t in self.df if t[:1] == u[:1] and abs(len(t) - len(u)) <= 2]
            best = difflib.get_close_matches(u, cands, n=1, cutoff=0.78)
            if best:
                fixed = [best[0] if t == u else t for t in fixed]
                changed = True
        return " ".join(fixed) if changed else None

    def explain(self, doc_idx, terms):
        """Rincian bobot TF-IDF tiap term kueri pada satu dokumen."""
        rows = []
        for t in dict.fromkeys(terms):
            f = self.doc_tf[doc_idx].get(t, 0)
            if f and t in self.idf:
                rows.append({"term": t, "tf": f, "idf": self.idf[t],
                             "w": (1 + math.log10(f)) * self.idf[t]})
        return rows

    # ---- tampilan snippet --------------------------------------------
    def snippet(self, doc_idx, terms, size=240):
        text = re.sub(r"\s+", " ", self.docs[doc_idx]["content"])
        termset = set(terms)
        words = list(re.finditer(r"[A-Za-z]+", text))
        first = None
        for m in words:
            if stem_word(m.group().lower()) in termset:
                first = m.start()
                break
        start = 0 if first is None else max(0, first - size // 3)
        if start > 0:
            sp = text.find(" ", start)
            start = sp + 1 if sp != -1 else start
        end = min(len(text), start + size)
        if end < len(text):
            sp = text.rfind(" ", start, end)
            end = sp if sp > start else end
        return self._highlight(text[start:end], termset,
                               prefix=start > 0, suffix=end < len(text))

    @staticmethod
    def _highlight(chunk, termset, prefix=False, suffix=False):
        out, last = [], 0
        for m in re.finditer(r"[A-Za-z]+", chunk):
            if stem_word(m.group().lower()) in termset:
                out.append(escape(chunk[last:m.start()]))
                out.append(Markup("<mark>") + escape(m.group()) + Markup("</mark>"))
                last = m.end()
        out.append(escape(chunk[last:]))
        html = Markup("").join(out)
        return Markup("&hellip; ") + html if prefix and suffix is False else (
            (Markup("&hellip; ") if prefix else Markup("")) + html +
            (Markup(" &hellip;") if suffix else Markup("")))

    def highlight_full(self, doc_idx, terms):
        return self._highlight(self.docs[doc_idx]["content"], set(terms))

    def top_terms(self, n=15):
        """Term dengan df tertinggi (untuk dashboard)."""
        return sorted(self.df.items(), key=lambda x: -x[1])[:n]
