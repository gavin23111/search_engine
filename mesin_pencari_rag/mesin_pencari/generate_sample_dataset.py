"""Membuat dataset.csv CONTOH berisi 1.000 dokumen berbahasa Indonesia.

Hanya untuk uji coba. Untuk tugas sebenarnya, ganti dengan file CSV dari asisten
praktikum (simpan sebagai dataset.csv). Kolom yang dikenali otomatis:
  id / judul (title) / isi (konten, content, teks, abstrak, ...) ; kolom lain jadi label.
"""
import csv
import random

random.seed(42)

TOPIK = {
    "Teknologi": {
        "subjek": ["Perusahaan rintisan", "Peneliti universitas", "Pemerintah", "Pengembang aplikasi", "Raksasa teknologi"],
        "aksi": ["meluncurkan", "mengembangkan", "menguji", "mengumumkan", "menyempurnakan"],
        "objek": ["sistem kecerdasan buatan", "aplikasi pembayaran digital", "jaringan internet 5G", "platform komputasi awan",
                  "teknologi keamanan siber", "robot pintar", "perangkat lunak pembelajaran mesin"],
        "ket": ["untuk meningkatkan layanan publik", "demi mempercepat transformasi digital", "guna melindungi data pengguna",
                "dengan dukungan investor", "bagi jutaan pengguna ponsel pintar"],
    },
    "Olahraga": {
        "subjek": ["Tim nasional", "Klub sepak bola", "Atlet bulu tangkis", "Pelatih", "Federasi olahraga"],
        "aksi": ["memenangkan", "mempersiapkan", "menjalani", "memperebutkan", "merayakan"],
        "objek": ["pertandingan sepak bola", "turnamen bulu tangkis", "kejuaraan dunia renang", "liga basket",
                  "babak final piala", "latihan intensif", "seleksi pemain muda"],
        "ket": ["di stadion utama", "dengan skor tipis", "di hadapan ribuan suporter", "setelah perpanjangan waktu",
                "untuk mengejar medali emas"],
    },
    "Ekonomi": {
        "subjek": ["Bank sentral", "Menteri keuangan", "Pelaku usaha kecil", "Pedagang pasar", "Para ekonom"],
        "aksi": ["menaikkan", "menurunkan", "memantau", "memprediksi", "mengendalikan"],
        "objek": ["suku bunga acuan", "harga pangan dan inflasi", "nilai tukar rupiah", "pertumbuhan ekonomi nasional",
                  "harga beras dan minyak goreng", "ekspor komoditas", "investasi asing"],
        "ket": ["pada kuartal ini", "menjelang akhir tahun", "di tengah ketidakpastian global",
                "untuk menjaga daya beli masyarakat", "agar stabilitas harga terjaga"],
    },
    "Kesehatan": {
        "subjek": ["Dokter spesialis", "Kementerian kesehatan", "Rumah sakit", "Peneliti medis", "Puskesmas"],
        "aksi": ["mengimbau", "menyediakan", "meneliti", "menangani", "mengampanyekan"],
        "objek": ["pencegahan penyakit jantung", "vaksinasi anak", "pola makan sehat", "layanan kesehatan mental",
                  "pengobatan diabetes", "olahraga rutin", "pemeriksaan kesehatan gratis"],
        "ket": ["bagi warga lanjut usia", "sepanjang tahun ini", "di daerah terpencil", "untuk menekan angka kematian",
                "dengan pendekatan baru"],
    },
    "Pendidikan": {
        "subjek": ["Kementerian pendidikan", "Guru sekolah dasar", "Mahasiswa", "Kepala sekolah", "Universitas negeri"],
        "aksi": ["memperkenalkan", "mengevaluasi", "melaksanakan", "membahas", "membuka"],
        "objek": ["kurikulum sekolah baru", "beasiswa penelitian", "pembelajaran daring", "ujian nasional",
                  "program magang industri", "pelatihan guru", "pendaftaran mahasiswa baru"],
        "ket": ["untuk meningkatkan mutu pendidikan", "mulai tahun ajaran depan", "di seluruh provinsi",
                "bagi siswa kurang mampu", "dengan melibatkan orang tua"],
    },
    "Wisata": {
        "subjek": ["Dinas pariwisata", "Wisatawan mancanegara", "Pengelola hotel", "Pemandu wisata", "Komunitas pecinta alam"],
        "aksi": ["mempromosikan", "mengunjungi", "menata", "menawarkan", "menjelajahi"],
        "objek": ["wisata pantai dan pulau", "pendakian gunung", "desa wisata budaya", "kuliner khas daerah",
                  "festival seni tahunan", "taman nasional", "paket liburan akhir pekan"],
        "ket": ["selama musim liburan", "dengan harga terjangkau", "yang kaya keindahan alam",
                "untuk menarik lebih banyak pengunjung", "di tengah kenaikan jumlah turis"],
    },
    "Politik": {
        "subjek": ["Dewan perwakilan rakyat", "Presiden", "Partai politik", "Komisi pemilihan umum", "Pemerintah daerah"],
        "aksi": ["mengesahkan", "membahas", "menetapkan", "menyampaikan", "meninjau"],
        "objek": ["rancangan undang-undang", "jadwal pemilihan umum", "anggaran belanja negara", "kebijakan otonomi daerah",
                  "reformasi birokrasi", "program bantuan sosial", "peraturan pemerintah"],
        "ket": ["dalam rapat paripurna", "setelah debat panjang", "demi kepentingan rakyat",
                "dengan persetujuan mayoritas", "menjelang masa sidang berikutnya"],
    },
    "Lingkungan": {
        "subjek": ["Aktivis lingkungan", "Badan meteorologi", "Pemerintah kota", "Petani", "Peneliti iklim"],
        "aksi": ["memperingatkan", "menanam", "mengurangi", "memantau", "menggagas"],
        "objek": ["banjir dan curah hujan tinggi", "sampah plastik", "hutan mangrove", "emisi karbon",
                  "energi surya dan angin", "polusi udara perkotaan", "musim kemarau panjang"],
        "ket": ["di wilayah pesisir", "dalam beberapa bulan terakhir", "untuk menjaga kelestarian alam",
                "bersama warga setempat", "akibat perubahan iklim"],
    },
}

PENUTUP = [
    "Menurut pengamat, langkah ini diharapkan membawa dampak positif dalam jangka panjang.",
    "Sejumlah pihak menyambut baik rencana tersebut, meski beberapa masih menunggu hasil nyata.",
    "Informasi lebih lanjut akan disampaikan melalui konferensi pers dalam waktu dekat.",
    "Warga berharap pelaksanaannya berjalan lancar dan merata di semua daerah.",
    "Hasil evaluasi akan dipublikasikan agar masyarakat dapat ikut mengawasi.",
]


def kalimat(t):
    return f"{random.choice(t['subjek'])} {random.choice(t['aksi'])} {random.choice(t['objek'])} {random.choice(t['ket'])}."


def main(n=1000, path="dataset.csv"):
    names = list(TOPIK)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "judul", "isi", "kategori"])
        for i in range(1, n + 1):
            # 80% dokumen satu topik, 20% campuran dua topik agar peringkat lebih bervariasi
            kat = random.choice(names)
            t = TOPIK[kat]
            judul = f"{random.choice(t['subjek'])} {random.choice(t['aksi'])} {random.choice(t['objek'])}"
            kal = [kalimat(t) for _ in range(random.randint(3, 6))]
            if random.random() < 0.2:
                kal.insert(random.randrange(len(kal)), kalimat(TOPIK[random.choice(names)]))
            kal.append(random.choice(PENUTUP))
            w.writerow([i, judul, " ".join(kal), kat])
    print(f"{n} dokumen contoh ditulis ke {path}")


if __name__ == "__main__":
    main()
