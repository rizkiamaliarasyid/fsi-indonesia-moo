"""Ekstraksi tabel IKP tingkat kabupaten dan kota dari PDF resmi Bapanas.

Level kabupaten/kota adalah level analisis utama penelitian ini (lihat README
§1). Tabelnya tersebar di beberapa dokumen dengan judul yang bervariasi:

| Dokumen | Kabupaten | Kota | Tahun |
|---|---|---|---|
| `ikp_2018.pdf` | Tabel 4 | Tabel 5 | 2018 |
| `ikp_2019.pdf` | Tabel 4 | Tabel 5 | 2019 |
| `ikp_2020.pdf` | Tabel 4 | Tabel 5 | 2020 |
| `ikp_2022.pdf` | Tabel 4 | Tabel 5 | 2022 |
| `fsva_2024_nasional.pdf` | Tabel 4.1 | Tabel 4.2 | 2024 |

Tahun 2021 dan 2023 tidak tersedia (lihat `docs/roadmap.md`).

Kunci pencocokan adalah **nama wilayah**, dan nama kabupaten kerap identik
dengan nama kota (Bogor, Malang, Bekasi, Solok, ...). Ambiguitas itu
diselesaikan dengan memakai jenis wilayah tabel asalnya: Tabel kabupaten
hanya dicocokkan ke kabupaten, tabel kota hanya ke kota.

Jalankan:  python -m src.data.extract_ikp_kabkota
Keluaran:  data/interim/ikp_kabkota_long.csv
"""

from __future__ import annotations

import difflib
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "fsva"
OUT_DIR = ROOT / "data" / "interim"
REF_PATH = ROOT / "data" / "external" / "ref_kabkota.csv"
OUT = OUT_DIR / "ikp_kabkota_long.csv"

PDFS: dict[str, int] = {
    "ikp_2018.pdf": 2018,
    "ikp_2019.pdf": 2019,
    "ikp_2020.pdf": 2020,
    "ikp_2022.pdf": 2022,
    "fsva_2024_nasional.pdf": 2024,
}

# Judul tabel. Spasi di dalam kata ("Ketaha nan") muncul akibat kerning PDF,
# karena itu setiap spasi opsional di antara huruf.
def _loose(word: str) -> str:
    return r"\s*".join(re.escape(c) for c in word)


TITLE = re.compile(
    rf"(?:tabel|lampiran)\s*[\d.]*\.?\s*"
    rf"{_loose('Peringkat')}\s+dan\s+"
    rf"(?:{_loose('Skor')}\s+)?(?:{_loose('Indeks')}\s+)?"
    rf"{_loose('Ketahanan')}\s*{_loose('Pangan')}\s*(?:\(\s*IKP\s*\))?\s*"
    rf"(Kabupaten|Kota|Provinsi)",
    re.IGNORECASE,
)

# "<peringkat> <Nama Wilayah> <skor>" — dua blok kolom per baris
ROW = re.compile(
    r"(?<![\d.,])(\d{1,3})\s+([A-Za-z][A-Za-z.\s'/()-]*?)\s+(\d{1,3}[.,]\d{1,2})(?![\d])"
)

# Baris tabel normal diawali angka peringkat; kalimat naratif tidak.
LEAD_RANK = re.compile(r"^\s*\d{1,3}\s+[A-Za-z]")

# Entri kolom kanan bisa muncul di baris yang diawali potongan nama kolom kiri,
# mis. "Bolaang Mongondow 331 Nias Barat 65,35".
EMBEDDED_RANK = re.compile(r"\s\d{1,3}\s+[A-Za-z]")

# Sel kolom kiri yang namanya terlipat ke baris tetangga hanya menyisakan
# "<peringkat> <skor>" pada barisnya sendiri.
WRAP_CELL = re.compile(r"^\s*(\d{1,3})\s+(\d{1,3}[.,]\d{1,2})\s*$")

# Ejaan menyimpang di dokumen resmi -> bentuk ternormalisasi pada referensi.
# Kunci dan nilai keduanya dalam bentuk hasil `normalize()` tanpa alias.
#
# Alias harus SADAR-JENIS: "Sawah Lunto" pada tabel kabupaten berarti Sijunjung
# (nama lama), sedangkan pada tabel kota berarti Kota Sawahlunto — dua wilayah
# berbeda dengan nama tercetak sama.
ALIASES_KAB: dict[str, str] = {
    "membramo raya": "mamberamo raya",
    "biak namfor": "biak numfor",
    "dharmas raya": "dharmasraya",
    "fakfak": "fak fak",
    "gunung kidul": "gunungkidul",
    "kota baru": "kotabaru",
    "kuantan sengingi": "kuantan singingi",
    "kutai": "kutai kartanegara",
    "kutai kertanegara": "kutai kartanegara",
    "labuhan batu": "labuhanbatu",
    "labuhan batu selatan": "labuhanbatu selatan",
    "labuhan batu utara": "labuhanbatu utara",
    "limapuluh koto": "lima puluh kota",
    "melawai": "melawi",
    "muara jambi": "muaro jambi",
    "mukomuko": "muko muko",
    "nageko": "nagekeo",
    "pakpak barat": "pakpak bharat",
    "piddie": "pidie",
    "rote nda": "rote ndao",
    "tolitoli": "toli toli",
    "pangkajene dan kepulauan": "pangkajene kepulauan",
    "bolmong": "bolaang mongondow",
    "bolmong selatan": "bolaang mongondow selatan",
    "bolmong timur": "bolaang mongondow timur",
    "bolmong utara": "bolaang mongondow utara",
    "bolmongondow utara": "bolaang mongondow utara",
    "kepulauan sangihe talaud": "kepulauan sangihe",
    "siau tagulandang biaro": "kepulauan siau tagulandang biaro",
    "batang hari": "batanghari",
    "serdang bedegai": "serdang bedagai",
    # Nama lama -> nama sekarang (perubahan nomenklatur resmi)
    "pontianak": "mempawah",
    "sawah lunto": "sijunjung",
    "yapen waropen": "kepulauan yapen",
    "pasir": "paser",
    "polewali mamasa": "polewali mandar",
    "mamuju utara": "pasangkayu",
    "maluku tenggara barat": "kepulauan tanimbar",
    "selayar": "kepulauan selayar",
    "toba samosir": "toba",
    # Singkatan yang dipakai dokumen
    "oku": "ogan komering ulu",
    "oku selatan": "ogan komering ulu selatan",
    "oku timur": "ogan komering ulu timur",
    "pali": "penukal abab lematang ilir",
    # Salah ketik pada master resmi, dipertahankan apa adanya sebagai target
    "penukal abab lematang": "penukal abab lematang ilir",
    "pohuwato": "pahuwato",
}

ALIASES_KOTA: dict[str, str] = {
    "mobago": "kotamobagu",
    "kotamobago": "kotamobagu",
    "gunung sitoli": "gunungsitoli",
    "padang sidimpuan": "padangsidimpuan",
    "padang sidempuan": "padangsidimpuan",
    "pematang siantar": "pematangsiantar",
    "bukit tinggi": "bukittinggi",
    "sawah lunto": "sawahlunto",
    "banjar baru": "banjarbaru",
    "pekan baru": "pekanbaru",
    "makasar": "makassar",
    "palangka raya": "palangkaraya",
    "parepare": "pare pare",
    "baubau": "bau bau",
    # Referensi resmi memakai bentuk terpisah untuk empat kota ini
    "lubuklinggau": "lubuk linggau",
    "pangkalpinang": "pangkal pinang",
    "tanjungpinang": "tanjung pinang",
    "tanjungbalai": "tanjung balai",
    "prabu mulih": "prabumulih",
}

PREFIX_KAB = re.compile(r"^(?:kabupaten|kabupaen|kab)\s+", re.IGNORECASE)
PREFIX_KOTA = re.compile(r"^(?:kota\s+administrasi|kota\s+adm|kota)\s+", re.IGNORECASE)


def normalize(raw: str, jenis: str | None = None, alias: bool = True) -> str:
    """Bentuk kunci pencocokan nama wilayah.

    Pengupasan awalan **wajib sadar-jenis**. Versi awal mengupas "Kota" dari
    nama apa pun, sehingga "Kota Baru" (Kabupaten Kotabaru, Kalimantan Selatan)
    menjadi "Baru" lalu tercocokkan secara mendekati ke "Barru" (Sulawesi
    Selatan) — dua wilayah di pulau berbeda. Di tabel kabupaten, awalan "Kota"
    karena itu tidak boleh dikupas.
    """
    s = unicodedata.normalize("NFKD", str(raw))
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = s.split("/")[0].strip()          # "Konawe/Kab Kendari" -> "Konawe"
    s = re.sub(r"\([^)]*\)", " ", s)     # "Muara Enim (Liot)" -> "Muara Enim"
    s = re.sub(r"\bkep\.\s*", "kepulauan ", s)   # "Kep.Sangihe" (tanpa spasi)
    s = re.sub(r"\bkep\s+", "kepulauan ", s)

    if jenis == "Kabupaten":
        s = PREFIX_KAB.sub("", s)
    elif jenis == "Kota":
        s = PREFIX_KOTA.sub("", s)
    else:
        s = PREFIX_KOTA.sub("", PREFIX_KAB.sub("", s))

    s = s.replace("’", "'")
    s = re.sub(r"[^a-z0-9' -]", " ", s)
    s = re.sub(r"[-\s]+", " ", s).strip()

    if not alias:
        return s
    tabel = ALIASES_KAB if jenis == "Kabupaten" else ALIASES_KOTA
    return tabel.get(s, s)


def load_reference() -> tuple[dict[tuple[str, str], dict], dict[str, list[str]]]:
    ref = pd.read_csv(REF_PATH)
    lookup: dict[tuple[str, str], dict] = {}
    by_jenis: dict[str, list[str]] = {"Kabupaten": [], "Kota": []}
    for _, r in ref.iterrows():
        jenis = str(r["jenis"])
        key = normalize(r["nama_kabkota"], jenis, alias=False)
        lookup[(jenis, key)] = {
            "kode_kabkota": int(r["kode_kabkota"]),
            "nama_kabkota": r["nama_kabkota"],
            "kode_prov": int(r["kode_prov"]),
            "kode_prov_induk": int(r["kode_prov_induk"]),
            "nama_prov_induk": r["nama_prov_induk"],
            "region": r["region"],
        }
        by_jenis[jenis].append(key)
    return lookup, by_jenis


def is_toc(text: str) -> bool:
    return text.count("....") >= 3


def _leading_text(line: str) -> str:
    """Bagian kiri baris sebelum entri kolom kanan dimulai."""
    m = EMBEDDED_RANK.search(line)
    return " ".join((line[: m.start()] if m else line).split())


def scan(path: Path, year: int) -> list[dict]:
    """Kumpulkan baris tabel kabupaten dan kota dari satu dokumen.

    Pemindaian dilakukan **per baris**, bukan per halaman. Pada `ikp_2019.pdf`
    dan `ikp_2020.pdf` tabel kota bersambung ke halaman yang juga memuat judul
    tabel provinsi; bila konteks ditentukan per halaman, judul terakhir
    ("Provinsi") mematikan seluruh halaman dan 28 kota terakhir hilang.

    `fsva_2024_nasional.pdf` menambah satu komplikasi: nama panjang pada kolom
    kiri terlipat menjadi tiga baris fisik, mis.

        Kep. Siau Tagulandang 405 Puncak 30,12
        372 53,11
        Biaro 406 Yahukimo 25,62

    Baris tengah memuat peringkat dan skor tanpa nama, sedangkan namanya
    terpotong di baris atas dan bawah. Enam wilayah hilang bila pola ini
    diabaikan.
    """
    rows: list[dict] = []
    mode: str | None = None

    def tambah(rank: int, nama: str, skor: str, page_no: int) -> None:
        rows.append(
            {
                "jenis": mode,
                "peringkat": rank,
                "nama_mentah": " ".join(nama.split()),
                "ikp": float(skor.replace(",", ".")),
                "tahun": year,
                "sumber_pdf": path.name,
                "halaman": page_no,
            }
        )

    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001
                continue
            if not text or is_toc(text):
                continue

            lines = text.splitlines()
            for idx, line in enumerate(lines):
                flat = " ".join(line.split())
                m = TITLE.search(flat)
                if m is None and idx + 1 < len(lines):
                    # `ikp_2022.pdf` memecah judul menjadi dua baris:
                    # "Tabel 4." lalu "Peringkat dan Indeks Ketahanan Pangan
                    # (IKP) Kabupaten 2022". Uji juga gabungan dua baris.
                    m = TITLE.search(" ".join((line + " " + lines[idx + 1]).split()))
                if m:
                    jenis = m.group(1).capitalize()
                    mode = jenis if jenis in {"Kabupaten", "Kota"} else None
                    continue

                if mode is None:
                    continue

                wrap = WRAP_CELL.match(line)
                if wrap and 0 < idx < len(lines) - 1:
                    nama = (_leading_text(lines[idx - 1]) + " "
                            + _leading_text(lines[idx + 1]))
                    if nama.strip():
                        tambah(int(wrap.group(1)), nama, wrap.group(2), i + 1)
                    continue

                if not (LEAD_RANK.match(line) or EMBEDDED_RANK.search(line)):
                    continue

                for rank, name, skor in ROW.findall(line):
                    tambah(int(rank), name, skor, i + 1)
    return rows


def resolve(rows: list[dict], lookup, by_jenis) -> tuple[pd.DataFrame, list[str]]:
    """Cocokkan nama mentah ke referensi; catat yang tidak terpetakan."""
    out: list[dict] = []
    unmatched: list[str] = []
    fuzzy: list[str] = []

    for r in rows:
        jenis = r["jenis"]
        key = normalize(r["nama_mentah"], jenis)
        hit = lookup.get((jenis, key))

        if hit is None:
            cand = difflib.get_close_matches(key, by_jenis[jenis], n=1, cutoff=0.88)
            # Pengaman: pencocokan mendekati hanya sah bila tiga huruf pertama
            # sama. Tanpa ini "baru" tercocokkan ke "barru", "kota" ke "kuta",
            # dan sejenisnya — wilayah berbeda pulau dengan skor berbeda jauh.
            if cand and cand[0][:3] == key[:3]:
                hit = lookup[(jenis, cand[0])]
                fuzzy.append(f"{jenis} '{r['nama_mentah']}' -> '{hit['nama_kabkota']}'")

        if hit is None:
            unmatched.append(f"{r['tahun']} {jenis} '{r['nama_mentah']}'")
            continue

        out.append({**r, **hit})

    if fuzzy:
        print(f"    pencocokan mendekati ({len(set(fuzzy))} unik):")
        for f in sorted(set(fuzzy))[:20]:
            print(f"      {f}")

    return pd.DataFrame(out), unmatched


def main() -> int:
    if not REF_PATH.exists():
        print(f"Referensi tidak ditemukan: {REF_PATH}. "
              "Jalankan src.data.fetch_ref_kabkota lebih dulu.")
        return 1

    lookup, by_jenis = load_reference()
    frames = []
    semua_unmatched: list[str] = []

    for name, year in PDFS.items():
        path = RAW_DIR / name
        if not path.exists():
            print(f"[ -- ] {name:38s} berkas tidak ada")
            continue

        rows = scan(path, year)
        if not rows:
            print(f"[ -- ] {name:38s} tidak ada tabel kab/kota")
            continue

        df, unmatched = resolve(rows, lookup, by_jenis)
        semua_unmatched += unmatched
        if df.empty:
            print(f"[FAIL] {name:38s} tidak ada baris yang terpetakan")
            continue

        df = df.drop_duplicates(subset=["tahun", "jenis", "kode_kabkota"], keep="first")
        n_kab = int((df["jenis"] == "Kabupaten").sum())
        n_kota = int((df["jenis"] == "Kota").sum())
        flag = "  OK " if unmatched == [] else "WARN "
        print(f"[{flag}] {name:38s} tahun={year}  {n_kab} kabupaten  {n_kota} kota"
              + (f"  ({len(unmatched)} tak terpetakan)" if unmatched else ""))
        frames.append(df)

    if not frames:
        print("Tidak ada data terkumpul.")
        return 1

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.drop_duplicates(subset=["tahun", "kode_kabkota"], keep="first")
    panel = panel.sort_values(["tahun", "kode_kabkota"]).reset_index(drop=True)

    cols = ["kode_kabkota", "nama_kabkota", "jenis", "kode_prov", "kode_prov_induk",
            "nama_prov_induk", "region", "tahun", "peringkat", "ikp",
            "sumber_pdf", "halaman"]
    panel = panel[cols]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT, index=False)

    print(f"\n{'=' * 70}\nTersimpan: {OUT}")
    print(f"{len(panel)} baris | {panel['tahun'].nunique()} tahun | "
          f"{panel['kode_kabkota'].nunique()} wilayah unik")
    print("\nCakupan per tahun:")
    for y, g in panel.groupby("tahun"):
        print(f"  {int(y)}: {len(g):>3} wilayah  "
              f"({int((g['jenis'] == 'Kabupaten').sum())} kab, "
              f"{int((g['jenis'] == 'Kota').sum())} kota)  "
              f"IKP {g['ikp'].min():.2f}-{g['ikp'].max():.2f}")

    ref = pd.read_csv(REF_PATH)
    lengkap = set(ref["kode_kabkota"])
    nama_ref = ref.set_index("kode_kabkota")["nama_kabkota"]
    print(f"\nWilayah yang belum terekam (dari {len(lengkap)} wilayah referensi):")
    ada_kurang = False
    for y, g in panel.groupby("tahun"):
        kurang = sorted(lengkap - set(g["kode_kabkota"]))
        if not kurang:
            print(f"  {int(y)}: lengkap")
            continue
        ada_kurang = True
        daftar = ", ".join(f"{nama_ref[k]} ({k})" for k in kurang[:10])
        print(f"  {int(y)}: {len(kurang)} kurang -> {daftar}")
    if not ada_kurang:
        print("  (tidak ada)")

    # Peringkat resmi selalu deret utuh 1..N. Lubang atau duplikat berarti ada
    # baris yang gagal terbaca atau terbaca ganda — keduanya harus terlihat,
    # bukan tersembunyi di balik jumlah baris yang kebetulan pas.
    print("\nKontinuitas peringkat (harus deret utuh 1..N):")
    for (y, jenis), g in panel.groupby(["tahun", "jenis"]):
        ranks = sorted(g["peringkat"].tolist())
        n = len(ranks)
        hilang = sorted(set(range(1, n + 1)) - set(ranks))
        ganda = sorted({r for r in ranks if ranks.count(r) > 1})
        if not hilang and not ganda:
            print(f"  {int(y)} {jenis:<10} 1..{n} utuh")
        else:
            print(f"  {int(y)} {jenis:<10} n={n} | hilang={hilang[:10]} | ganda={ganda[:10]}")

    if semua_unmatched:
        uniq = sorted(set(semua_unmatched))
        print(f"\n{len(uniq)} nama tidak terpetakan (perlu alias baru):")
        for u in uniq[:40]:
            print(f"  {u}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
