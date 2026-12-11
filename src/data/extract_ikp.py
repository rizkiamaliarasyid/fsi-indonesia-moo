"""Ekstraksi tabel "Peringkat dan Indeks Ketahanan Pangan (IKP) Provinsi"
dari dokumen PDF resmi Bapanas.

`extract_tables()` pdfplumber menghasilkan struktur yang kacau pada dokumen ini
(kolom hantu, sel None berselang-seling). Ekstraksi berbasis teks jauh lebih
andal karena tata letaknya konsisten: dua blok kolom per baris, masing-masing
`Peringkat | Nama Provinsi | IKP`.

Jalankan:  python -m src.data.extract_ikp
Keluaran:  data/interim/ikp_provinsi_long.csv
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "fsva"
OUT_DIR = ROOT / "data" / "interim"
REF_PATH = ROOT / "data" / "external" / "ref_provinsi.csv"

# Berkas PDF -> tahun data yang dikandungnya.
# CATATAN: judul publikasi kadang berbeda satu tahun dari tahun data
# (mis. "FSVA 2023 (Data Indikator Tahun 2022)"). Tahun di bawah mengacu
# pada tahun yang tertulis pada judul tabel di dalam dokumen, yang
# diverifikasi ulang oleh fungsi `verify_year`.
PDF_YEARS: dict[str, int] = {
    "ikp_2018.pdf": 2018,
    "fsva_2018.pdf": 2018,
    "ikp_2019.pdf": 2019,
    "fsva_2019.pdf": 2019,
    "ikp_2020.pdf": 2020,
    "fsva_2020.pdf": 2020,
    "ikp_2022.pdf": 2022,
    "fsva_2024_nasional.pdf": 2024,
    "statistik_ketahanan_pangan_2021.pdf": 2021,
}

# Satu baris dapat memuat dua pasang (peringkat, provinsi, ikp)
ROW_PAIR = re.compile(
    r"(?<!\d)(\d{1,2})\s+([A-Za-z][A-Za-z.\s'()-]*?)\s+(\d{1,3},\d{1,2})"
)

TABLE_HINT = re.compile(
    r"peringkat\s+dan\s+(?:skor\s+)?(?:indeks\s+)?ketahanan\s+pangan.*?provinsi",
    re.IGNORECASE | re.DOTALL,
)
YEAR_IN_TITLE = re.compile(r"provinsi\s*(?:tahun\s*)?(20\d{2})", re.IGNORECASE)

# Normalisasi ejaan nama provinsi antar dokumen
ALIASES: dict[str, str] = {
    "di yogyakarta": "DI Yogyakarta",
    "d i yogyakarta": "DI Yogyakarta",
    "di. yogyakarta": "DI Yogyakarta",
    "daerah istimewa yogyakarta": "DI Yogyakarta",
    "dki jakarta": "DKI Jakarta",
    "d k i jakarta": "DKI Jakarta",
    "kep. bangka belitung": "Kepulauan Bangka Belitung",
    "kep bangka belitung": "Kepulauan Bangka Belitung",
    "kepulauan bangka belitung": "Kepulauan Bangka Belitung",
    "bangka belitung": "Kepulauan Bangka Belitung",
    "kep. riau": "Kepulauan Riau",
    "kep riau": "Kepulauan Riau",
    "kepulauan riau": "Kepulauan Riau",
    "nusa tenggara barat": "Nusa Tenggara Barat",
    "nusa tenggara timur": "Nusa Tenggara Timur",
    "ntb": "Nusa Tenggara Barat",
    "ntt": "Nusa Tenggara Timur",
    "papua barat daya": "Papua Barat Daya",
    "papua pegunungan": "Papua Pegunungan",
    "papua tengah": "Papua Tengah",
    "papua selatan": "Papua Selatan",
}


def normalize_name(raw: str) -> str:
    s = unicodedata.normalize("NFKD", raw).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,;:")
    key = s.lower()
    if key in ALIASES:
        return ALIASES[key]
    return s.title()


def load_reference() -> dict[str, int]:
    ref = pd.read_csv(REF_PATH)
    mapping = {}
    for _, r in ref.iterrows():
        mapping[normalize_name(r["nama_prov"]).lower()] = int(r["kode_prov"])
    # alias tambahan menunjuk ke kode yang sama
    for alias, canonical in ALIASES.items():
        code = mapping.get(canonical.lower())
        if code is not None:
            mapping[alias] = code
    return mapping


def find_table_pages(pdf: pdfplumber.PDF) -> list[tuple[int, str]]:
    """Halaman yang memuat judul tabel IKP provinsi."""
    pages = []
    for i, page in enumerate(pdf.pages):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            continue
        if TABLE_HINT.search(text.replace("\n", " ")):
            pages.append((i, text))
    return pages


def is_toc(text: str) -> bool:
    """Halaman daftar isi: banyak titik-titik penuntun."""
    return text.count("....") >= 3


def candidate_pages(pdf: pdfplumber.PDF, ref: dict[str, int]) -> list[tuple[int, str, int | None]]:
    """Halaman tabel IKP provinsi beserta halaman lanjutannya.

    Beberapa tabel indikator FSVA juga memiliki pola baris mirip tabel IKP.
    Karena itu pencarian harus dimulai dari judul tabel IKP provinsi, lalu
    hanya meneruskan ke halaman berikutnya selama masih ada baris provinsi.
    """
    out = []
    in_table = False
    for i, page in enumerate(pdf.pages):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            in_table = False
            continue
        if not text or is_toc(text):
            in_table = False
            continue

        flat = text.replace("\n", " ")
        has_title = bool(TABLE_HINT.search(flat))
        n_hits = 0
        for line in text.splitlines():
            for _, name, _ in ROW_PAIR.findall(line):
                if normalize_name(name).lower() in ref:
                    n_hits += 1

        if has_title:
            in_table = True
        if in_table and n_hits:
            out.append((i, text, verify_year(text)))
            continue
        if in_table and not has_title:
            in_table = False
    return out


def verify_year(text: str) -> int | None:
    flat = text.replace("\n", " ")
    m = TABLE_HINT.search(flat)
    if not m:
        return None
    tail = flat[m.end() : m.end() + 40]
    ym = re.search(r"(20\d{2})", tail)
    return int(ym.group(1)) if ym else None


def parse_page(text: str, ref: dict[str, int]) -> list[dict]:
    """Ambil seluruh pasangan (peringkat, provinsi, ikp) dari teks halaman."""
    records = []
    for line in text.splitlines():
        for rank, name, ikp in ROW_PAIR.findall(line):
            canon = normalize_name(name)
            code = ref.get(canon.lower())
            if code is None:
                continue  # bukan nama provinsi (kemungkinan kab/kota)
            r = int(rank)
            if not 1 <= r <= 38:
                continue
            records.append(
                {
                    "kode_prov": code,
                    "nama_prov": canon,
                    "peringkat": r,
                    "ikp": float(ikp.replace(",", ".")),
                }
            )
    return records


def extract_from_pdf(path: Path, ref: dict[str, int]) -> pd.DataFrame:
    """Ekstrak tabel IKP provinsi dan validasi kelengkapan peringkat 1..N."""
    declared = PDF_YEARS.get(path.name)
    rows: list[dict] = []

    with pdfplumber.open(path) as pdf:
        pages = candidate_pages(pdf, ref)
        current_year = None
        for page_no, text, page_year in pages:
            if page_year:
                current_year = page_year
            year = page_year or current_year or declared
            for r in parse_page(text, ref):
                r["tahun"] = year
                r["sumber_pdf"] = path.name
                r["halaman"] = page_no + 1
                rows.append(r)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Satu (tahun, peringkat) hanya boleh muncul sekali; ambil kemunculan pertama
    df = df.drop_duplicates(subset=["tahun", "peringkat"], keep="first")
    df = df.drop_duplicates(subset=["tahun", "kode_prov"], keep="first")

    # Validasi: peringkat harus membentuk deret utuh 1..n, dan nilai IKP
    # harus berada pada rentang yang masuk akal (cut-off resmi FSVA: 45,59-77,35;
    # nilai ekstrem historis berkisar 25-90).
    keep = []
    for year, g in df.groupby("tahun"):
        ranks = sorted(g["peringkat"].tolist())
        n = len(ranks)

        if n != 34 or ranks != list(range(1, 35)):
            expected = set(range(1, 35))
            missing = sorted(expected - set(ranks))
            print(f"       [tolak] {path.name} tahun={year}: {n} baris, "
                  f"peringkat bolong={missing[:12]}")
            continue

        lo, hi, med = g["ikp"].min(), g["ikp"].max(), g["ikp"].median()
        if not (15.0 <= lo and hi <= 100.0 and 40.0 <= med <= 95.0):
            print(f"       [tolak] {path.name} tahun={year}: nilai di luar rentang "
                  f"IKP wajar (min={lo:.2f} max={hi:.2f} median={med:.2f}) "
                  f"— kemungkinan tabel indikator, bukan IKP")
            continue

        # IKP harus menurun seiring peringkat membesar
        ordered = g.sort_values("peringkat")["ikp"].to_numpy()
        n_inversi = int((ordered[1:] > ordered[:-1] + 1e-9).sum())
        if n_inversi > 0:
            print(f"       [tolak] {path.name} tahun={year}: {n_inversi} inversi "
                  f"peringkat-vs-IKP — pasangan kolom kemungkinan salah")
            continue

        keep.append(g)

    if not keep:
        return pd.DataFrame()

    out = pd.concat(keep, ignore_index=True)
    return out.sort_values(["tahun", "peringkat"]).reset_index(drop=True)


def main() -> int:
    if not RAW_DIR.exists():
        print(f"Direktori tidak ada: {RAW_DIR}")
        return 1

    ref = load_reference()
    frames = []

    for path in sorted(RAW_DIR.glob("*.pdf")):
        try:
            df = extract_from_pdf(path, ref)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {path.name:42s} {type(exc).__name__}: {exc}")
            continue

        if df.empty:
            print(f"[ -- ] {path.name:42s} tidak ada tabel IKP provinsi")
            continue

        for year, g in df.groupby("tahun"):
            declared = PDF_YEARS.get(path.name)
            warn = "" if declared in (None, year) else f"  <-- judul menyebut {declared}!"
            print(f"[ OK ] {path.name:42s} tahun={year}  {len(g)} provinsi  "
                  f"IKP {g['ikp'].min():.2f}-{g['ikp'].max():.2f}{warn}")
        frames.append(df)

    if not frames:
        print("\nTidak ada data yang berhasil diekstrak.")
        return 1

    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["tahun", "kode_prov"], keep="first")
    out = out.sort_values(["tahun", "peringkat"]).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / "ikp_provinsi_long.csv"
    out.to_csv(dest, index=False)

    print(f"\n{'=' * 70}")
    print(f"Tersimpan: {dest}")
    print(f"Total {len(out)} baris, {out['tahun'].nunique()} tahun, "
          f"{out['kode_prov'].nunique()} provinsi unik")
    print("\nCakupan per tahun:")
    for year, g in out.groupby("tahun"):
        print(f"  {year}: {len(g):2d} provinsi   "
              f"IKP min={g['ikp'].min():5.2f} max={g['ikp'].max():5.2f} "
              f"mean={g['ikp'].mean():5.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
