"""Ekstraksi Tabel IV.7 "Indeks Ketahanan Pangan Per Provinsi" dari
Statistik Ketahanan Pangan 2021 (memuat kolom IKP 2020 dan IKP 2021).

Dokumen ini memakai font subset tanpa peta ToUnicode. Strategi:
  1. Ambil span teks beserta nama fontnya (PyMuPDF).
  2. Hanya span ber-font subset yang didekode; span ASCII dibiarkan.
  3. Angka didekode lewat peta digit yang sudah terverifikasi.
  4. Identitas provinsi ditentukan dari nomor urut baris (urutan baku BPS),
     bukan dari hasil dekode huruf, karena beberapa glyph huruf ambigu.
  5. Hasil kolom IKP 2020 divalidasi silang terhadap ekstraksi independen
     dari ikp_2020.pdf. Jika tidak cocok, proses dibatalkan.

Jalankan:  python -m src.data.extract_ikp_2021
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "data" / "raw" / "fsva" / "statistik_ketahanan_pangan_2021.pdf"
REF = ROOT / "data" / "external" / "ref_provinsi.csv"
INTERIM = ROOT / "data" / "interim"
PAGE_INDEX = 118  # 0-based; halaman 119

DIGITS = {1004 + i: str(i) for i in range(10)}
PUNCT = {853: ",", 3: " ", 882: "-", 481: "."}

# Urutan baris 34 provinsi pada tabel publikasi, dinyatakan sebagai NAMA.
#
# Versi awal menuliskannya sebagai kode mentah yang diakhiri `[91, 94]`. Itu
# menyandikan dua hal sekaligus — urutan baris dokumen DAN pemetaan kode — di
# satu tempat, sehingga koreksi kode provinsi Papua ke standar BPS langsung
# memecahkan validasi silang. Dengan memakai nama, urutan baris tetap eksplisit
# dan kodenya dicari dari `ref_provinsi.csv`.
#
# Catatan: dua baris terakhir dokumen adalah Papua Barat lalu Papua (bukan
# urutan kode BPS), terkonfirmasi lewat validasi silang terhadap ikp_2020.pdf.
PROV_ORDER_NAMA = [
    "Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Jambi",
    "Sumatera Selatan", "Bengkulu", "Lampung", "Kepulauan Bangka Belitung",
    "Kepulauan Riau",
    "DKI Jakarta", "Jawa Barat", "Jawa Tengah", "DI Yogyakarta", "Jawa Timur",
    "Banten", "Bali", "Nusa Tenggara Barat", "Nusa Tenggara Timur",
    "Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan",
    "Kalimantan Timur", "Kalimantan Utara",
    "Sulawesi Utara", "Sulawesi Tengah", "Sulawesi Selatan",
    "Sulawesi Tenggara", "Gorontalo", "Sulawesi Barat",
    "Maluku", "Maluku Utara", "Papua Barat", "Papua",
]

NUMBER = re.compile(r"^\d{1,3},\s?\d{1,2}$")


def decode_numeric(codes: list[int]) -> str | None:
    """Terjemahkan span yang seluruhnya berisi glyph angka/tanda baca."""
    out = []
    for c in codes:
        if c in DIGITS:
            out.append(DIGITS[c])
        elif c in PUNCT:
            out.append(PUNCT[c])
        elif 32 <= c < 127:
            out.append(chr(c))
        else:
            return None  # ada huruf -> bukan span angka
    return "".join(out).strip()


def read_tokens() -> list[str]:
    """Kumpulkan token angka berurutan dari halaman tabel."""
    tokens: list[str] = []
    with pymupdf.open(PDF) as doc:
        page = doc[PAGE_INDEX]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    codes = [ord(ch) for ch in span["text"]]
                    val = decode_numeric(codes)
                    if val:
                        tokens.append(val)
    return tokens


def parse(tokens: list[str]) -> pd.DataFrame:
    """Susun baris tabel: No, IKP2020, Peringkat2020, IKP2021, Peringkat2021."""
    # Buang token header ("2017", "2021", "2020", "91", dst) dengan mencari
    # pola berulang: <no int> <ikp desimal> <rank int> <ikp desimal> <rank int>
    rows = []
    i = 0
    expected_no = 1
    while i < len(tokens) and expected_no <= 34:
        if tokens[i].strip() != str(expected_no):
            i += 1
            continue
        window = tokens[i + 1 : i + 5]
        if len(window) < 4:
            break
        ikp20, rank20, ikp21, rank21 = window
        if not (NUMBER.match(ikp20) and NUMBER.match(ikp21)):
            i += 1
            continue
        try:
            rows.append(
                {
                    "no": expected_no,
                    "ikp_2020": float(ikp20.replace(" ", "").replace(",", ".")),
                    "peringkat_2020": int(rank20),
                    "ikp_2021": float(ikp21.replace(" ", "").replace(",", ".")),
                    "peringkat_2021": int(rank21),
                }
            )
        except ValueError:
            i += 1
            continue
        expected_no += 1
        i += 5

    return pd.DataFrame(rows)


def main() -> int:
    if not PDF.exists():
        print(f"PDF tidak ditemukan: {PDF}")
        return 1

    tokens = read_tokens()
    df = parse(tokens)

    if len(df) != 34:
        print(f"GAGAL: hanya {len(df)} baris terbaca (harus 34).")
        print(f"Token contoh: {tokens[:30]}")
        return 1

    ref_df = pd.read_csv(REF)
    nama_ke_kode = {str(n): int(k) for k, n in
                    zip(ref_df["kode_prov"], ref_df["nama_prov"])}
    hilang = [n for n in PROV_ORDER_NAMA if n not in nama_ke_kode]
    if hilang:
        print(f"GAGAL: nama provinsi tidak ada di referensi: {hilang}")
        return 1

    df["kode_prov"] = [nama_ke_kode[n] for n in PROV_ORDER_NAMA]
    df["nama_prov"] = PROV_ORDER_NAMA

    # --- Validasi silang terhadap sumber independen ikp_2020.pdf ---
    check_path = INTERIM / "ikp_provinsi_long.csv"
    if check_path.exists():
        prev = pd.read_csv(check_path)
        prev2020 = prev[prev["tahun"] == 2020][["kode_prov", "ikp"]]
        if not prev2020.empty:
            merged = df.merge(prev2020, on="kode_prov", how="inner")
            diff = (merged["ikp_2020"] - merged["ikp"]).abs()
            n_match = int((diff < 0.011).sum())
            print(f"[validasi silang] IKP 2020 vs ikp_2020.pdf: "
                  f"{n_match}/{len(merged)} cocok (toleransi 0,01), "
                  f"selisih maks {diff.max():.4f}")
            if n_match < len(merged):
                bad = merged[diff >= 0.011][["nama_prov", "ikp_2020", "ikp"]]
                print("  Baris tidak cocok:")
                print(bad.to_string(index=False))
                print("  DIBATALKAN — urutan provinsi tidak dapat dipastikan.")
                return 1
        else:
            print("[validasi silang] dilewati: tidak ada data 2020 pembanding")
    else:
        print("[validasi silang] dilewati: ikp_provinsi_long.csv belum ada")

    # Bentuk long format
    long = pd.concat(
        [
            df[["kode_prov", "nama_prov", "ikp_2020", "peringkat_2020"]]
            .rename(columns={"ikp_2020": "ikp", "peringkat_2020": "peringkat"})
            .assign(tahun=2020),
            df[["kode_prov", "nama_prov", "ikp_2021", "peringkat_2021"]]
            .rename(columns={"ikp_2021": "ikp", "peringkat_2021": "peringkat"})
            .assign(tahun=2021),
        ],
        ignore_index=True,
    )
    long["sumber_pdf"] = PDF.name
    long["halaman"] = PAGE_INDEX + 1
    long = long[["kode_prov", "nama_prov", "tahun", "peringkat", "ikp",
                 "sumber_pdf", "halaman"]]

    INTERIM.mkdir(parents=True, exist_ok=True)
    dest = INTERIM / "ikp_provinsi_2020_2021.csv"
    long.sort_values(["tahun", "peringkat"]).to_csv(dest, index=False)

    print(f"\nTersimpan: {dest}")
    for year, g in long.groupby("tahun"):
        print(f"  {year}: {len(g)} provinsi  IKP {g['ikp'].min():.2f}-{g['ikp'].max():.2f} "
              f"mean={g['ikp'].mean():.2f}")
    print("\n5 provinsi paling rawan (IKP terendah) 2021:")
    print(long[long["tahun"] == 2021].nsmallest(5, "ikp")[["nama_prov", "ikp", "peringkat"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
