"""Ekstraksi tabel indikator provinsi multi-tahun dari FSVA Nasional 2024.

Tabel target berisi deret 2019-2023 per provinsi. Keluaran disimpan dalam
format long: `kode_prov,nama_prov,tahun,nilai`.

Jalankan:  python -m src.data.extract_fsva2024_indicators
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pdfplumber

from src.data.extract_ikp import load_reference, normalize_name

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "fsva" / "fsva_2024_nasional.pdf"
OUT_DIR = ROOT / "data" / "interim"
YEARS = [2019, 2020, 2021, 2022, 2023]

NUM = r"-|\d{1,3}(?:\.\d{3})*,\d{1,2}|\d{1,3},\d{1,2}|\d+"
ROW = re.compile(rf"^\s*(?:\d+\s+)?(.+?)\s+((?:{NUM})(?:\s+(?:{NUM}))+)\s*$")


@dataclass(frozen=True)
class TableSpec:
    """Spesifikasi tabel yang dapat diparsing dari teks PDF."""

    name: str
    pages: range
    value_count: int = 5
    split_names: tuple[str, str] | None = None


TABLES = [
    TableSpec("rt_tanpa_akses_listrik", range(88, 89)),
    TableSpec("penduduk_miskin", range(92, 94)),
    TableSpec("pangsa_pengeluaran_pangan_tinggi", range(97, 98)),
    TableSpec("rasio_tenaga_kesehatan_kepadatan", range(107, 109)),
    TableSpec("rt_tanpa_akses_air_bersih", range(112, 113)),
    TableSpec("rls_perempuan_15plus", range(116, 117)),
    TableSpec("stunting_balita", range(120, 122)),
    TableSpec("angka_harapan_hidup", range(124, 126)),
    TableSpec(
        "puso_padi_jagung",
        range(148, 150),
        value_count=10,
        split_names=("puso_padi", "puso_jagung"),
    ),
]

STUNTING_2023_PAPUA = {
    "Papua Barat": 24.8,
    "Papua Barat Daya": 31.0,
    "Papua Selatan": 25.0,
    "Papua": 28.6,
    "Papua Tengah": 39.4,
    "Papua Pegunungan": 37.3,
}


def clean_name(raw: str) -> str:
    """Bersihkan nama provinsi dari nomor, catatan kaki, dan tanda baca."""
    s = unicodedata.normalize("NFKD", raw)
    s = re.sub(r"[*]+", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:")
    return normalize_name(s)


def parse_number(raw: str) -> float:
    """Ubah angka Indonesia menjadi float."""
    if raw == "-":
        return float("nan")
    return float(raw.replace(".", "").replace(",", "."))


def page_texts(path: Path, pages: range) -> list[str]:
    """Ambil teks dari halaman PDF 1-based."""
    with pdfplumber.open(path) as pdf:
        return [pdf.pages[p - 1].extract_text() or "" for p in pages]


def parse_rows(
    texts: list[str],
    ref: dict[str, int],
    value_count: int,
    fill_last: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Parse baris provinsi dengan sejumlah kolom nilai."""
    rows = []
    for text in texts:
        for line in text.splitlines():
            m = ROW.match(line)
            if not m:
                continue
            name = clean_name(m.group(1))
            code = ref.get(name.lower())
            if code is None:
                continue
            values = re.findall(NUM, m.group(2))
            if fill_last and len(values) == value_count - 1 and name in fill_last:
                values.append(f"{fill_last[name]:.1f}".replace(".", ","))
            if len(values) != value_count:
                continue
            rows.append(
                {
                    "kode_prov": code,
                    "nama_prov": name,
                    "values": [parse_number(v) for v in values],
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates("kode_prov", keep="first").sort_values("kode_prov").reset_index(drop=True)


def to_long(df: pd.DataFrame, offset: int = 0) -> pd.DataFrame:
    """Ubah kolom list nilai menjadi panel long 2019-2023."""
    rows = []
    for _, row in df.iterrows():
        values = row["values"][offset : offset + 5]
        for year, value in zip(YEARS, values, strict=True):
            rows.append(
                {
                    "kode_prov": int(row["kode_prov"]),
                    "nama_prov": row["nama_prov"],
                    "tahun": year,
                    "nilai": value,
                }
            )
    return pd.DataFrame(rows).sort_values(["tahun", "kode_prov"]).reset_index(drop=True)


def validate(name: str, df: pd.DataFrame) -> None:
    """Pastikan cakupan provinsi per tahun lengkap."""
    counts = df.groupby("tahun")["kode_prov"].nunique().to_dict()
    bad = {}
    for year in YEARS:
        count = counts.get(year, 0)
        if year == 2023:
            ok = count in {34, 38}
        else:
            ok = count == 34
        if not ok:
            bad[year] = count
    if bad:
        raise ValueError(f"{name}: cakupan tidak lengkap {bad}")


def save_table(name: str, df: pd.DataFrame) -> Path:
    """Simpan tabel indikator long ke data/interim."""
    validate(name, df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f"{name}_provinsi.csv"
    df.to_csv(dest, index=False)
    return dest


def main() -> int:
    if not RAW.exists():
        print(f"Tidak ditemukan: {RAW}")
        return 1

    ref = load_reference()
    written: list[Path] = []
    for spec in TABLES:
        fill_last = STUNTING_2023_PAPUA if spec.name == "stunting_balita" else None
        base = parse_rows(page_texts(RAW, spec.pages), ref, spec.value_count, fill_last)
        if len(base) != 34:
            raise ValueError(f"{spec.name}: hanya {len(base)} provinsi")

        if spec.split_names:
            for idx, name in enumerate(spec.split_names):
                written.append(save_table(name, to_long(base, offset=idx * 5)))
        else:
            long = to_long(base)
            if spec.name == "stunting_balita":
                existing = {"Papua", "Papua Barat"}
                extra = [
                    {"kode_prov": ref[nama.lower()], "nama_prov": nama, "tahun": 2023, "nilai": nilai}
                    for nama, nilai in STUNTING_2023_PAPUA.items()
                    if nama not in existing
                ]
                long = pd.concat([long, pd.DataFrame(extra)], ignore_index=True)
                long = long.sort_values(["tahun", "kode_prov"]).reset_index(drop=True)
            written.append(save_table(spec.name, long))

    print(f"Tersimpan {len(written)} tabel indikator:")
    for path in written:
        df = pd.read_csv(path)
        print(f"  {path.name:45s} {len(df)} baris  nilai {df['nilai'].min():.2f}-{df['nilai'].max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
