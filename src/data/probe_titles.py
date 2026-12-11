"""Telusuri baris judul tabel yang menyebut IKP/Provinsi pada PDF tertentu,
untuk mengkalibrasi pola regex di extract_ikp.py.

Jalankan:  python -m src.data.probe_titles [file.pdf ...]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pdfplumber

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "fsva"

TITLE = re.compile(
    r"(tabel|lampiran)[^\n]{0,120}", re.IGNORECASE
)
PROV_ROW = re.compile(r"^\s*\d{1,2}\s+[A-Z][A-Za-z.\s'()-]{3,30}\s+\d{1,3},\d{1,2}")


def probe(path: Path) -> None:
    print(f"\n{'=' * 78}\n{path.name}\n{'=' * 78}")
    try:
        pdf = pdfplumber.open(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  GAGAL dibuka: {type(exc).__name__}: {exc}")
        return

    with pdf:
        print(f"  Halaman: {len(pdf.pages)}")
        titles: list[tuple[int, str]] = []
        prov_pages: list[int] = []

        for i, page in enumerate(pdf.pages):
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001
                continue
            low = text.lower()
            if "provinsi" in low and ("ikp" in low or "indeks ketahanan" in low):
                for m in TITLE.finditer(text):
                    line = " ".join(m.group(0).split())
                    if "provinsi" in line.lower():
                        titles.append((i + 1, line[:130]))
            n_rows = sum(1 for ln in text.splitlines() if PROV_ROW.match(ln))
            if n_rows >= 8:
                prov_pages.append(i + 1)

        print(f"  Halaman dengan >=8 baris pola '<no> <Nama> <angka,angka>': {prov_pages[:25]}")
        if titles:
            print("  Judul tabel/lampiran yang menyebut provinsi:")
            seen = set()
            for pg, t in titles:
                if t in seen:
                    continue
                seen.add(t)
                print(f"    hlm {pg:4d} | {t}")
        else:
            print("  Tidak ada judul tabel/lampiran menyebut provinsi.")


def main(argv: list[str]) -> int:
    paths = [RAW_DIR / a for a in argv] if argv else sorted(RAW_DIR.glob("*.pdf"))
    for p in paths:
        if p.exists():
            probe(p)
        else:
            print(f"Tidak ditemukan: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
