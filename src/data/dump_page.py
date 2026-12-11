"""Cetak teks mentah halaman PDF tertentu.

Jalankan:  python -m src.data.dump_page <file.pdf> <hlm> [hlm ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pdfplumber

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "fsva"


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    path = RAW_DIR / argv[0]
    pages = [int(a) for a in argv[1:]]

    with pdfplumber.open(path) as pdf:
        for pno in pages:
            if not (1 <= pno <= len(pdf.pages)):
                print(f"Halaman {pno} di luar rentang 1-{len(pdf.pages)}")
                continue
            text = pdf.pages[pno - 1].extract_text() or ""
            print(f"\n{'=' * 78}\n{path.name} — halaman {pno}\n{'=' * 78}")
            print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
