"""Alat eksplorasi: temukan halaman PDF yang memuat tabel IKP provinsi.

Dipakai sekali untuk memetakan struktur dokumen sebelum menulis parser final.

Jalankan:  python -m src.data.probe_pdf [nama_file.pdf ...]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pdfplumber

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "fsva"

# Provinsi penanda: jika beberapa muncul di satu halaman, kemungkinan besar
# halaman itu memuat tabel rekap tingkat provinsi.
PROV_MARKERS = [
    "Aceh", "Sumatera Utara", "Jawa Barat", "Jawa Tengah", "Bali",
    "Nusa Tenggara Timur", "Kalimantan Barat", "Sulawesi Selatan",
    "Maluku", "Papua", "Gorontalo", "Banten",
]

IKP_HINTS = [
    "indeks ketahanan pangan",
    "ikp",
    "peringkat",
    "komposit",
]

NUM = re.compile(r"\b\d{1,3}[.,]\d{1,2}\b")


def probe(path: Path, max_pages: int | None = None) -> None:
    print(f"\n{'=' * 78}\n{path.name}\n{'=' * 78}")
    try:
        pdf = pdfplumber.open(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  GAGAL dibuka: {type(exc).__name__}: {exc}")
        return

    with pdf:
        n = len(pdf.pages)
        print(f"  Halaman: {n}")
        limit = n if max_pages is None else min(n, max_pages)

        hits = []
        for i in range(limit):
            try:
                text = pdf.pages[i].extract_text() or ""
            except Exception:  # noqa: BLE001
                continue
            low = text.lower()
            n_prov = sum(1 for m in PROV_MARKERS if m.lower() in low)
            n_num = len(NUM.findall(text))
            hint = any(h in low for h in IKP_HINTS)
            # Halaman tabel provinsi: banyak nama provinsi + banyak angka desimal
            if n_prov >= 6 and n_num >= 15:
                hits.append((i + 1, n_prov, n_num, hint, text))

        if not hits:
            print("  Tidak ada halaman yang cocok pola tabel provinsi.")
            return

        print(f"  Halaman kandidat tabel provinsi: {[h[0] for h in hits]}")
        page_no, n_prov, n_num, hint, text = hits[0]
        print(f"\n  --- Cuplikan halaman {page_no} "
              f"(provinsi={n_prov}, angka={n_num}, hint_ikp={hint}) ---")
        for line in text.splitlines()[:28]:
            print(f"  | {line}")

        # Coba ekstraksi tabel terstruktur
        try:
            tables = pdf.pages[page_no - 1].extract_tables()
            print(f"\n  extract_tables() -> {len(tables)} tabel")
            if tables:
                t = tables[0]
                print(f"  Dimensi tabel[0]: {len(t)} baris x {max(len(r) for r in t)} kolom")
                for row in t[:8]:
                    print(f"  | {row}")
        except Exception as exc:  # noqa: BLE001
            print(f"  extract_tables gagal: {exc}")


def main(argv: list[str]) -> int:
    if argv:
        paths = [RAW_DIR / a for a in argv]
    else:
        paths = sorted(RAW_DIR.glob("*.pdf"))

    if not paths:
        print(f"Tidak ada PDF di {RAW_DIR}")
        return 1

    for p in paths:
        if p.exists():
            probe(p)
        else:
            print(f"Tidak ditemukan: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
