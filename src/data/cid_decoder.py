"""Dekoder teks PDF ber-font subset tanpa peta ToUnicode.

Beberapa dokumen Bapanas (mis. Statistik Ketahanan Pangan 2021) menyematkan
font subset tanpa `ToUnicode`, sehingga ekstraktor mengembalikan indeks glyph
mentah alih-alih karakter. pdfplumber menampilkannya sebagai `(cid:N)`,
PyMuPDF sebagai `chr(N)`.

Modul ini memetakan indeks glyph tersebut kembali ke karakter. Peta dibangun
dari observasi langsung pada teks yang diketahui kebenarannya (judul kolom
"No", "Nama Provinsi", "IKP 2020", dan nama-nama provinsi standar).

Jalankan mandiri untuk melihat CID yang belum terpetakan:
    python -m src.data.cid_decoder <file.pdf> <hlm>
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "fsva"

# Peta indeks glyph -> karakter, diturunkan dari teks yang diketahui.
CID_MAP: dict[int, str] = {
    3: " ",
    # Huruf kapital
    4: "A", 17: "B", 18: "C", 24: "D", 28: "E", 29: "F", 39: "G", 44: "H",
    47: "I", 58: "J", 60: "K", 62: "L", 68: "M", 69: "N", 82: "O", 87: "P",
    88: "Q", 90: "R", 94: "S", 100: "T", 104: "U", 111: "V", 116: "W",
    120: "X", 122: "Y", 125: "Z",
    # Huruf kecil
    258: "a", 271: "b", 272: "c", 282: "d", 286: "e", 296: "f", 336: "g",
    346: "h", 349: "i", 361: "j", 364: "k", 367: "l", 373: "m", 374: "n",
    381: "o", 393: "p", 395: "q", 396: "r", 400: "s", 410: "t", 437: "u",
    448: "v", 449: "w", 454: "x", 455: "y", 460: "z",
    # Angka
    1004: "0", 1005: "1", 1006: "2", 1007: "3", 1008: "4",
    1009: "5", 1010: "6", 1011: "7", 1012: "8", 1013: "9",
    # Tanda baca
    853: ",", 855: ":", 856: ";", 882: "-", 894: "(", 895: ")", 481: ".",
}


def decode(text: str) -> str:
    """Terjemahkan string hasil PyMuPDF (chr(cid)) menjadi teks terbaca.

    Karakter ASCII yang sudah benar (mis. judul halaman yang memakai font
    berbeda) dibiarkan apa adanya bila indeksnya tidak ada di peta.
    """
    out = []
    for ch in text:
        code = ord(ch)
        if code in CID_MAP:
            out.append(CID_MAP[code])
        elif ch in "\n\r\t":
            out.append(ch)
        elif 32 <= code < 127:
            out.append(ch)  # sudah ASCII wajar
        else:
            out.append(f"<{code}>")  # tandai yang belum terpetakan
    return "".join(out)


def unmapped(text: str) -> Counter:
    """Hitung indeks glyph yang belum ada di peta."""
    c: Counter = Counter()
    for ch in text:
        code = ord(ch)
        if code in CID_MAP or ch in "\n\r\t" or 32 <= code < 127:
            continue
        c[code] += 1
    return c


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    import pymupdf

    path = RAW_DIR / argv[0]
    pages = [int(a) for a in argv[1:]]

    with pymupdf.open(path) as doc:
        for pno in pages:
            raw = doc[pno - 1].get_text()
            dec = decode(raw)
            un = unmapped(raw)
            out_path = RAW_DIR.parent.parent / "interim" / f"_decoded_{path.stem}_p{pno}.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(dec, encoding="utf-8")
            print(f"halaman {pno}: {len(dec)} char -> {out_path}")
            if un:
                print(f"  CID belum terpetakan: {dict(un.most_common(20))}")
            else:
                print("  Semua CID terpetakan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
