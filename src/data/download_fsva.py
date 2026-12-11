"""Unduh dokumen FSVA / IKP resmi Bapanas.

Sumber URL diverifikasi lewat Wayback Machine CDX API dan fetch langsung
(lihat docs/sumber-data-pdf-bps.md). Situs asli sering timeout, sehingga
untuk beberapa dokumen dipakai snapshot Wayback dengan sufiks `id_` yang
mengembalikan berkas asli tanpa banner arsip.

Jalankan:  python -m src.data.download_fsva
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "fsva"

# (nama_berkas, url, catatan)
SOURCES: list[tuple[str, str, str]] = [
    (
        "fsva_2018.pdf",
        "https://badanpangan.go.id/storage/app/media/Pusat%20Ketersediaan/Bidang%20Ketersediaan/peta-ketahanan-kerentanan-pangan-2018.pdf",
        "FSVA 2018 (live, 167 hlm)",
    ),
    (
        "ikp_2018.pdf",
        "https://badanpangan.go.id/storage/app/media/Pusat%20Ketersediaan/Bidang%20Ketersediaan/Indeks%20Ketahanan%20Pangan%202018.pdf",
        "IKP 2018 (live)",
    ),
    (
        "ikp_2019.pdf",
        "https://web.archive.org/web/20220710094408id_/http://badanpangan.go.id/storage/app/media/Bahan%202020/IKP%202019%20FINAL.pdf",
        "IKP 2019 (Wayback; snapshot lengkap)",
    ),
    (
        "fsva_2019.pdf",
        "https://web.archive.org/web/20240607160039id_/https://badanpangan.go.id/storage/app/media/Pusat%20Ketersediaan/FSVA%202019%20FINAL.pdf",
        "FSVA 2019 (Wayback; live timeout)",
    ),
    (
        "fsva_2020.pdf",
        "https://badanpangan.go.id/storage/app/media/2021/fsva-2020-202101261020fix.pdf",
        "FSVA 2020 (live)",
    ),
    (
        "ikp_2020.pdf",
        "https://web.archive.org/web/20220710094413id_/http://badanpangan.go.id/storage/app/media/2021/ikp-2020-20210120fix.pdf",
        "IKP 2020 (Wayback)",
    ),
    (
        "ikp_2022.pdf",
        "https://badanpangan.go.id/storage/app/media/2023/Buku%20Digital/Buku%20Indeks%20Ketahanan%20Pangan%202022%20Signed.pdf",
        "IKP 2022 (live)",
    ),
    (
        "fsva_2024_nasional.pdf",
        "https://web.archive.org/web/20250429163433id_/https://dasibangsida.lhokseumawekota.go.id/assets/upload/file/FSVA_2024_NASIONAL_resize.pdf",
        "FSVA 2024 Nasional (Wayback; live selalu timeout)",
    ),
    (
        "statistik_ketahanan_pangan_2021.pdf",
        "https://badanpangan.go.id/storage/app/media/2023/Buku%20Digital/Statistik%20Ketahanan%20Pangan%202021.pdf",
        "Kandidat penutup gap 2021",
    ),
    (
        "panduan_fsva_provinsi_2020.pdf",
        "https://badanpangan.go.id/storage/app/media/Bahan%202020/PANDUAN%20FSVA%20PROVINSI%202020.pdf",
        "Metodologi & bobot indikator (provinsi)",
    ),
    (
        "panduan_fsva_kabkota_2020.pdf",
        "https://badanpangan.go.id/storage/app/media/Bahan%202020/PANDUAN%20FSVA%20KAB-KOTA%202020.pdf",
        "Metodologi & bobot indikator (kab/kota)",
    ),
    (
        "perbadan_10_2022_fsva.pdf",
        "https://badanpangan.go.id/storage/app/media/2022/Regulasi%20NFA%202022/Peraturan%20Badan%20Pangan%20Nomor%2010%20Tahun%202022%20tentang%20Tata%20Cara%20Penyusunan%20Peta%20Ketahanan%20Dan%20Kerentanan%20Pangan.pdf",
        "Regulasi resmi metodologi IKP",
    ),
]

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppData/Research"


def download(name: str, url: str, note: str, timeout: int = 120) -> tuple[str, bool, str]:
    dest = RAW_DIR / name
    if dest.exists():
        size = dest.stat().st_size
        if size > 10_000 and size != 1_048_576:
            return name, True, f"sudah ada ({size:,} B)"

    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except Exception as exc:  # noqa: BLE001 - laporkan apa pun yang gagal
        return name, False, f"GAGAL: {type(exc).__name__}: {exc}"

    if not data.startswith(b"%PDF"):
        return name, False, f"GAGAL: bukan PDF (awalan {data[:16]!r})"
    if len(data) == 1_048_576:
        return name, False, "GAGAL: unduhan tepat 1 MiB, kemungkinan snapshot Wayback terpotong"

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return name, True, f"OK {len(data):,} B — {note}"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, url, note in SOURCES:
        n, success, msg = download(name, url, note)
        flag = "  OK " if success else "FAIL "
        print(f"[{flag}] {n:42s} {msg}", flush=True)
        ok += int(success)
        time.sleep(1.0)

    print(f"\nBerhasil {ok}/{len(SOURCES)} berkas -> {RAW_DIR}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
