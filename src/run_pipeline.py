"""Jalankan seluruh pipeline penelitian dari awal sampai figur siap publikasi.

Urutan dijaga karena setiap tahap bergantung pada keluaran tahap sebelumnya.
Tahap yang lambat ditandai agar pengguna tahu apa yang sedang ditunggu.

Jalankan:
    python -m src.run_pipeline              # seluruh tahap
    python -m src.run_pipeline --cepat      # lewati MOO (tahap paling lambat)
    python -m src.run_pipeline --dari 5     # lanjutkan dari tahap tertentu
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (nomor, modul, deskripsi, perkiraan durasi, lambat?)
TAHAP = [
    (1, "src.data.download_fsva", "Unduh dokumen resmi FSVA/IKP", "~2 mnt", False),
    (2, "src.data.fetch_ref_kabkota", "Bangun referensi 514 kab/kota", "~30 dtk", False),
    (3, "src.data.extract_ikp", "Ekstrak tabel IKP provinsi", "~3 mnt", True),
    (4, "src.data.extract_ikp_2021", "Ekstrak IKP 2021 (font CID)", "~10 dtk", False),
    (5, "src.data.extract_ikp_kabkota", "Ekstrak tabel IKP kab/kota", "~4 mnt", True),
    (6, "src.data.extract_lampiran", "Ekstrak lampiran (pilar + indikator)", "~4 mnt", True),
    (7, "src.data.extract_fsva2024_indicators", "Ekstrak indikator provinsi", "~2 mnt", True),
    (8, "src.data.consolidate_ikp", "Konsolidasi seri IKP provinsi", "~5 dtk", False),
    (9, "src.features.build_target", "Bentuk target provinsi", "~5 dtk", False),
    (10, "src.data.build_panel", "Rakit panel provinsi + uji integritas", "~5 dtk", False),
    (11, "src.features.build_target_kabkota", "Bentuk target kab/kota", "~10 dtk", False),
    (12, "src.data.build_panel_kabkota", "Rakit panel kab/kota + uji integritas", "~10 dtk", False),
    (13, "src.data.verify_codes", "Gerbang mutu kode wilayah", "~5 dtk", False),
    (14, "src.models.train", "Eksperimen ML E1/E2/E3", "~1 mnt", False),
    (15, "src.models.explain", "Analisis SHAP", "~1 mnt", False),
    (16, "src.optimization.experiment", "Eksperimen MOO 12 skenario", "~55 mnt", True),
    (17, "src.viz.figures", "Buat tujuh figur publikasi", "~30 dtk", False),
]

LAMBAT = {16}


def jalankan(modul: str) -> tuple[bool, float]:
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", modul], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    durasi = time.time() - t0
    if p.returncode != 0:
        print(f"\n  GAGAL (kode {p.returncode}). Keluaran terakhir:")
        for ln in (p.stdout or "").splitlines()[-8:]:
            print(f"    {ln}")
        for ln in (p.stderr or "").splitlines()[-12:]:
            print(f"    {ln}")
    return p.returncode == 0, durasi


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cepat", action="store_true",
                    help="lewati tahap lambat (MOO)")
    ap.add_argument("--dari", type=int, default=1,
                    help="mulai dari nomor tahap tertentu")
    ap.add_argument("--sampai", type=int, default=99,
                    help="berhenti setelah nomor tahap tertentu")
    a = ap.parse_args()

    pilih = [t for t in TAHAP if a.dari <= t[0] <= a.sampai]
    if a.cepat:
        pilih = [t for t in pilih if t[0] not in LAMBAT]

    print("=" * 78)
    print(f"PIPELINE PENELITIAN — {len(pilih)} tahap")
    print("=" * 78)

    t0 = time.time()
    gagal = []
    for no, modul, desc, perkiraan, _ in pilih:
        print(f"\n[{no:>2}/{TAHAP[-1][0]}] {desc} ({perkiraan})")
        print(f"       {modul}", flush=True)
        ok, durasi = jalankan(modul)
        status = "OK  " if ok else "GAGAL"
        print(f"       [{status}] {durasi:.1f}s")
        if not ok:
            gagal.append(modul)

    print("\n" + "=" * 78)
    total = time.time() - t0
    if gagal:
        print(f"SELESAI DENGAN {len(gagal)} KEGAGALAN dalam {total / 60:.1f} menit")
        for m in gagal:
            print(f"  - {m}")
        return 1
    print(f"SELURUH {len(pilih)} TAHAP BERHASIL dalam {total / 60:.1f} menit")
    print("\nKeluaran:")
    print("  data/processed/   panel_kabkota.csv, panel_provinsi.csv, target_*.csv")
    print("  results/tables/   tab2-tab9 + uji statistik (JSON)")
    print("  results/figures/  fig1-fig7 (PNG 300 dpi + PDF)")
    print("  results/models/   model final (.pkl)")
    print("  paper/            manuscript.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
