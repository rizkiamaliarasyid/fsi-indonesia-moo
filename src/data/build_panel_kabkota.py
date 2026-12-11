"""Rakit panel kabupaten/kota: target IKP + seluruh fitur yang tersedia.

Menggabungkan `data/processed/target_kabkota.csv` dengan indikator mentah hasil
`src/data/extract_lampiran.py`, lalu melaporkan kelengkapan dan menjalankan uji
integritas yang sama seperti panel provinsi.

⚠️ **Risiko kebocoran target.** Sub-indeks pilar (ketersediaan, keterjangkauan,
pemanfaatan) dan kesembilan indikator mentah adalah **komponen pembentuk IKP**
pada tahun yang sama. Memakainya untuk memprediksi IKP tahun itu juga bukan
prediksi, melainkan merekonstruksi rumus. Keduanya hanya sah dipakai sebagai
fitur **bertanda waktu lebih awal** (tahun t untuk memprediksi IKP tahun t+1),
persis seperti desain forecasting pada panel provinsi.

Jalankan:  python -m src.data.build_panel_kabkota
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
TARGET = PROCESSED / "target_kabkota.csv"
INDIKATOR = INTERIM / "lampiran_indikator_kabkota.csv"
OUT = PROCESSED / "panel_kabkota.csv"

PILAR = ["ketersediaan", "keterjangkauan", "pemanfaatan"]
INDIKATOR_KOL = ["ncpr", "pov", "food", "elec", "water", "life", "health",
                 "school", "stunting"]

RANGES = {
    "ikp": (0.0, 100.0),
    "ketersediaan": (0.0, 100.0),
    "keterjangkauan": (0.0, 100.0),
    "pemanfaatan": (0.0, 100.0),
    "pov": (0.0, 100.0),
    "food": (0.0, 100.0),
    "elec": (0.0, 100.0),
    "water": (0.0, 100.0),
    "stunting": (0.0, 100.0),
    "life": (40.0, 90.0),
    "school": (0.0, 18.0),
}


def integrity_report(panel: pd.DataFrame, fitur: list[str]) -> int:
    print(f"\n{'=' * 78}\nUJI INTEGRITAS\n{'=' * 78}")
    temuan = 0

    dup = panel[panel.duplicated(["kode_kabkota", "tahun"], keep=False)]
    if len(dup):
        temuan += 1
        print(f"  [GAGAL] {len(dup)} baris duplikat pada (kode_kabkota, tahun)")
    else:
        print("  [OK]    tidak ada duplikasi (kode_kabkota, tahun)")

    ref = pd.read_csv(ROOT / "data" / "external" / "ref_kabkota.csv")
    asing = sorted(set(panel["kode_kabkota"]) - set(ref["kode_kabkota"]))
    if asing:
        temuan += 1
        print(f"  [GAGAL] kode kab/kota di luar referensi: {asing[:10]}")
    else:
        print(f"  [OK]    seluruh {panel['kode_kabkota'].nunique()} kode ada di referensi")

    nol = []
    for col in fitur:
        for tahun, g in panel.groupby("tahun"):
            s = g[col]
            if s.notna().all() and (s == 0).all():
                nol.append(f"{col}@{int(tahun)}")
    if nol:
        temuan += 1
        print(f"  [GAGAL] blok seluruhnya nol (curiga NaN jadi 0): {', '.join(nol)}")
    else:
        print("  [OK]    tidak ada variabel-tahun yang seluruhnya bernilai nol")

    luar = []
    for col, (lo, hi) in RANGES.items():
        if col not in panel.columns:
            continue
        bad = panel[(panel[col] < lo) | (panel[col] > hi)]
        for _, r in bad.iterrows():
            luar.append(f"{col} {r['nama_kabkota']} {int(r['tahun'])} = {r[col]:g}")
    if luar:
        temuan += 1
        print(f"  [PERIKSA] {len(luar)} nilai di luar rentang wajar:")
        for item in luar[:10]:
            print(f"            {item}")
    else:
        print("  [OK]    seluruh nilai berada dalam rentang wajar")

    return temuan


def main() -> int:
    if not TARGET.exists():
        print(f"Target tidak ditemukan: {TARGET}. "
              "Jalankan src.features.build_target_kabkota lebih dulu.")
        return 1

    panel = pd.read_csv(TARGET)

    if INDIKATOR.exists():
        ind = pd.read_csv(INDIKATOR)
        kolom = ["kode_kabkota", "tahun"] + [c for c in INDIKATOR_KOL if c in ind.columns]
        panel = panel.merge(ind[kolom], on=["kode_kabkota", "tahun"], how="left")
        print(f"Indikator mentah digabung dari {INDIKATOR.name} "
              f"(tahun {sorted(int(t) for t in ind['tahun'].unique())})")
    else:
        print(f"(lewati: {INDIKATOR.name} belum ada)")

    panel = panel.sort_values(["kode_kabkota", "tahun"]).reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT, index=False)

    fitur = [c for c in PILAR + INDIKATOR_KOL if c in panel.columns]
    years = sorted(int(t) for t in panel["tahun"].unique())
    print(f"\n{'=' * 78}")
    print(f"Tersimpan: {OUT}")
    print(f"{len(panel)} baris | {len(years)} tahun {years} | "
          f"{panel['kode_kabkota'].nunique()} wilayah | {len(fitur)} fitur")

    temuan = integrity_report(panel, fitur)

    print(f"\n{'=' * 78}\nKELENGKAPAN FITUR PER TAHUN\n{'=' * 78}")
    print(f"{'Tahun':>6} {'N':>5} {'IKP':>5}  " + "  ".join(f"{c[:6]:>6}" for c in fitur))
    for y, g in panel.groupby("tahun"):
        isi = "  ".join(f"{int(g[c].notna().sum()):>6}" for c in fitur)
        print(f"{int(y):>6} {len(g):>5} {int(g['ikp'].notna().sum()):>5}  {isi}")

    print(f"\n{'=' * 78}\nDESAIN FORECASTING (fitur t -> IKP t+1)\n{'=' * 78}")
    for t in years:
        if t + 1 not in years:
            continue
        g = panel[panel["tahun"] == t]
        n_pilar = int(g[PILAR].notna().all(axis=1).sum()) if all(
            c in panel.columns for c in PILAR) else 0
        n_ind = int(g[INDIKATOR_KOL[1:]].notna().all(axis=1).sum()) if all(
            c in panel.columns for c in INDIKATOR_KOL[1:]) else 0
        print(f"  fitur {t} -> IKP {t + 1}   pilar lengkap: {n_pilar:>3} | "
              f"indikator lengkap: {n_ind:>3} (dari {len(g)})")

    print("\n  Catatan: pilar dan indikator adalah komponen penyusun IKP tahun yang")
    print("  sama. Pakai HANYA sebagai fitur tahun t untuk target tahun t+1.")
    return 0 if temuan == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
