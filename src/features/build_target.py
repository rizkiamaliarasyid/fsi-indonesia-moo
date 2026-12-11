"""Konstruksi variabel target untuk pemodelan.

Nilai IKP mentah tidak sebanding antar tahun karena Bapanas merevisi
metodologi. Diagnosis (`src/data/diagnose_panel.py`) menunjukkan pergeseran
level serempak pada 2019->2020: korelasi peringkat turun ke 0,813 dan simpangan
baku perubahan mencapai 6,33 — tiga sampai empat kali lipat pasangan tahun lain.

Karena tujuan penelitian adalah PRIORITISASI RELATIF antarprovinsi, target
dinyatakan dalam posisi relatif di dalam tahunnya masing-masing. Ini membuat
model kebal terhadap revisi metodologi sekaligus mempertahankan seluruh tahun
yang tersedia.

Target yang dibentuk:
    ikp_z        z-score IKP dalam tahun yang sama
    ikp_pct      peringkat persentil dalam tahun (0 = paling rawan, 1 = paling tahan)
    risk_norm    1 - ikp_pct, dipakai langsung sebagai koefisien risiko pada MOO
    kelas_ikp    kelas prioritas 1-6 menurut cut-off resmi FSVA (skala absolut)

Jalankan:  python -m src.features.build_target
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "ikp_provinsi.csv"
OUT = ROOT / "data" / "processed" / "target_provinsi.csv"


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby("tahun")["ikp"]

    out["ikp_mean_tahun"] = g.transform("mean")
    out["ikp_sd_tahun"] = g.transform("std")
    out["ikp_z"] = (out["ikp"] - out["ikp_mean_tahun"]) / out["ikp_sd_tahun"]

    # Persentil dalam tahun: 0 = paling rawan, 1 = paling tahan pangan
    out["ikp_pct"] = g.rank(pct=True, method="average")
    out["risk_norm"] = 1.0 - out["ikp_pct"]

    return out


def main() -> int:
    if not PANEL.exists():
        print(f"Panel tidak ditemukan: {PANEL}")
        return 1

    df = pd.read_csv(PANEL)
    out = build_targets(df)

    cols = ["kode_prov", "nama_prov", "region", "tahun", "peringkat",
            "ikp", "ikp_z", "ikp_pct", "risk_norm",
            "kelas_ikp", "label_kelas", "status_rawan",
            "ikp_mean_tahun", "ikp_sd_tahun", "sumber_pdf"]
    out = out[[c for c in cols if c in out.columns]]
    out = out.sort_values(["tahun", "peringkat"]).reset_index(drop=True)
    out.to_csv(OUT, index=False)

    years = sorted(out["tahun"].unique())
    print(f"Tersimpan: {OUT}")
    print(f"{len(out)} baris | {len(years)} tahun {years}\n")

    print("Verifikasi standardisasi (rata harus ~0, SD harus ~1):")
    print(f"{'Tahun':>6} {'rata z':>9} {'SD z':>7} {'min z':>7} {'maks z':>8}")
    for y, gg in out.groupby("tahun"):
        print(f"{y:>6} {gg['ikp_z'].mean():>9.6f} {gg['ikp_z'].std():>7.4f} "
              f"{gg['ikp_z'].min():>7.3f} {gg['ikp_z'].max():>8.3f}")

    # Setelah standardisasi, korelasi antar tahun harus stabil untuk SEMUA pasangan
    from scipy import stats

    piv_raw = out.pivot(index="kode_prov", columns="tahun", values="ikp")
    piv_z = out.pivot(index="kode_prov", columns="tahun", values="ikp_z")

    print("\nDampak standardisasi pada pergeseran level antar tahun:")
    print(f"{'Pasangan':>14} {'d rata (IKP)':>14} {'d rata (z)':>12} {'rho':>8}")
    for a, b in zip(years, years[1:]):
        d_raw = (piv_raw[b] - piv_raw[a]).dropna()
        d_z = (piv_z[b] - piv_z[a]).dropna()
        rho, _ = stats.spearmanr(piv_z[a], piv_z[b])
        print(f"{f'{a}->{b}':>14} {d_raw.mean():>14.2f} {d_z.mean():>12.4f} {rho:>8.4f}")

    print("\n  Pergeseran level pada skala z mendekati nol untuk semua pasangan,")
    print("  sehingga target sudah sebanding antar tahun. Korelasi peringkat")
    print("  tidak berubah karena standardisasi bersifat monoton.")

    print("\nDistribusi kelas prioritas per tahun (skala absolut, tetap dipertahankan):")
    tab = out.pivot_table(index="tahun", columns="kelas_ikp",
                          values="kode_prov", aggfunc="count").fillna(0).astype(int)
    print(tab.to_string())

    print("\nLima provinsi dengan risiko tertinggi (rata risk_norm lintas tahun):")
    top = (out.groupby(["kode_prov", "nama_prov"])["risk_norm"]
           .mean().sort_values(ascending=False).head(5))
    for (_, nama), v in top.items():
        print(f"    {nama:<24} risk_norm rata = {v:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
