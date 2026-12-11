"""Diagnosis konsistensi panel IKP lintas tahun.

Menjawab pertanyaan: apakah lompatan nilai antar tahun mencerminkan perubahan
nyata, kesalahan ekstraksi, atau perubahan metodologi (structural break)?

Pembeda utamanya adalah korelasi peringkat. Bila peringkat antarprovinsi tetap
stabil sementara level nilainya bergeser serempak, penyebabnya adalah
perubahan skala/metodologi — bukan salah tabel. Bila peringkatnya ikut acak,
tabel yang diekstrak kemungkinan besar salah.

Jalankan:  python -m src.data.diagnose_panel
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "ikp_provinsi.csv"


def main() -> int:
    if not PANEL.exists():
        print(f"Panel tidak ditemukan: {PANEL}")
        return 1

    df = pd.read_csv(PANEL)
    piv = df.pivot(index="kode_prov", columns="tahun", values="ikp")
    years = sorted(piv.columns)

    print("=" * 78)
    print("1. STATISTIK LEVEL PER TAHUN")
    print("=" * 78)
    print(f"{'Tahun':>6} {'rata':>8} {'median':>8} {'SD':>8} {'min':>8} {'maks':>8}")
    for y in years:
        s = piv[y].dropna()
        print(f"{y:>6} {s.mean():>8.2f} {s.median():>8.2f} {s.std():>8.2f} "
              f"{s.min():>8.2f} {s.max():>8.2f}")

    print()
    print("=" * 78)
    print("2. KORELASI ANTAR TAHUN (Spearman = stabilitas peringkat)")
    print("=" * 78)
    print(f"{'Pasangan':>14} {'Pearson':>9} {'Spearman':>10} {'d rata':>9} {'SD d':>8}")

    verdicts = []
    for a, b in zip(years, years[1:]):
        pair = piv[[a, b]].dropna()
        if len(pair) < 10:
            continue
        r, _ = stats.pearsonr(pair[a], pair[b])
        rho, _ = stats.spearmanr(pair[a], pair[b])
        d = pair[b] - pair[a]
        gap = "" if b - a == 1 else f"  (lompat {b - a} th)"
        print(f"{f'{a}->{b}':>14} {r:>9.4f} {rho:>10.4f} "
              f"{d.mean():>9.2f} {d.std():>8.2f}{gap}")
        verdicts.append((a, b, rho, d.mean(), d.std()))

    print()
    print("=" * 78)
    print("3. DIAGNOSIS")
    print("=" * 78)
    for a, b, rho, dmean, dsd in verdicts:
        if rho >= 0.90 and abs(dmean) > 2.0:
            verdict = ("PERGESERAN LEVEL SEREMPAK — peringkat sangat stabil "
                       "tetapi skala bergeser.\n      Indikasi perubahan "
                       "metodologi, bukan salah ekstraksi.")
        elif rho >= 0.90:
            verdict = "KONSISTEN — peringkat dan level sama-sama stabil."
        elif rho >= 0.70:
            verdict = ("PERUBAHAN SEDANG — sebagian peringkat bergeser. "
                       "Perlu ditinjau manual.")
        else:
            verdict = ("MENCURIGAKAN — peringkat tidak berkorelasi. "
                       "Kemungkinan besar tabel yang diekstrak berbeda.")
        print(f"  {a}->{b} (rho={rho:.3f}, pergeseran rata {dmean:+.2f}): {verdict}")

    print()
    print("=" * 78)
    print("4. PROVINSI DENGAN PERUBAHAN TERBESAR (tahun berurutan)")
    print("=" * 78)
    ref = df.drop_duplicates("kode_prov").set_index("kode_prov")["nama_prov"]
    for a, b in zip(years, years[1:]):
        if b - a != 1:
            continue
        d = (piv[b] - piv[a]).dropna()
        top = d.reindex(d.abs().sort_values(ascending=False).index).head(5)
        print(f"  {a} -> {b}:")
        for kode, val in top.items():
            print(f"    {ref[kode]:<28} {piv.loc[kode, a]:>6.2f} -> "
                  f"{piv.loc[kode, b]:>6.2f}  ({val:+.2f})")

    print()
    print("=" * 78)
    print("5. IMPLIKASI UNTUK PEMODELAN")
    print("=" * 78)
    shifts = [(a, b, rho, dm) for a, b, rho, dm, _ in verdicts
              if rho >= 0.90 and abs(dm) > 2.0]
    if shifts:
        print("  Terdeteksi pergeseran level serempak pada:",
              ", ".join(f"{a}->{b}" for a, b, _, _ in shifts))
        print("  Opsi penanganan:")
        print("    (a) Buang tahun sebelum pergeseran (paling aman, mengurangi data)")
        print("    (b) Tambahkan dummy rezim metodologi sebagai fitur")
        print("    (c) Standardisasi IKP per tahun (z-score) sehingga model")
        print("        memodelkan posisi relatif, bukan level absolut")
        print("    (d) Jadikan target sebagai peringkat/kelas, bukan nilai mentah")
        print("  Rekomendasi: (c) atau (d) — mempertahankan seluruh tahun dan")
        print("  tetap sejalan dengan tujuan penelitian, yaitu PRIORITISASI relatif.")
    else:
        print("  Tidak ada pergeseran level serempak. Seluruh tahun dapat")
        print("  dipakai apa adanya.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
