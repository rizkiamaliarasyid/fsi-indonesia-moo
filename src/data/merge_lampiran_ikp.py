"""Sambungkan hasil lampiran ke seri IKP provinsi.

Kolom `komposit` pada lampiran **adalah** nilai IKP. Lampiran 7
`fsva_2024_nasional.pdf` karena itu menjadi satu-satunya sumber terbaca mesin
untuk **IKP provinsi 2023** — di badan laporan tahun itu hanya muncul sebagai
grafik raster (Gambar 4.3), dan tidak ada buku IKP/FSVA 2023 yang terbit.

Tahun yang sudah punya sumber sendiri tidak ditimpa; sebaliknya dipakai sebagai
**uji konsistensi**: komposit lampiran harus sama dengan IKP tabel peringkat.
Ketidakcocokan berarti salah satu ekstraksi keliru dan proses dihentikan.

Jalankan:  python -m src.data.merge_lampiran_ikp
Keluaran:  data/interim/ikp_provinsi_2023.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
LAMPIRAN = INTERIM / "lampiran_pilar_provinsi.csv"
TOLERANSI = 0.011


def main() -> int:
    if not LAMPIRAN.exists():
        print(f"Tidak ditemukan: {LAMPIRAN}. "
              "Jalankan src.data.extract_lampiran lebih dulu.")
        return 1

    lam = pd.read_csv(LAMPIRAN)
    ada = PROCESSED / "ikp_provinsi.csv"
    tahun_ada: set[int] = set()
    if ada.exists():
        seri = pd.read_csv(ada)
        tahun_ada = {int(t) for t in seri["tahun"].unique()}

        print("Uji konsistensi komposit lampiran vs tabel peringkat:")
        gagal = 0
        for t in sorted(tahun_ada & {int(x) for x in lam["tahun"].unique()}):
            a = seri[seri["tahun"] == t][["kode_prov", "ikp"]]
            b = lam[lam["tahun"] == t][["kode_prov", "komposit"]]
            m = a.merge(b, on="kode_prov")
            if m.empty:
                continue
            d = (m["ikp"] - m["komposit"]).abs()
            n_ok = int((d < TOLERANSI).sum())
            tanda = "OK  " if n_ok == len(m) else "BEDA"
            print(f"  [{tanda}] {t}: {n_ok}/{len(m)} cocok, selisih maks {d.max():.4f}")
            if n_ok != len(m):
                gagal += 1
                print(m.loc[d >= TOLERANSI].head(5).to_string(index=False))
        if gagal:
            print("\nDIBATALKAN: ekstraksi lampiran dan tabel peringkat bertentangan.")
            return 1

    baru = sorted({int(t) for t in lam["tahun"].unique()} - tahun_ada)
    if not baru:
        print("\nTidak ada tahun baru dari lampiran.")
        return 0

    print(f"\nTahun baru dari lampiran: {baru}")
    out = lam[lam["tahun"].isin(baru)].copy()
    out = out.rename(columns={"komposit": "ikp"})
    out["peringkat"] = out.groupby("tahun")["ikp"].rank(
        ascending=False, method="first").astype(int)
    out = out[["kode_prov", "nama_prov", "tahun", "peringkat", "ikp",
               "sumber_pdf", "halaman"]]

    dest = INTERIM / "ikp_provinsi_2023.csv"
    out.sort_values(["tahun", "peringkat"]).to_csv(dest, index=False)
    print(f"Tersimpan: {dest}")
    for t, g in out.groupby("tahun"):
        print(f"  {int(t)}: {len(g)} provinsi  IKP {g['ikp'].min():.2f}-{g['ikp'].max():.2f}")
    print("\n5 provinsi paling rawan:")
    print(out.nsmallest(5, "ikp")[["nama_prov", "tahun", "ikp", "peringkat"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
