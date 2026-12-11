"""Konstruksi variabel target untuk level kabupaten/kota.

Level ini adalah **analisis utama** penelitian (514 wilayah × 5 tahun =
2.570 observasi), sedangkan provinsi dipakai untuk validasi lintas skala dan
optimisasi. Logika target sengaja identik dengan `src/features/build_target.py`
agar perbandingan lintas skala (eksperimen E1 vs E3 pada roadmap) adil:
standardisasi dalam tahun, persentil dalam tahun, dan kelas prioritas memakai
cut-off absolut resmi FSVA yang sama.

Jalankan:  python -m src.features.build_target_kabkota
Keluaran:  data/processed/ikp_kabkota.csv, data/processed/target_kabkota.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.data.consolidate_ikp import classify
from src.features.build_target import build_targets

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "interim" / "ikp_kabkota_long.csv"
LAMPIRAN = ROOT / "data" / "interim" / "lampiran_pilar_kabkota.csv"
OUT_IKP = ROOT / "data" / "processed" / "ikp_kabkota.csv"
OUT_TARGET = ROOT / "data" / "processed" / "target_kabkota.csv"
PILAR = ["ketersediaan", "keterjangkauan", "pemanfaatan"]
TOLERANSI = 0.011


def gabung_lampiran(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan tahun dan kolom pilar dari lampiran.

    Kolom `komposit` pada lampiran adalah nilai IKP itu sendiri, sehingga
    lampiran menutup tahun yang tidak punya tabel peringkat (2021 dan 2023).
    Untuk tahun yang punya kedua sumber, keduanya wajib sama — perbedaan
    berarti salah satu ekstraksi keliru dan proses dihentikan.
    """
    if not LAMPIRAN.exists():
        print(f"(lewati lampiran: {LAMPIRAN.name} belum ada)")
        return df

    lam = pd.read_csv(LAMPIRAN)
    tahun_ada = {int(t) for t in df["tahun"].unique()}

    print("Uji konsistensi komposit lampiran vs tabel peringkat:")
    for t in sorted(tahun_ada & {int(x) for x in lam["tahun"].unique()}):
        a = df[df["tahun"] == t][["kode_kabkota", "ikp"]]
        b = lam[lam["tahun"] == t][["kode_kabkota", "komposit"]]
        m = a.merge(b, on="kode_kabkota")
        if m.empty:
            continue
        d = (m["ikp"] - m["komposit"]).abs()
        n_ok = int((d < TOLERANSI).sum())
        tanda = "OK  " if n_ok == len(m) else "BEDA"
        print(f"  [{tanda}] {t}: {n_ok}/{len(m)} cocok, selisih maks {d.max():.4f}")
        if n_ok != len(m):
            raise SystemExit("DIBATALKAN: lampiran dan tabel peringkat bertentangan.")

    baru = sorted({int(t) for t in lam["tahun"].unique()} - tahun_ada)
    if baru:
        tambah = lam[lam["tahun"].isin(baru)].copy()
        tambah = tambah.rename(columns={"komposit": "ikp"})
        tambah["jenis"] = tambah["nama_kabkota"].str.startswith("Kota").map(
            {True: "Kota", False: "Kabupaten"})
        tambah["peringkat"] = tambah.groupby(["tahun", "jenis"])["ikp"].rank(
            ascending=False, method="first").astype(int)
        df = pd.concat([df, tambah], ignore_index=True)
        print(f"  Tahun baru dari lampiran: {baru}")

    # Baris tambahan di atas sudah membawa kolom pilar. Kolom itu harus dibuang
    # sebelum merge, jika tidak pandas membuat pasangan `_x`/`_y` dan kolom
    # pilar yang benar tidak pernah masuk ke panel.
    df = df.drop(columns=[c for c in PILAR if c in df.columns])
    kolom = ["kode_kabkota", "tahun"] + [c for c in PILAR if c in lam.columns]
    df = df.merge(lam[kolom], on=["kode_kabkota", "tahun"], how="left")
    return df


def main() -> int:
    if not SRC.exists():
        print(f"Sumber tidak ditemukan: {SRC}. "
              "Jalankan src.data.extract_ikp_kabkota lebih dulu.")
        return 1

    df = pd.read_csv(SRC)
    df = gabung_lampiran(df)

    # Lengkapi atribut wilayah untuk baris yang datang dari lampiran
    ref = pd.read_csv(ROOT / "data" / "external" / "ref_kabkota.csv")
    atribut = ref.set_index("kode_kabkota")[
        ["nama_kabkota", "jenis", "kode_prov", "kode_prov_induk",
         "nama_prov_induk", "region"]]
    for kolom in atribut.columns:
        df[kolom] = df["kode_kabkota"].map(atribut[kolom])

    df[["kelas_ikp", "label_kelas"]] = df["ikp"].apply(
        lambda v: pd.Series(classify(v))
    )
    df["status_rawan"] = (df["kelas_ikp"] <= 3).astype(int)

    OUT_IKP.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["tahun", "jenis", "peringkat"]).to_csv(OUT_IKP, index=False)

    out = build_targets(df)
    cols = ["kode_kabkota", "nama_kabkota", "jenis", "kode_prov",
            "kode_prov_induk", "nama_prov_induk", "region", "tahun",
            "peringkat", "ikp", "ikp_z", "ikp_pct", "risk_norm",
            "kelas_ikp", "label_kelas", "status_rawan",
            *PILAR, "ikp_mean_tahun", "ikp_sd_tahun", "sumber_pdf"]
    out = out[[c for c in cols if c in out.columns]]
    out = out.sort_values(["tahun", "kode_kabkota"]).reset_index(drop=True)
    out.to_csv(OUT_TARGET, index=False)

    years = sorted(int(y) for y in out["tahun"].unique())
    print(f"Tersimpan: {OUT_IKP}")
    print(f"Tersimpan: {OUT_TARGET}")
    print(f"{len(out)} baris | {len(years)} tahun {years} | "
          f"{out['kode_kabkota'].nunique()} wilayah\n")

    print("Verifikasi standardisasi (rata ~0, SD ~1):")
    print(f"{'Tahun':>6} {'N':>5} {'rata z':>10} {'SD z':>7} {'min z':>7} {'maks z':>8}")
    for y, g in out.groupby("tahun"):
        print(f"{int(y):>6} {len(g):>5} {g['ikp_z'].mean():>10.6f} "
              f"{g['ikp_z'].std():>7.4f} {g['ikp_z'].min():>7.3f} "
              f"{g['ikp_z'].max():>8.3f}")

    print("\nDistribusi kelas prioritas per tahun (skala absolut FSVA):")
    tab = out.pivot_table(index="tahun", columns="kelas_ikp",
                          values="kode_kabkota", aggfunc="count").fillna(0).astype(int)
    print(tab.to_string())

    print("\nJumlah wilayah rawan (kelas 1-3) per tahun:")
    for y, g in out.groupby("tahun"):
        n = int(g["status_rawan"].sum())
        print(f"  {int(y)}: {n:>3} dari {len(g)} ({n / len(g) * 100:.1f}%)")

    print("\nPerbandingan daya uji dengan level provinsi:")
    prov = ROOT / "data" / "processed" / "target_provinsi.csv"
    if prov.exists():
        p = pd.read_csv(prov)
        print(f"  provinsi     : {len(p):>5} observasi, "
              f"{p['kode_prov'].nunique()} unit, {p['tahun'].nunique()} tahun")
    print(f"  kabupaten/kota: {len(out):>5} observasi, "
          f"{out['kode_kabkota'].nunique()} unit, {out['tahun'].nunique()} tahun")
    return 0


if __name__ == "__main__":
    sys.exit(main())
