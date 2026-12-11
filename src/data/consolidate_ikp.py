"""Gabungkan seluruh hasil ekstraksi IKP provinsi menjadi satu panel bersih.

Menyatukan keluaran beberapa jalur ekstraksi (regex pdfplumber dan dekoder
font CID), menyelesaikan konflik antar sumber, lalu melaporkan cakupan dan
konsistensi lintas tahun.

Jalankan:  python -m src.data.consolidate_ikp
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
REF = ROOT / "data" / "external" / "ref_provinsi.csv"

# Urutan prioritas sumber bila satu (tahun, provinsi) muncul lebih dari sekali.
# Publikasi khusus IKP lebih diutamakan daripada ringkasan statistik.
SOURCE_PRIORITY = {
    "ikp_2018.pdf": 0,
    "ikp_2019.pdf": 0,
    "ikp_2020.pdf": 0,
    "ikp_2022.pdf": 0,
    "fsva_2024_nasional.pdf": 1,
    "fsva_2018.pdf": 2,
    "fsva_2019.pdf": 2,
    "fsva_2020.pdf": 2,
    "statistik_ketahanan_pangan_2021.pdf": 3,
}

# Cut-off resmi FSVA (fsva.badanpangan.go.id)
CUTOFFS = [
    (45.59, 1, "Prioritas 1 - Sangat Rentan"),
    (53.43, 2, "Prioritas 2 - Rentan"),
    (61.48, 3, "Prioritas 3 - Agak Rentan"),
    (69.53, 4, "Prioritas 4 - Agak Tahan"),
    (77.36, 5, "Prioritas 5 - Tahan"),
    (float("inf"), 6, "Prioritas 6 - Sangat Tahan"),
]


def classify(ikp: float) -> tuple[int, str]:
    for threshold, kelas, label in CUTOFFS:
        if ikp < threshold:
            return kelas, label
    return 6, CUTOFFS[-1][2]


def load_sources() -> pd.DataFrame:
    frames = []
    for name in ("ikp_provinsi_long.csv", "ikp_provinsi_2020_2021.csv"):
        path = INTERIM / name
        if not path.exists():
            print(f"  (lewati, tidak ada) {name}")
            continue
        df = pd.read_csv(path)
        frames.append(df)
        print(f"  dimuat {name}: {len(df)} baris, tahun {sorted(df['tahun'].unique())}")

    # Berkas indikator tambahan hasil ekstraksi lain, bila ada
    for path in sorted(INTERIM.glob("ikp_provinsi_*.csv")):
        if path.name in {"ikp_provinsi_long.csv", "ikp_provinsi_2020_2021.csv"}:
            continue
        df = pd.read_csv(path)
        if {"kode_prov", "tahun", "ikp"}.issubset(df.columns):
            frames.append(df)
            print(f"  dimuat {path.name}: {len(df)} baris, tahun {sorted(df['tahun'].unique())}")

    if not frames:
        raise SystemExit("Tidak ada berkas sumber di data/interim/")
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    print("Memuat sumber:")
    df = load_sources()

    df = df.dropna(subset=["kode_prov", "tahun", "ikp"])
    df["kode_prov"] = df["kode_prov"].astype(int)
    df["tahun"] = df["tahun"].astype(int)
    df["prio"] = df.get("sumber_pdf", pd.Series("", index=df.index)).map(SOURCE_PRIORITY).fillna(9)

    # --- Deteksi konflik antar sumber sebelum dedup ---
    dup = df.groupby(["tahun", "kode_prov"])["ikp"].agg(["nunique", "min", "max"])
    conflict = dup[dup["nunique"] > 1]
    if not conflict.empty:
        conflict = conflict.assign(selisih=lambda d: (d["max"] - d["min"]).round(4))
        serious = conflict[conflict["selisih"] > 0.011]
        print(f"\n[!] {len(conflict)} pasangan (tahun, provinsi) punya >1 nilai; "
              f"{len(serious)} selisihnya > 0,01")
        if not serious.empty:
            print(serious.head(10).to_string())
    else:
        print("\nTidak ada konflik nilai antar sumber.")

    df = df.sort_values(["tahun", "kode_prov", "prio"])
    df = df.drop_duplicates(subset=["tahun", "kode_prov"], keep="first").drop(columns="prio")

    ref = pd.read_csv(REF)
    df["nama_prov"] = df["kode_prov"].map(ref.set_index("kode_prov")["nama_prov"])
    df["region"] = df["kode_prov"].map(ref.set_index("kode_prov")["region"])

    df[["kelas_ikp", "label_kelas"]] = df["ikp"].apply(
        lambda v: pd.Series(classify(v))
    )
    df["status_rawan"] = (df["kelas_ikp"] <= 3).astype(int)

    cols = ["kode_prov", "nama_prov", "region", "tahun", "peringkat", "ikp",
            "kelas_ikp", "label_kelas", "status_rawan", "sumber_pdf", "halaman"]
    df = df[[c for c in cols if c in df.columns]]
    df = df.sort_values(["tahun", "peringkat"]).reset_index(drop=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    dest = PROCESSED / "ikp_provinsi.csv"
    df.to_csv(dest, index=False)

    years = sorted(int(y) for y in df["tahun"].unique())
    print(f"\n{'=' * 74}")
    print(f"Tersimpan: {dest}")
    print(f"{len(df)} baris | {len(years)} tahun {years} | "
          f"{df['kode_prov'].nunique()} provinsi")

    print(f"\n{'Tahun':>6} {'N':>4} {'min':>7} {'maks':>7} {'rata':>7} {'rawan(K1-3)':>12}")
    for y, g in df.groupby("tahun"):
        print(f"{y:>6} {len(g):>4} {g['ikp'].min():>7.2f} {g['ikp'].max():>7.2f} "
              f"{g['ikp'].mean():>7.2f} {int(g['status_rawan'].sum()):>12}")

    missing = sorted(set(range(years[0], years[-1] + 1)) - set(years))
    if missing:
        print(f"\n[!] Tahun yang masih kosong: {missing}")

    # Konsistensi lintas waktu: lonjakan tidak wajar menandakan salah tabel.
    # Hanya dibandingkan antar tahun yang benar-benar berurutan.
    piv = df.pivot(index="kode_prov", columns="tahun", values="ikp")
    nama_by_kode = ref.set_index("kode_prov")["nama_prov"]
    anomali = []
    for a, b in zip(years, years[1:]):
        if b - a != 1:
            continue
        d = (piv[b] - piv[a]).abs().dropna()
        for kode, val in d[d > 15].items():
            anomali.append((nama_by_kode[kode], a, b, float(val)))

    if anomali:
        print(f"\n[!] {len(anomali)} perubahan IKP > 15 poin antar tahun berurutan "
              f"(periksa kemungkinan salah tabel):")
        for nama, a, b, val in anomali[:10]:
            print(f"    {nama}: {a}->{b} berubah {val:.2f} poin")
    else:
        print("\nTidak ada lonjakan IKP antar tahun berurutan yang mencurigakan.")

    gaps = [(a, b) for a, b in zip(years, years[1:]) if b - a != 1]
    if gaps:
        print(f"    (pemeriksaan dilewati untuk lompatan tahun: "
              f"{', '.join(f'{a}->{b}' for a, b in gaps)})")

    print("\n5 provinsi paling rawan pada tahun terakhir:")
    last = df[df["tahun"] == years[-1]].nsmallest(5, "ikp")
    print(last[["nama_prov", "ikp", "kelas_ikp", "label_kelas"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
