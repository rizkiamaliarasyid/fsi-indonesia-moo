"""Rakit panel provinsi: target IKP + seluruh indikator yang tersedia.

Menggabungkan `data/processed/target_provinsi.csv` dengan tabel-tabel
indikator hasil ekstraksi di `data/interim/*_provinsi.csv`, lalu melaporkan
kelengkapan data per variabel dan per tahun.

Jalankan:  python -m src.data.build_panel
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TARGET = PROCESSED / "target_provinsi.csv"
OUT = PROCESSED / "panel_provinsi.csv"

# Berkas interim yang BUKAN tabel indikator
SKIP = {"ikp_provinsi_long.csv", "ikp_provinsi_2020_2021.csv"}

# Indikator penyusun IKP (hati-hati: memakai ini sebagai fitur untuk
# memprediksi IKP pada tahun yang sama = target leakage).
# Lihat docs/data-dictionary.md bagian 5.
CONSTITUENT = {
    "penduduk_miskin",
    "pangsa_pengeluaran_pangan_tinggi",
    "rt_tanpa_akses_listrik",
    "rt_tanpa_akses_air_bersih",
    "rls_perempuan_15plus",
    "rasio_tenaga_kesehatan_kepadatan",
    "stunting_balita",
    "angka_harapan_hidup",
}
EXOGENOUS = {"puso_padi", "puso_jagung"}


def load_indicators() -> tuple[pd.DataFrame, list[str]]:
    frames = []
    names = []
    for path in sorted(INTERIM.glob("*_provinsi.csv")):
        if path.name in SKIP:
            continue
        df = pd.read_csv(path)
        if not {"kode_prov", "tahun", "nilai"}.issubset(df.columns):
            print(f"  (lewati, kolom tidak sesuai) {path.name}")
            continue
        name = path.stem.removesuffix("_provinsi")
        df = df[["kode_prov", "tahun", "nilai"]].rename(columns={"nilai": name})
        df = df.drop_duplicates(subset=["kode_prov", "tahun"])
        frames.append(df)
        names.append(name)
        years = sorted(df["tahun"].unique())
        print(f"  {name:<36} {len(df):>4} baris  tahun {years[0]}-{years[-1]}")

    if not frames:
        raise SystemExit("Tidak ada tabel indikator ditemukan.")

    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on=["kode_prov", "tahun"], how="outer")
    return merged, names


# Indikator yang bersifat ADITIF (jumlah/luasan absolut) — digabung dengan
# penjumlahan saat agregasi pemekaran wilayah. Sisanya berupa rasio/persentase
# dan digabung dengan rata-rata.
#
# CATATAN: `puso_padi`/`puso_jagung` PERNAH diklasifikasikan aditif karena kamus
# data menyebut satuannya hektar. Verifikasi ke sumber (FSVA Nasional 2024
# Tabel 8.3) menunjukkan keduanya adalah **rasio area puso terhadap luas tanam
# dalam persen** — baris "Jumlah" pada tabel bernilai 0,59 sementara provinsi
# berkisar 0–124, jadi jelas bukan penjumlahan. Menjumlahkan persentase saat
# agregasi wilayah menghasilkan nilai yang tidak bermakna.
ADDITIVE: set[str] = set()


def _sum_keep_na(s: pd.Series) -> float:
    """Penjumlahan yang mempertahankan NaN bila seluruh nilai kosong.

    `Series.sum()` bawaan mengembalikan 0.0 untuk grup yang seluruhnya NaN.
    Pada panel ini perilaku tersebut memalsukan data: tahun tanpa data puso
    akan tampak seolah-olah luas puso benar-benar nol. `min_count=1`
    memastikan grup kosong tetap NaN sehingga terdeteksi sebagai missing.
    """
    return s.sum(min_count=1)


def merge_papua(df: pd.DataFrame, names: list[str], ref_path: Path) -> pd.DataFrame:
    """Agregasi balik provinsi hasil pemekaran Papua 2022 ke provinsi induk.

    FSVA melaporkan 38 provinsi untuk tahun 2023, sedangkan seri IKP dan
    seluruh tahun lain memakai 34 provinsi. Agar panel seimbang, provinsi
    pemekaran (92, 93, 95, 96) dikembalikan ke induknya (91 dan 94).

    Variabel luasan dijumlahkan; variabel rasio/persentase dirata-ratakan.

    KETERBATASAN: rata-rata tidak dibobot populasi karena data populasi
    per provinsi belum tersedia pada tahap ini. Bila data populasi sudah
    masuk, ganti dengan rata-rata terbobot. Wajib dicatat di Limitations.
    """
    ref = pd.read_csv(ref_path)
    induk = ref.set_index("kode_prov")["prov_induk"].to_dict()

    df = df.copy()
    df["kode_induk"] = df["kode_prov"].map(induk).fillna(df["kode_prov"]).astype(int)

    pemekaran = df[df["kode_prov"] != df["kode_induk"]]
    if pemekaran.empty:
        return df.drop(columns="kode_induk")

    affected = sorted(pemekaran[["kode_prov", "tahun"]]
                      .drop_duplicates()["tahun"].unique().astype(int))
    print(f"\n  Agregasi pemekaran Papua pada tahun: {affected}")
    print(f"  Provinsi digabung: {sorted(pemekaran['kode_prov'].unique().tolist())}")

    agg = {}
    for c in names:
        if c in df.columns:
            agg[c] = _sum_keep_na if c in ADDITIVE else "mean"

    keep_cols = [c for c in df.columns
                 if c not in names and c not in {"kode_prov", "kode_induk"}]
    other = {c: "first" for c in keep_cols if c not in {"tahun"}}

    merged = (df.groupby(["kode_induk", "tahun"], as_index=False)
                .agg({**agg, **other}))
    merged = merged.rename(columns={"kode_induk": "kode_prov"})

    # Nama provinsi dipulihkan dari referensi agar tidak terbawa nama anak
    nama = ref.set_index("kode_prov")["nama_prov"]
    region = ref.set_index("kode_prov")["region"]
    merged["nama_prov"] = merged["kode_prov"].map(nama)
    merged["region"] = merged["kode_prov"].map(region)
    return merged


RANGES = {
    "pangsa_pengeluaran_pangan_tinggi": (0.0, 100.0),
    "penduduk_miskin": (0.0, 100.0),
    "rt_tanpa_akses_air_bersih": (0.0, 100.0),
    "rt_tanpa_akses_listrik": (0.0, 100.0),
    "stunting_balita": (0.0, 100.0),
    "puso_padi": (0.0, 100.0),
    "puso_jagung": (0.0, 100.0),
    "angka_harapan_hidup": (50.0, 85.0),
    "rls_perempuan_15plus": (0.0, 18.0),
    "ikp": (0.0, 100.0),
}


def integrity_report(panel: pd.DataFrame, names: list[str], ref_path: Path) -> int:
    """Uji integritas panel. Mengembalikan jumlah temuan.

    Menangkap tiga kelas kesalahan yang pernah lolos tanpa terdeteksi:
    duplikasi kunci, blok tahun yang seluruhnya nol (gejala NaN yang
    diam-diam berubah menjadi 0 saat agregasi), dan nilai di luar rentang
    yang mungkin secara definisi.
    """
    print(f"\n{'=' * 78}\nUJI INTEGRITAS\n{'=' * 78}")
    findings = 0

    dup = panel[panel.duplicated(["kode_prov", "tahun"], keep=False)]
    if len(dup):
        findings += 1
        print(f"  [GAGAL] {len(dup)} baris duplikat pada (kode_prov, tahun)")
    else:
        print("  [OK]    tidak ada duplikasi (kode_prov, tahun)")

    ref = pd.read_csv(ref_path)
    induk = set(ref.loc[ref["kode_prov"] == ref["prov_induk"], "kode_prov"])
    asing = sorted(set(panel["kode_prov"]) - induk)
    if asing:
        findings += 1
        print(f"  [GAGAL] kode provinsi di luar 34 provinsi induk: {asing}")
    else:
        print(f"  [OK]    seluruh {panel['kode_prov'].nunique()} kode provinsi "
              "ada di daftar provinsi induk")

    nol = []
    for col in names:
        if col not in panel.columns:
            continue
        for tahun, g in panel.groupby("tahun"):
            s = g[col]
            if s.notna().all() and (s == 0).all():
                nol.append(f"{col}@{int(tahun)}")
    if nol:
        findings += 1
        print(f"  [GAGAL] blok seluruhnya nol (curiga NaN jadi 0): {', '.join(nol)}")
    else:
        print("  [OK]    tidak ada variabel-tahun yang seluruhnya bernilai nol")

    luar = []
    for col, (lo, hi) in RANGES.items():
        if col not in panel.columns:
            continue
        bad = panel[(panel[col] < lo) | (panel[col] > hi)]
        for _, r in bad.iterrows():
            luar.append(f"{col} {r['nama_prov']} {int(r['tahun'])} = {r[col]:g} "
                        f"(wajar {lo:g}-{hi:g})")
    if luar:
        findings += 1
        print(f"  [PERIKSA] {len(luar)} nilai di luar rentang wajar:")
        for item in luar:
            print(f"            {item}")
        print("            Verifikasi ke PDF sumber; bila nilai memang demikian,")
        print("            tangani di tahap outlier (winsorization) dan catat di Limitations.")
    else:
        print("  [OK]    seluruh nilai berada dalam rentang wajar")

    return findings


def main() -> int:
    if not TARGET.exists():
        print(f"Target tidak ditemukan: {TARGET}. Jalankan src.features.build_target lebih dulu.")
        return 1

    print("Memuat tabel indikator:")
    ind, names = load_indicators()

    target = pd.read_csv(TARGET)
    panel = target.merge(ind, on=["kode_prov", "tahun"], how="outer")

    ref_path = ROOT / "data" / "external" / "ref_provinsi.csv"
    panel = merge_papua(panel, names, ref_path)

    panel = panel.sort_values(["kode_prov", "tahun"]).reset_index(drop=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT, index=False)

    years = sorted(panel["tahun"].dropna().unique().astype(int))
    print(f"\n{'=' * 78}")
    print(f"Tersimpan: {OUT}")
    print(f"{len(panel)} baris | {len(years)} tahun {years} | "
          f"{panel['kode_prov'].nunique()} provinsi | {len(names)} indikator")

    integrity_report(panel, names, ref_path)

    print(f"\n{'=' * 78}\nKELENGKAPAN DATA PER VARIABEL\n{'=' * 78}")
    print(f"{'Variabel':<38} {'terisi':>7} {'%':>7} {'tahun tersedia'}")
    for col in ["ikp"] + names:
        if col not in panel.columns:
            continue
        s = panel[col]
        yrs = sorted(panel.loc[s.notna(), "tahun"].dropna().unique().astype(int))
        kind = ""
        if col in CONSTITUENT:
            kind = " [penyusun IKP]"
        elif col in EXOGENOUS:
            kind = " [eksogen]"
        span = f"{yrs[0]}-{yrs[-1]}" if yrs else "-"
        print(f"{col + kind:<38} {s.notna().sum():>7} "
              f"{s.notna().mean() * 100:>6.1f}% {span}")

    print(f"\n{'=' * 78}\nKELENGKAPAN PER TAHUN\n{'=' * 78}")
    feat_cols = [c for c in names if c in panel.columns]
    print(f"{'Tahun':>6} {'N prov':>7} {'IKP':>6} {'indikator terisi (dari '}{len(feat_cols)})")
    for y, g in panel.groupby("tahun"):
        n_ikp = int(g["ikp"].notna().sum())
        filled = int(sum(g[c].notna().any() for c in feat_cols))
        print(f"{int(y):>6} {len(g):>7} {n_ikp:>6}   {filled}")

    # Tahun beririsan: hanya tahun dengan target DAN fitur yang bisa dipakai model
    usable = panel.dropna(subset=["ikp"])
    usable = usable[usable[feat_cols].notna().any(axis=1)]
    uy = sorted(usable["tahun"].unique().astype(int))
    print(f"\n{'=' * 78}\nIRISAN SIAP MODEL\n{'=' * 78}")
    print(f"  Tahun dengan target DAN minimal satu fitur: {uy}")
    print(f"  Jumlah observasi: {len(usable)}")

    full = panel.dropna(subset=["ikp"] + feat_cols)
    fy = sorted(full["tahun"].unique().astype(int)) if len(full) else []
    print(f"  Observasi lengkap tanpa missing sama sekali: {len(full)} "
          f"pada tahun {fy}")

    # Desain forecasting: fitur tahun t -> IKP tahun t+1
    print(f"\n{'=' * 78}\nDESAIN FORECASTING (fitur t -> IKP t+1)\n{'=' * 78}")
    feat_years = sorted(panel.loc[panel[feat_cols].notna().all(axis=1), "tahun"]
                        .dropna().unique().astype(int))
    ikp_years = sorted(panel.loc[panel["ikp"].notna(), "tahun"]
                       .dropna().unique().astype(int))
    pairs = [(t, t + 1) for t in feat_years if (t + 1) in ikp_years]
    for t, t1 in pairs:
        n = int(panel[panel["tahun"] == t][feat_cols].notna().all(axis=1).sum())
        print(f"  fitur {t} -> IKP {t1}   ({n} provinsi)")
    if pairs:
        print(f"\n  {len(pairs) - 1} pasangan untuk latih/validasi, "
              f"1 pasangan terakhir sebagai uji held-out: "
              f"fitur {pairs[-1][0]} -> IKP {pairs[-1][1]}")
        print("  Uji held-out ini kuat karena target 2024 berasal dari dokumen")
        print("  yang sepenuhnya terpisah (FSVA 2024 Nasional).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
