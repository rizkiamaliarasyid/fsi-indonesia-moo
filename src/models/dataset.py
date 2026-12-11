"""Konstruksi dataset supervised dari panel, dengan desain forecasting t -> t+1.

Prinsip yang dijaga modul ini:

1. **Tidak ada kebocoran target.** Sub-indeks pilar dan indikator penyusun IKP
   adalah komponen pembentuk IKP pada tahun yang sama. Karena itu seluruh
   fitur diambil dari tahun *t* sedangkan target diambil dari tahun *t+1*.
   Fitur tahun *t+1* tidak pernah menyentuh baris pelatihan.
2. **Lag dihitung dalam grup wilayah.** Pergeseran nilai dilakukan per unit
   setelah pengurutan tahun sehingga tidak ada kebocoran antarwilayah.
3. **Baris tanpa target dibuang.** Tahun terakhir tidak punya *t+1*.

Dipakai oleh `src/models/train.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

PILAR = ["ketersediaan", "keterjangkauan", "pemanfaatan"]
IND_PROV = [
    "angka_harapan_hidup", "pangsa_pengeluaran_pangan_tinggi", "penduduk_miskin",
    "puso_padi", "puso_jagung", "rasio_tenaga_kesehatan_kepadatan",
    "rls_perempuan_15plus", "rt_tanpa_akses_air_bersih",
    "rt_tanpa_akses_listrik", "stunting_balita",
]


@dataclass
class Dataset:
    """Matriks fitur, target, dan metadata untuk satu level analisis."""

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    feature_names: list[str]
    level: str

    def __len__(self) -> int:
        return len(self.X)

    def __repr__(self) -> str:  # pragma: no cover
        th = sorted(self.meta["tahun_fitur"].unique())
        return (f"Dataset({self.level}, n={len(self)}, p={len(self.feature_names)}, "
                f"tahun_fitur={th})")


def _tambah_lag(df: pd.DataFrame, id_col: str, kolom: list[str],
                lags: tuple[int, ...]) -> pd.DataFrame:
    out = df.sort_values([id_col, "tahun"]).copy()
    for c in kolom:
        if c not in out.columns:
            continue
        for l in lags:
            out[f"{c}_lag{l}"] = out.groupby(id_col)[c].shift(l)
    return out


def build(level: str, horizon: int = 1,
          lags: tuple[int, ...] = (1, 2)) -> Dataset:
    """Bangun dataset supervised untuk level 'kabkota' atau 'provinsi'."""
    if level == "kabkota":
        path, id_col = PROCESSED / "panel_kabkota.csv", "kode_kabkota"
        kandidat = PILAR
    elif level == "provinsi":
        path, id_col = PROCESSED / "panel_provinsi.csv", "kode_prov"
        kandidat = IND_PROV
    else:
        raise ValueError("level harus 'kabkota' atau 'provinsi'")

    if not path.exists():
        raise FileNotFoundError(f"Panel tidak ditemukan: {path}")

    df = pd.read_csv(path).sort_values([id_col, "tahun"]).reset_index(drop=True)

    # Target masa depan: IKP tahun t+horizon
    df["y"] = df.groupby(id_col)["ikp"].shift(-horizon)
    df["tahun_target"] = df["tahun"] + horizon

    # Riwayat IKP sebagai fitur autoregresif
    df = _tambah_lag(df, id_col, ["ikp"], lags)
    df["ikp_delta1"] = df["ikp"] - df["ikp_lag1"]

    fitur = ["ikp"] + [f"ikp_lag{l}" for l in lags] + ["ikp_delta1"]
    fitur += [c for c in kandidat if c in df.columns]

    if "jenis" in df.columns:
        df["is_kota"] = (df["jenis"] == "Kota").astype(int)
        fitur.append("is_kota")

    # Posisi relatif dalam tahunnya: membuat model peka pada peringkat, bukan
    # hanya level absolut yang bergeser akibat revisi metodologi.
    df["ikp_pct_tahun"] = df.groupby("tahun")["ikp"].rank(pct=True)
    fitur.append("ikp_pct_tahun")

    kerja = df.dropna(subset=["y"]).copy()

    # Fitur inti autoregresif wajib ada; sisanya boleh kosong dan diimputasi
    # DI DALAM pipeline (fit hanya pada fold latih) agar tidak bocor.
    inti = ["ikp", "ikp_lag1"]
    kerja = kerja.dropna(subset=inti)

    fitur = [c for c in fitur if kerja[c].notna().any()]

    # Penanda nilai kosong. `ketersediaan` kosong untuk seluruh kota bukan
    # karena data hilang, melainkan karena pilar itu memang tidak berlaku bagi
    # wilayah kota. Penanda eksplisit mencegah model memperlakukan hasil
    # imputasi sebagai pengukuran nyata.
    penanda = []
    for c in fitur:
        if kerja[c].isna().any():
            nama = f"{c}_kosong"
            kerja[nama] = kerja[c].isna().astype(int)
            penanda.append(nama)
    fitur = fitur + penanda

    nama_col = "nama_kabkota" if level == "kabkota" else "nama_prov"
    meta_cols = [id_col, nama_col, "tahun", "tahun_target", "ikp"]
    if "kode_prov_induk" in kerja.columns:
        meta_cols.append("kode_prov_induk")
    if "region" in kerja.columns:
        meta_cols.append("region")

    meta = kerja[meta_cols].rename(columns={"tahun": "tahun_fitur",
                                            "ikp": "ikp_t"}).reset_index(drop=True)
    return Dataset(
        X=kerja[fitur].reset_index(drop=True),
        y=kerja["y"].reset_index(drop=True),
        meta=meta,
        feature_names=list(fitur),
        level=level,
    )


def ringkas(ds: Dataset) -> str:
    baris = [f"{ds.level}: {len(ds)} observasi, {len(ds.feature_names)} fitur"]
    for t, g in ds.meta.groupby("tahun_fitur"):
        baris.append(f"    fitur {int(t)} -> IKP {int(t) + 1}: {len(g)} unit")
    return "\n".join(baris)


if __name__ == "__main__":  # pragma: no cover
    for lv in ("kabkota", "provinsi"):
        try:
            d = build(lv)
            print(ringkas(d))
            print(f"    fitur: {d.feature_names}\n")
        except FileNotFoundError as e:
            print(f"{lv}: {e}")
