"""Skema validasi temporal untuk data panel provinsi x tahun.

Penggunaan random K-fold pada data panel adalah kesalahan metodologis yang
umum dan hampir selalu ditandai reviewer sebagai data leakage: observasi
provinsi yang sama pada tahun berdekatan sangat berkorelasi, sehingga fold
acak membocorkan informasi masa depan ke dalam training.

Modul ini menyediakan pembagian *rolling-origin* (expanding window) berbasis
tahun, sehingga model selalu dilatih hanya pada masa lalu.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Satu fold temporal."""

    train_years: tuple[int, ...]
    test_year: int
    train_idx: np.ndarray
    test_idx: np.ndarray

    def __repr__(self) -> str:  # pragma: no cover - representasi manusiawi
        return (
            f"TemporalSplit(train={self.train_years[0]}-{self.train_years[-1]}, "
            f"test={self.test_year}, n_train={self.train_idx.size}, n_test={self.test_idx.size})"
        )


class RollingOriginSplitter:
    """Expanding-window split berbasis kolom tahun.

    Parameters
    ----------
    year_col:
        Nama kolom tahun.
    initial_train_years:
        Jumlah tahun minimum pada fold pertama.
    horizon:
        Jarak tahun antara akhir periode training dan tahun uji.
        ``horizon=1`` berarti melatih hingga tahun *t* dan menguji pada *t+1*.
    max_train_years:
        Bila diisi, gunakan sliding window (bukan expanding) dengan panjang ini.
    """

    def __init__(
        self,
        year_col: str = "tahun",
        initial_train_years: int = 4,
        horizon: int = 1,
        max_train_years: int | None = None,
    ) -> None:
        if initial_train_years < 1:
            raise ValueError("initial_train_years harus >= 1")
        if horizon < 1:
            raise ValueError("horizon harus >= 1")
        self.year_col = year_col
        self.initial_train_years = initial_train_years
        self.horizon = horizon
        self.max_train_years = max_train_years

    def split(self, df: pd.DataFrame) -> Iterator[TemporalSplit]:
        if self.year_col not in df.columns:
            raise KeyError(f"Kolom '{self.year_col}' tidak ada di DataFrame")

        years = np.sort(df[self.year_col].unique())
        positions = np.arange(len(df))

        for i in range(self.initial_train_years, len(years) - self.horizon + 1):
            train_years = years[:i]
            if self.max_train_years is not None:
                train_years = train_years[-self.max_train_years :]
            test_year = years[i + self.horizon - 1]

            train_mask = df[self.year_col].isin(train_years).to_numpy()
            test_mask = (df[self.year_col] == test_year).to_numpy()
            if not test_mask.any():
                continue

            yield TemporalSplit(
                train_years=tuple(int(y) for y in train_years),
                test_year=int(test_year),
                train_idx=positions[train_mask],
                test_idx=positions[test_mask],
            )

    def get_n_splits(self, df: pd.DataFrame) -> int:
        return sum(1 for _ in self.split(df))


def make_lag_features(
    df: pd.DataFrame,
    group_col: str = "kode_prov",
    year_col: str = "tahun",
    cols: list[str] | None = None,
    lags: tuple[int, ...] = (1, 2),
) -> pd.DataFrame:
    """Tambahkan fitur lag per provinsi.

    Lag dihitung dalam grup provinsi setelah pengurutan tahun, sehingga tidak
    ada kebocoran antarprovinsi.
    """
    out = df.sort_values([group_col, year_col]).copy()
    cols = cols or [c for c in out.columns if c not in {group_col, year_col}]
    for col in cols:
        for lag in lags:
            out[f"{col}_lag{lag}"] = out.groupby(group_col)[col].shift(lag)
    return out


def make_forecast_target(
    df: pd.DataFrame,
    target_col: str,
    group_col: str = "kode_prov",
    year_col: str = "tahun",
    horizon: int = 1,
) -> pd.DataFrame:
    """Bentuk target *t+horizon* sehingga fitur tahun t memprediksi masa depan.

    Menghasilkan kolom ``{target_col}_t{horizon}``. Baris tanpa target
    (tahun terakhir) tetap dipertahankan agar dapat dipakai untuk inferensi.
    """
    out = df.sort_values([group_col, year_col]).copy()
    out[f"{target_col}_t{horizon}"] = out.groupby(group_col)[target_col].shift(-horizon)
    return out
