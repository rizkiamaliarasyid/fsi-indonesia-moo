"""Analisis explainability: SHAP, permutation importance, dan koefisien linear.

Tujuannya menjawab pertanyaan kebijakan "faktor apa yang paling menentukan
perubahan ketahanan pangan", bukan sekadar melaporkan akurasi.

Catatan interpretasi yang penting. Model dilatih pada **selisih**
Δ = IKP(t+1) − IKP(t), sehingga nilai SHAP menjelaskan pendorong *perubahan*
IKP, bukan pendorong level IKP. Membaca hasilnya sebagai penjelas level adalah
salah tafsir. Karena eksperimen menunjukkan perubahan IKP hampir tidak dapat
diprediksi dari fitur yang tersedia, besaran kontribusi di sini harus dibaca
sebagai **arah asosiasi yang lemah**, bukan hubungan sebab-akibat yang kuat.

Jalankan:  python -m src.models.explain
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.models import dataset as ds
from src.models.train import buat_model

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
SEED = 42

LABEL = {
    "ikp": "IKP tahun t",
    "ikp_lag1": "IKP t−1",
    "ikp_lag2": "IKP t−2",
    "ikp_delta1": "Perubahan IKP t−1→t",
    "ikp_pct_tahun": "Persentil IKP dalam tahun",
    "ketersediaan": "Indeks ketersediaan",
    "keterjangkauan": "Indeks keterjangkauan",
    "pemanfaatan": "Indeks pemanfaatan",
    "is_kota": "Wilayah kota",
    "angka_harapan_hidup": "Angka harapan hidup",
    "pangsa_pengeluaran_pangan_tinggi": "Pangsa pengeluaran pangan >65%",
    "penduduk_miskin": "Penduduk miskin (%)",
    "puso_padi": "Rasio puso padi (%)",
    "puso_jagung": "Rasio puso jagung (%)",
    "rasio_tenaga_kesehatan_kepadatan": "Rasio tenaga kesehatan",
    "rls_perempuan_15plus": "Lama sekolah perempuan 15+",
    "rt_tanpa_akses_air_bersih": "RT tanpa air bersih (%)",
    "rt_tanpa_akses_listrik": "RT tanpa listrik (%)",
    "stunting_balita": "Stunting balita (%)",
}


def label(c: str) -> str:
    if c.endswith("_kosong"):
        return f"[penanda kosong] {LABEL.get(c[:-7], c[:-7])}"
    return LABEL.get(c, c)


def analisis(level: str) -> pd.DataFrame:
    data = ds.build(level)
    X = data.X.to_numpy(dtype=float)
    y = data.y.to_numpy(dtype=float)
    anchor = X[:, data.feature_names.index("ikp")]
    delta = y - anchor
    nama = data.feature_names

    print(f"\n{'=' * 74}\n{level}: {len(data)} observasi, {len(nama)} fitur")
    print(f"{'=' * 74}")

    imp = SimpleImputer(strategy="median")
    Xi = imp.fit_transform(X)

    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                               n_jobs=-1, random_state=SEED)
    rf.fit(Xi, delta)

    baris: list[dict] = []

    try:
        import shap
        expl = shap.TreeExplainer(rf)
        sv = expl.shap_values(Xi, check_additivity=False)
        mean_abs = np.abs(sv).mean(axis=0)
        # Arah asosiasi: korelasi nilai fitur dengan nilai SHAP-nya
        arah = [float(np.corrcoef(Xi[:, j], sv[:, j])[0, 1])
                if np.std(Xi[:, j]) > 0 else 0.0 for j in range(len(nama))]
        np.save(TABLES / f"shap_values_{level}.npy", sv)
        np.save(TABLES / f"shap_X_{level}.npy", Xi)
        print(f"  SHAP tersimpan: results/tables/shap_values_{level}.npy")
    except ImportError:
        mean_abs = rf.feature_importances_
        arah = [0.0] * len(nama)
        print("  (shap tidak terpasang; memakai impurity importance)")

    perm = permutation_importance(rf, Xi, delta, n_repeats=10,
                                  random_state=SEED, n_jobs=-1)

    for j, c in enumerate(nama):
        baris.append({
            "fitur": c, "label": label(c),
            "shap_mean_abs": float(mean_abs[j]),
            "arah_asosiasi": arah[j],
            "perm_importance": float(perm.importances_mean[j]),
            "perm_std": float(perm.importances_std[j]),
        })

    df = pd.DataFrame(baris).sort_values("shap_mean_abs", ascending=False)
    df["shap_share_persen"] = (df["shap_mean_abs"] /
                               df["shap_mean_abs"].sum() * 100).round(2)

    print("\n  Sepuluh fitur paling berpengaruh pada PERUBAHAN IKP:")
    print(df.head(10)[["label", "shap_mean_abs", "shap_share_persen",
                       "arah_asosiasi", "perm_importance"]]
          .round(4).to_string(index=False))

    df.round(6).to_csv(TABLES / f"tab9_shap_{level}.csv", index=False)
    print(f"  tersimpan: results/tables/tab9_shap_{level}.csv")
    return df


def koefisien_linear(level: str) -> pd.DataFrame:
    """Koefisien model pemenang (ElasticNet/Ridge) pada skala terstandardisasi."""
    data = ds.build(level)
    X = data.X.to_numpy(dtype=float)
    y = data.y.to_numpy(dtype=float)
    anchor = X[:, data.feature_names.index("ikp")]

    pipe: Pipeline = buat_model()["elasticnet"]
    pipe.fit(X, y - anchor)
    koef = pipe.named_steps["model"].coef_

    df = pd.DataFrame({
        "fitur": data.feature_names,
        "label": [label(c) for c in data.feature_names],
        "koefisien": koef,
        "abs_koefisien": np.abs(koef),
    }).sort_values("abs_koefisien", ascending=False)
    df.round(6).to_csv(TABLES / f"tab9b_koefisien_{level}.csv", index=False)
    print(f"\n  Koefisien ElasticNet (fitur terstandardisasi), 8 terbesar:")
    print(df.head(8)[["label", "koefisien"]].round(4).to_string(index=False))
    return df


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    for lv in ("kabkota", "provinsi"):
        analisis(lv)
        koefisien_linear(lv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
