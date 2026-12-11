"""Pelatihan dan evaluasi model prediksi IKP dengan validasi temporal.

Desain eksperimen mengikuti `docs/roadmap.md` §3.1:

| Eksperimen | Latih | Uji | Pertanyaan |
|---|---|---|---|
| E1 | Kab/kota | Kab/kota (fold temporal) | Performa dasar |
| E2 | Kab/kota | Provinsi (agregasi prediksi) | Apakah model transferabel lintas skala? |
| E3 | Provinsi | Provinsi | Apakah melatih langsung di provinsi lebih baik? |

Tiga keputusan metodologis yang menentukan kredibilitas hasil:

1. **Rolling-origin, bukan K-fold acak.** Pada data panel, fold acak
   menempatkan tahun masa depan dari wilayah yang sama di data latih —
   kebocoran yang hampir selalu ditandai reviewer.
2. **Seluruh praproses berada di dalam pipeline.** Imputer dan scaler
   di-*fit* hanya pada fold latih, sehingga statistik data uji tidak pernah
   bocor ke pelatihan.
3. **Baseline persistence wajib.** Tanpa pembanding naif (IKP tahun depan =
   IKP tahun ini), nilai R² yang tinggi pada deret yang sangat autokorelasi
   tidak membuktikan apa pun.

Jalankan:  python -m src.models.train
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.evaluation.stats import (average_ranks, critical_difference,
                                  friedman_test, skill_score,
                                  wilcoxon_pairwise)
from src.features.temporal_cv import RollingOriginSplitter
from src.models import dataset as ds

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"
SEED = 42

try:
    from xgboost import XGBRegressor
    ADA_XGB = True
except ImportError:  # pragma: no cover
    ADA_XGB = False

try:
    from lightgbm import LGBMRegressor
    ADA_LGB = True
except ImportError:  # pragma: no cover
    ADA_LGB = False


def _num_pipeline(model, scale: bool = False) -> Pipeline:
    langkah = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        langkah.append(("scaler", StandardScaler()))
    langkah.append(("model", model))
    return Pipeline(langkah)


def buat_model(seed: int = SEED) -> dict[str, Pipeline]:
    """Kumpulan model pembanding. Kunci dipakai sebagai nama kolom hasil."""
    m: dict[str, Pipeline] = {
        "ridge": _num_pipeline(Ridge(alpha=1.0, random_state=seed), scale=True),
        "elasticnet": _num_pipeline(
            ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=seed),
            scale=True),
        "svr": _num_pipeline(SVR(kernel="rbf", C=10.0, epsilon=0.5), scale=True),
        "mlp": _num_pipeline(
            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1500,
                         early_stopping=True, random_state=seed), scale=True),
        "random_forest": _num_pipeline(
            RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                  n_jobs=-1, random_state=seed)),
    }
    if ADA_XGB:
        m["xgboost"] = _num_pipeline(
            XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8,
                         reg_lambda=1.0, n_jobs=-1, random_state=seed,
                         verbosity=0))
    if ADA_LGB:
        m["lightgbm"] = _num_pipeline(
            LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                          subsample=0.8, colsample_bytree=0.8,
                          min_child_samples=10, n_jobs=-1, random_state=seed,
                          verbose=-1))
    return m


def metrik(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = y - p
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err / np.where(y == 0, np.nan, y))) * 100)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}


@dataclass
class HasilFold:
    fold: int
    tahun_uji: int
    n_train: int
    n_test: int
    pred: pd.DataFrame       # satu kolom per model + kolom y
    metrik: pd.DataFrame     # satu baris per model


def jalankan_cv(data: ds.Dataset, initial_train_years: int = 2,
                seed: int = SEED, diam: bool = False) -> list[HasilFold]:
    """Rolling-origin CV; mengembalikan prediksi dan metrik per fold.

    **Model mempelajari selisih, bukan level.** Target yang dipelajari adalah
    Δ = IKP(t+1) − IKP(t), lalu prediksi akhir disusun kembali sebagai
    IKP(t) + Δ̂. Alasannya metodologis, bukan kosmetik: IKP sangat
    autokorelasi (ρ ≈ 0,98), dan model berbasis pohon **tidak dapat
    mengekstrapolasi** di luar rentang nilai latih. Melatih pohon pada level
    membuatnya kalah dari tebakan naif. Dalam formulasi selisih, seluruh model
    mengerjakan bagian yang benar-benar sulit — memperkirakan perubahan —
    sementara baseline persistence setara dengan menebak Δ = 0. Perbandingan
    menjadi adil dan metrik tidak digelembungkan oleh autokorelasi.
    """
    meta = data.meta.reset_index(drop=True)
    splitter = RollingOriginSplitter(year_col="tahun_fitur",
                                     initial_train_years=initial_train_years,
                                     horizon=1)
    X, y = data.X.to_numpy(dtype=float), data.y.to_numpy(dtype=float)
    idx_ikp = data.feature_names.index("ikp")
    anchor = X[:, idx_ikp]          # IKP tahun t
    delta = y - anchor              # target yang dipelajari

    hasil: list[HasilFold] = []
    for k, sp in enumerate(splitter.split(meta), start=1):
        tr, te = sp.train_idx, sp.test_idx
        pred = {"y": y[te], "ikp_t": anchor[te], "persistence": anchor[te]}

        for nama, model in buat_model(seed).items():
            t0 = time.time()
            model.fit(X[tr], delta[tr])
            pred[nama] = anchor[te] + model.predict(X[te])
            if not diam:
                print(f"      {nama:<14} {time.time() - t0:>5.1f}s", flush=True)

        dfp = pd.DataFrame(pred)
        baris = []
        for nama in dfp.columns.drop(["y", "ikp_t"]):
            m = metrik(dfp["y"].to_numpy(), dfp[nama].to_numpy())
            m["skill_vs_persistence"] = skill_score(
                dfp["y"], dfp[nama], dfp["persistence"], "rmse")
            # R2 pada skala perubahan: ukuran jujur tentang seberapa banyak
            # variasi PERUBAHAN IKP yang benar-benar dijelaskan model.
            m["r2_delta"] = metrik(
                (dfp["y"] - dfp["ikp_t"]).to_numpy(),
                (dfp[nama] - dfp["ikp_t"]).to_numpy())["r2"]
            baris.append({"model": nama, **m})

        hasil.append(HasilFold(
            fold=k, tahun_uji=sp.test_year, n_train=tr.size, n_test=te.size,
            pred=pd.concat([meta.loc[te].reset_index(drop=True), dfp], axis=1),
            metrik=pd.DataFrame(baris).assign(fold=k, tahun_uji=sp.test_year),
        ))
        if not diam:
            print(f"    fold {k}: latih {sorted(set(meta.loc[tr, 'tahun_fitur']))} "
                  f"-> uji {sp.test_year} (n={te.size})")
    return hasil


def uji_statistik(pred_all: pd.DataFrame, models: list[str]) -> dict:
    """Uji signifikansi berbasis galat kuadrat per observasi.

    Blok uji adalah **observasi wilayah-tahun**, bukan fold. Dengan hanya 2-3
    fold temporal, uji Wilcoxon berkoreksi Holm secara matematis tidak dapat
    mencapai p < 0,05 (p minimum 2/2^n). Memakai galat berpasangan pada
    observasi yang sama mempertahankan sifat berpasangan sekaligus memberi
    daya uji yang memadai.
    """
    galat = pd.DataFrame(
        {m: (pred_all["y"] - pred_all[m]) ** 2 for m in models})

    fried = friedman_test(galat)
    cd = critical_difference(len(models), len(galat))
    wil = wilcoxon_pairwise(galat, baseline="persistence")
    ranks = average_ranks(galat)

    return {
        "friedman": fried,
        "critical_difference": cd,
        "mean_ranks": ranks.to_dict(),
        "wilcoxon_vs_persistence": wil.to_dict(orient="records"),
        "n_blok": int(len(galat)),
    }


def agregasi_ke_provinsi(pred: pd.DataFrame, kolom: str) -> pd.DataFrame:
    """Agregasi prediksi kab/kota menjadi nilai provinsi (rata-rata).

    KETERBATASAN: rata-rata tidak dibobot populasi karena data populasi per
    wilayah belum tersedia. Ini menimbulkan *Modifiable Areal Unit Problem*
    dan wajib dicantumkan pada bagian Limitations.
    """
    g = (pred.groupby(["kode_prov_induk", "tahun_target"])[kolom]
         .mean().reset_index().rename(columns={kolom: "pred_agregat"}))
    return g


def simpan(nama: str, obj) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / nama
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(path, index=False)
    else:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"  tersimpan: {path.relative_to(ROOT)}")


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ringkasan: dict = {}

    # ---------------- E1: kab/kota -> kab/kota ----------------
    print("=" * 74)
    print("E1  Latih kab/kota -> uji kab/kota (fold temporal)")
    print("=" * 74)
    d_kk = ds.build("kabkota")
    print(ds.ringkas(d_kk))
    fold_kk = jalankan_cv(d_kk, initial_train_years=2)

    pred_kk = pd.concat([f.pred for f in fold_kk], ignore_index=True)
    met_kk = pd.concat([f.metrik for f in fold_kk], ignore_index=True)
    models = [c for c in pred_kk.columns
              if c in ["persistence"] + list(buat_model().keys())]

    KOL = ["rmse", "mae", "mape", "r2", "r2_delta", "skill_vs_persistence"]
    rangkum_kk = met_kk.groupby("model")[KOL].agg(["mean", "std"]).round(4)
    rangkum_kk.columns = ["_".join(c) for c in rangkum_kk.columns]
    rangkum_kk = rangkum_kk.reset_index().sort_values("rmse_mean")

    print("\n  Performa rata-rata lintas fold (diurut RMSE):")
    print(rangkum_kk[["model", "rmse_mean", "rmse_std", "mae_mean",
                      "r2_mean", "r2_delta_mean", "skill_vs_persistence_mean"]]
          .to_string(index=False))

    stat_kk = uji_statistik(pred_kk, models)
    print(f"\n  Friedman: chi2={stat_kk['friedman']['statistic']:.2f} "
          f"p={stat_kk['friedman']['p_value']:.3e} "
          f"(n blok = {stat_kk['n_blok']})")
    print(f"  Critical difference (Nemenyi, alpha=0,05): "
          f"{stat_kk['critical_difference']:.4f}")
    print("  Wilcoxon vs persistence (Holm):")
    for r in stat_kk["wilcoxon_vs_persistence"]:
        tanda = "signifikan" if r["significant_005"] else "tidak signifikan"
        print(f"    {r['model']:<14} p_holm={r['p_holm']:.3e}  {tanda}")

    simpan("tab2_model_comparison_kabkota.csv", rangkum_kk)
    simpan("tab2b_metrik_per_fold_kabkota.csv", met_kk.round(4))
    simpan("pred_kabkota.csv", pred_kk.round(4))
    simpan("tab5_uji_statistik_kabkota.json", stat_kk)

    # Model final harus dapat dilatih; persistence hanyalah aturan tetap.
    dapat_dilatih = set(buat_model().keys())
    terbaik_kk = next(m for m in rangkum_kk["model"] if m in dapat_dilatih)
    juara_kk = rangkum_kk.iloc[0]["model"]
    if juara_kk == "persistence":
        print("\n  [!] Baseline persistence tetap unggul di level kab/kota.")
        print(f"      Model terbaik yang dapat dilatih: {terbaik_kk}")
    ringkasan["E1"] = {"n": len(d_kk), "fold": len(fold_kk),
                       "juara": str(juara_kk), "model_dipakai": str(terbaik_kk),
                       "rmse": float(rangkum_kk.iloc[0]["rmse_mean"])}

    # ---------------- E3: provinsi -> provinsi ----------------
    print("\n" + "=" * 74)
    print("E3  Latih provinsi -> uji provinsi")
    print("=" * 74)
    d_pv = ds.build("provinsi")
    print(ds.ringkas(d_pv))
    fold_pv = jalankan_cv(d_pv, initial_train_years=2, diam=True)

    pred_pv = pd.concat([f.pred for f in fold_pv], ignore_index=True)
    met_pv = pd.concat([f.metrik for f in fold_pv], ignore_index=True)
    rangkum_pv = met_pv.groupby("model")[KOL].agg(["mean", "std"]).round(4)
    rangkum_pv.columns = ["_".join(c) for c in rangkum_pv.columns]
    rangkum_pv = rangkum_pv.reset_index().sort_values("rmse_mean")
    print("\n  Performa rata-rata lintas fold (diurut RMSE):")
    print(rangkum_pv[["model", "rmse_mean", "rmse_std", "mae_mean",
                      "r2_mean", "r2_delta_mean", "skill_vs_persistence_mean"]]
          .to_string(index=False))

    stat_pv = uji_statistik(pred_pv, models)
    simpan("tab3_model_comparison_provinsi.csv", rangkum_pv)
    simpan("pred_provinsi.csv", pred_pv.round(4))
    simpan("tab5b_uji_statistik_provinsi.json", stat_pv)

    terbaik_pv = next(m for m in rangkum_pv["model"] if m in dapat_dilatih)
    ringkasan["E3"] = {"n": len(d_pv), "fold": len(fold_pv),
                       "juara": str(rangkum_pv.iloc[0]["model"]),
                       "model_dipakai": str(terbaik_pv),
                       "rmse": float(rangkum_pv.iloc[0]["rmse_mean"])}

    # ---------------- E2: kab/kota -> provinsi (lintas skala) ----------------
    print("\n" + "=" * 74)
    print("E2  Latih kab/kota -> uji provinsi (agregasi prediksi)")
    print("=" * 74)
    from scipy import stats as sps

    aktual = pd.read_csv(ROOT / "data" / "processed" / "ikp_provinsi.csv")
    aktual = aktual.rename(columns={"tahun": "tahun_target", "ikp": "ikp_aktual"})

    baris = []
    for m in models:
        agg = agregasi_ke_provinsi(pred_kk, m).merge(
            aktual[["kode_prov", "tahun_target", "ikp_aktual"]],
            left_on=["kode_prov_induk", "tahun_target"],
            right_on=["kode_prov", "tahun_target"], how="inner")
        if agg.empty:
            continue
        mm = metrik(agg["ikp_aktual"].to_numpy(), agg["pred_agregat"].to_numpy())
        pear = sps.pearsonr(agg["ikp_aktual"], agg["pred_agregat"])
        spear = sps.spearmanr(agg["ikp_aktual"], agg["pred_agregat"])
        baris.append({"model": m, **mm, "n": len(agg),
                      "pearson_r": float(pear[0]), "pearson_p": float(pear[1]),
                      "spearman_rho": float(spear[0]),
                      "spearman_p": float(spear[1])})

    lintas = pd.DataFrame(baris).sort_values("rmse").round(4)
    print(lintas[["model", "rmse", "mae", "r2", "pearson_r",
                  "spearman_rho", "n"]].to_string(index=False))
    print("\n  Catatan: agregasi memakai rata-rata TIDAK berbobot populasi.")
    print("  Selisih level (bias MAUP) wajar terjadi; korelasi peringkat")
    print("  (Spearman) adalah ukuran transferabilitas yang lebih relevan.")
    simpan("tab4_lintas_skala.csv", lintas)
    ringkasan["E2"] = {"terbaik": str(lintas.iloc[0]["model"]),
                       "spearman": float(lintas.iloc[0]["spearman_rho"]),
                       "pearson": float(lintas.iloc[0]["pearson_r"])}

    # ---------------- Model final untuk tahap MOO ----------------
    print("\n" + "=" * 74)
    print("Model final (dilatih pada seluruh data) untuk input MOO")
    print("=" * 74)
    import joblib

    def latih_final(data: ds.Dataset, nama: str, berkas: str) -> None:
        """Latih ulang pada seluruh data, konsisten dengan formulasi selisih."""
        X = data.X.to_numpy(dtype=float)
        y = data.y.to_numpy(dtype=float)
        anchor = X[:, data.feature_names.index("ikp")]
        model = buat_model()[nama]
        model.fit(X, y - anchor)
        joblib.dump({"model": model, "fitur": data.feature_names,
                     "level": data.level, "nama": nama,
                     "target": "delta_ikp",
                     "catatan": "prediksi = ikp_t + model.predict(X)"},
                    MODELS_DIR / berkas)
        print(f"  tersimpan: results/models/{berkas} ({nama}, target selisih)")

    latih_final(d_kk, terbaik_kk, "final_kabkota.pkl")
    latih_final(d_pv, terbaik_pv, "final_provinsi.pkl")

    simpan("ringkasan_eksperimen.json", ringkasan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
