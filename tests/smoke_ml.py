"""Smoke test untuk skema validasi temporal dan uji statistik.

Jalankan:  python -m tests.smoke_ml
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.stats import (
    average_ranks,
    critical_difference,
    friedman_test,
    nemenyi_posthoc,
    skill_score,
    wilcoxon_pairwise,
)
from src.features.temporal_cv import (
    RollingOriginSplitter,
    make_forecast_target,
    make_lag_features,
)

RNG = np.random.default_rng(7)


def synthetic_panel(n_prov: int = 34, years=range(2018, 2025)) -> pd.DataFrame:
    rows = []
    base = RNG.normal(65, 10, size=n_prov)
    for p in range(n_prov):
        level = base[p]
        for t in years:
            level += RNG.normal(0.6, 1.5)
            rows.append(
                {
                    "kode_prov": 11 + p,
                    "tahun": t,
                    "ikp": np.clip(level, 20, 98),
                    "produksi_padi": RNG.lognormal(13, 1.1),
                    "kemiskinan": np.clip(RNG.normal(11, 5), 2, 30),
                    "curah_hujan": RNG.normal(2200, 400),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    df = synthetic_panel()
    print(f"[1] Panel sintetis: {df.shape[0]} baris, "
          f"{df['kode_prov'].nunique()} provinsi, tahun {df['tahun'].min()}-{df['tahun'].max()}")

    df = make_lag_features(df, cols=["ikp", "produksi_padi", "kemiskinan"], lags=(1, 2))
    df = make_forecast_target(df, target_col="ikp", horizon=1)
    print(f"[2] Setelah lag + target forecast: {df.shape[1]} kolom")

    splitter = RollingOriginSplitter(initial_train_years=4, horizon=1)
    splits = list(splitter.split(df))
    print(f"[3] Jumlah fold temporal: {len(splits)}")
    for s in splits:
        assert max(s.train_years) < s.test_year, "Kebocoran temporal terdeteksi!"
        print(f"    {s}")

    # Baseline persistence: IKP(t+1) = IKP(t)
    eval_df = df.dropna(subset=["ikp_t1"])
    y_true = eval_df["ikp_t1"].to_numpy()
    y_base = eval_df["ikp"].to_numpy()
    y_model = y_base + RNG.normal(0, 1.0, size=y_base.size)  # model pura-pura
    ss = skill_score(y_true, y_model, y_base)
    print(f"[4] Skill score model-dummy vs persistence: {ss:+.4f}")

    # Uji statistik antar 5 model pada 7 fold
    scores = pd.DataFrame(
        {
            "persistence": RNG.normal(5.0, 0.4, 7),
            "elasticnet": RNG.normal(4.6, 0.4, 7),
            "random_forest": RNG.normal(4.1, 0.4, 7),
            "xgboost": RNG.normal(3.8, 0.4, 7),
            "stacking": RNG.normal(3.6, 0.4, 7),
        }
    )
    fr = friedman_test(scores)
    print(f"[5] Friedman: chi2={fr['statistic']:.4f} p={fr['p_value']:.5f}")
    print(f"    Rata-rata peringkat: { {k: round(v,2) for k,v in fr['mean_ranks'].items()} }")

    cd = critical_difference(scores.shape[1], scores.shape[0])
    print(f"[6] Critical difference (Nemenyi, alpha=0.05): {cd:.4f}")
    nem = nemenyi_posthoc(scores)
    print(f"    Pasangan berbeda signifikan: "
          f"{int(((nem.to_numpy() > cd).sum() - 0) / 2)} dari {scores.shape[1]*(scores.shape[1]-1)//2}")

    wil = wilcoxon_pairwise(scores, baseline="persistence")
    print("[7] Wilcoxon vs persistence (Holm-corrected):")
    for _, r in wil.iterrows():
        flag = "SIGNIFIKAN" if r["significant_005"] else "tidak signifikan"
        print(f"    {r['model']:14s} p_holm={r['p_holm']:.5f}  {flag}")

    assert len(splits) == 3, f"Fold diharapkan 3, dapat {len(splits)}"
    assert average_ranks(scores).index[0] == "stacking"
    print("\nSMOKE TEST LULUS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
