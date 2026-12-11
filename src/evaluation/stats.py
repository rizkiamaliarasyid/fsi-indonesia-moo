"""Uji statistik untuk perbandingan model dan algoritma.

Reviewer jurnal terindeks umumnya menuntut bukti bahwa selisih performa
antar model bukan sekadar noise. Modul ini menyediakan Friedman test dan
post-hoc Nemenyi (critical difference), serta Wilcoxon signed-rank.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def friedman_test(scores: pd.DataFrame) -> dict:
    """Friedman test pada matriks skor.

    Parameters
    ----------
    scores:
        Baris = dataset/fold/run, kolom = model. Nilai = metrik performa.

    Returns
    -------
    dict dengan statistik, p-value, dan rata-rata peringkat tiap model.
    """
    if scores.shape[1] < 3:
        raise ValueError("Friedman test memerlukan minimal 3 model")
    stat, p = stats.friedmanchisquare(*[scores[c].to_numpy() for c in scores.columns])
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "n_datasets": int(scores.shape[0]),
        "n_models": int(scores.shape[1]),
        "mean_ranks": average_ranks(scores).to_dict(),
    }


def average_ranks(scores: pd.DataFrame, lower_is_better: bool = True) -> pd.Series:
    """Rata-rata peringkat tiap model across baris."""
    ranked = scores.rank(axis=1, ascending=lower_is_better)
    return ranked.mean(axis=0).sort_values()


# Nilai kritis q_alpha untuk uji Nemenyi (alpha = 0.05), indeks = jumlah model
_Q_ALPHA_005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
    9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391,
}
_Q_ALPHA_010 = {
    2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693, 8: 2.780,
    9: 2.855, 10: 2.920, 11: 2.978, 12: 3.030, 13: 3.077, 14: 3.120, 15: 3.159,
}


def critical_difference(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    """Critical difference Nemenyi (Demsar, 2006).

    CD = q_alpha * sqrt(k(k+1) / (6N))
    """
    table = _Q_ALPHA_005 if alpha == 0.05 else _Q_ALPHA_010
    if n_models not in table:
        raise ValueError(f"n_models={n_models} di luar tabel (2-15)")
    q = table[n_models]
    return float(q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets)))


def nemenyi_posthoc(scores: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Matriks selisih peringkat dan penanda signifikansi antar pasangan model."""
    ranks = average_ranks(scores)
    cd = critical_difference(scores.shape[1], scores.shape[0], alpha)
    models = list(ranks.index)
    out = pd.DataFrame(index=models, columns=models, dtype=float)
    for a in models:
        for b in models:
            out.loc[a, b] = abs(ranks[a] - ranks[b])
    out.attrs["critical_difference"] = cd
    out.attrs["alpha"] = alpha
    return out


def wilcoxon_pairwise(scores: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Wilcoxon signed-rank tiap model terhadap satu baseline.

    Menerapkan koreksi Holm-Bonferroni untuk perbandingan ganda.
    """
    if baseline not in scores.columns:
        raise KeyError(f"Baseline '{baseline}' tidak ada di kolom")

    others = [c for c in scores.columns if c != baseline]
    rows = []
    for col in others:
        diff = scores[col].to_numpy() - scores[baseline].to_numpy()
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = stats.wilcoxon(scores[col], scores[baseline])
        rows.append({"model": col, "statistic": stat, "p_value": float(p),
                     "median_diff": float(np.median(diff))})

    df = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    m = len(df)
    df["p_holm"] = [min(1.0, p * (m - i)) for i, p in enumerate(df["p_value"])]
    # Jaga monotonisitas Holm
    df["p_holm"] = np.maximum.accumulate(df["p_holm"])
    df["significant_005"] = df["p_holm"] < 0.05
    return df


def skill_score(y_true, y_pred, y_baseline, metric: str = "rmse") -> float:
    """Skill score terhadap prediksi baseline. 1 = sempurna, 0 = setara baseline.

    Metrik ini menjawab pertanyaan reviewer "apakah model Anda lebih baik
    daripada sekadar menebak nilai tahun lalu?"
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_baseline = np.asarray(y_baseline, dtype=float)

    if metric == "rmse":
        num = np.sqrt(np.mean((y_true - y_pred) ** 2))
        den = np.sqrt(np.mean((y_true - y_baseline) ** 2))
    elif metric == "mae":
        num = np.mean(np.abs(y_true - y_pred))
        den = np.mean(np.abs(y_true - y_baseline))
    else:
        raise ValueError("metric harus 'rmse' atau 'mae'")

    if den <= 1e-12:
        return float("nan")
    return float(1.0 - num / den)
