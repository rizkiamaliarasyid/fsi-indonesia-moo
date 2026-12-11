"""English-language publication figures (300 dpi) for the JNEST submission.

Mirrors ``src.viz.figures_color`` but renders every axis label, title, legend
and tick label in English, as required for an English-language manuscript.
Output goes to ``results/figures_en/`` so the Indonesian colour figures in
``results/figures_color/`` remain untouched.

Run:  python -m src.viz.figures_en
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures_en"
PROCESSED = ROOT / "data" / "processed"
PARETO = ROOT / "results" / "pareto"

DPI = 300
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "figure.constrained_layout.use": True,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
})
PALETTE = ["#164E63", "#0F766E", "#D97706", "#7C3AED", "#BE185D",
           "#2563EB", "#65A30D", "#0891B2"]
NAVY = "#164E63"
TEAL = "#0F766E"
ORANGE = "#D97706"
PALE = "#B9DDE5"

REGION_EN = {
    "Jawa-Bali": "Java-Bali",
    "Kalimantan": "Kalimantan",
    "Maluku-Papua": "Maluku-Papua",
    "Nusa Tenggara": "Nusa Tenggara",
    "Sulawesi": "Sulawesi",
    "Sumatera": "Sumatra",
}

PROVINCE_EN = {
    "Aceh": "Aceh",
    "Sumatera Utara": "North Sumatra",
    "Sumatera Barat": "West Sumatra",
    "Riau": "Riau",
    "Jambi": "Jambi",
    "Sumatera Selatan": "South Sumatra",
    "Bengkulu": "Bengkulu",
    "Lampung": "Lampung",
    "Kepulauan Bangka Belitung": "Bangka Belitung Islands",
    "Kepulauan Riau": "Riau Islands",
    "DKI Jakarta": "Jakarta",
    "Jawa Barat": "West Java",
    "Jawa Tengah": "Central Java",
    "DI Yogyakarta": "Yogyakarta",
    "Jawa Timur": "East Java",
    "Banten": "Banten",
    "Bali": "Bali",
    "Nusa Tenggara Barat": "West Nusa Tenggara",
    "Nusa Tenggara Timur": "East Nusa Tenggara",
    "Kalimantan Barat": "West Kalimantan",
    "Kalimantan Tengah": "Central Kalimantan",
    "Kalimantan Selatan": "South Kalimantan",
    "Kalimantan Timur": "East Kalimantan",
    "Kalimantan Utara": "North Kalimantan",
    "Sulawesi Utara": "North Sulawesi",
    "Sulawesi Tengah": "Central Sulawesi",
    "Sulawesi Selatan": "South Sulawesi",
    "Sulawesi Tenggara": "Southeast Sulawesi",
    "Gorontalo": "Gorontalo",
    "Sulawesi Barat": "West Sulawesi",
    "Maluku": "Maluku",
    "Maluku Utara": "North Maluku",
    "Papua Barat": "West Papua",
    "Papua": "Papua",
}

MODEL_EN = {
    "elasticnet": "ElasticNet",
    "mlp": "MLP",
    "ridge": "Ridge",
    "persistence": "Persistence",
    "random_forest": "Random Forest",
    "svr": "SVR",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}

ALGO_EN = {"nsga2": "NSGA-II", "nsga3": "NSGA-III", "spea2": "SPEA2"}

SHAP_EN = {
    "Perubahan IKP t−1→t": "FSI change t−1→t",
    "Persentil IKP dalam tahun": "Within-year FSI percentile",
    "Wilayah kota": "Urban (city) region",
    "IKP tahun t": "FSI at year t",
    "IKP t−1": "FSI t−1",
    "IKP t−2": "FSI t−2",
    "Indeks ketersediaan": "Availability sub-index",
    "Indeks keterjangkauan": "Affordability sub-index",
    "Indeks pemanfaatan": "Utilisation sub-index",
    "Stunting balita (%)": "Under-five stunting (%)",
    "Rasio puso jagung (%)": "Maize crop-failure ratio (%)",
    "Rasio puso padi (%)": "Rice crop-failure ratio (%)",
    "Pangsa pengeluaran pangan >65%": "Food expenditure share >65%",
    "RT tanpa air bersih (%)": "Households without clean water (%)",
    "RT tanpa listrik (%)": "Households without electricity (%)",
    "Lama sekolah perempuan 15+": "Female years of schooling (15+)",
    "Rasio tenaga kesehatan": "Health-worker ratio",
    "Penduduk miskin (%)": "Poverty rate (%)",
    "Angka harapan hidup": "Life expectancy",
}

INDICATOR_EN = {
    "ikp": "FSI",
    "penduduk_miskin": "Poverty",
    "pangsa_pengeluaran_pangan_tinggi": "Food exp. share",
    "stunting_balita": "Stunting",
    "angka_harapan_hidup": "Life exp.",
    "rls_perempuan_15plus": "Female schooling",
    "rt_tanpa_akses_air_bersih": "No clean water",
    "rt_tanpa_akses_listrik": "No electricity",
    "rasio_tenaga_kesehatan_kepadatan": "Health workers",
    "puso_padi": "Rice failure",
    "puso_jagung": "Maize failure",
}


def _shap_label(raw: str) -> str:
    """Translate a SHAP feature label, preserving the empty-marker prefix."""
    marker = "[penanda kosong] "
    if raw.startswith(marker):
        return f"[missing flag] {SHAP_EN.get(raw[len(marker):], raw[len(marker):])}"
    return SHAP_EN.get(raw, raw)


def save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}")
    plt.close(fig)
    print(f"  saved: results/figures_en/{name}.png (+pdf)")


# --------------------------------------------------------------------------
def fig1_distribution() -> None:
    kk = pd.read_csv(PROCESSED / "panel_kabkota.csv")

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))

    years = sorted(kk["tahun"].unique())
    data = [kk.loc[kk["tahun"] == t, "ikp"].dropna() for t in years]
    bp = ax[0].boxplot(data, positions=range(len(years)), widths=0.6,
                       patch_artist=True, medianprops=dict(color="black", lw=1.2),
                       flierprops=dict(marker=".", markersize=2, alpha=0.4))
    for i, p in enumerate(bp["boxes"]):
        p.set_facecolor(PALETTE[i % len(PALETTE)])
        p.set_edgecolor("black")
    ax[0].set_xticks(range(len(years)))
    ax[0].set_xticklabels([str(int(t)) for t in years], rotation=45)
    ax[0].set_ylabel("FSI score")
    ax[0].set_title("(a) FSI distribution, 514 districts")

    reg = kk.groupby(["region", "tahun"])["ikp"].mean().reset_index()
    for i, (r, g) in enumerate(reg.groupby("region")):
        ax[1].plot(g["tahun"], g["ikp"], marker="os^vD<>"[i % 8],
                   color=PALETTE[i % len(PALETTE)], lw=1.3, ms=4,
                   label=REGION_EN.get(r, r))
    ax[1].set_xlabel("Year")
    ax[1].set_ylabel("Mean FSI score")
    ax[1].set_title("(b) Regional mean trend")
    ax[1].legend(fontsize=6, frameon=False, ncol=2)
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))

    classes = (kk.groupby(["tahun", "kelas_ikp"]).size()
               .unstack(fill_value=0).sort_index())
    bottom = np.zeros(len(classes))
    for j, k in enumerate(classes.columns):
        ax[2].bar(classes.index.astype(int).astype(str), classes[k], bottom=bottom,
                  color=PALETTE[j % len(PALETTE)], edgecolor="black", lw=0.4,
                  label=f"P{int(k)}")
        bottom += classes[k].to_numpy()
    ax[2].set_ylabel("Number of districts")
    ax[2].set_title("(c) Priority-class composition")
    ax[2].legend(fontsize=6, frameon=False, ncol=3, title="Priority",
                 title_fontsize=6)
    ax[2].tick_params(axis="x", rotation=45)
    save(fig, "fig1_distribution")


# --------------------------------------------------------------------------
def fig2_correlation() -> None:
    pv = pd.read_csv(PROCESSED / "panel_provinsi.csv")
    cols = [c for c in INDICATOR_EN if c in pv.columns]

    C = pv[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    lab = [INDICATOR_EN[c] for c in cols]
    ax.set_xticks(range(len(cols)), lab, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(cols)), lab, fontsize=7)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = C.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(v) > 0.55 else "black")
    ax.set_title("Spearman correlation of province-level indicators")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="rho")
    save(fig, "fig2_correlation")


# --------------------------------------------------------------------------
def fig3_model_comparison() -> None:
    kk = pd.read_csv(TABLES / "tab2_model_comparison_kabkota.csv")
    pv = pd.read_csv(TABLES / "tab3_model_comparison_provinsi.csv")

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))

    for k, (df, title) in enumerate([(kk, "(a) District level (E1)"),
                                     (pv, "(b) Province level (E3)")]):
        d = df.sort_values("rmse_mean")
        colors = [ORANGE if m == "persistence" else TEAL for m in d["model"]]
        ax[k].barh([MODEL_EN.get(m, m) for m in d["model"]], d["rmse_mean"],
                   xerr=d["rmse_std"], color=colors, edgecolor="black", lw=0.5,
                   error_kw=dict(lw=0.7, capsize=2))
        ax[k].invert_yaxis()
        ax[k].set_xlabel("RMSE (FSI points)")
        ax[k].set_title(title)

    d = kk.sort_values("skill_vs_persistence_mean", ascending=False)
    d = d[d["model"] != "persistence"]
    colors = [TEAL if v > 0 else ORANGE for v in d["skill_vs_persistence_mean"]]
    ax[2].barh([MODEL_EN.get(m, m) for m in d["model"]],
               d["skill_vs_persistence_mean"] * 100,
               color=colors, edgecolor="black", lw=0.5)
    ax[2].axvline(0, color="black", lw=1)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("Skill score vs persistence (%)")
    ax[2].set_title("(c) Gain over the naive baseline")
    save(fig, "fig3_model_comparison")


# --------------------------------------------------------------------------
def fig4_shap() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for k, (lv, title) in enumerate([("kabkota", "(a) District level"),
                                     ("provinsi", "(b) Province level")]):
        p = TABLES / f"tab9_shap_{lv}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p).head(10).iloc[::-1]
        colors = [ORANGE if a < 0 else TEAL for a in d["arah_asosiasi"]]
        ax[k].barh([_shap_label(s) for s in d["label"]], d["shap_share_persen"],
                   color=colors, edgecolor="black", lw=0.5)
        ax[k].set_xlabel("SHAP contribution (% of total |SHAP|)")
        ax[k].set_title(title)
        ax[k].tick_params(axis="y", labelsize=7)
    negative = plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec="black")
    positive = plt.Rectangle((0, 0), 1, 1, fc=TEAL, ec="black")
    ax[1].legend([negative, positive], ["negative association",
                                        "positive association"],
                 fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Drivers of the predicted FSI change "
                 "(Δ = FSI$_{t+1}$ − FSI$_t$)", fontsize=10)
    save(fig, "fig4_shap")


# --------------------------------------------------------------------------
def fig5_pareto() -> None:
    p = PARETO / "pareto_F_2024.csv"
    if not p.exists():
        print("  (skipping fig5: Pareto front not available)")
        return
    F = pd.read_csv(p).to_numpy()

    fig = plt.figure(figsize=(10.5, 3.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.scatter(F[:, 0], F[:, 1], F[:, 2], c=F[:, 2], cmap="viridis",
                edgecolor="black", lw=0.3, s=18)
    ax1.set_xlabel("$f_1$ risk", labelpad=-2)
    ax1.set_ylabel("$f_2$ cost", labelpad=-2)
    ax1.set_zlabel("")
    ax1.set_zticklabels([])
    ax1.tick_params(labelsize=6)
    ax1.set_title("(a) 3-D Pareto front ($f_3$: Gini)")

    ax2 = fig.add_subplot(1, 3, 2)
    Fn = (F - F.min(0)) / np.where(F.max(0) - F.min(0) > 0,
                                   F.max(0) - F.min(0), 1)
    for row in Fn:
        ax2.plot([0, 1, 2], row, color=plt.cm.viridis(row[2]), alpha=0.35, lw=0.6)
    ax2.plot([0, 1, 2], Fn.mean(0), color=NAVY, lw=2, label="mean")
    ax2.set_xticks([0, 1, 2], ["$f_1$\nrisk", "$f_2$\ncost", "$f_3$\nGini"])
    ax2.set_ylabel("Normalised value")
    ax2.set_title("(b) Parallel coordinates")
    ax2.legend(fontsize=7, frameon=False)

    ax3 = fig.add_subplot(1, 3, 3)
    sc = ax3.scatter(F[:, 1], F[:, 0], c=F[:, 2], cmap="viridis",
                     edgecolor="black", lw=0.3, s=20)
    ax3.set_xlabel("$f_2$ total cost")
    ax3.set_ylabel("$f_1$ residual risk")
    ax3.set_title("(c) Cost vs risk trade-off")
    fig.colorbar(sc, ax=ax3, shrink=0.85, label="$f_3$ Gini")
    save(fig, "fig5_pareto")


# --------------------------------------------------------------------------
def fig6_moo_vs_baseline() -> None:
    p = TABLES / "tab7_sensitivitas_skenario.csv"
    if not p.exists():
        print("  (skipping fig6: sensitivity results not available)")
        return
    s = pd.read_csv(p)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))

    x = np.arange(len(s))
    ax[0].bar(x - 0.2, s["f1_baseline"], 0.4, label="Risk-proportional baseline",
              color=PALE, edgecolor="black", lw=0.5)
    ax[0].bar(x + 0.2, s["f1_moo"], 0.4, label="MOO (TOPSIS)",
              color=TEAL, edgecolor="black", lw=0.5)
    ax[0].set_xticks(x, [f"S{i + 1}" for i in x], fontsize=6, rotation=90)
    ax[0].set_ylabel("$f_1$ residual risk")
    ax[0].set_title("(a) Residual risk per scenario")
    ax[0].legend(fontsize=7, frameon=False)

    ax[1].bar(x, s["perbaikan_f1_persen"], color=TEAL,
              edgecolor="black", lw=0.5, label="$f_1$ risk")
    ax[1].plot(x, s["perbaikan_f3_persen"], "o--", color=ORANGE, ms=4,
               lw=1, label="$f_3$ inequality")
    ax[1].axhline(0, color="black", lw=1)
    ax[1].set_xticks(x, [f"S{i + 1}" for i in x], fontsize=6, rotation=90)
    ax[1].set_ylabel("Improvement over baseline (%)")
    ax[1].set_title("(b) Robustness of the MOO advantage")
    ax[1].legend(fontsize=7, frameon=False)

    m = TABLES / "tab6_metrik_moo.csv"
    if m.exists():
        dm = pd.read_csv(m)
        algos = sorted(dm["algoritma"].unique())
        data = [dm.loc[dm["algoritma"] == a, "hv"] for a in algos]
        bp = ax[2].boxplot(data, tick_labels=[ALGO_EN.get(a, a) for a in algos],
                           patch_artist=True, widths=0.55,
                           medianprops=dict(color="black", lw=1.2))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(PALETTE[i % len(PALETTE)])
            b.set_edgecolor("black")
        ax[2].set_ylabel("Hypervolume")
        ax[2].set_title("(c) Algorithm comparison")
        ax[2].tick_params(axis="x", rotation=15)
    save(fig, "fig6_moo_vs_baseline")


# --------------------------------------------------------------------------
def fig7_priority() -> None:
    p = TABLES / "tab8_prioritas_provinsi.csv"
    if not p.exists():
        print("  (skipping fig7: priority table not available)")
        return
    d = pd.read_csv(p).sort_values("peringkat_moo").head(20)
    labels = d["nama_prov"].map(lambda s: PROVINCE_EN.get(s, s))
    missing = sorted(set(d["nama_prov"]) - set(PROVINCE_EN))
    if missing:
        print(f"  (warning: province names without an English label: {missing})")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))

    y = np.arange(len(d))
    ax[0].barh(y, d["alokasi_moo"], 0.4, color=TEAL,
               edgecolor="black", lw=0.5, label="MOO")
    ax[0].barh(y + 0.42, d["alokasi_baseline"], 0.4, color=PALE,
               edgecolor="black", lw=0.5, label="FSI-ranking baseline")
    ax[0].set_yticks(y + 0.2, labels, fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Budget share")
    ax[0].set_title("(a) Allocation for the top 20 priority provinces")
    ax[0].legend(fontsize=7, frameon=False)

    colors = [TEAL if v > 0 else ORANGE for v in d["geser"]]
    ax[1].barh(y, d["geser"], color=colors, edgecolor="black", lw=0.5)
    ax[1].axvline(0, color="black", lw=1)
    ax[1].set_yticks(y, labels, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Rank shift (FSI rank − MOO rank)")
    ax[1].set_title("(b) Change in priority ordering")
    save(fig, "fig7_priority")


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    print("Building English figures:")
    for f in (fig1_distribution, fig2_correlation, fig3_model_comparison,
              fig4_shap, fig5_pareto, fig6_moo_vs_baseline, fig7_priority):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            print(f"  [FAILED] {f.__name__}: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
