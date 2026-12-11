"""Figur publikasi berbahasa Indonesia (300 dpi) untuk naskah JNEST versi Indonesia.

Mencerminkan ``src.viz.figures_en`` tetapi seluruh label sumbu, judul panel,
legenda, dan label tik ditulis dalam bahasa Indonesia. Keluaran disimpan pada
``results/figures_id/`` sehingga figur pada ``results/figures_color/`` dan
``results/figures_en/`` tidak terpengaruh.

Jalankan:  python -m src.viz.figures_id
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
FIGS = ROOT / "results" / "figures_id"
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
PALET = ["#164E63", "#0F766E", "#D97706", "#7C3AED", "#BE185D",
         "#2563EB", "#65A30D", "#0891B2"]
NAVY = "#164E63"
TEAL = "#0F766E"
ORANGE = "#D97706"
PALE = "#B9DDE5"

WILAYAH_ID = {
    "Jawa-Bali": "Jawa-Bali",
    "Kalimantan": "Kalimantan",
    "Maluku-Papua": "Maluku-Papua",
    "Nusa Tenggara": "Nusa Tenggara",
    "Sulawesi": "Sulawesi",
    "Sumatera": "Sumatera",
}

MODEL_ID = {
    "elasticnet": "ElasticNet",
    "mlp": "MLP",
    "ridge": "Ridge",
    "persistence": "Persistensi",
    "random_forest": "Random Forest",
    "svr": "SVR",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}

ALGO_ID = {"nsga2": "NSGA-II", "nsga3": "NSGA-III", "spea2": "SPEA2"}

INDIKATOR_ID = {
    "ikp": "IKP",
    "penduduk_miskin": "Miskin",
    "pangsa_pengeluaran_pangan_tinggi": "Pangsa pangan",
    "stunting_balita": "Stunting",
    "angka_harapan_hidup": "AHH",
    "rls_perempuan_15plus": "RLS-P",
    "rt_tanpa_akses_air_bersih": "Tanpa air",
    "rt_tanpa_akses_listrik": "Tanpa listrik",
    "rasio_tenaga_kesehatan_kepadatan": "Nakes",
    "puso_padi": "Puso padi",
    "puso_jagung": "Puso jagung",
}


def simpan(fig, nama: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{nama}.{ext}")
    plt.close(fig)
    print(f"  tersimpan: results/figures_id/{nama}.png (+pdf)")


# --------------------------------------------------------------------------
def fig1_sebaran_ikp() -> None:
    kk = pd.read_csv(PROCESSED / "panel_kabkota.csv")

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))

    tahun = sorted(kk["tahun"].unique())
    data = [kk.loc[kk["tahun"] == t, "ikp"].dropna() for t in tahun]
    bp = ax[0].boxplot(data, positions=range(len(tahun)), widths=0.6,
                       patch_artist=True, medianprops=dict(color="black", lw=1.2),
                       flierprops=dict(marker=".", markersize=2, alpha=0.4))
    for i, p in enumerate(bp["boxes"]):
        p.set_facecolor(PALET[i % len(PALET)])
        p.set_edgecolor("black")
    ax[0].set_xticks(range(len(tahun)))
    ax[0].set_xticklabels([str(int(t)) for t in tahun], rotation=45)
    ax[0].set_ylabel("Skor IKP")
    ax[0].set_title("(a) Sebaran IKP 514 kabupaten/kota")

    reg = kk.groupby(["region", "tahun"])["ikp"].mean().reset_index()
    for i, (r, g) in enumerate(reg.groupby("region")):
        ax[1].plot(g["tahun"], g["ikp"], marker="os^vD<>"[i % 8],
                   color=PALET[i % len(PALET)], lw=1.3, ms=4,
                   label=WILAYAH_ID.get(r, r))
    ax[1].set_xlabel("Tahun")
    ax[1].set_ylabel("Rata-rata skor IKP")
    ax[1].set_title("(b) Tren rata-rata per wilayah")
    ax[1].legend(fontsize=6, frameon=False, ncol=2)
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))

    kelas = (kk.groupby(["tahun", "kelas_ikp"]).size()
             .unstack(fill_value=0).sort_index())
    bawah = np.zeros(len(kelas))
    for j, k in enumerate(kelas.columns):
        ax[2].bar(kelas.index.astype(int).astype(str), kelas[k], bottom=bawah,
                  color=PALET[j % len(PALET)], edgecolor="black", lw=0.4,
                  label=f"P{int(k)}")
        bawah += kelas[k].to_numpy()
    ax[2].set_ylabel("Jumlah kabupaten/kota")
    ax[2].set_title("(c) Komposisi kelas prioritas")
    ax[2].legend(fontsize=6, frameon=False, ncol=3, title="Prioritas",
                 title_fontsize=6)
    ax[2].tick_params(axis="x", rotation=45)
    simpan(fig, "fig1_sebaran_ikp")


# --------------------------------------------------------------------------
def fig2_korelasi() -> None:
    pv = pd.read_csv(PROCESSED / "panel_provinsi.csv")
    kol = [c for c in INDIKATOR_ID if c in pv.columns]

    C = pv[kol].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    lab = [INDIKATOR_ID[c] for c in kol]
    ax.set_xticks(range(len(kol)), lab, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(kol)), lab, fontsize=7)
    for i in range(len(kol)):
        for j in range(len(kol)):
            v = C.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(v) > 0.55 else "black")
    ax.set_title("Korelasi Spearman indikator tingkat provinsi")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="rho")
    simpan(fig, "fig2_korelasi")


# --------------------------------------------------------------------------
def fig3_perbandingan_model() -> None:
    kk = pd.read_csv(TABLES / "tab2_model_comparison_kabkota.csv")
    pv = pd.read_csv(TABLES / "tab3_model_comparison_provinsi.csv")

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))

    for k, (df, judul) in enumerate([(kk, "(a) Level kabupaten/kota (E1)"),
                                     (pv, "(b) Level provinsi (E3)")]):
        d = df.sort_values("rmse_mean")
        warna = [ORANGE if m == "persistence" else TEAL for m in d["model"]]
        ax[k].barh([MODEL_ID.get(m, m) for m in d["model"]], d["rmse_mean"],
                   xerr=d["rmse_std"], color=warna, edgecolor="black", lw=0.5,
                   error_kw=dict(lw=0.7, capsize=2))
        ax[k].invert_yaxis()
        ax[k].set_xlabel("RMSE (poin IKP)")
        ax[k].set_title(judul)

    d = kk.sort_values("skill_vs_persistence_mean", ascending=False)
    d = d[d["model"] != "persistence"]
    warna = [TEAL if v > 0 else ORANGE for v in d["skill_vs_persistence_mean"]]
    ax[2].barh([MODEL_ID.get(m, m) for m in d["model"]],
               d["skill_vs_persistence_mean"] * 100,
               color=warna, edgecolor="black", lw=0.5)
    ax[2].axvline(0, color="black", lw=1)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("Skill score terhadap persistensi (%)")
    ax[2].set_title("(c) Perolehan atas baseline naif")
    simpan(fig, "fig3_perbandingan_model")


# --------------------------------------------------------------------------
def fig4_shap() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for k, (lv, judul) in enumerate([("kabkota", "(a) Level kabupaten/kota"),
                                     ("provinsi", "(b) Level provinsi")]):
        p = TABLES / f"tab9_shap_{lv}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p).head(10).iloc[::-1]
        warna = [ORANGE if a < 0 else TEAL for a in d["arah_asosiasi"]]
        ax[k].barh(d["label"], d["shap_share_persen"], color=warna,
                   edgecolor="black", lw=0.5)
        ax[k].set_xlabel("Kontribusi SHAP (% dari total |SHAP|)")
        ax[k].set_title(judul)
        ax[k].tick_params(axis="y", labelsize=7)
    negatif = plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec="black")
    positif = plt.Rectangle((0, 0), 1, 1, fc=TEAL, ec="black")
    ax[1].legend([negatif, positif], ["asosiasi negatif", "asosiasi positif"],
                 fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Determinan prediksi perubahan IKP "
                 "(Δ = IKP$_{t+1}$ − IKP$_t$)", fontsize=10)
    simpan(fig, "fig4_shap")


# --------------------------------------------------------------------------
def fig5_pareto() -> None:
    p = PARETO / "pareto_F_2024.csv"
    if not p.exists():
        print("  (lewati fig5: front Pareto belum tersedia)")
        return
    F = pd.read_csv(p).to_numpy()

    fig = plt.figure(figsize=(10.5, 3.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.scatter(F[:, 0], F[:, 1], F[:, 2], c=F[:, 2], cmap="viridis",
                edgecolor="black", lw=0.3, s=18)
    ax1.set_xlabel("$f_1$ risiko", labelpad=-2)
    ax1.set_ylabel("$f_2$ biaya", labelpad=-2)
    ax1.set_zlabel("")
    ax1.set_zticklabels([])
    ax1.tick_params(labelsize=6)
    ax1.set_title("(a) Front Pareto 3D ($f_3$: Gini)")

    ax2 = fig.add_subplot(1, 3, 2)
    Fn = (F - F.min(0)) / np.where(F.max(0) - F.min(0) > 0,
                                   F.max(0) - F.min(0), 1)
    for row in Fn:
        ax2.plot([0, 1, 2], row, color=plt.cm.viridis(row[2]), alpha=0.35, lw=0.6)
    ax2.plot([0, 1, 2], Fn.mean(0), color=NAVY, lw=2, label="rata-rata")
    ax2.set_xticks([0, 1, 2], ["$f_1$\nrisiko", "$f_2$\nbiaya", "$f_3$\nGini"])
    ax2.set_ylabel("Nilai ternormalisasi")
    ax2.set_title("(b) Koordinat paralel")
    ax2.legend(fontsize=7, frameon=False)

    ax3 = fig.add_subplot(1, 3, 3)
    sc = ax3.scatter(F[:, 1], F[:, 0], c=F[:, 2], cmap="viridis",
                     edgecolor="black", lw=0.3, s=20)
    ax3.set_xlabel("$f_2$ total biaya")
    ax3.set_ylabel("$f_1$ sisa risiko")
    ax3.set_title("(c) Trade-off biaya vs risiko")
    fig.colorbar(sc, ax=ax3, shrink=0.85, label="$f_3$ Gini")
    simpan(fig, "fig5_pareto")


# --------------------------------------------------------------------------
def fig6_moo_vs_baseline() -> None:
    p = TABLES / "tab7_sensitivitas_skenario.csv"
    if not p.exists():
        print("  (lewati fig6: hasil sensitivitas belum tersedia)")
        return
    s = pd.read_csv(p)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))

    x = np.arange(len(s))
    ax[0].bar(x - 0.2, s["f1_baseline"], 0.4, label="Baseline proporsional risiko",
              color=PALE, edgecolor="black", lw=0.5)
    ax[0].bar(x + 0.2, s["f1_moo"], 0.4, label="MOO (TOPSIS)",
              color=TEAL, edgecolor="black", lw=0.5)
    ax[0].set_xticks(x, [f"S{i + 1}" for i in x], fontsize=6, rotation=90)
    ax[0].set_ylabel("$f_1$ sisa risiko")
    ax[0].set_title("(a) Sisa risiko per skenario")
    ax[0].legend(fontsize=7, frameon=False)

    ax[1].bar(x, s["perbaikan_f1_persen"], color=TEAL,
              edgecolor="black", lw=0.5, label="$f_1$ risiko")
    ax[1].plot(x, s["perbaikan_f3_persen"], "o--", color=ORANGE, ms=4,
               lw=1, label="$f_3$ ketimpangan")
    ax[1].axhline(0, color="black", lw=1)
    ax[1].set_xticks(x, [f"S{i + 1}" for i in x], fontsize=6, rotation=90)
    ax[1].set_ylabel("Perbaikan atas baseline (%)")
    ax[1].set_title("(b) Ketahanan keunggulan MOO")
    ax[1].legend(fontsize=7, frameon=False)

    m = TABLES / "tab6_metrik_moo.csv"
    if m.exists():
        dm = pd.read_csv(m)
        algos = sorted(dm["algoritma"].unique())
        data = [dm.loc[dm["algoritma"] == a, "hv"] for a in algos]
        bp = ax[2].boxplot(data, tick_labels=[ALGO_ID.get(a, a) for a in algos],
                           patch_artist=True, widths=0.55,
                           medianprops=dict(color="black", lw=1.2))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(PALET[i % len(PALET)])
            b.set_edgecolor("black")
        ax[2].set_ylabel("Hypervolume")
        ax[2].set_title("(c) Perbandingan algoritma")
        ax[2].tick_params(axis="x", rotation=15)
    simpan(fig, "fig6_moo_vs_baseline")


# --------------------------------------------------------------------------
def fig7_prioritas() -> None:
    p = TABLES / "tab8_prioritas_provinsi.csv"
    if not p.exists():
        print("  (lewati fig7: tabel prioritas belum tersedia)")
        return
    d = pd.read_csv(p).sort_values("peringkat_moo").head(20)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))

    y = np.arange(len(d))
    ax[0].barh(y, d["alokasi_moo"], 0.4, color=TEAL,
               edgecolor="black", lw=0.5, label="MOO")
    ax[0].barh(y + 0.42, d["alokasi_baseline"], 0.4, color=PALE,
               edgecolor="black", lw=0.5, label="Baseline peringkat IKP")
    ax[0].set_yticks(y + 0.2, d["nama_prov"], fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Porsi anggaran")
    ax[0].set_title("(a) Alokasi 20 provinsi prioritas teratas")
    ax[0].legend(fontsize=7, frameon=False)

    warna = [TEAL if v > 0 else ORANGE for v in d["geser"]]
    ax[1].barh(y, d["geser"], color=warna, edgecolor="black", lw=0.5)
    ax[1].axvline(0, color="black", lw=1)
    ax[1].set_yticks(y, d["nama_prov"], fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Pergeseran peringkat (peringkat IKP − peringkat MOO)")
    ax[1].set_title("(b) Perubahan urutan prioritas")
    simpan(fig, "fig7_prioritas")


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    print("Membuat figur berbahasa Indonesia:")
    for f in (fig1_sebaran_ikp, fig2_korelasi, fig3_perbandingan_model,
              fig4_shap, fig5_pareto, fig6_moo_vs_baseline, fig7_prioritas):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            print(f"  [GAGAL] {f.__name__}: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
