"""Jalankan MOO pada data IKP nyata dan hasilkan peringkat prioritas provinsi.

Risiko tiap provinsi diambil dari `risk_norm` hasil pemodelan target
(1 - persentil IKP dalam tahunnya), sehingga sebanding antar tahun.

CATATAN KETERBATASAN: parameter `population`, `unit_cost`, `efficacy`, dan
`need` belum tersedia dari sumber resmi pada tahap ini, sehingga di sini
dipakai nilai netral/proksi. Angka prioritas yang dihasilkan BELUM boleh
dipakai sebagai klaim kebijakan di manuskrip sampai keempat parameter itu
diisi dari data nyata. Yang dibuktikan skrip ini adalah bahwa seluruh
rantai data -> prediksi -> optimisasi -> prioritisasi berjalan utuh.

Jalankan:  python -m src.optimization.run_real [tahun]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.optimization.problem import FoodSecurityAllocationProblem, ProvinceData, gini
from src.optimization.run_moo import hypervolume, reference_point, run, spacing

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_provinsi.csv"
OUT_DIR = ROOT / "results"


def topsis(F: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """TOPSIS untuk matriks objektif yang seluruhnya diminimalkan."""
    F = np.atleast_2d(F).astype(float)
    norm = np.sqrt((F ** 2).sum(axis=0))
    norm[norm == 0] = 1.0
    V = F / norm
    if weights is None:
        weights = entropy_weights(F)
    V = V * weights

    ideal = V.min(axis=0)      # solusi terbaik (semua objektif diminimalkan)
    anti = V.max(axis=0)
    d_pos = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - anti) ** 2).sum(axis=1))
    denom = d_pos + d_neg
    denom[denom == 0] = 1e-12
    return d_neg / denom


def entropy_weights(F: np.ndarray) -> np.ndarray:
    """Pembobotan entropi Shannon berdasarkan keragaman tiap objektif."""
    F = np.atleast_2d(F).astype(float)
    rng = F.max(axis=0) - F.min(axis=0)
    rng[rng == 0] = 1.0
    P = (F - F.min(axis=0)) / rng
    P = P + 1e-12
    P = P / P.sum(axis=0)
    n = P.shape[0]
    E = -(P * np.log(P)).sum(axis=0) / np.log(n)
    d = 1.0 - E
    if d.sum() <= 0:
        return np.full(F.shape[1], 1.0 / F.shape[1])
    return d / d.sum()


def build_data(df: pd.DataFrame) -> ProvinceData:
    n = len(df)
    risk = df["risk_norm"].to_numpy(dtype=float)

    # Proksi sementara — ganti dengan data nyata sebelum dipakai di manuskrip.
    population = np.full(n, 1.0)
    unit_cost = np.full(n, 1.0)
    efficacy = np.full(n, 0.6)
    capacity = np.full(n, 0.15)
    need = np.full(n, 1.0 / n)
    priority = (df["kelas_ikp"] <= 2).to_numpy()

    return ProvinceData(
        codes=df["kode_prov"].to_numpy(),
        risk=risk,
        population=population,
        unit_cost=unit_cost,
        efficacy=efficacy,
        capacity=capacity,
        need=need,
        priority_mask=priority,
    )


def main(argv: list[str]) -> int:
    if not PANEL.exists():
        print(f"Panel tidak ditemukan: {PANEL}")
        return 1

    panel = pd.read_csv(PANEL)
    panel = panel.dropna(subset=["risk_norm", "ikp"])
    years = sorted(panel["tahun"].unique().astype(int))
    year = int(argv[0]) if argv else years[-1]
    if year not in years:
        print(f"Tahun {year} tidak tersedia. Pilihan: {years}")
        return 1

    df = panel[panel["tahun"] == year].sort_values("kode_prov").reset_index(drop=True)
    print(f"Tahun analisis: {year}  ({len(df)} provinsi)")
    print(f"  risk_norm: min={df['risk_norm'].min():.4f} "
          f"maks={df['risk_norm'].max():.4f}")
    print(f"  provinsi kelas prioritas 1-2: "
          f"{df.loc[df['kelas_ikp'] <= 2, 'nama_prov'].tolist()}")

    data = build_data(df)
    problem = FoodSecurityAllocationProblem(data, total_budget=1.0,
                                            min_alloc_priority=0.01)

    results = {}
    for algo in ("nsga2", "nsga3"):
        res = run(problem, algorithm=algo, pop_size=150, n_gen=250, seed=42)
        results[algo] = res
        print(f"  {algo:6s} -> {res.n_solutions:3d} solusi Pareto "
              f"({res.n_evals} evaluasi)")

    ref_pt = reference_point([r.F for r in results.values()])
    print(f"\nMetrik kualitas front (reference point {np.round(ref_pt, 4)}):")
    for algo, res in results.items():
        print(f"  {algo:6s} HV={hypervolume(res.F, ref_pt):.6f}  "
              f"Spacing={spacing(res.F):.6f}")

    best = results["nsga2"]
    w = entropy_weights(best.F)
    print(f"\nBobot entropi objektif "
          f"[risiko, biaya, ketimpangan] = {np.round(w, 4)}")

    scores = topsis(best.F, w)
    k = int(np.argmax(scores))
    spend = best.X[k]                 # belanja absolut per provinsi
    share = best.X_norm[k]            # porsi relatif, untuk pelaporan
    total_spend = float(spend.sum())
    print(f"Solusi kompromi TOPSIS: indeks {k}, skor {scores[k]:.4f}")
    print(f"  f1 sisa risiko = {best.F[k, 0]:.5f}")
    print(f"  f2 biaya       = {best.F[k, 1]:.5f}  (total belanja {total_spend:.4f} dari pagu 1,0)")
    print(f"  f3 ketimpangan = {best.F[k, 2]:.5f}")

    out = df[["kode_prov", "nama_prov", "region", "ikp", "kelas_ikp",
              "risk_norm"]].copy()
    out["belanja_moo"] = spend
    out["porsi_moo"] = share
    out["peringkat_moo"] = out["belanja_moo"].rank(ascending=False).astype(int)
    out["peringkat_ikp"] = out["ikp"].rank(ascending=True).astype(int)
    out["selisih_peringkat"] = out["peringkat_ikp"] - out["peringkat_moo"]
    out = out.sort_values("peringkat_moo").reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tables").mkdir(exist_ok=True)
    (OUT_DIR / "pareto").mkdir(exist_ok=True)
    out.to_csv(OUT_DIR / "tables" / f"prioritas_provinsi_{year}.csv", index=False)
    np.savetxt(OUT_DIR / "pareto" / f"pareto_F_{year}.csv", best.F,
               delimiter=",", header="residual_risk,total_cost,inequity", comments="")

    print(f"\n{'=' * 74}\n10 PRIORITAS TERATAS HASIL MOO ({year})\n{'=' * 74}")
    print(f"{'#':>3} {'Provinsi':<26} {'IKP':>6} {'risiko':>7} "
          f"{'porsi':>7} {'rank IKP':>9} {'geser':>6}")
    for _, r in out.head(10).iterrows():
        print(f"{r['peringkat_moo']:>3} {r['nama_prov']:<26} {r['ikp']:>6.2f} "
              f"{r['risk_norm']:>7.4f} {r['porsi_moo']:>7.4f} "
              f"{r['peringkat_ikp']:>9} {r['selisih_peringkat']:>+6}")

    # Baseline dibandingkan pada TOTAL BELANJA YANG SAMA agar adil:
    # anggaran dialokasikan proporsional terhadap risiko (praktik ranking IKP).
    base = data.risk / data.risk.sum() * total_spend
    resid_base = data.risk * (1 - data.efficacy * np.minimum(1, base / data.need))
    f1_base = float(np.sum(data.pop_weight * resid_base))
    f3_base = gini(resid_base)
    f1_moo = float(best.F[k, 0])
    f3_moo = float(best.F[k, 2])

    print(f"\n{'=' * 74}")
    print(f"PERBANDINGAN TERHADAP BASELINE RANKING IKP (belanja sama = {total_spend:.4f})")
    print(f"{'=' * 74}")
    print(f"{'':<22}{'baseline':>12}{'MOO (TOPSIS)':>16}{'perbaikan':>12}")
    print(f"{'sisa risiko (f1)':<22}{f1_base:>12.5f}{f1_moo:>16.5f}"
          f"{(f1_base - f1_moo) / f1_base * 100:>11.2f}%")
    print(f"{'ketimpangan (f3)':<22}{f3_base:>12.5f}{f3_moo:>16.5f}"
          f"{(f3_base - f3_moo) / f3_base * 100:>11.2f}%")

    # Titik ekstrem front: solusi terbaik untuk tiap objektif secara terpisah
    print(f"\nRentang trade-off pada Pareto front:")
    for j, nama in enumerate(["sisa risiko", "biaya", "ketimpangan"]):
        print(f"  {nama:<14} min={best.F[:, j].min():.5f}  maks={best.F[:, j].max():.5f}")

    moved = out[out["selisih_peringkat"].abs() >= 3]
    print(f"\n{len(moved)} provinsi bergeser >= 3 peringkat dibanding ranking IKP murni")
    print("— inilah nilai tambah pendekatan Pareto dibanding skor tunggal.")

    print("\n[!] Parameter populasi, biaya, efektivitas, dan kebutuhan masih proksi.")
    print("    Angka di atas membuktikan pipeline berjalan, BUKAN rekomendasi kebijakan.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
