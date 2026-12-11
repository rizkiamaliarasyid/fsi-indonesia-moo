"""Eksperimen MOO lengkap: predict-then-optimize untuk prioritisasi provinsi.

Rantai yang diuji utuh:

    fitur tahun t  ->  model ML  ->  prediksi IKP t+1  ->  koefisien risiko
                   ->  NSGA-II / NSGA-III / MOEA-D  ->  front Pareto
                   ->  entropy weighting + TOPSIS   ->  peringkat prioritas

Dua keputusan yang menjaga kejujuran hasil:

1. **Risiko berasal dari prediksi luar sampel.** Nilai IKP yang dipakai
   sebagai koefisien objektif adalah prediksi model pada fold uji, bukan nilai
   aktual. Memakai nilai aktual berarti mengasumsikan perencana sudah
   mengetahui masa depan.
2. **Parameter yang tidak tersedia diuji sebagai skenario, bukan ditebak
   diam-diam.** Populasi, biaya satuan, efektivitas, dan kebutuhan tidak
   terbit resmi per provinsi. Alih-alih memakai satu nilai proksi lalu
   melaporkannya seolah data nyata, seluruh kombinasi skenario dijalankan dan
   yang dilaporkan adalah **ketahanan kesimpulan** terhadap variasi itu.

Jalankan:  python -m src.optimization.experiment
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.optimization.problem import FoodSecurityAllocationProblem, ProvinceData, gini
from src.optimization.run_moo import (hypervolume, igd_plus, reference_point,
                                      run, spacing)
from src.optimization.run_real import entropy_weights, topsis

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
PARETO = ROOT / "results" / "pareto"
PRED = TABLES / "pred_provinsi.csv"
PANEL = ROOT / "data" / "processed" / "panel_provinsi.csv"

ALGOS = ("nsga2", "nsga3", "spea2")
N_RUNS = 15
POP, NGEN = 120, 300
TAHUN = 2024


@dataclass(frozen=True)
class Skenario:
    """Satu kombinasi asumsi parameter yang tidak tersedia resmi."""

    efficacy: float
    biaya_heterogen: bool
    need_proporsional: bool

    @property
    def label(self) -> str:
        return (f"eff{self.efficacy:.1f}_"
                f"{'biaya-het' if self.biaya_heterogen else 'biaya-rata'}_"
                f"{'need-prop' if self.need_proporsional else 'need-rata'}")


SKENARIO = [Skenario(e, b, n) for e, b, n
            in product((0.4, 0.6, 0.8), (False, True), (False, True))]


def risiko_dari_prediksi(model: str, tahun: int) -> pd.DataFrame:
    """Koefisien risiko dari prediksi IKP luar sampel."""
    if not PRED.exists():
        raise FileNotFoundError(f"{PRED} tidak ada. Jalankan src.models.train dulu.")
    p = pd.read_csv(PRED)
    p = p[p["tahun_target"] == tahun].copy()
    if p.empty:
        raise ValueError(f"Tidak ada prediksi untuk tahun {tahun}")

    p = p.rename(columns={model: "ikp_pred", "y": "ikp_aktual"})
    # Risiko = posisi relatif terbalik dalam tahunnya: 1 = paling rawan.
    p["risk_pred"] = 1.0 - p["ikp_pred"].rank(pct=True)
    p["risk_aktual"] = 1.0 - p["ikp_aktual"].rank(pct=True)

    panel = pd.read_csv(PANEL)
    kelas = panel[panel["tahun"] == tahun][["kode_prov", "kelas_ikp"]]
    p = p.merge(kelas, on="kode_prov", how="left")
    return p.sort_values("kode_prov").reset_index(drop=True)


def bangun_data(df: pd.DataFrame, sk: Skenario, kolom_risk: str) -> ProvinceData:
    n = len(df)
    risk = df[kolom_risk].to_numpy(dtype=float)
    risk = np.clip(risk, 0.0, 1.0)

    # Biaya heterogen: wilayah paling rawan umumnya paling terpencil sehingga
    # biaya logistiknya lebih tinggi. Diuji sebagai skenario, bukan fakta.
    unit_cost = 1.0 + 0.5 * risk if sk.biaya_heterogen else np.ones(n)
    need = (0.5 + risk) / (0.5 + risk).sum() if sk.need_proporsional \
        else np.full(n, 1.0 / n)

    return ProvinceData(
        codes=df["kode_prov"].to_numpy(),
        risk=risk,
        population=np.ones(n),
        unit_cost=unit_cost,
        efficacy=np.full(n, sk.efficacy),
        capacity=np.full(n, 0.15),
        need=need,
        priority_mask=(df["kelas_ikp"] <= 2).to_numpy(),
    )


def sisa_risiko(data: ProvinceData, x: np.ndarray) -> np.ndarray:
    s = np.minimum(1.0, x / data.need)
    return data.risk * (1.0 - data.efficacy * s)


def alokasi_baseline(data: ProvinceData, total: float) -> np.ndarray:
    """Baseline kebijakan: anggaran dibagi proporsional terhadap peringkat IKP.

    Inilah praktik yang digantikan — alokasi mengikuti skor tunggal IKP tanpa
    mempertimbangkan biaya, kapasitas serap, maupun pemerataan hasil.
    """
    w = data.risk / data.risk.sum()
    x = w * total
    return np.minimum(x, data.capacity)


def evaluasi_alokasi(data: ProvinceData, x: np.ndarray) -> dict:
    r = sisa_risiko(data, x)
    return {"f1_risiko": float(r.sum() / data.n),
            "f2_biaya": float((data.unit_cost * x).sum()),
            "f3_gini": float(gini(r)),
            "total_belanja": float(x.sum())}


def jalankan_skenario(df: pd.DataFrame, sk: Skenario, kolom_risk: str,
                      n_runs: int = N_RUNS) -> dict:
    data = bangun_data(df, sk, kolom_risk)
    problem = FoodSecurityAllocationProblem(data, total_budget=1.0,
                                            min_alloc_priority=0.01)

    hasil: dict[str, list] = {a: [] for a in ALGOS}
    for algo in ALGOS:
        for seed in range(n_runs):
            hasil[algo].append(run(problem, algorithm=algo, pop_size=POP,
                                   n_gen=NGEN, seed=seed))

    semua_F = [r.F for a in ALGOS for r in hasil[a]]
    ref = reference_point(semua_F, margin=0.1)
    gabungan = np.vstack(semua_F)
    # Front referensi untuk IGD+: non-dominated dari gabungan seluruh run
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    nd = NonDominatedSorting().do(gabungan, only_non_dominated_front=True)
    front_ref = gabungan[nd]

    metrik = []
    for algo in ALGOS:
        for i, r in enumerate(hasil[algo]):
            metrik.append({
                "skenario": sk.label, "algoritma": algo, "run": i,
                "hv": hypervolume(r.F, ref),
                "igd_plus": igd_plus(r.F, front_ref),
                "spacing": spacing(r.F),
                "n_solusi": r.n_solutions,
            })
    dfm = pd.DataFrame(metrik)

    # Solusi kompromi: entropy weighting + TOPSIS pada front gabungan terbaik
    algo_terbaik = dfm.groupby("algoritma")["hv"].mean().idxmax()
    run_terbaik = max(hasil[algo_terbaik],
                      key=lambda r: hypervolume(r.F, ref))
    F, X = run_terbaik.F, run_terbaik.X
    skor = topsis(F, entropy_weights(F))
    pilih = int(np.argmax(skor))
    x_moo = X[pilih]

    # Baseline disamakan total belanjanya agar perbandingan adil
    x_base = alokasi_baseline(data, float(x_moo.sum()))
    e_moo, e_base = evaluasi_alokasi(data, x_moo), evaluasi_alokasi(data, x_base)

    return {
        "skenario": sk.label, "efficacy": sk.efficacy,
        "biaya_heterogen": sk.biaya_heterogen,
        "need_proporsional": sk.need_proporsional,
        "algo_terbaik": algo_terbaik,
        "metrik": dfm,
        "x_moo": x_moo, "x_base": x_base,
        "F_terbaik": F,
        "eval_moo": e_moo, "eval_base": e_base,
        "perbaikan_f1": (e_base["f1_risiko"] - e_moo["f1_risiko"])
                        / e_base["f1_risiko"] * 100,
        "perbaikan_f3": (e_base["f3_gini"] - e_moo["f3_gini"])
                        / e_base["f3_gini"] * 100 if e_base["f3_gini"] > 0 else 0.0,
    }


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    PARETO.mkdir(parents=True, exist_ok=True)

    ring = json.loads((TABLES / "ringkasan_eksperimen.json").read_text("utf-8"))
    model = ring["E3"]["model_dipakai"]
    print(f"Koefisien risiko dari prediksi luar sampel model '{model}' tahun {TAHUN}")

    df = risiko_dari_prediksi(model, TAHUN)
    rho = sps.spearmanr(df["risk_pred"], df["risk_aktual"])
    print(f"  Spearman risiko prediksi vs aktual: rho={rho[0]:.4f} p={rho[1]:.2e}")
    print(f"  {len(df)} provinsi | prioritas kelas 1-2: "
          f"{int((df['kelas_ikp'] <= 2).sum())}")

    print(f"\nMenjalankan {len(SKENARIO)} skenario x {len(ALGOS)} algoritma "
          f"x {N_RUNS} run (pop={POP}, gen={NGEN}) ...")
    t0 = time.time()
    hasil = []
    for i, sk in enumerate(SKENARIO, 1):
        h = jalankan_skenario(df, sk, "risk_pred")
        hasil.append(h)
        print(f"  [{i:>2}/{len(SKENARIO)}] {sk.label:<34} "
              f"algo={h['algo_terbaik']:<6} "
              f"dF1={h['perbaikan_f1']:>6.2f}%  dF3={h['perbaikan_f3']:>6.2f}%  "
              f"({time.time() - t0:.0f}s)", flush=True)

    # ---------- Tabel metrik MOO + uji antar algoritma ----------
    metrik = pd.concat([h["metrik"] for h in hasil], ignore_index=True)
    metrik.to_csv(TABLES / "tab6_metrik_moo.csv", index=False)

    rangkum = (metrik.groupby("algoritma")[["hv", "igd_plus", "spacing"]]
               .agg(["mean", "std"]).round(6))
    rangkum.columns = ["_".join(c) for c in rangkum.columns]
    print("\nMetrik MOO (rata-rata seluruh skenario dan run):")
    print(rangkum.to_string())
    rangkum.reset_index().to_csv(TABLES / "tab6b_ringkasan_moo.csv", index=False)

    print("\nUji Wilcoxon rank-sum antar algoritma pada Hypervolume:")
    uji = []
    for a, b in [("nsga2", "nsga3"), ("nsga2", "spea2"), ("nsga3", "spea2")]:
        ha = metrik.loc[metrik["algoritma"] == a, "hv"].to_numpy()
        hb = metrik.loc[metrik["algoritma"] == b, "hv"].to_numpy()
        st, p = sps.ranksums(ha, hb)
        uji.append({"a": a, "b": b, "statistic": float(st), "p_value": float(p),
                    "mean_a": float(ha.mean()), "mean_b": float(hb.mean()),
                    "signifikan_005": bool(p < 0.05)})
        print(f"  {a} vs {b}: z={st:>7.3f} p={p:.3e} "
              f"{'signifikan' if p < 0.05 else 'tidak signifikan'}")
    pd.DataFrame(uji).to_csv(TABLES / "tab6c_uji_algoritma.csv", index=False)

    # ---------- Ketahanan keunggulan MOO terhadap skenario ----------
    sens = pd.DataFrame([{
        "skenario": h["skenario"], "efficacy": h["efficacy"],
        "biaya_heterogen": h["biaya_heterogen"],
        "need_proporsional": h["need_proporsional"],
        "algo_terbaik": h["algo_terbaik"],
        "f1_baseline": h["eval_base"]["f1_risiko"],
        "f1_moo": h["eval_moo"]["f1_risiko"],
        "perbaikan_f1_persen": h["perbaikan_f1"],
        "f3_baseline": h["eval_base"]["f3_gini"],
        "f3_moo": h["eval_moo"]["f3_gini"],
        "perbaikan_f3_persen": h["perbaikan_f3"],
        "total_belanja": h["eval_moo"]["total_belanja"],
    } for h in hasil]).round(5)
    sens.to_csv(TABLES / "tab7_sensitivitas_skenario.csv", index=False)

    print(f"\n{'=' * 74}")
    print("KETAHANAN KEUNGGULAN MOO TERHADAP ASUMSI PARAMETER")
    print(f"{'=' * 74}")
    print(f"  Skenario diuji            : {len(sens)}")
    print(f"  Perbaikan f1 (sisa risiko): "
          f"median {sens['perbaikan_f1_persen'].median():.2f}%  "
          f"rentang {sens['perbaikan_f1_persen'].min():.2f}% "
          f"s.d. {sens['perbaikan_f1_persen'].max():.2f}%")
    print(f"  Perbaikan f3 (ketimpangan): "
          f"median {sens['perbaikan_f3_persen'].median():.2f}%  "
          f"rentang {sens['perbaikan_f3_persen'].min():.2f}% "
          f"s.d. {sens['perbaikan_f3_persen'].max():.2f}%")
    n_unggul = int((sens["perbaikan_f1_persen"] > 0).sum())
    print(f"  Skenario dengan MOO unggul: {n_unggul}/{len(sens)}")
    st, p = sps.wilcoxon(sens["f1_moo"], sens["f1_baseline"])
    print(f"  Wilcoxon berpasangan f1   : stat={st:.1f} p={p:.3e} "
          f"{'signifikan' if p < 0.05 else 'tidak signifikan'}")

    # ---------- Peringkat prioritas pada skenario acuan ----------
    acuan = next(h for h in hasil
                 if h["skenario"] == Skenario(0.6, False, False).label)
    data_acuan = bangun_data(df, Skenario(0.6, False, False), "risk_pred")
    x_moo, x_base = acuan["x_moo"], acuan["x_base"]

    prioritas = pd.DataFrame({
        "kode_prov": df["kode_prov"], "nama_prov": df["nama_prov"],
        "ikp_pred": df["ikp_pred"].round(2),
        "ikp_aktual": df["ikp_aktual"].round(2),
        "risk_pred": df["risk_pred"].round(4),
        "alokasi_moo": x_moo.round(5),
        "alokasi_baseline": x_base.round(5),
        "sisa_risiko_moo": sisa_risiko(data_acuan, x_moo).round(4),
        "sisa_risiko_baseline": sisa_risiko(data_acuan, x_base).round(4),
    })
    prioritas["peringkat_moo"] = prioritas["alokasi_moo"].rank(
        ascending=False, method="first").astype(int)
    prioritas["peringkat_ikp"] = prioritas["ikp_pred"].rank(
        ascending=True, method="first").astype(int)
    prioritas["geser"] = prioritas["peringkat_ikp"] - prioritas["peringkat_moo"]
    prioritas = prioritas.sort_values("peringkat_moo")
    prioritas.to_csv(TABLES / "tab8_prioritas_provinsi.csv", index=False)

    n_geser = int((prioritas["geser"].abs() >= 3).sum())
    print(f"\n  {n_geser} dari {len(prioritas)} provinsi bergeser >= 3 peringkat "
          "dibanding ranking IKP murni")
    print("\n  10 provinsi prioritas teratas menurut MOO:")
    print(prioritas.head(10)[["nama_prov", "ikp_pred", "alokasi_moo",
                              "peringkat_moo", "peringkat_ikp", "geser"]]
          .to_string(index=False))

    np.savetxt(PARETO / f"pareto_F_{TAHUN}.csv", acuan["F_terbaik"],
               delimiter=",", header="f1_risiko,f2_biaya,f3_gini", comments="")
    print(f"\n  Front Pareto acuan: {len(acuan['F_terbaik'])} solusi -> "
          f"results/pareto/pareto_F_{TAHUN}.csv")

    (TABLES / "ringkasan_moo.json").write_text(json.dumps({
        "tahun": TAHUN, "model_risiko": model,
        "spearman_pred_vs_aktual": float(rho[0]),
        "n_skenario": len(sens), "n_runs_per_algo": N_RUNS,
        "pop_size": POP, "n_gen": NGEN,
        "perbaikan_f1_median": float(sens["perbaikan_f1_persen"].median()),
        "perbaikan_f1_min": float(sens["perbaikan_f1_persen"].min()),
        "perbaikan_f1_maks": float(sens["perbaikan_f1_persen"].max()),
        "perbaikan_f3_median": float(sens["perbaikan_f3_persen"].median()),
        "skenario_moo_unggul": n_unggul,
        "wilcoxon_p": float(p),
        "provinsi_bergeser_3plus": n_geser,
        "hv_rata": {a: float(metrik.loc[metrik["algoritma"] == a, "hv"].mean())
                    for a in ALGOS},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal waktu: {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
