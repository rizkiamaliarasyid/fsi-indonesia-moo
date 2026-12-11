"""Smoke test: memastikan formulasi MOO berjalan dan menghasilkan Pareto front
yang masuk akal, memakai data sintetis 34 provinsi.

Jalankan:  python -m tests.smoke_moo
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.optimization.problem import FoodSecurityAllocationProblem, build_from_predictions, gini
from src.optimization.run_moo import hypervolume, reference_point, run, spacing

RNG = np.random.default_rng(42)


def make_synthetic(n: int = 34):
    ref = pd.read_csv(Path(__file__).resolve().parents[1] / "data/external/ref_provinsi.csv")
    ref = ref[ref["kode_prov"] == ref["prov_induk"]].head(n)

    ikp_pred = np.clip(RNG.normal(68, 12, size=len(ref)), 25, 95)
    population = RNG.lognormal(mean=14.6, sigma=1.0, size=len(ref))
    unit_cost = np.clip(RNG.normal(1.0, 0.25, size=len(ref)), 0.4, 2.5)
    efficacy = np.clip(RNG.normal(0.6, 0.12, size=len(ref)), 0.2, 0.9)
    need = np.full(len(ref), 1.0 / len(ref)) * RNG.uniform(0.6, 1.6, size=len(ref))
    priority = ikp_pred < 53.42  # kelas prioritas 1-2 sesuai cut-off FSVA

    data = build_from_predictions(
        codes=ref["kode_prov"].to_numpy(),
        ikp_pred=ikp_pred,
        population=population,
        unit_cost=unit_cost,
        efficacy=efficacy,
        capacity=np.full(len(ref), 0.15),
        need=need,
        priority_mask=priority,
    )
    return ref, data


def main() -> int:
    ref, data = make_synthetic()
    print(f"[1] Data sintetis: {data.n} provinsi, {int(data.priority_mask.sum())} berstatus prioritas")
    print(f"    risk  min={data.risk.min():.3f} max={data.risk.max():.3f}")

    problem = FoodSecurityAllocationProblem(data, total_budget=1.0, min_alloc_priority=0.01)
    print(f"[2] Problem: n_var={problem.n_var} n_obj={problem.n_obj} n_constr={problem.n_ieq_constr}")

    results = {}
    for algo in ("nsga2", "nsga3"):
        res = run(problem, algorithm=algo, pop_size=100, n_gen=120, seed=42)
        results[algo] = res
        print(f"[3] {algo:6s} -> {res.n_solutions:3d} solusi Pareto, {res.n_evals} evaluasi")

    ref_pt = reference_point([r.F for r in results.values()])
    print(f"[4] Reference point HV: {np.round(ref_pt, 4)}")

    for algo, res in results.items():
        hv = hypervolume(res.F, ref_pt)
        sp = spacing(res.F)
        print(f"    {algo:6s} HV={hv:.6f}  Spacing={sp:.6f}")

    # Verifikasi kendala terpenuhi
    best = results["nsga2"]
    viol_budget = int((best.X.sum(axis=1) > 1.0 + 1e-6).sum())
    viol_prio = 0
    for x in best.X:
        if data.priority_mask.any() and (x[data.priority_mask] < 0.01 - 1e-6).any():
            viol_prio += 1
    print(f"[5] Pelanggaran pagu anggaran   : {viol_budget}/{best.n_solutions}")
    print(f"    Pelanggaran alokasi minimum : {viol_prio}/{best.n_solutions}")

    # Bandingkan dengan baseline pada total belanja yang sama
    total_spend = float(best.X.sum(axis=1).mean())
    rank_alloc = data.risk / data.risk.sum() * total_spend
    resid_base = data.risk * (1 - data.efficacy * np.minimum(1, rank_alloc / data.need))
    f1_base = float(np.sum(data.pop_weight * resid_base))
    f3_base = gini(resid_base)

    f1_moo = best.F[:, 0].min()
    f3_moo = best.F[:, 2].min()
    print(f"[6] Baseline ranking-IKP : f1(risk)={f1_base:.5f}  f3(gini)={f3_base:.5f}")
    print(f"    MOO best-per-objective: f1(risk)={f1_moo:.5f}  f3(gini)={f3_moo:.5f}")
    print(f"    Perbaikan f1: {(f1_base - f1_moo) / f1_base * 100:.2f}%")

    assert best.n_solutions > 1, "Pareto front seharusnya berisi lebih dari satu solusi"
    assert viol_budget == 0, "Ada solusi yang melanggar pagu anggaran"
    assert best.F[:, 1].std() > 1e-6, "Objektif biaya degenerate (tidak bervariasi)"
    print("\nSMOKE TEST LULUS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
