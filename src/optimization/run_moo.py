"""Runner Multi-Objective Optimization: menjalankan NSGA-II / NSGA-III / SPEA2
pada :class:`FoodSecurityAllocationProblem` dan menghitung metrik kualitas front.

CATATAN PEMILIHAN ALGORITMA. Rencana awal memakai MOEA/D sebagai pembanding
berbasis dekomposisi, tetapi implementasi MOEA/D di pymoo **tidak mendukung
kendala** (`AssertionError: This implementation of MOEAD does not support any
constraints`). Problem ini memiliki kendala pagu anggaran dan jaminan alokasi
minimum bagi provinsi prioritas — keduanya inti dari rumusan kebijakan dan
tidak boleh dilepas hanya demi mengakomodasi satu algoritma. SPEA2 dipakai
sebagai pembanding ketiga karena mendukung kendala dan berasal dari keluarga
berbeda (kekuatan Pareto), sehingga tetap memberi keragaman pembanding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

from .problem import FoodSecurityAllocationProblem

ALGORITHMS = ("nsga2", "nsga3", "spea2")


@dataclass
class MOOResult:
    algorithm: str
    seed: int
    F: np.ndarray            # nilai objektif solusi non-dominated
    X: np.ndarray            # variabel keputusan (belum dinormalisasi)
    X_norm: np.ndarray       # alokasi ternormalisasi, sum = 1
    n_solutions: int
    n_evals: int


def _build_algorithm(name: str, n_obj: int, pop_size: int, crossover, mutation):
    name = name.lower()
    if name == "nsga2":
        return NSGA2(
            pop_size=pop_size,
            sampling=FloatRandomSampling(),
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )
    if name == "nsga3":
        ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=12)
        return NSGA3(
            ref_dirs=ref_dirs,
            pop_size=pop_size,
            sampling=FloatRandomSampling(),
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )
    if name == "spea2":
        return SPEA2(
            pop_size=pop_size,
            sampling=FloatRandomSampling(),
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )
    raise ValueError(f"Algoritma tidak dikenal: {name!r}. Pilihan: {ALGORITHMS}")


def run(
    problem: FoodSecurityAllocationProblem,
    algorithm: str = "nsga2",
    pop_size: int = 200,
    n_gen: int = 500,
    seed: int = 42,
    sbx_eta: float = 15.0,
    sbx_prob: float = 0.9,
    pm_eta: float = 20.0,
    verbose: bool = False,
) -> MOOResult:
    """Jalankan satu independent run dan kembalikan front non-dominated."""
    crossover = SBX(eta=sbx_eta, prob=sbx_prob)
    mutation = PM(eta=pm_eta)
    algo = _build_algorithm(algorithm, problem.n_obj, pop_size, crossover, mutation)

    res = minimize(
        problem,
        algo,
        ("n_gen", n_gen),
        seed=seed,
        save_history=False,
        verbose=verbose,
    )

    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    X_norm = np.apply_along_axis(problem.normalize, 1, X)

    return MOOResult(
        algorithm=algorithm,
        seed=seed,
        F=F,
        X=X,
        X_norm=X_norm,
        n_solutions=F.shape[0],
        n_evals=int(res.algorithm.evaluator.n_eval),
    )


def reference_point(fronts, margin: float = 0.1) -> np.ndarray:
    """Titik referensi hypervolume dari nadir gabungan seluruh front + margin."""
    stacked = np.vstack([np.atleast_2d(f) for f in fronts])
    nadir = stacked.max(axis=0)
    ideal = stacked.min(axis=0)
    span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
    return nadir + margin * span


def hypervolume(F: np.ndarray, ref_point: np.ndarray) -> float:
    return float(HV(ref_point=np.asarray(ref_point, dtype=float))(np.atleast_2d(F)))


def spacing(F: np.ndarray) -> float:
    """Metrik Spacing (Schott). Makin kecil = distribusi makin merata."""
    F = np.atleast_2d(F)
    if F.shape[0] < 2:
        return 0.0
    diff = np.abs(F[:, None, :] - F[None, :, :]).sum(axis=2)
    np.fill_diagonal(diff, np.inf)
    d = diff.min(axis=1)
    return float(np.sqrt(np.mean((d.mean() - d) ** 2)))


def igd_plus(F: np.ndarray, reference_front: np.ndarray) -> float:
    """IGD+ (Ishibuchi et al.) — dominance-compliant, untuk minimisasi."""
    F = np.atleast_2d(F)
    R = np.atleast_2d(reference_front)
    diff = np.clip(F[None, :, :] - R[:, None, :], 0.0, None)
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return float(dist.min(axis=1).mean())
