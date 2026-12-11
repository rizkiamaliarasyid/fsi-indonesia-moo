"""Stabilitas prioritas provinsi pada 360 solusi kompromi.

Eksperimen utama (``src.optimization.experiment``) memilih SATU solusi kompromi
per skenario: run dengan hypervolume tertinggi dari algoritma terbaik. Aturan
itu menyeleksi run memakai metrik yang sama yang dipakai menilai, sehingga
variasi antar-seed tidak pernah terlihat.

Modul ini memakai SELURUH 15 run dari algoritma terbaik:

    12 skenario x 2 sumber risiko x 15 seed = 360 solusi kompromi

Untuk tiap kombinasi (sumber risiko, skenario):

1. Algoritma terbaik diambil dari ``tab10_ablasi_risiko.csv`` (dipilih
   berdasarkan rata-rata hypervolume pada eksperimen ablasi).
2. Seluruh 15 run (seed 0-14) algoritma itu dijalankan ulang.
3. Entropy weighting + TOPSIS diterapkan pada front Pareto SETIAP run.
4. Satu solusi kompromi disimpan dari setiap run.
5. Alokasi dan peringkat seluruh 34 provinsi disimpan.

Seed, populasi, generasi, operator, dan formulasi objektif identik dengan
eksperimen asli, sehingga run ber-hypervolume tertinggi pada tiap kombinasi
mereproduksi alokasi yang tersimpan di ``tab10c_ablasi_alokasi.csv``. Hal itu
diverifikasi otomatis pada akhir proses.

Kelompok konsistensi yang dipakai pada keluaran merupakan konvensi pelaporan
deskriptif, BUKAN ambang kebijakan tervalidasi:

    High consistency      masuk top-10 pada >= 75% dari 360 solusi
    Moderate consistency  masuk top-10 pada >= 25% tetapi < 75%
    Lower consistency     masuk top-10 pada < 25%

Keluaran (tidak menimpa hasil lama):
    results/tables/tab11_alokasi_per_seed.csv      12.240 baris
    results/tables/tab11b_stabilitas_prioritas.csv 34 baris

Jalankan:  python -m src.optimization.stability [--workers N]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
F_ABLASI = TABLES / "tab10_ablasi_risiko.csv"
F_ALOKASI_LAMA = TABLES / "tab10c_ablasi_alokasi.csv"
F_PER_SEED = TABLES / "tab11_alokasi_per_seed.csv"
F_STABIL = TABLES / "tab11b_stabilitas_prioritas.csv"

TOP5_HI, TOP10_HI, TOP10_LO = 5, 10, 0.25
BATAS_HIGH = 0.75


def kerjakan(tugas: tuple[str, str, str]) -> list[dict]:
    """Seluruh 15 run algoritma terbaik untuk satu (sumber risiko, skenario)."""
    from src.optimization.experiment import (N_RUNS, POP, NGEN, SKENARIO, TAHUN,
                                             bangun_data, risiko_dari_prediksi)
    from src.optimization.problem import FoodSecurityAllocationProblem
    from src.optimization.run_moo import run
    from src.optimization.run_real import entropy_weights, topsis

    sumber, label, algo = tugas
    sk = next(s for s in SKENARIO if s.label == label)

    df = risiko_dari_prediksi(sumber, TAHUN)
    data = bangun_data(df, sk, "risk_pred")
    problem = FoodSecurityAllocationProblem(data, total_budget=1.0,
                                            min_alloc_priority=0.01)

    kode = df["kode_prov"].to_numpy()
    nama = df["nama_prov"].to_numpy()

    baris = []
    for seed in range(N_RUNS):
        r = run(problem, algorithm=algo, pop_size=POP, n_gen=NGEN, seed=seed)
        # Solusi kompromi run ini: entropy weighting + TOPSIS pada front-nya
        skor = topsis(r.F, entropy_weights(r.F))
        x = np.asarray(r.X[int(np.argmax(skor))], dtype=float)

        peringkat = pd.Series(x).rank(ascending=False, method="min").astype(int)
        for i in range(len(kode)):
            p = int(peringkat.iloc[i])
            baris.append({
                "risk_source": sumber,
                "scenario": label,
                "algorithm": algo,
                "seed": seed,
                "province_code": int(kode[i]),
                "province_name": str(nama[i]),
                "allocation": float(x[i]),
                "allocation_rank": p,
                "top_5": bool(p <= TOP5_HI),
                "top_10": bool(p <= TOP10_HI),
            })
    return baris


def kelompok(freq10: float) -> str:
    if freq10 >= BATAS_HIGH:
        return "High consistency"
    if freq10 >= TOP10_LO:
        return "Moderate consistency"
    return "Lower consistency"


def ringkas(per_seed: pd.DataFrame) -> pd.DataFrame:
    g = per_seed.groupby(["province_code", "province_name"], sort=False)
    out = g.agg(
        median_allocation=("allocation", "median"),
        median_rank=("allocation_rank", "median"),
        rank_q1=("allocation_rank", lambda s: s.quantile(0.25)),
        rank_q3=("allocation_rank", lambda s: s.quantile(0.75)),
        rank_min=("allocation_rank", "min"),
        rank_max=("allocation_rank", "max"),
        top5_frequency=("top_5", "mean"),
        top10_frequency=("top_10", "mean"),
    ).reset_index()
    out["rank_iqr"] = out["rank_q3"] - out["rank_q1"]
    out["consistency_group"] = out["top10_frequency"].map(kelompok)
    out = out[["province_code", "province_name", "median_allocation",
               "median_rank", "rank_q1", "rank_q3", "rank_iqr",
               "rank_min", "rank_max", "top5_frequency", "top10_frequency",
               "consistency_group"]]
    return out.sort_values(["top10_frequency", "median_rank"],
                           ascending=[False, True]).reset_index(drop=True)


def verifikasi_reproduksi(per_seed: pd.DataFrame) -> dict:
    """Cek bahwa alokasi tersimpan sebelumnya muncul di antara 15 solusi seed."""
    if not F_ALOKASI_LAMA.exists():
        return {"status": "file lama tidak ada"}
    lama = pd.read_csv(F_ALOKASI_LAMA)
    cocok, total = 0, 0
    for (src, sc), g in lama.groupby(["sumber_risiko", "skenario"]):
        total += 1
        ref = g.sort_values("kode_prov")["alokasi_moo"].to_numpy()
        sub = per_seed[(per_seed.risk_source == src) & (per_seed.scenario == sc)]
        if sub.empty:
            continue
        for _, gs in sub.groupby("seed"):
            v = gs.sort_values("province_code")["allocation"].to_numpy()
            if v.shape == ref.shape and np.allclose(v, ref, atol=1e-6):
                cocok += 1
                break
    return {"kombinasi": total, "tereproduksi": cocok}


def main() -> int:
    from src.optimization.experiment import N_RUNS, SKENARIO

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6,
                    help="jumlah proses paralel (baku 6)")
    args = ap.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    if not F_ABLASI.exists():
        raise FileNotFoundError(f"{F_ABLASI} tidak ada. Jalankan src.optimization.ablation dulu.")

    ab = pd.read_csv(F_ABLASI)
    tugas = [(r["sumber_risiko"], r["skenario"], r["algo_terbaik"])
             for _, r in ab.iterrows()]
    n_sol = len(tugas) * N_RUNS

    print(f"Kombinasi (sumber risiko x skenario) : {len(tugas)}")
    print(f"Run per kombinasi                    : {N_RUNS} (seed 0-{N_RUNS - 1})")
    print(f"Total solusi kompromi                : {n_sol}")
    print(f"Algoritma terpilih                   : "
          f"{dict(pd.Series([t[2] for t in tugas]).value_counts())}")
    print(f"Proses paralel                       : {args.workers}\n", flush=True)

    mulai = time.time()
    hasil: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(kerjakan, t): t for t in tugas}
        for n, fut in enumerate(as_completed(futs), 1):
            src, sc, algo = futs[fut]
            hasil.extend(fut.result())
            print(f"  [{n:2d}/{len(tugas)}] {src:11s} {sc:34s} {algo:6s} "
                  f"({(time.time() - mulai) / 60:5.1f} menit)", flush=True)
    durasi = time.time() - mulai

    per_seed = pd.DataFrame(hasil).sort_values(
        ["risk_source", "scenario", "seed", "province_code"]).reset_index(drop=True)
    per_seed.to_csv(F_PER_SEED, index=False)

    stabil = ringkas(per_seed)
    stabil.to_csv(F_STABIL, index=False)

    n_prov = per_seed["province_code"].nunique()
    harapan = n_sol * n_prov
    print(f"\nDurasi rerun          : {durasi / 60:.1f} menit ({durasi:.0f} detik)")
    print(f"Solusi kompromi       : {per_seed.groupby(['risk_source','scenario','seed']).ngroups}")
    print(f"Provinsi              : {n_prov}")
    print(f"Baris tab11           : {len(per_seed)} (harapan {n_sol} x {n_prov} = {harapan})")
    print(f"Validasi jumlah baris : {'LULUS' if len(per_seed) == harapan else 'GAGAL'}")
    print(f"Baris tab11b          : {len(stabil)}")
    print(f"Reproduksi hasil lama : {verifikasi_reproduksi(per_seed)}")
    print(f"\nDitulis: {F_PER_SEED}")
    print(f"Ditulis: {F_STABIL}")
    print("\nKelompok konsistensi (konvensi pelaporan deskriptif, bukan ambang "
          "kebijakan tervalidasi):")
    print(stabil["consistency_group"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
