"""Ablasi sumber koefisien risiko: prediksi MLP versus baseline persistensi.

Pertanyaan yang dijawab: apakah tahap prediksi pembelajaran mesin benar-benar
mengubah keputusan alokasi, atau koefisien risiko dari baseline persistensi
menghasilkan alokasi yang setara?

Seluruh pengaturan disamakan dengan ``src.optimization.experiment``: 12
skenario, tiga algoritma, 15 seed (0-14), populasi 120, 300 generasi. Satu-
satunya yang berbeda adalah kolom prediksi yang dipakai untuk menurunkan
koefisien risiko.

Beban kerjanya 1.080 run optimisasi yang saling independen, sehingga dijalankan
paralel antarproses. Hasil tiap skenario langsung ditulis ke disk dan skenario
yang sudah selesai dilewati pada eksekusi berikutnya, sehingga proses dapat
dilanjutkan bila terhenti.

Keluaran:
    results/tables/tab10_ablasi_risiko.csv      metrik per skenario per sumber
    results/tables/tab10c_ablasi_alokasi.csv    alokasi per provinsi
    results/tables/tab10b_ablasi_selisih.csv    selisih alokasi antarsumber
    results/tables/ringkasan_ablasi.json        ringkasan untuk naskah

Jalankan:  python -m src.optimization.ablation [--workers N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
SUMBER = ("mlp", "persistence")
F_METRIK = TABLES / "tab10_ablasi_risiko.csv"
F_ALOKASI = TABLES / "tab10c_ablasi_alokasi.csv"
F_SELISIH = TABLES / "tab10b_ablasi_selisih.csv"
F_RINGKAS = TABLES / "ringkasan_ablasi.json"


def kerjakan(tugas: tuple[str, int]) -> dict:
    """Satu skenario untuk satu sumber risiko (45 run optimisasi)."""
    from src.optimization.experiment import (N_RUNS, SKENARIO, TAHUN,
                                             jalankan_skenario,
                                             risiko_dari_prediksi)
    sumber, idx = tugas
    sk = SKENARIO[idx]
    df = risiko_dari_prediksi(sumber, TAHUN)
    res = jalankan_skenario(df, sk, "risk_pred", n_runs=N_RUNS)
    return {
        "sumber_risiko": sumber,
        "skenario": sk.label,
        "efficacy": sk.efficacy,
        "biaya_heterogen": sk.biaya_heterogen,
        "need_proporsional": sk.need_proporsional,
        "algo_terbaik": res["algo_terbaik"],
        "f1_moo": res["eval_moo"]["f1_risiko"],
        "f1_baseline": res["eval_base"]["f1_risiko"],
        "f3_moo": res["eval_moo"]["f3_gini"],
        "f3_baseline": res["eval_base"]["f3_gini"],
        "total_belanja": res["eval_moo"]["total_belanja"],
        "perbaikan_f1_persen": res["perbaikan_f1"],
        "perbaikan_f3_persen": res["perbaikan_f3"],
        "_kode": df["kode_prov"].tolist(),
        "_x_moo": np.asarray(res["x_moo"], dtype=float).tolist(),
        "_x_base": np.asarray(res["x_base"], dtype=float).tolist(),
    }


def banding_risiko() -> dict:
    """Bandingkan vektor risiko kedua sumber sebelum masuk optimisasi."""
    from src.optimization.experiment import TAHUN
    p = pd.read_csv(TABLES / "pred_provinsi.csv")
    p = p[p["tahun_target"] == TAHUN].copy()
    risk = {s: 1.0 - p[s].rank(pct=True) for s in SUMBER}
    risk_akt = 1.0 - p["y"].rank(pct=True)
    geser = (risk["mlp"].rank(ascending=False)
             - risk["persistence"].rank(ascending=False)).abs()
    return {
        "rho_mlp_vs_persistensi": float(sps.spearmanr(risk["mlp"], risk["persistence"])[0]),
        "rho_mlp_vs_aktual": float(sps.spearmanr(risk["mlp"], risk_akt)[0]),
        "rho_persistensi_vs_aktual": float(sps.spearmanr(risk["persistence"], risk_akt)[0]),
        "maks_selisih_risiko": float((risk["mlp"] - risk["persistence"]).abs().max()),
        "n_prov_risiko_geser_ge1": int((geser >= 1).sum()),
        "n_prov_risiko_geser_ge3": int((geser >= 3).sum()),
        "maks_geser_peringkat_risiko": int(geser.max()),
    }


def simpan(rows: list[dict]) -> None:
    metrik = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    pd.DataFrame(metrik).to_csv(F_METRIK, index=False)
    alok = []
    for r in rows:
        for kode, xm, xb in zip(r["_kode"], r["_x_moo"], r["_x_base"]):
            alok.append({"sumber_risiko": r["sumber_risiko"], "skenario": r["skenario"],
                         "kode_prov": kode, "alokasi_moo": xm, "alokasi_baseline": xb})
    pd.DataFrame(alok).to_csv(F_ALOKASI, index=False)


def muat_selesai() -> list[dict]:
    """Muat skenario yang sudah lengkap (metrik dan alokasinya ada)."""
    if not (F_METRIK.exists() and F_ALOKASI.exists()):
        return []
    m = pd.read_csv(F_METRIK)
    a = pd.read_csv(F_ALOKASI)
    rows = []
    for _, r in m.iterrows():
        sub = a[(a["sumber_risiko"] == r["sumber_risiko"])
                & (a["skenario"] == r["skenario"])]
        if sub.empty:
            continue
        d = r.to_dict()
        d["_kode"] = sub["kode_prov"].tolist()
        d["_x_moo"] = sub["alokasi_moo"].tolist()
        d["_x_base"] = sub["alokasi_baseline"].tolist()
        rows.append(d)
    return rows


def ringkas(rows: list[dict], ring: dict, durasi: float) -> dict:
    from src.optimization.experiment import N_RUNS, SKENARIO
    df_all = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                           for r in rows])
    alok = {(r["sumber_risiko"], r["skenario"]): np.asarray(r["_x_moo"]) for r in rows}

    selisih = []
    for sk in SKENARIO:
        a, b = alok.get(("mlp", sk.label)), alok.get(("persistence", sk.label))
        if a is None or b is None:
            continue
        geser = (pd.Series(a).rank(ascending=False)
                 - pd.Series(b).rank(ascending=False)).abs()
        selisih.append({
            "skenario": sk.label,
            "l1_alokasi": float(np.abs(a - b).sum()),
            "maks_selisih_alokasi": float(np.abs(a - b).max()),
            "rho_alokasi": float(sps.spearmanr(a, b)[0]),
            "n_prov_geser_ge3": int((geser >= 3).sum()),
            "maks_geser_peringkat": int(geser.max()),
        })
    ds = pd.DataFrame(selisih)
    ds.to_csv(F_SELISIH, index=False)

    piv = df_all.pivot(index="skenario", columns="sumber_risiko",
                       values="perbaikan_f1_persen")
    wil = sps.wilcoxon(piv["mlp"], piv["persistence"])
    ring.update({
        "n_skenario": len(SKENARIO), "n_runs_per_algo": N_RUNS,
        "perbaikan_f1_median_mlp": float(piv["mlp"].median()),
        "perbaikan_f1_median_persistensi": float(piv["persistence"].median()),
        "perbaikan_f1_rentang_mlp": [float(piv["mlp"].min()), float(piv["mlp"].max())],
        "perbaikan_f1_rentang_persistensi": [float(piv["persistence"].min()),
                                             float(piv["persistence"].max())],
        "selisih_perbaikan_f1_maks": float((piv["mlp"] - piv["persistence"]).abs().max()),
        "wilcoxon_p_perbaikan_f1": float(wil.pvalue),
        "l1_alokasi_median": float(ds["l1_alokasi"].median()),
        "l1_alokasi_maks": float(ds["l1_alokasi"].max()),
        "rho_alokasi_min": float(ds["rho_alokasi"].min()),
        "n_skenario_dengan_geser_ge3": int((ds["n_prov_geser_ge3"] > 0).sum()),
        "maks_geser_peringkat_alokasi": int(ds["maks_geser_peringkat"].max()),
        "durasi_menit": round(durasi / 60, 1),
    })
    F_RINGKAS.write_text(json.dumps(ring, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    return ring


def main() -> int:
    from src.optimization.experiment import SKENARIO
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4,
                    help="jumlah proses paralel (baku 4; RAM mesin terbatas)")
    args = ap.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    mulai = time.time()

    ring = banding_risiko()
    print("Perbandingan vektor risiko (sebelum optimisasi):", flush=True)
    for k, v in ring.items():
        print(f"  {k:30s} {v}", flush=True)

    rows = muat_selesai()
    sudah = {(r["sumber_risiko"], r["skenario"]) for r in rows}
    tugas = [(s, i) for s in SUMBER for i in range(len(SKENARIO))
             if (s, SKENARIO[i].label) not in sudah]
    print(f"\n{len(sudah)} skenario sudah ada, {len(tugas)} perlu dijalankan "
          f"({args.workers} proses paralel)", flush=True)

    if tugas:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(kerjakan, t): t for t in tugas}
            for n, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                rows.append(r)
                simpan(rows)
                print(f"  [{n:2d}/{len(tugas)}] {r['sumber_risiko']:11s} "
                      f"{r['skenario']:34s} perbaikan f1 "
                      f"{r['perbaikan_f1_persen']:6.2f}%  "
                      f"({(time.time() - mulai) / 60:.1f} menit)", flush=True)

    ring = ringkas(rows, ring, time.time() - mulai)
    print("\nRingkasan ablasi:", flush=True)
    for k, v in ring.items():
        print(f"  {k:34s} {v}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
