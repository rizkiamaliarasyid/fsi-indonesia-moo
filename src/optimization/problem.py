"""Definisi problem Multi-Objective Optimization untuk alokasi intervensi
ketahanan pangan antarprovinsi.

Formulasi (semua objektif diminimalkan, sesuai konvensi pymoo):

    Variabel keputusan
        x = (x_1, ..., x_n),  x_i in [0, cap_i]
        x_i = porsi anggaran total yang dibelanjakan di provinsi i.
        TIDAK dipaksa berjumlah 1: total belanja justru menjadi objektif.

    f1  Sisa risiko tertimbang populasi
        f1(x) = sum_i  w_i * risk_i * (1 - eff_i * s_i(x))
        dengan s_i(x) = min(1, x_i / need_i) = tingkat pemenuhan kebutuhan

    f2  Total biaya intervensi
        f2(x) = sum_i  cost_i * x_i * B

    f3  Ketimpangan hasil (Gini dari sisa risiko antarprovinsi)
        f3(x) = Gini({risk_i * (1 - eff_i * s_i(x))})

    Kendala
        g0: sum_i x_i - 1 <= 0                  (pagu anggaran)
        gk: min_alloc - x_i <= 0                (jaminan minimum provinsi prioritas)

CATATAN DESAIN: versi awal memaksa sum(x) = 1, yang membuat f2 konstan
sehingga objektif biaya menjadi degenerate dan Hypervolume runtuh ke nol.
Dengan membebaskan total belanja dan memindahkannya menjadi kendala pagu,
ketiga objektif menjadi benar-benar saling bertentangan: membelanjakan lebih
banyak menurunkan risiko tetapi menaikkan biaya.

Referensi konsep: predict-then-optimize (output model ML menjadi koefisien
fungsi objektif), lihat docs/roadmap.md Tahap 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pymoo.core.problem import ElementwiseProblem


def gini(values: np.ndarray) -> float:
    """Koefisien Gini untuk array non-negatif.

    Nilai 0 = pemerataan sempurna, mendekati 1 = ketimpangan ekstrem.
    """
    v = np.asarray(values, dtype=float)
    v = np.clip(v, 0.0, None)
    total = v.sum()
    if total <= 1e-12:
        return 0.0
    v = np.sort(v)
    n = v.size
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * v)) / (n * total) - (n + 1.0) / n)


@dataclass
class ProvinceData:
    """Parameter per provinsi yang menjadi koefisien fungsi objektif.

    Attributes
    ----------
    codes:
        Kode BPS provinsi, panjang n.
    risk:
        Risiko rawan pangan hasil prediksi model ML, dinormalisasi ke [0, 1].
        Diperoleh dari ``1 - ikp_hat/100`` atau probabilitas kelas rawan.
    population:
        Jumlah penduduk, dipakai sebagai bobot dampak.
    unit_cost:
        Biaya relatif per unit intervensi (indeks kemahalan/logistik), > 0.
    efficacy:
        Efektivitas marjinal intervensi di provinsi i, dalam [0, 1].
    capacity:
        Batas atas proporsi anggaran yang dapat diserap provinsi i.
    need:
        Kebutuhan anggaran relatif untuk menutup gap penuh. Dipakai untuk
        menghitung tingkat pemenuhan s_i = min(1, x_i / need_i).
    priority_mask:
        Boolean, True untuk provinsi kelas prioritas 1-2 yang wajib
        memperoleh alokasi minimum.
    """

    codes: np.ndarray
    risk: np.ndarray
    population: np.ndarray
    unit_cost: np.ndarray
    efficacy: np.ndarray
    capacity: np.ndarray
    need: np.ndarray
    priority_mask: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        arrays = {
            "risk": self.risk,
            "population": self.population,
            "unit_cost": self.unit_cost,
            "efficacy": self.efficacy,
            "capacity": self.capacity,
            "need": self.need,
        }
        for name, arr in arrays.items():
            setattr(self, name, np.asarray(arr, dtype=float))
        n = self.risk.size
        for name, arr in arrays.items():
            if getattr(self, name).size != n:
                raise ValueError(f"Panjang '{name}' ({getattr(self, name).size}) != n ({n})")
        if np.any(self.risk < 0) or np.any(self.risk > 1):
            raise ValueError("risk harus berada di rentang [0, 1]")
        if np.any(self.efficacy < 0) or np.any(self.efficacy > 1):
            raise ValueError("efficacy harus berada di rentang [0, 1]")
        if np.any(self.unit_cost <= 0):
            raise ValueError("unit_cost harus positif")
        if np.any(self.need <= 0):
            raise ValueError("need harus positif")
        if self.priority_mask is None:
            self.priority_mask = np.zeros(n, dtype=bool)
        else:
            self.priority_mask = np.asarray(self.priority_mask, dtype=bool)

    @property
    def n(self) -> int:
        return int(self.risk.size)

    @property
    def pop_weight(self) -> np.ndarray:
        """Bobot populasi ternormalisasi (menjumlah ke 1)."""
        return self.population / self.population.sum()


class FoodSecurityAllocationProblem(ElementwiseProblem):
    """Problem alokasi anggaran intervensi ketahanan pangan (3 objektif).

    Parameters
    ----------
    data:
        Parameter per provinsi.
    total_budget:
        Total anggaran B dalam satuan moneter. Hanya menskalakan f2.
    min_alloc_priority:
        Alokasi minimum yang dijamin untuk provinsi prioritas (kendala g).
    """

    def __init__(
        self,
        data: ProvinceData,
        total_budget: float = 1.0,
        min_alloc_priority: float = 0.01,
    ) -> None:
        n_priority = int(data.priority_mask.sum())
        # g0 = pagu anggaran; sisanya jaminan alokasi minimum provinsi prioritas
        super().__init__(
            n_var=data.n,
            n_obj=3,
            n_ieq_constr=1 + n_priority,
            xl=np.zeros(data.n),
            xu=data.capacity.copy(),
        )
        # Ditetapkan setelah super().__init__ karena pymoo.Problem memakai
        # atribut `self.data` untuk menyimpan kwargs.
        self.province_data = data
        self.total_budget = float(total_budget)
        self.min_alloc_priority = float(min_alloc_priority)

    @staticmethod
    def normalize(x: np.ndarray) -> np.ndarray:
        """Proporsi relatif alokasi, dipakai hanya untuk pelaporan.

        Optimisasi sendiri bekerja pada nilai belanja absolut `x`, karena
        total belanja merupakan salah satu objektif.
        """
        x = np.asarray(x, dtype=float)
        total = x.sum()
        if total <= 1e-12:
            return np.full_like(x, 1.0 / x.size)
        return x / total

    def _fulfillment(self, x: np.ndarray) -> np.ndarray:
        """Tingkat pemenuhan kebutuhan s_i in [0, 1]."""
        return np.minimum(1.0, x / self.province_data.need)

    def residual_risk(self, x: np.ndarray) -> np.ndarray:
        """Sisa risiko per provinsi setelah intervensi."""
        d = self.province_data
        s = self._fulfillment(x)
        return d.risk * (1.0 - d.efficacy * s)

    def _evaluate(self, x, out, *args, **kwargs) -> None:
        d = self.province_data
        x = np.asarray(x, dtype=float)

        residual = self.residual_risk(x)

        f1 = float(np.sum(d.pop_weight * residual))
        f2 = float(np.sum(d.unit_cost * x) * self.total_budget)
        f3 = gini(residual)

        out["F"] = np.array([f1, f2, f3], dtype=float)

        g = [x.sum() - 1.0]
        if d.priority_mask.any():
            g.extend((self.min_alloc_priority - x[d.priority_mask]).tolist())
        out["G"] = np.array(g, dtype=float)


def build_from_predictions(
    codes,
    ikp_pred,
    population,
    unit_cost=None,
    efficacy=None,
    capacity=None,
    need=None,
    priority_mask=None,
    ikp_scale: float = 100.0,
) -> ProvinceData:
    """Bentuk :class:`ProvinceData` dari output model ML.

    Nilai default yang digunakan bila parameter tidak disediakan bersifat
    netral dan harus diganti dengan estimasi empiris sebelum dipakai untuk
    klaim kebijakan di manuskrip.
    """
    ikp_pred = np.asarray(ikp_pred, dtype=float)
    risk = np.clip(1.0 - ikp_pred / ikp_scale, 0.0, 1.0)
    n = risk.size

    return ProvinceData(
        codes=np.asarray(codes),
        risk=risk,
        population=np.asarray(population, dtype=float),
        unit_cost=np.ones(n) if unit_cost is None else unit_cost,
        efficacy=np.full(n, 0.6) if efficacy is None else efficacy,
        capacity=np.full(n, 0.15) if capacity is None else capacity,
        need=np.full(n, 1.0 / n) if need is None else need,
        priority_mask=priority_mask,
    )
