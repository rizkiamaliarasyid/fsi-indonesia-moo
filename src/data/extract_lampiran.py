"""Ekstraksi lampiran dokumen IKP/FSVA resmi.

Lampiran memuat data yang tidak ada di tabel peringkat utama, dan justru di
sinilah dua kekurangan terbesar panel tertutup:

* **Fitur untuk level kabupaten/kota.** Sebelumnya level analisis utama hanya
  punya target tanpa satu pun variabel penjelas.
* **Tahun yang dikira hilang.** Skor komposit pada lampiran *adalah* nilai IKP.
  `ikp_2022.pdf` memuat kolom 2021, dan `fsva_2024_nasional.pdf` memuat kolom
  2023 — dua tahun yang tidak punya dokumen tersendiri dan di badan laporan
  hanya muncul sebagai grafik raster.

Skema tabel **dideteksi dari blok judul kolom**, bukan dari nomor lampiran,
karena penomoran berbeda antar dokumen (di FSVA 2024 tabel pilar provinsi
adalah Lampiran 7, di IKP 2022 adalah Lampiran 3).

Tiga bentuk yang dikenali:

| Bentuk | Penanda judul | Nilai per baris |
|---|---|---|
| Indikator mentah | memuat `NCPR`/`STUNTING` | 9 (kabupaten) atau 8 (kota) |
| Pilar satu tahun | memuat `KOMPOSIT` atau `(IK)` | 4 (kab/prov) atau 3 (kota) |
| Pilar dua tahun | judul memuat dua tahun | kelipatan dua dari di atas |

Kota tidak memiliki pilar ketersediaan maupun indikator NCPR karena rasio
konsumsi normatif terhadap produksi serealia tidak berlaku untuk wilayah kota.

Jalankan:  python -m src.data.extract_lampiran
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pdfplumber

from src.data.extract_ikp import ALIASES as ALIASES_PROV
from src.data.extract_ikp import normalize_name
from src.data.extract_ikp_kabkota import load_reference, normalize

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "fsva"
REF_PROV = ROOT / "data" / "external" / "ref_provinsi.csv"
OUT_DIR = ROOT / "data" / "interim"

IND_KAB = ["ncpr", "pov", "food", "elec", "water", "life", "health",
           "school", "stunting"]
IND_KOTA = [c for c in IND_KAB if c != "ncpr"]

PILAR_KAB = ["ketersediaan", "keterjangkauan", "pemanfaatan", "komposit"]
PILAR_KOTA = ["keterjangkauan", "pemanfaatan", "komposit"]


@dataclass(frozen=True)
class DocSpec:
    berkas: str
    mulai_hlm: int
    tahun_default: int


DOCS = [
    # `ikp_2019.pdf` SENGAJA TIDAK DIIKUTKAN. Lampirannya mengulang judul kolom
    # "No. Kabupaten" di atas tabel kota, sehingga baris kota tertempel ke
    # kabupaten bernama sama (Solok, Madiun, Bogor, ...). Uji konsistensi
    # menangkapnya sebagai selisih 2,53 poin pada 2019. Kerugiannya hanya
    # sub-indeks pilar 2019 — nilai IKP 2019 sendiri sudah lengkap 514/514 dari
    # Tabel 4 & 5 lewat `src/data/extract_ikp_kabkota.py`.
    DocSpec("ikp_2020.pdf", 24, 2020),
    DocSpec("ikp_2022.pdf", 35, 2022),
    DocSpec("fsva_2024_nasional.pdf", 160, 2024),
]

NUMTOK = re.compile(r"-?\d{1,3},\d{1,2}")
ROW_START = re.compile(r"^\s*(\d{1,3})\s+(.*)$")
TAHUN = re.compile(r"\b(20\d{2})\b")

ALIASES_TAMBAHAN = {
    "d.i yogyakarta": "DI Yogyakarta",
    "d.i. yogyakarta": "DI Yogyakarta",
    "kep. bangka belitung": "Kepulauan Bangka Belitung",
    "kep. riau": "Kepulauan Riau",
}


def kolom_pilar(level: str) -> list[str]:
    return PILAR_KOTA if level == "Kota" else PILAR_KAB


def kolom_indikator(level: str) -> list[str]:
    return IND_KOTA if level == "Kota" else IND_KAB


def baca_judul(lines: list[str]) -> str:
    return " ".join(" ".join(lines[:8]).split())


def deteksi_level(head: str) -> str | None:
    """Tentukan level tabel dari blok judul.

    Judul lampiran ("... Wilayah Kota") diperiksa lebih dulu daripada judul
    kolom ("No. Kabupaten"), karena `ikp_2019.pdf` mengulang judul kolom
    **kabupaten** di atas tabel kota — kesalahan dokumen aslinya. Mengikuti
    judul kolom membuat baris kota tertempel ke kabupaten bernama mirip.
    """
    u = head.upper()
    if "PROVINSI/" in u:
        if "KABUPATEN" in u:
            return "Kabupaten"
        if "KOTA" in u:
            return "Kota"
        return None
    if re.search(r"\bWILAYAH\s+KOTA\b", u):
        return "Kota"
    if re.search(r"\bWILAYAH\s+KABUPATEN\b", u):
        return "Kabupaten"
    if re.search(r"\bWILAYAH\s+PROVINSI\b", u):
        return "Provinsi"
    if re.search(r"\bNO\.?\s+KABUPATEN\b", u):
        return "Kabupaten"
    if re.search(r"\bNO\.?\s+KOTA\b", u):
        return "Kota"
    if "PROVINSI" in u:
        return "Provinsi"
    return None


def deteksi_skema(head: str) -> str | None:
    u = head.upper()
    if "NCPR" in u or "STUNTING" in u:
        return "indikator"
    if "KOMPOSIT" in u or "(IK)" in u or "KETAHANAN" in u:
        return "pilar"
    return None


def deteksi_tahun(head: str, default: int) -> list[int]:
    tahun = sorted({int(t) for t in TAHUN.findall(head) if 2015 <= int(t) <= 2030})
    return tahun if tahun else [default]


def kolom_dari_modus(skema: str, modus: int, n_tahun: int) -> list[str] | None:
    """Tentukan set kolom dari jumlah nilai yang paling sering muncul.

    Jumlah kolom TIDAK dapat disimpulkan dari level maupun judul. Lampiran kota
    pada `ikp_2020.pdf` memuat empat kolom pilar, sedangkan pada `ikp_2022.pdf`
    dan `fsva_2024_nasional.pdf` hanya tiga. Judulnya pun menyesatkan: judul
    Lampiran 2 `ikp_2022.pdf` menyebut "Indeks Ketersediaan" padahal tabelnya
    tidak memuat kolom itu. Data sendirilah penentu yang andal.
    """
    if skema == "indikator":
        if modus == len(IND_KAB):
            return list(IND_KAB)
        if modus == len(IND_KOTA):
            return list(IND_KOTA)
        return None

    if n_tahun <= 0 or modus % n_tahun:
        return None
    per = modus // n_tahun
    if per == len(PILAR_KAB):
        return list(PILAR_KAB)
    if per == len(PILAR_KOTA):
        return list(PILAR_KOTA)
    return None


def scan(spec: DocSpec) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    anomali: list[str] = []
    level = skema = None
    tahun: list[int] = []
    # Level yang ditetapkan judul lampiran tidak boleh ditimpa judul kolom
    # halaman lanjutan, yang pada sebagian dokumen salah cetak.
    terkunci = False

    path = RAW_DIR / spec.berkas
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            if i + 1 < spec.mulai_hlm:
                continue
            text = page.extract_text() or ""
            if not text or text.count("....") >= 3:
                continue

            lines = text.splitlines()
            head = baca_judul(lines)
            lv, sk = deteksi_level(head), deteksi_skema(head)
            if "LAMPIRAN" in head.upper():
                terkunci = lv is not None
                if lv:
                    level = lv
                if sk:
                    skema = sk
                tahun = deteksi_tahun(head, spec.tahun_default)
            elif lv and sk and not terkunci:
                level, skema = lv, sk
                tahun = deteksi_tahun(head, spec.tahun_default)
            elif sk and skema is None:
                skema = sk
                tahun = tahun or deteksi_tahun(head, spec.tahun_default)
            if level is None or skema is None:
                continue

            kandidat: list[tuple[str, list[str], str]] = []
            for ln in lines:
                m = ROW_START.match(ln)
                if not m:
                    continue
                sisa = m.group(2)
                nums = NUMTOK.findall(sisa)
                if not nums:
                    continue
                awal = NUMTOK.search(sisa)
                nama = sisa[: awal.start()].strip()
                if not nama or any(ch.isdigit() for ch in nama):
                    continue
                kandidat.append((" ".join(nama.split()), nums, ln))

            if not kandidat:
                continue

            jumlah = [len(n) for _, n, _ in kandidat]
            modus = max(set(jumlah), key=jumlah.count)
            kolom = kolom_dari_modus(skema, modus, len(tahun))
            if kolom is None:
                anomali.append(f"{spec.berkas} hlm{i + 1} {level}/{skema}: "
                               f"modus {modus} nilai tidak cocok skema apa pun")
                continue

            for nama, nums, ln in kandidat:
                if len(nums) != modus:
                    anomali.append(f"{spec.berkas} hlm{i + 1} {level}/{skema}: "
                                   f"{len(nums)} nilai (modus {modus}) | {ln.strip()[:60]}")
                    continue
                rows.append(
                    {
                        "berkas": spec.berkas,
                        "level": level,
                        "skema": skema,
                        "tahun": list(tahun),
                        "kolom": kolom,
                        "nama_mentah": nama,
                        "nilai": [float(v.replace(",", ".")) for v in nums],
                        "halaman": i + 1,
                    }
                )
    return rows, anomali


def cocokkan_kabkota(rows: list[dict], lookup) -> tuple[list[dict], list[str]]:
    out, gagal = [], []
    for r in rows:
        hit = lookup.get((r["level"], normalize(r["nama_mentah"], r["level"])))
        if hit is None:
            gagal.append(f"{r['berkas']} {r['level']} '{r['nama_mentah']}'")
            continue
        out.append({**r, **hit})
    return out, gagal


def cocokkan_provinsi(rows: list[dict]) -> tuple[list[dict], list[str]]:
    ref = pd.read_csv(REF_PROV)
    peta = {normalize_name(n).lower(): int(k)
            for k, n in zip(ref["kode_prov"], ref["nama_prov"])}
    for alias, kanon in {**ALIASES_PROV, **ALIASES_TAMBAHAN}.items():
        kode = peta.get(str(kanon).lower())
        if kode is not None:
            peta[alias.lower()] = kode

    nama_kanon = ref.set_index("kode_prov")["nama_prov"]
    out, gagal = [], []
    for r in rows:
        kode = peta.get(normalize_name(r["nama_mentah"]).lower())
        if kode is None:
            gagal.append(f"{r['berkas']} Provinsi '{r['nama_mentah']}'")
            continue
        out.append({**r, "kode_prov": kode, "nama_prov": nama_kanon[kode]})
    return out, gagal


def bentang(rows: list[dict], kunci: list[str]) -> pd.DataFrame:
    """Ubah daftar nilai menjadi baris panjang per tahun."""
    baris = []
    for r in rows:
        kolom = r["kolom"]
        n = len(kolom)
        tahun = r["tahun"] if r["skema"] == "pilar" else r["tahun"][-1:]
        for idx, th in enumerate(tahun):
            rec = {k: r[k] for k in kunci}
            rec["tahun"] = th
            rec["sumber_pdf"] = r["berkas"]
            rec["halaman"] = r["halaman"]
            rec.update(dict(zip(kolom, r["nilai"][idx * n: (idx + 1) * n])))
            baris.append(rec)
    return pd.DataFrame(baris)


def main() -> int:
    lookup, _ = load_reference()
    semua: list[dict] = []
    semua_anomali: list[str] = []

    print("Memindai lampiran:")
    for spec in DOCS:
        if not (RAW_DIR / spec.berkas).exists():
            print(f"  [ -- ] {spec.berkas}: berkas tidak ada")
            continue
        rows, anomali = scan(spec)
        semua += rows
        semua_anomali += anomali
        ringkas: dict[tuple, int] = {}
        for r in rows:
            k = (r["level"], r["skema"], tuple(r["tahun"]))
            ringkas[k] = ringkas.get(k, 0) + 1
        print(f"  [ OK ] {spec.berkas}: {len(rows)} baris")
        for k, v in sorted(ringkas.items()):
            print(f"           {k[0]:<10} {k[1]:<10} tahun {list(k[2])}: {v} baris")

    if semua_anomali:
        print(f"\n[!] {len(semua_anomali)} baris dengan jumlah nilai tidak sesuai:")
        for a in semua_anomali[:15]:
            print(f"    {a}")

    kk = [r for r in semua if r["level"] in {"Kabupaten", "Kota"}]
    pv = [r for r in semua if r["level"] == "Provinsi"]
    kk_ok, gagal_kk = cocokkan_kabkota(kk, lookup)
    pv_ok, gagal_pv = cocokkan_provinsi(pv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kunci_kk = ["kode_kabkota", "nama_kabkota", "kode_prov", "kode_prov_induk"]

    ind = bentang([r for r in kk_ok if r["skema"] == "indikator"], kunci_kk)
    if len(ind):
        ind = ind.drop_duplicates(["kode_kabkota", "tahun"])
        dest = OUT_DIR / "lampiran_indikator_kabkota.csv"
        ind.sort_values(["tahun", "kode_kabkota"]).to_csv(dest, index=False)
        print(f"\nTersimpan: {dest}")
        for t, g in ind.groupby("tahun"):
            print(f"  {int(t)}: {len(g)} wilayah")

    pil_kk = bentang([r for r in kk_ok if r["skema"] == "pilar"], kunci_kk)
    if len(pil_kk):
        pil_kk = pil_kk.drop_duplicates(["kode_kabkota", "tahun"])
        dest = OUT_DIR / "lampiran_pilar_kabkota.csv"
        pil_kk.sort_values(["tahun", "kode_kabkota"]).to_csv(dest, index=False)
        print(f"\nTersimpan: {dest}")
        for t, g in pil_kk.groupby("tahun"):
            print(f"  {int(t)}: {len(g):>3} wilayah  komposit "
                  f"{g['komposit'].min():.2f}-{g['komposit'].max():.2f}")

    pil_pv = bentang([r for r in pv_ok if r["skema"] == "pilar"],
                     ["kode_prov", "nama_prov"])
    if len(pil_pv):
        pil_pv = pil_pv.drop_duplicates(["kode_prov", "tahun"])
        dest = OUT_DIR / "lampiran_pilar_provinsi.csv"
        pil_pv.sort_values(["tahun", "kode_prov"]).to_csv(dest, index=False)
        print(f"\nTersimpan: {dest}")
        for t, g in pil_pv.groupby("tahun"):
            print(f"  {int(t)}: {len(g):>3} provinsi  komposit "
                  f"{g['komposit'].min():.2f}-{g['komposit'].max():.2f}")

    gagal = sorted(set(gagal_kk + gagal_pv))
    if gagal:
        print(f"\n[!] {len(gagal)} nama tidak terpetakan:")
        for g in gagal[:25]:
            print(f"    {g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
