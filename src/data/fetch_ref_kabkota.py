"""Bangun tabel referensi kabupaten/kota (kode BPS) dari portal SiPangan Bapanas.

Endpoint `\
https://sipangan.badanpangan.go.id/portal/pdi/fsva/cities?provinsi_id={kode}`
mengembalikan pemetaan `{kode_kabkota: nama}` dengan kode BPS 4 digit.

Endpoint ini memiliki dua cacat yang ditangani di sini:

1. **Kebocoran antarprovinsi.** Respons untuk `provinsi_id=11` (Aceh) ikut
   memuat `"3211": "Kabupaten Sumedang"` yang jelas milik Jawa Barat. Karena
   dua digit pertama kode BPS selalu sama dengan kode provinsi, entri yang
   awalannya tidak cocok dibuang.
2. **Provinsi pemekaran.** Portal mengenal 37-38 provinsi. Kolom `kode_prov`
   di sini memakai provinsi induk (34 provinsi) agar konsisten dengan
   `ref_provinsi.csv` dan seluruh panel.

Jalankan:  python -m src.data.fetch_ref_kabkota
Keluaran:  data/external/ref_kabkota.csv
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REF_PROV = ROOT / "data" / "external" / "ref_provinsi.csv"
OUT = ROOT / "data" / "external" / "ref_kabkota.csv"

BASE = "https://sipangan.badanpangan.go.id/portal/pdi/fsva/cities?provinsi_id={}"
PROVINCES = "https://sipangan.badanpangan.go.id/portal/pdi/fsva/provinces"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"

# Ejaan portal berbeda dari ejaan kanonis proyek untuk beberapa provinsi
EJAAN_PORTAL = {
    "aceh (nad)": "aceh",
    "nusa tenggara barat (ntb)": "nusa tenggara barat",
    "nusa tenggara timur (ntt)": "nusa tenggara timur",
}


def _get(url: str, timeout: int = 60):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": UA, "X-Requested-With": "XMLHttpRequest",
                 "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def verify_province_codes(prov: pd.DataFrame) -> int:
    """Bandingkan kode provinsi lokal dengan master resmi portal.

    Kode provinsi yang salah tidak menimbulkan galat apa pun selama seluruh
    penggabungan dilakukan lewat nama. Kesalahan baru muncul — diam-diam dan
    merusak — saat panel digabung dengan sumber eksternal berbasis kode
    (BPS Web API, shapefile peta, data populasi). Karena itu pemeriksaan ini
    dijalankan setiap kali referensi dibangun ulang.
    """
    try:
        master = _get(PROVINCES)
    except Exception as exc:  # noqa: BLE001
        print(f"  (lewati verifikasi kode: {type(exc).__name__}: {exc})")
        return 0

    lokal = {int(r["kode_prov"]): str(r["nama_prov"]) for _, r in prov.iterrows()}
    beda = []
    for kode_s, nama in master.items():
        kode = int(kode_s)
        if kode not in lokal:
            continue
        resmi = EJAAN_PORTAL.get(str(nama).strip().lower(), str(nama).strip().lower())
        if resmi != lokal[kode].strip().lower():
            beda.append(f"kode {kode}: lokal='{lokal[kode]}' vs resmi='{nama}'")

    if beda:
        print("  [GAGAL] kode provinsi menyimpang dari master resmi:")
        for b in beda:
            print(f"          {b}")
    else:
        print(f"  [OK] {len(master)} kode provinsi cocok dengan master resmi")
    return len(beda)


def fetch(kode_prov: int, timeout: int = 60) -> dict[str, str]:
    payload = _get(BASE.format(kode_prov), timeout)
    # Provinsi tanpa data mengembalikan list kosong, bukan objek
    return payload if isinstance(payload, dict) else {}


def main() -> int:
    prov = pd.read_csv(REF_PROV)

    print("Verifikasi kode provinsi terhadap master resmi:")
    if verify_province_codes(prov):
        print("\nHentikan: perbaiki data/external/ref_provinsi.csv lebih dulu.")
        return 1

    print("\nMengambil daftar kabupaten/kota:")
    kode_valid = {int(k) for k in prov["kode_prov"]}
    semua: dict[int, str] = {}

    for _, p in prov.iterrows():
        kode = int(p["kode_prov"])
        try:
            payload = fetch(kode)
        except Exception as exc:  # noqa: BLE001
            print(f"  [GAGAL] provinsi {kode} {p['nama_prov']}: "
                  f"{type(exc).__name__}: {exc}")
            continue

        baru = 0
        for kode_kk, nama in payload.items():
            if not str(kode_kk).isdigit() or len(str(kode_kk)) != 4:
                continue
            kk = int(kode_kk)
            if kk // 100 not in kode_valid:
                continue
            # Provinsi ditentukan oleh awalan kode BPS, bukan oleh parameter
            # kueri: respons portal bocor antarprovinsi (mis. "3211 Kabupaten
            # Sumedang" ikut muncul pada kueri provinsi 11). Mengumpulkan
            # seluruh respons lalu memetakan lewat awalan kode membuat wilayah
            # yang hanya muncul sebagai bocoran tetap ikut terekam.
            if kk not in semua:
                semua[kk] = " ".join(str(nama).split())
                baru += 1

        print(f"  {kode:>2} {p['nama_prov']:<24} +{baru:>3} wilayah baru")
        time.sleep(0.3)

    rows = []
    for kk, nama in semua.items():
        kode = kk // 100
        rows.append(
            {
                "kode_kabkota": kk,
                "nama_kabkota": nama,
                "jenis": "Kota" if nama.lower().startswith("kota") else "Kabupaten",
                "kode_prov": kode,
                "kode_prov_induk": int(prov.loc[prov["kode_prov"] == kode,
                                                "prov_induk"].iloc[0]),
            }
        )

    if not rows:
        print("Tidak ada data terkumpul.")
        return 1

    df = pd.DataFrame(rows).drop_duplicates("kode_kabkota")

    nama_prov = prov.set_index("kode_prov")["nama_prov"]
    region = prov.set_index("kode_prov")["region"]
    df["nama_prov"] = df["kode_prov"].map(nama_prov)
    df["nama_prov_induk"] = df["kode_prov_induk"].map(nama_prov)
    df["region"] = df["kode_prov_induk"].map(region)
    df = df.sort_values("kode_kabkota").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    n_kab = int((df["jenis"] == "Kabupaten").sum())
    n_kota = int((df["jenis"] == "Kota").sum())
    print(f"\nTersimpan: {OUT}")
    print(f"{len(df)} wilayah ({n_kab} kabupaten, {n_kota} kota) "
          f"di {df['kode_prov'].nunique()} provinsi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
