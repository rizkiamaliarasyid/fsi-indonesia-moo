"""Verifikasi konsistensi kode wilayah lintas seluruh berkas data.

Kode wilayah adalah satu-satunya kunci yang menghubungkan panel dengan sumber
eksternal (BPS Web API, shapefile peta, data populasi). Kode yang salah tidak
menimbulkan galat apa pun — ia hanya menempelkan angka provinsi A ke provinsi B
tanpa jejak. Pemeriksaan ini karena itu dijalankan sebagai gerbang mutu.

Jalankan:  python -m src.data.verify_codes
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

# Kode BPS resmi untuk wilayah Papua — titik paling rawan tertukar
PAPUA_RESMI = {
    91: "Papua",
    92: "Papua Barat",
    93: "Papua Selatan",
    94: "Papua Tengah",
    95: "Papua Pegunungan",
    96: "Papua Barat Daya",
}


def main() -> int:
    temuan = 0
    ref = pd.read_csv(EXTERNAL / "ref_provinsi.csv")
    kanon = {int(k): str(n) for k, n in zip(ref["kode_prov"], ref["nama_prov"])}

    print("1. Kode Papua terhadap standar BPS")
    salah = {k: kanon.get(k) for k, n in PAPUA_RESMI.items() if kanon.get(k) != n}
    if salah:
        temuan += 1
        for k, got in salah.items():
            print(f"   [GAGAL] {k}: '{got}' seharusnya '{PAPUA_RESMI[k]}'")
    else:
        print("   [OK] enam kode Papua sesuai standar BPS")

    print("\n2. Konsistensi kode<->nama provinsi di seluruh berkas")
    berkas = sorted(INTERIM.glob("*.csv")) + sorted(PROCESSED.glob("*.csv"))
    for path in berkas:
        df = pd.read_csv(path)
        if not {"kode_prov", "nama_prov"}.issubset(df.columns):
            continue
        beda = []
        for k, n in df[["kode_prov", "nama_prov"]].drop_duplicates().itertuples(index=False):
            if pd.isna(k) or pd.isna(n):
                continue
            if kanon.get(int(k)) != str(n):
                beda.append(f"{int(k)}='{n}' (kanon '{kanon.get(int(k))}')")
        if beda:
            temuan += 1
            print(f"   [GAGAL] {path.name}: {'; '.join(beda[:5])}")
        else:
            print(f"   [OK] {path.name}")

    print("\n3. Kode kabupaten/kota bersarang benar di provinsinya")
    kk_path = EXTERNAL / "ref_kabkota.csv"
    if kk_path.exists():
        kk = pd.read_csv(kk_path)
        salah_prefix = kk[kk["kode_kabkota"] // 100 != kk["kode_prov"]]
        if len(salah_prefix):
            temuan += 1
            print(f"   [GAGAL] {len(salah_prefix)} kode tidak cocok awalan provinsinya")
        else:
            print(f"   [OK] {len(kk)} kode kab/kota sesuai awalan provinsinya")

        n_kab = int((kk["jenis"] == "Kabupaten").sum())
        n_kota = int((kk["jenis"] == "Kota").sum())
        if (n_kab, n_kota) != (416, 98):
            temuan += 1
            print(f"   [GAGAL] jumlah wilayah {n_kab} kab + {n_kota} kota "
                  "(seharusnya 416 + 98)")
        else:
            print("   [OK] 416 kabupaten + 98 kota sesuai jumlah resmi")

    print("\n4. Panel kab/kota memetakan ke provinsi induk yang sah")
    tgt = PROCESSED / "target_kabkota.csv"
    if tgt.exists():
        t = pd.read_csv(tgt)
        induk_sah = set(ref.loc[ref["kode_prov"] == ref["prov_induk"], "kode_prov"])
        asing = sorted(set(t["kode_prov_induk"]) - induk_sah)
        if asing:
            temuan += 1
            print(f"   [GAGAL] kode induk asing: {asing}")
        else:
            print(f"   [OK] {t['kode_prov_induk'].nunique()} provinsi induk, "
                  f"{t['kode_kabkota'].nunique()} wilayah, {len(t)} baris")

        beda_nama = t.groupby("kode_kabkota")["nama_kabkota"].nunique()
        if (beda_nama > 1).any():
            temuan += 1
            print("   [GAGAL] ada kode kab/kota dengan lebih dari satu nama")
        else:
            print("   [OK] setiap kode kab/kota memiliki tepat satu nama")

    print(f"\n{'=' * 60}")
    print("LULUS: tidak ada masalah kode wilayah" if temuan == 0
          else f"{temuan} kelompok temuan perlu diperbaiki")
    return 0 if temuan == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
