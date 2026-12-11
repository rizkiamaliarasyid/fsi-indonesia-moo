# Raw source documents

The official PDF documents are **not redistributed** in this repository. They are publications of the
National Food Agency of Indonesia (Badan Pangan Nasional, Bapanas) and the Ministry of Agriculture.
Download them into this folder with:

```bash
python -m src.data.download_fsva
```

Several original URLs time out, so archived Wayback Machine snapshots are used where noted
(the `id_` suffix returns the original file without the archive banner).

| File | Source URL | Note |
|---|---|---|
| `fsva_2018.pdf` | <https://badanpangan.go.id/storage/app/media/Pusat%20Ketersediaan/Bidang%20Ketersediaan/peta-ketahanan-kerentanan-pangan-2018.pdf> | FSVA 2018 (original URL, 167 pages) |
| `ikp_2018.pdf` | <https://badanpangan.go.id/storage/app/media/Pusat%20Ketersediaan/Bidang%20Ketersediaan/Indeks%20Ketahanan%20Pangan%202018.pdf> | IKP 2018 (original URL) |
| `ikp_2019.pdf` | <https://web.archive.org/web/20220710094408id_/http://badanpangan.go.id/storage/app/media/Bahan%202020/IKP%202019%20FINAL.pdf> | IKP 2019 (Wayback; complete snapshot) |
| `fsva_2019.pdf` | <https://web.archive.org/web/20240607160039id_/https://badanpangan.go.id/storage/app/media/Pusat%20Ketersediaan/FSVA%202019%20FINAL.pdf> | FSVA 2019 (Wayback; original URL times out) |
| `fsva_2020.pdf` | <https://badanpangan.go.id/storage/app/media/2021/fsva-2020-202101261020fix.pdf> | FSVA 2020 (original URL) |
| `ikp_2020.pdf` | <https://web.archive.org/web/20220710094413id_/http://badanpangan.go.id/storage/app/media/2021/ikp-2020-20210120fix.pdf> | IKP 2020 (Wayback) |
| `ikp_2022.pdf` | <https://badanpangan.go.id/storage/app/media/2023/Buku%20Digital/Buku%20Indeks%20Ketahanan%20Pangan%202022%20Signed.pdf> | IKP 2022 (original URL) |
| `fsva_2024_nasional.pdf` | <https://web.archive.org/web/20250429163433id_/https://dasibangsida.lhokseumawekota.go.id/assets/upload/file/FSVA_2024_NASIONAL_resize.pdf> | FSVA 2024 Nasional (Wayback; original URL always times out) |
| `statistik_ketahanan_pangan_2021.pdf` | <https://badanpangan.go.id/storage/app/media/2023/Buku%20Digital/Statistik%20Ketahanan%20Pangan%202021.pdf> | Statistik Ketahanan Pangan 2021 (source of the 2021 values) |
| `panduan_fsva_provinsi_2020.pdf` | <https://badanpangan.go.id/storage/app/media/Bahan%202020/PANDUAN%20FSVA%20PROVINSI%202020.pdf> | Methodology and indicator weights (provinces); not parsed |
| `panduan_fsva_kabkota_2020.pdf` | <https://badanpangan.go.id/storage/app/media/Bahan%202020/PANDUAN%20FSVA%20KAB-KOTA%202020.pdf> | Methodology and indicator weights (districts); not parsed |
| `perbadan_10_2022_fsva.pdf` | <https://badanpangan.go.id/storage/app/media/2022/Regulasi%20NFA%202022/Peraturan%20Badan%20Pangan%20Nomor%2010%20Tahun%202022%20tentang%20Tata%20Cara%20Penyusunan%20Peta%20Ketahanan%20Dan%20Kerentanan%20Pangan.pdf> | Official regulation on the FSI methodology; not parsed |

The nine documents used to reconstruct the panel are the FSVA 2018, 2019, 2020 and 2024 reports, the
IKP (FSI) 2018, 2019, 2020 and 2022 reports, and Statistik Ketahanan Pangan 2021. The FSVA guidance
documents and the 2022 regulation document the official methodology and are not parsed.
