# Kamus Data (Data Dictionary)

> Status verifikasi sumber: **sedang diverifikasi** oleh agen riset.
> Setelah verifikasi selesai, URL & ketersediaan tahun akan dilengkapi di `sumber-data.md`.

## 0. Struktur Panel Data Final

Unit analisis: **provinsi × tahun**. Target ~34–38 provinsi × 7 tahun (2018–2024) ≈ 238–266 observasi.

| Kolom kunci | Tipe | Keterangan |
|---|---|---|
| `kode_prov` | str | Kode BPS 2 digit (mis. `11` = Aceh) |
| `nama_prov` | str | Nama provinsi terstandardisasi |
| `tahun` | int | Tahun observasi |
| `pulau` | str | Pengelompokan region (Sumatera, Jawa-Bali, Kalimantan, Sulawesi, Nusa Tenggara, Maluku-Papua) |

> **Catatan penting:** pemekaran 4 provinsi baru di Papua (2022) menyebabkan
> ketidakseimbangan panel. Dua opsi penanganan — (a) gabungkan kembali ke provinsi induk
> agar panel seimbang 34 provinsi, atau (b) gunakan unbalanced panel dan laporkan
> sebagai keterbatasan. **Rekomendasi: opsi (a)** untuk konsistensi deret waktu.

---

## 1. Variabel Target (Dependent Variable)

| Kode | Nama | Tipe | Rentang | Sumber | Keterangan |
|---|---|---|---|---|---|
| `ikp` | Indeks Ketahanan Pangan | float | 0–100 | FSVA Bapanas (`Komposit`) | Target **regresi**. Makin tinggi = makin tahan pangan |
| `kelas_ikp` | Kelas Prioritas FSVA | ordinal 1–6 | 1–6 | Turunan dari cut-off resmi | Target **klasifikasi** |
| `status_rawan` | Status rawan pangan | biner | 0/1 | Turunan | 1 jika `kelas_ikp` ∈ {1,2,3} |

**Cut-off resmi IKP (terverifikasi dari `fsva.badanpangan.go.id`):**

| Kelas | Rentang IKP | Kategori |
|---|---|---|
| 1 | < 45,59 | Prioritas 1 – Sangat Rentan |
| 2 | 45,60 – 53,42 | Prioritas 2 – Rentan |
| 3 | 53,43 – 61,47 | Prioritas 3 – Agak Rentan |
| 4 | 61,48 – 69,52 | Prioritas 4 – Agak Tahan |
| 5 | 69,53 – 77,35 | Prioritas 5 – Tahan |
| 6 | > 77,35 | Prioritas 6 – Sangat Tahan |

> 🎯 **Ini research gap terkuat Anda.** Kutipan resmi Bapanas:
> *"Metode analisis FSVA menggunakan metode pembobotan berdasarkan **expert judgement**."*
> Artinya IKP resmi dibangun dari bobot **subjektif**, bukan model prediktif dan bukan optimisasi.
> Posisikan kontribusi sebagai: *mengganti pembobotan expert judgement dengan
> (a) model ML terkalibrasi dan (b) prioritisasi Pareto-optimal multi-objektif*.
> Bonus: kategori resminya sudah bernama "Prioritas 1–6", jadi output MOO Anda
> **langsung sebanding** dengan baseline kebijakan yang berlaku.

Strategi: model **regresi** sebagai analisis utama (menghasilkan skor kontinu yang
dibutuhkan sebagai koefisien MOO), model **klasifikasi** sebagai analisis pendukung.

---

## 2. Fitur Penyusun IKP (9 Indikator FSVA)

> ✅ **TERVERIFIKASI** dari `sipangan.badanpangan.go.id/portal/pdi/fsva` dan
> `badanpangan.go.id/blog/post/peta-fsva`. Detail lengkap: [`sumber-data.md`](sumber-data.md) §2.
>
> ⚠️ **STRUCTURAL BREAK 2025.** Bapanas mengubah metodologi FSVA pada 2025:
> dari **9 indikator** menjadi **12 indikator** (mengacu GFSI/EIU dan FAO).
> Indikator yang **dihapus**: % RT tanpa listrik, rasio tenaga kesehatan,
> angka harapan hidup, % RT pengeluaran pangan >65%.
> Indikator **baru**: rasio ketersediaan energi, rasio protein hewani, rasio CBPK,
> koefisien varian harga, PoU, % keamanan pangan, skor PPH.
>
> ➡️ **Keputusan:** kunci rentang **2018–2024 dengan set 9 indikator**.
> Mencampur dua generasi akan menciptakan structural break yang merusak validitas model.
> Justifikasi tambahan: data padi BPS seragam metode **KSA sejak 2018** (sebelumnya *eye estimate*).

**Peringatan metodologis:** jika target `ikp` dihitung langsung dari kesembilan indikator ini,
maka memprediksi `ikp` dari indikator penyusunnya adalah **kebocoran target (target leakage)**
dan akan ditolak reviewer. Lihat Bagian 5 untuk strategi mitigasi.

### Pilar A — Ketersediaan (Availability)

| Kode | Indikator | Satuan | Arah | Sumber |
|---|---|---|---|---|
| `ncpr` | Rasio konsumsi normatif per kapita terhadap ketersediaan bersih serealia + umbi (padi, jagung, ubi kayu, ubi jalar) | rasio | ↑ = makin rawan | BPS/Bapanas |

### Pilar B — Keterjangkauan (Access)

| Kode | Indikator | Satuan | Arah | Sumber |
|---|---|---|---|---|
| `kemiskinan` | Persentase penduduk di bawah garis kemiskinan | % | ↑ = makin rawan | **BPS var 192** ✅ |
| `pengeluaran_pangan` | % rumah tangga dengan pangsa pengeluaran pangan > 65% | % | ↑ = makin rawan | Susenas/BPS |
| `tanpa_listrik` | % rumah tangga tanpa akses listrik | % | ↑ = makin rawan | Susenas/BPS |

### Pilar C — Pemanfaatan (Utilization)

| Kode | Indikator | Satuan | Arah | Sumber |
|---|---|---|---|---|
| `lama_sekolah_p` | Rata-rata lama sekolah perempuan usia ≥15 tahun | tahun | ↓ = makin rawan | BPS |
| `tanpa_air_bersih` | % rumah tangga tanpa akses air bersih layak | % | ↑ = makin rawan | Susenas/BPS |
| `rasio_nakes` | Rasio penduduk per tenaga kesehatan terhadap kepadatan penduduk | rasio | ↑ = makin rawan | Kemenkes/BPS |
| `stunting` | Prevalensi balita stunting (pendek + sangat pendek) | % | ↑ = makin rawan | SSGI 2022 / **SKI 2023** ⚠️ lihat §7 |
| `ahh` | Angka Harapan Hidup saat lahir | tahun | ↓ = makin rawan | BPS |

---

## 3. Fitur Eksogen Tambahan (Kandidat — Sumber Novelty)

Fitur di luar formula IKP. **Inilah yang membuat model punya nilai prediktif nyata**
dan menghindari target leakage.

### C1. Produksi & Agrikultur

| Kode | Indikator | Satuan | Sumber |
|---|---|---|---|
| `produksi_padi` | Produksi padi (GKG) | ton | **BPS var 1498 / 2506** ✅ |
| `luas_panen` | Luas panen padi | ha | **BPS var 1498 / 2504** ✅ (metode KSA sejak 2018) |
| `produktivitas` | Produktivitas padi | ku/ha | **BPS var 1498** ✅ |
| `lahan_baku_sawah` | Luas lahan baku sawah | ha | Kementan/BPS (belum diverifikasi) |
| `alih_fungsi_lahan` | Laju perubahan lahan sawah YoY | % | Turunan |
| `ntp` | Nilai Tukar Petani | indeks | BPS (var_id belum diverifikasi) |
| `share_pdrb_tani` | Kontribusi sektor pertanian terhadap PDRB | % | BPS (var_id belum diverifikasi) |

### C2. Ekonomi & Harga

| Kode | Indikator | Satuan | Sumber |
|---|---|---|---|
| `pdrb_kapita` | PDRB per kapita ADHK | Rp juta | BPS |
| `harga_beras` | Harga eceran beras rata-rata | Rp/kg | BPS / Panel Harga Bapanas |
| `volatilitas_harga` | Koefisien variasi harga beras bulanan | % | Turunan |
| `inflasi_pangan` | Inflasi kelompok makanan | % | BPS |
| `gini` | Rasio Gini | 0–1 | BPS |
| `tpt` | Tingkat Pengangguran Terbuka | % | BPS |

### C3. Iklim & Risiko Bencana

| Kode | Indikator | Satuan | Sumber |
|---|---|---|---|
| `curah_hujan` | Curah hujan tahunan rata-rata | mm | **CHIRPS v2.0** ✅ (bukan BMKG — lihat catatan) |
| `anomali_hujan` | Deviasi curah hujan dari normal 30 tahun | % | Turunan dari CHIRPS |
| `hari_kering` | Jumlah hari kering berturut-turut maks | hari | Turunan dari CHIRPS |
| `indeks_risiko_bencana` | Indeks Risiko Bencana Indonesia | indeks | BNPB (belum diverifikasi) |
| `puso_padi` | Rasio area puso padi terhadap luas tanam | % | **FSVA Nasional 2024 Tabel 8.3** ✅ (sumber asli: Kementan 2023) |
| `puso_jagung` | Rasio area puso jagung terhadap luas tanam | % | **FSVA Nasional 2024 Tabel 8.3** ✅ (sumber asli: Kementan 2023) |

> **Koreksi satuan puso.** Versi awal kamus ini mencatat `luas_puso` bersatuan
> **hektar**. Verifikasi ke FSVA Nasional 2024 Tabel 8.3 ("Perbandingan Area Puso
> Padi dan Jagung Akibat Banjir, Kekeringan dan Organisme Pengganggu Tanaman
> 2019–2023") menunjukkan nilainya adalah **rasio dalam persen**: baris *Jumlah*
> bernilai 0,59–1,08 sementara provinsi berkisar 0–124, jadi baris total itu
> rasio nasional dan bukan penjumlahan luasan. Konsekuensinya kedua variabel
> **tidak boleh dijumlahkan** saat agregasi pemekaran wilayah — lihat `ADDITIVE`
> di `src/data/build_panel.py`.
>
> **Outlier sumber.** Maluku Utara 2020 tercatat **124,84%** pada kolom padi.
> Nilai ini memang tertulis demikian di PDF resmi (bukan kesalahan ekstraksi,
> sudah dicek ke halaman 149) dan secara definisi mustahil untuk sebuah rasio.
> Tangani pada tahap winsorization dan cantumkan di bagian *Limitations*.

> **Mengapa CHIRPS, bukan BMKG:** `dataonline.bmkg.go.id` memerlukan registrasi,
> membatasi unduhan **maksimal 30 hari per permintaan**, dan datanya **per stasiun (titik)**
> sehingga perlu interpolasi spasial. CHIRPS v2.0
> (`https://data.chc.ucsb.edu/products/CHIRPS-2.0/`) adalah grid 0,05° terbuka
> tanpa registrasi, yang langsung mendukung *zonal statistics* per poligon provinsi.

### C4. Infrastruktur & Aksesibilitas

| Kode | Indikator | Satuan | Sumber |
|---|---|---|---|
| `panjang_jalan_baik` | % jalan kondisi baik | % | BPS/PUPR |
| `desa_akses_sulit` | % desa dengan akses transportasi sulit | % | Podes/BPS |
| `penetrasi_internet` | % penduduk mengakses internet | % | BPS |
| `jml_pasar` | Jumlah pasar per 10.000 penduduk | unit | Podes/BPS |

### C5. Demografi

| Kode | Indikator | Satuan | Sumber |
|---|---|---|---|
| `populasi` | Jumlah penduduk | jiwa | BPS |
| `kepadatan` | Kepadatan penduduk | jiwa/km² | BPS |
| `pop_balita` | Jumlah balita | jiwa | BPS |
| `urbanisasi` | % penduduk perkotaan | % | BPS |

---

## 4. Variabel untuk Tahap Optimasi (MOO)

| Kode | Nama | Keterangan |
|---|---|---|
| `risk_hat_i` | Risiko rawan pangan prediksi provinsi *i* | Output model ML, dinormalisasi 0–1 |
| `pop_i` | Populasi terdampak provinsi *i* | Pembobot dampak |
| `cost_i` | Biaya unit intervensi provinsi *i* | Proksi dari indeks kemahalan konstruksi / jarak logistik |
| `eff_i` | Efektivitas marjinal intervensi | Diestimasi dari elastisitas historis atau SHAP |
| `cap_i` | Kapasitas serap maksimum | Batas atas alokasi (constraint) |
| `x_i` | Variabel keputusan | Proporsi anggaran dialokasikan ke provinsi *i*, Σxᵢ = 1 |

---

## 5. Mitigasi Target Leakage — WAJIB DIBACA

Ini isu paling kritis yang akan diserang reviewer Scopus.

**Masalah:** IKP adalah agregat tertimbang dari 9 indikator. Melatih model untuk
memprediksi IKP menggunakan kesembilan indikator itu = mereproduksi rumus, bukan
prediksi. R² akan ~0,99 dan hasilnya tidak bermakna ilmiah.

**Tiga strategi mitigasi (pilih salah satu / kombinasi):**

| Opsi | Desain | Kelebihan | Kekurangan |
|---|---|---|---|
| **O1. Forecasting temporal** | Prediksi IKP tahun *t+1* dari fitur tahun *t* (dan lag). Split train/test **berdasarkan tahun**, bukan acak | Bermakna kebijakan (early warning), menghindari leakage secara alami | Butuh deret waktu cukup panjang |
| **O2. Eksogen-only** | Buang 9 indikator penyusun, pakai hanya fitur C1–C5 | Bersih dari leakage, novelty tinggi | R² lebih rendah; perlu justifikasi kuat |
| **O3. Target alternatif** | Ganti target ke **prevalensi PoU** atau **prevalensi stunting**, bukan IKP | Target independen dari fitur | Menggeser framing penelitian |

**Rekomendasi: O1 + O2 digabung** — forecasting IKP *t+1* menggunakan fitur eksogen
tahun *t* dan lag IKP. Ini desain yang standar diterima di jurnal Scopus dan bisa
diklaim sebagai *early-warning system*.

---

## 6. Konvensi Penamaan File

```
data/raw/{sumber}_{indikator}_{tahun-awal}-{tahun-akhir}.{ext}
data/interim/{indikator}_clean.csv
data/processed/panel_provinsi_2018-2024.csv
```

---

## 7. Hambatan Akuisisi Data — Status Terverifikasi

### ✅ TERPECAHKAN — Rute PDF berhasil menggantikan API yang mati

Blocker API SiPangan (di bawah) **sudah teratasi**. Kunci pemecahannya adalah
**Wayback Machine CDX API**, bukan mesin pencari:

```
https://web.archive.org/cdx/search/cdx?url=<domain>/*&output=json&filter=mimetype:application/pdf
```

Berkas diunduh lewat pola `https://web.archive.org/web/<TIMESTAMP>id_/<URL_ASLI>`
yang mengembalikan berkas asli tanpa banner arsip. Dengan ini 10 PDF resmi
berhasil diunduh, termasuk FSVA 2024 Nasional yang situs aslinya selalu timeout.

**Status data IKP provinsi saat ini** (`data/processed/ikp_provinsi.csv`):

| Tahun | N provinsi | IKP min–maks | Sumber | Status |
|---|---|---|---|---|
| 2018 | — | — | `fsva_2018.pdf`, `ikp_2018.pdf` | 🔄 sedang dikerjakan |
| 2019 | — | — | `ikp_2019.pdf` (unduhan terpotong) | 🔄 sedang dikerjakan |
| 2020 | 34 | 34,79–84,54 | `ikp_2020.pdf` | ✅ |
| 2021 | 34 | 35,48–83,82 | `statistik_ketahanan_pangan_2021.pdf` Tabel IV.7 | ✅ |
| 2022 | 34 | 37,80–85,19 | `ikp_2022.pdf` | ✅ |
| 2023 | — | — | FSVA 2023 terkunci login | 🔄 sedang dikerjakan |
| 2024 | 34 | 40,21–88,23 | `fsva_2024_nasional.pdf` Tabel 4.3 | ✅ |

**Validasi yang sudah dijalankan** (`src/data/`):
1. **Validasi silang antar sumber independen.** IKP 2020 dari `ikp_2020.pdf`
   dibandingkan dengan IKP 2020 dari `statistik_ketahanan_pangan_2021.pdf`:
   **34/34 cocok, selisih maksimum 0,0000**. Ini sekaligus membuktikan asumsi
   urutan baku provinsi pada tabel ber-font CID, sehingga kolom IKP 2021 valid.
2. **Kelengkapan peringkat** — peringkat harus membentuk deret utuh 1…34.
3. **Rentang nilai wajar** — menolak tabel indikator yang tersamar sebagai IKP
   (contoh nyata: satu tabel di `fsva_2019.pdf` bernilai 0,01–29,41, ditolak).
4. **Monotonisitas** — IKP harus menurun saat peringkat membesar.
5. **Konsistensi antar tahun** — perubahan > 15 poin ditandai untuk ditinjau.

### 🔧 Catatan teknis: font CID tanpa peta ToUnicode

`statistik_ketahanan_pangan_2021.pdf` menyematkan font subset tanpa `ToUnicode`,
sehingga ekstraktor mengembalikan indeks glyph mentah (pdfplumber: `(cid:N)`,
PyMuPDF: `chr(N)`). Ditangani oleh `src/data/cid_decoder.py` dan
`src/data/extract_ikp_2021.py`, yang mendekode angka lewat peta glyph terverifikasi
dan menentukan identitas provinsi dari nomor urut baris, lalu memvalidasinya
silang terhadap sumber independen.

> ⚠️ **Tahun publikasi ≠ tahun data.** Katalog resmi menulis
> *"PETA KETAHANAN DAN KERENTANAN PANGAN TAHUN 2023 (Data Indikator Tahun 2022)"*.
> Ada lag satu tahun antara judul publikasi dan tahun data indikator.
> Penyelarasan waktu wajib diverifikasi langsung dari isi PDF, bukan dari judulnya.

### 🔴 Blocker #1 (historis) — API FSVA SiPangan tidak mengembalikan nilai numerik

Endpoint yang dipakai portal resmi:

```
GET https://sipangan.badanpangan.go.id/portal/pdi/data-fsva?tahun={YYYY}&provinsi_id={wid}0
```

**Hasil pengujian langsung (5 varian parameter, 2026-09-04):** seluruhnya HTTP 200,
JSON valid ~30,6 KB berisi 514 record — tetapi **hanya field `Provinsi` dan
`Kabupaten/Kota`**. Tidak ada satu pun nilai indikator.

Pembedahan JavaScript halaman mengonfirmasi bahwa **tabel dan peta memakai endpoint
yang sama**, dan fungsi `populateTable()` mengharapkan 10 field numerik
(`Komposit`, `NCPR`, `Kemiskinan (%)`, `Pengeluaran Pangan (%)`, `Tanpa Listrik (%)`,
`Tanpa Air Bersih (%)`, `Lama Sekolah Perempuan (tahun)`, `Rasio Tenaga Kesehatan`,
`Angka Harapan Hidup (tahun)`, `Stunting (%)`). Mengubah `provinsi_id` (`00`, `0`,
`11`, `110`, dihilangkan) **tidak mengubah respons sama sekali** — parameter diabaikan
server. Kesimpulan: tabel backend kosong atau di-*gate*, **bukan** kesalahan parameter.

**Rute alternatif, berurutan prioritas:**

| # | Rute | Status | Catatan |
|---|---|---|---|
| 1 | Ekstraksi tabel dari **PDF FSVA resmi** (Tabel 4.3 "Peringkat dan IKP Provinsi") | ⭐ Rute utama | Perlu `pdfplumber`/`camelot`. FSVA 2024 mencakup perbandingan 2020–2024 |
| 2 | `https://pustaka.badanpangan.go.id/` | Perlu dicoba | Indeks memuat "PETA KETAHANAN DAN KERENTANAN PANGAN NASIONAL 2024" |
| 3 | Tombol **Download** di UI SiPangan (perlu browser sungguhan) | Perlu dicoba | Ada di HTML; mungkin memicu jalur server berbeda |
| 4 | **Permohonan PPID Bapanas** | Rute formal | `badanpangan.go.id/wiki/prosedur-ppid` |
| 5 | FSVA daerah (provinsi/kabupaten menerbitkan FSVA sendiri) | Fallback | Contoh terindeks: Kotawaringin Barat 2024 |

### 🔴 Blocker #2 — SSGI 2022 tidak mencakup Provinsi NTT

Kutipan resmi Kemenkes: *"Pengumpulan data SSGI 2022 dilakukan di 33 provinsi…
Terdapat satu provinsi yang tidak dilaksanakan pengumpulan data yaitu **Provinsi
Nusa Tenggara Timur**."*

NTT adalah salah satu provinsi **paling rawan pangan**. Ini menjadikan missing data
tersebut **MNAR (missing not at random)** yang membiaskan model tepat di ujung
distribusi yang paling penting untuk prioritisasi.

**Mitigasi wajib:** gunakan **SKI 2023** (mencakup seluruh provinsi) sebagai sumber
utama stunting; imputasi NTT 2022 dengan interpolasi antara SSGI 2021 dan SKI 2023;
**bahas eksplisit di bagian Limitations** manuskrip.

### 🟠 Hambatan lain

| Sumber | Status | Alternatif |
|---|---|---|
| `panelharga.badanpangan.go.id` | ❌ "Sedang Dalam Pemeliharaan" | Harga eceran BPS; atau endpoint `badanpangan.go.id/api/panel-harga/{tgl}/{jenis}` (belum teruji) |
| `sig.badanpangan.go.id` | ❌ DNS tidak ada | Pakai `fsva.badanpangan.go.id` |
| BPS Web API | ⚠️ Perlu API key gratis (2–3 token/user) | Daftar di `webapi.bps.go.id/developer/login` |
| BPS `datacontent` | ⚠️ Jebakan parser | Kunci JSON = string gabungan `{vervar}{var}{turvar}{tahun}{turth}`, harus dibongkar manual |
| `data.go.id` | ⚠️ Sedang kurasi; API CKAN 404 | Unduh manual per dataset |
| FAOSTAT bulk | ❌ Direktori kosong / domain parkir | Level nasional saja — nilai tambah rendah |
| World Bank PoU | ⚠️ **Nasional saja**, tidak ada breakdown provinsi | Publikasi BPS "Prevalensi Ketidakcukupan Konsumsi Pangan" |

### ⚠️ Cakupan provinsi

API SiPangan `/fsva/provinces` mengembalikan **37 provinsi** (kode 11–95);
**Papua Barat Daya (96) tidak ada**. Data historis = 34 provinsi.

➡️ **Keputusan: gunakan 34 provinsi** dengan agregasi balik pemekaran Papua 2022
(92, 93, 95, 96 → provinsi induk). Wajib didokumentasikan di bagian Metode.
