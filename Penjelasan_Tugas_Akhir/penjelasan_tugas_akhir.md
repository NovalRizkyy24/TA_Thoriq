# Penjelasan Tugas Akhir

**Deteksi Manipulasi Likuiditas pada Ekosistem Solana Menggunakan XGBoost dan Shapley Additive Explanations (SHAP)**

Thoriq Najmu Tsaqib (152022167) · Program Studi Informatika · Institut Teknologi Nasional Bandung · 2026

> Dokumen ini menjelaskan isi dan jalannya penelitian, dari konsep dasar sampai hasil eksperimen. Angka hasil berasal dari skrip `skenario_a.py` yang dijalankan pada dataset SolRPDS di folder proyek. Bagian yang berbeda dari proposal (OTW SEMPRO) ditandai jelas di Bagian 11.

---

## Daftar Isi

1. [Ringkasan Satu Halaman](#1-ringkasan-satu-halaman)
2. [Latar Belakang: Konsep Dasar](#2-latar-belakang-konsep-dasar)
3. [Rumusan Masalah, Tujuan, dan Batasan](#3-rumusan-masalah-tujuan-dan-batasan)
4. [Dataset SolRPDS](#4-dataset-solrpds)
5. [Temuan Kualitas Data](#5-temuan-kualitas-data)
6. [Metodologi: Alur Pengolahan Data](#6-metodologi-alur-pengolahan-data)
7. [Model dan Tuning](#7-model-dan-tuning)
8. [Metrik Evaluasi](#8-metrik-evaluasi)
9. [Interpretasi: SHAP dan Multikolinearitas](#9-interpretasi-shap-dan-multikolinearitas)
10. [Hasil Eksperimen](#10-hasil-eksperimen)
11. [Perbedaan terhadap Proposal (Bab III)](#11-perbedaan-terhadap-proposal-bab-iii)
12. [Pembahasan dan Keterbatasan](#12-pembahasan-dan-keterbatasan)
13. [Antisipasi Pertanyaan Penguji](#13-antisipasi-pertanyaan-penguji)
14. [Cara Menjalankan Ulang dan Struktur Berkas](#14-cara-menjalankan-ulang-dan-struktur-berkas)
15. [Glosarium](#15-glosarium)

---

## 1. Ringkasan Satu Halaman

**Masalah.** Di blockchain Solana, biaya transaksi sangat murah dan pembuatan token hampir gratis. Akibatnya banyak pelaku menerbitkan token, mengumpulkan dana pengguna di *liquidity pool*, lalu menarik semua dananya (*rug pull*). Siklusnya bisa hanya beberapa menit, sehingga audit manual tidak mungkin dilakukan.

**Ide penelitian.** Seluruh aktivitas pool tercatat permanen di blockchain (data *on-chain*). Dari data itu dibangun model klasifikasi yang mengenali pool dengan pola mencurigakan, dan SHAP dipakai agar keputusan model bisa dijelaskan.

**Data.** SolRPDS (Alhaidari et al., 2025): data tingkat pool dari Februari 2021 sampai November 2024, diturunkan dari 3,69 miliar transaksi. Labelnya `INACTIVITY_STATUS` (Active atau Inactive).

**Metode.** XGBoost sebagai model utama, dibandingkan dengan Logistic Regression, Random Forest, dan LightGBM. Interpretasi memakai SHAP, diperkuat dengan permutation importance, ablation, dan uji stabilitas karena fitur saling berkorelasi.

**Hasil utama** (split berkelompok, tanpa token pasangan SOL/USDC/USDT):

| Model | PR-AUC | AUC-ROC | F1 |
|---|---|---|---|
| XGBoost | 0,694 | 0,817 | 0,649 |
| LightGBM | 0,693 | 0,817 | 0,650 |
| Random Forest | 0,688 | 0,813 | 0,646 |
| Logistic Regression | 0,484 | 0,669 | 0,518 |

**Pesan penting.**

- XGBoost setara dengan LightGBM dan Random Forest, dan jelas di atas Logistic Regression. Keunggulan XGBoost atas model pohon lain **belum terbukti**.
- Pada uji temporal (latih 2021–2023, uji 2024), kinerja turun tajam (PR-AUC 0,48). Model belum terbukti stabil lintas periode.
- Label adalah **sinyal inaktivitas**, bukan bukti rug pull terkonfirmasi.

---

## 2. Latar Belakang: Konsep Dasar

### 2.1 Blockchain dan Solana

Blockchain adalah buku besar terdistribusi yang mencatat transaksi secara permanen dan transparan. Solana adalah blockchain berkinerja tinggi yang memakai *Proof of History* dan *Proof of Stake*. Biaya per transaksi sekitar 0,00025 dolar dan kapasitasnya sampai puluhan ribu transaksi per detik. Dua hal ini baik untuk pengguna, tetapi juga murah bagi penipu.

### 2.2 DeFi, DEX, dan AMM

- **DeFi** (*Decentralized Finance*): layanan keuangan yang berjalan lewat *smart contract* tanpa perantara.
- **DEX** (*Decentralized Exchange*): bursa tanpa perantara, misalnya Raydium dan Jupiter di Solana.
- **AMM** (*Automated Market Maker*): DEX tidak memakai buku order. Harga ditentukan oleh rasio cadangan dua token di dalam sebuah **liquidity pool**.

### 2.3 Liquidity pool

Pool adalah kumpulan dana dua token yang disetor penyedia likuiditas. Setiap pool punya aksi **tambah likuiditas** (*add*), **tarik likuiditas** (*remove*), dan **pertukaran** (*swap*) oleh pengguna.

### 2.4 Rug pull

Pelaku menerbitkan token, menarik pengguna menyetor dana, lalu menarik seluruh likuiditas sehingga token tidak bernilai. Ciri yang diamati pada data:

- umur pool sangat pendek (menurut paper SolRPDS, sekitar 75% token inactive berumur kurang dari satu hari),
- penarikan likuiditas besar,
- aktivitas swap berhenti setelah penarikan.

### 2.5 Mengapa machine learning dan XAI

Skala jutaan transaksi per hari membuat audit manual tidak realistis. Model klasifikasi dapat mengenali pola di data tabular, tetapi model kompleks bersifat *black box*. Karena itu dipakai **Explainable AI** (SHAP) agar kontribusi tiap fitur dapat dipertanggungjawabkan.

---

## 3. Rumusan Masalah, Tujuan, dan Batasan

**Rumusan masalah** (Bab I):

1. Bagaimana mendeteksi manipulasi likuiditas pada liquidity pool Solana dengan XGBoost berbasis fitur on-chain?
2. Bagaimana performa XGBoost dibandingkan model pembanding?
3. Fitur on-chain apa yang paling berkontribusi menurut SHAP?

**Tujuan:** membangun model XGBoost, mengevaluasinya dengan enam metrik terhadap tiga baseline, dan menganalisis kontribusi fitur secara global dan lokal.

**Batasan utama:**

- Unit analisis: satu baris = aktivitas satu pool (tingkat pool).
- Data hanya SolRPDS, tanpa data off-chain (media sosial, whitepaper, berita).
- Eksperimen retrospektif, tanpa antarmuka aplikasi dan tanpa deteksi real-time.
- `inactivity_status` dipakai sebagai target proksi (*proxy ground truth*).

---

## 4. Dataset SolRPDS

### 4.1 Asal data

SolRPDS (*Solana Rug Pull Dataset*) dipublikasikan di CODASPY 2025 oleh Alhaidari, Kalal, Palanisamy, dan Sural. Data diambil dari Flipside, mencakup periode 12 Februari 2021 sampai 1 November 2024 (*cutoff*), dan tersedia terbuka di GitHub `DeFiLabX/SolRPDS` (lisensi CC BY 4.0).

### 4.2 Kolom

| Kolom | Arti |
|---|---|
| `LIQUIDITY_POOL_ADDRESS` | Alamat pool |
| `MINT` | Token yang diperdagangkan (identitas token) |
| `TOTAL_ADDED_LIQUIDITY` | Total likuiditas yang disetor |
| `TOTAL_REMOVED_LIQUIDITY` | Total likuiditas yang ditarik |
| `NUM_LIQUIDITY_ADDS` / `NUM_LIQUIDITY_REMOVES` | Jumlah transaksi tambah / tarik |
| `ADD_TO_REMOVE_RATIO` | Total ditambah dibagi total ditarik (berbasis volume) |
| `FIRST_/LAST_POOL_ACTIVITY_TIMESTAMP` | Aktivitas pertama / terakhir pool |
| `LAST_SWAP_TIMESTAMP`, `LAST_SWAP_TX_ID` | Swap terakhir |
| `INACTIVITY_STATUS` | **Label**: Active atau Inactive |

### 4.3 Bagaimana label dibuat

Menurut paper, sebuah pool **Inactive** bila swap terakhirnya terjadi **setelah** aksi penarikan likuiditas dan sesudah itu tidak ada interaksi sampai *cutoff*. Pool yang masih diperdagangkan sampai *cutoff* berstatus **Active**.

> Paper menegaskan bahwa inaktivitas diperlakukan sebagai **sinyal** perilaku mencurigakan, **bukan bukti pasti** rug pull. Pernyataan ini perlu tercermin di skripsi.

### 4.4 File lokal

| File | Baris (label tidak kosong) | Inactive |
|---|---|---|
| `2021.csv` | 1.702 | 90 |
| `2022.csv` | 3.694 | 495 |
| `2023.csv` | 15.476 | 2.896 |
| `Jan_2024-Nov_2024.csv` | 95.432 | 19.074 |
| **Total** | **116.304** | |

Setelah pasangan (pool, mint) yang muncul di beberapa file dikurangi: **109.668 baris**, sama dengan jumlah baris agregat yang dilaporkan paper.

---

## 5. Temuan Kualitas Data

Pemeriksaan data menemukan beberapa hal yang mengubah rancangan awal. Semuanya perlu ditulis di Bab III dan pembahasan.

### 5.1 Timestamp file 2024 rusak, lalu diperbaiki

Salinan awal file 2024 hanya berisi `menit:detik` (misalnya `52:02.0`) di ketiga kolom waktu, akibat file pernah disimpan ulang lewat Excel. File diunduh ulang dari GitHub dan versi baru **utuh** (`2024-10-31 23:52:02.000`). Sesuai keputusan, fitur waktu tetap tidak dipakai (lihat 5.4).

### 5.2 Kunci unik adalah (pool, mint), bukan pool saja

Satu alamat pool dapat muncul bersama beberapa mint. Dedup berdasarkan alamat pool saja akan membuang baris yang sah. Dedup dilakukan atas pasangan (pool, mint), dan untuk pasangan yang muncul di beberapa file diambil dari file terbaru (6.636 baris dibuang).

### 5.3 Token pasangan (SOL, USDC, USDT)

| MINT | Baris | Inactive |
|---|---|---|
| Wrapped SOL | 30.867 | 0% |
| USDC | 7.533 | 0% |
| USDT | 993 | 0% |

Ketiganya adalah token pasangan yang muncul di hampir setiap pool, selalu Active, dan bukan objek rug pull. Totalnya 39.393 baris (sekitar 36% data). Jika dipertahankan:

- split berkelompok per MINT menjadi timpang (Inactive 24,1% di data latih vs 12,7% di data uji),
- skor menggelembung (lihat Bagian 10.3).

**Keputusan:** ketiganya dikeluarkan. Sisa data: **70.275 baris**, 33.355 MINT, **31,86% Inactive**.

### 5.4 Fitur waktu berisiko membocorkan label

Label dihitung dari `LAST_SWAP_TIMESTAMP` dan waktu penarikan. Fitur `swap_inactivity_window` pada dasarnya adalah definisi label itu sendiri, dan `pool_duration` juga dekat dengannya. Sesuai keputusan (Skenario A), **semua fitur waktu tidak dipakai**. Ini sejalan dengan paper SolRPDS, yang juga hanya memakai fitur volume dan jumlah aksi.

### 5.5 Redundansi sempurna antar-fitur

`ADD_TO_REMOVE_RATIO` = A / R, sedangkan `net_liquidity_ratio` = (A − R) / A = 1 − 1/rasio. Hubungannya monoton sempurna: korelasi Spearman |ρ| = 1,000 dan VIF sekitar 64.000. Salah satunya harus dibuang.

---

## 6. Metodologi: Alur Pengolahan Data

Urutan langkah dirancang agar tidak terjadi kebocoran data (*leakage*): semua statistik dihitung **hanya dari data latih**.

```
CSV 2021–2024
   │ 1. muat, buang label kosong
   │ 2. dedup (pool, mint), keluarkan token pasangan
   │ 3. target biner: Inactive = 1, Active = 0
   ▼
Split stratified 80:20 berkelompok per MINT
   │ 4. bentuk fitur
   │ 5. seleksi korelasi Spearman + VIF (data latih)
   │ 6. scale_pos_weight dari data latih
   ▼
Tuning 4 model (RandomizedSearch, 5-fold stratified-group, skor PR-AUC)
   ▼
Evaluasi di data uji (6 metrik + kurva PR/ROC)
   ▼
Interpretasi: SHAP, permutation, ablation, stabilitas seed
```

### 6.1 Target

`INACTIVITY_STATUS` diubah menjadi y ∈ {0, 1}; y = 1 adalah pool Inactive (pola mencurigakan).

### 6.2 Fitur (Skenario A, non-temporal)

| Fitur | Rumus |
|---|---|
| `total_added_liquidity` | A |
| `total_removed_liquidity` | R |
| `num_liquidity_adds` | n_add |
| `num_liquidity_removes` | n_rem |
| `net_liquidity_ratio` | (A − R) / (A + ε) |
| `remove_frequency_ratio` | n_rem / (n_add + n_rem + ε) |
| `add_to_remove_ratio` (kolom asli) | A / R |

ε = 10⁻⁶ ditambahkan di penyebut untuk menghindari pembagian nol. Nilai `net_liquidity_ratio` mendekati 0 atau negatif menandakan pengurasan likuiditas besar.

### 6.3 Seleksi fitur

Pada data latih dihitung korelasi **Spearman** antar-fitur. Untuk setiap pasangan dengan |ρ| > 0,8, salah satu dibuang. Hasil pada split utama:

| Pasangan | \|ρ\| | Yang dibuang |
|---|---|---|
| `net_liquidity_ratio` ~ `add_to_remove_ratio` | 1,000 | `add_to_remove_ratio` |
| `total_added` ~ `total_removed` | 0,831 | `total_removed_liquidity` |
| `num_adds` ~ `num_removes` | 0,827 | `num_liquidity_removes` |

Fitur akhir (4): `total_added_liquidity`, `num_liquidity_adds`, `net_liquidity_ratio`, `remove_frequency_ratio`. VIF turun dari maksimum 64.156 menjadi sekitar 1,1.

| Fitur | VIF sebelum | VIF sesudah |
|---|---|---|
| `total_added_liquidity` | 5,5 | 1,06 |
| `num_liquidity_adds` | 10,9 | 1,18 |
| `net_liquidity_ratio` | 64.155,8 | 1,06 |
| `remove_frequency_ratio` | 3,5 | 1,15 |

![Korelasi sebelum seleksi](gambar/utama_korelasi_sebelum.png)

![Korelasi sesudah seleksi](gambar/utama_korelasi_sesudah.png)

### 6.4 Pembagian data

- **Utama:** stratified 80:20 yang **berkelompok per MINT** (token yang sama tidak pernah ada di data latih dan uji sekaligus). Latih 56.220 baris, uji 14.055 baris, Inactive 31,86% di keduanya.
- **Uji ketahanan:** temporal. Latih 2021–2023, uji 2024. MINT yang tumpang tindih disaring dari data latih.

### 6.5 Ketidakseimbangan kelas

Digunakan *cost-sensitive learning*:

```
scale_pos_weight = N_negatif(latih) / N_positif(latih)      (= 2,139 pada split utama)
```

Random Forest dan Logistic Regression memakai `class_weight='balanced'`. Metrik pemilih model adalah **PR-AUC**, yang lebih informatif daripada akurasi pada data tidak seimbang.

### 6.6 Transformasi khusus

Hanya Logistic Regression yang memakai `ln(1 + x)` pada kolom volume lalu Z-score (parameter dari data latih). Model berbasis pohon tidak membutuhkan standardisasi.

---

## 7. Model dan Tuning

### 7.1 XGBoost (model utama)

Gradient boosting atas pohon keputusan. Probabilitas pool ke-i bermasalah:

ŷᵢ = σ( Σₖ fₖ(xᵢ) ),  σ(z) = 1 / (1 + e⁻ᶻ)

Setiap pohon baru meminimalkan fungsi objektif ter-regularisasi (ekspansi Taylor orde dua):

Obj⁽ᵗ⁾ = Σᵢ l(yᵢ, ŷᵢ⁽ᵗ⁻¹⁾ + fₜ(xᵢ)) + γT + ½ λ Σⱼ wⱼ²

Parameter γ dan λ membatasi kompleksitas pohon sehingga model lebih stabil.

### 7.2 Model pembanding (baseline)

| Model | Paradigma | Parameter yang dicari |
|---|---|---|
| Logistic Regression | Linear | C ∈ {0,01; 0,1; 1; 10}, penalti L2 |
| Random Forest | Bagging pohon | n_estimators ∈ {100, 200, 300}, max_depth ∈ {5, 10, 15, None} |
| LightGBM | Boosting leaf-wise | n_estimators, learning_rate, num_leaves |

### 7.3 Tuning

- Metode: **Randomized Search**, 30 iterasi.
- Validasi: **5-fold stratified-group** (kelompok = MINT) di dalam data latih saja.
- Skor: **PR-AUC** (*average precision*).
- Ruang XGBoost: `n_estimators` {100, 200, 300, 500}, `max_depth` {3, 5, 7, 9}, `learning_rate` {0,01; 0,05; 0,1; 0,2}, `subsample` {0,7; 0,8; 1,0}, `colsample_bytree` {0,7; 0,8; 1,0}, `gamma` {0; 0,1; 0,5; 1,0}, `reg_lambda` {1; 5; 10}.
- Parameter terbaik XGBoost (split utama): `n_estimators` 500, `max_depth` 5, `learning_rate` 0,05, `subsample` 1,0, `colsample_bytree` 0,8, `gamma` 0,1, `reg_lambda` 5.

---

## 8. Metrik Evaluasi

Berdasarkan matriks konfusi (TP, TN, FP, FN):

| Metrik | Rumus | Arti pada kasus ini |
|---|---|---|
| Accuracy | (TP + TN) / total | Proporsi prediksi benar |
| Precision | TP / (TP + FP) | Dari pool yang diprediksi Inactive, berapa yang benar |
| Recall | TP / (TP + FN) | Dari pool yang benar-benar Inactive, berapa yang terdeteksi |
| F1-Score | 2PR / (P + R) | Rata-rata harmonik precision dan recall |
| AUC-ROC | Luas kurva TPR vs FPR | Kemampuan memisahkan kelas di semua ambang |
| **PR-AUC** | Luas kurva Precision vs Recall | **Metrik utama** pada data tidak seimbang |

Ambang klasifikasi yang dipakai adalah 0,5. Sebagai acuan, PR-AUC model acak sama dengan proporsi kelas positif (sekitar 0,32 pada split utama).

---

## 9. Interpretasi: SHAP dan Multikolinearitas

### 9.1 SHAP

SHAP memberi setiap fitur nilai kontribusi terhadap prediksi, berdasarkan nilai Shapley dari teori permainan. **TreeSHAP** menghitungnya efisien untuk model pohon.

- **Global:** *summary plot*, rata-rata \|SHAP\| per fitur.
- **Lokal:** *waterfall plot* untuk satu pool.

### 9.2 Kritik dosen penguji dan jawabannya

Kritik: interpretasi hanya memakai satu metode (SHAP), sedangkan fitur saling berkorelasi. Bila fitur berkorelasi, kredit atribusi SHAP terbagi secara tidak stabil di antara fitur yang membawa informasi sama.

Tanggapan dalam skrip:

1. **Mengurangi redundansi** dengan seleksi Spearman (ambang 0,8) dan VIF.
2. **Atribusi per kelompok fitur.** Fitur diklaster dengan jarak 1 − \|ρ\| lalu nilai SHAP dijumlahkan per kelompok.
3. **Triangulasi:** SHAP, permutation importance per kelompok (penurunan PR-AUC), dan ablation (latih ulang tanpa kelompok).
4. **Uji stabilitas:** peringkat SHAP pada 5 seed model.

### 9.3 Hasil interpretasi (split utama)

| Kelompok fitur | Peringkat SHAP | Perm. (penurunan PR-AUC) | Ablation (penurunan PR-AUC) |
|---|---|---|---|
| `num_liquidity_adds` | **1** (0,598) | 0,097 | 0,009 |
| `total_added_liquidity` | 2 (0,581) | 0,111 | 0,046 |
| `net_liquidity_ratio` | 3 (0,508) | **0,193** | **0,083** |
| `remove_frequency_ratio` | 4 (0,340) | 0,046 | 0,015 |

Peringkat SHAP stabil di 5 seed (simpangan 0). **Namun metode berbeda memberi peringkat berbeda**: SHAP menempatkan `num_liquidity_adds` di posisi pertama, sedangkan permutation dan ablation menempatkan `net_liquidity_ratio`. Ini menunjukkan mengapa satu metode saja tidak cukup.

**Kesimpulan yang aman:** kelompok likuiditas (`net_liquidity_ratio` dan `total_added_liquidity`) paling berpengaruh pada performa, dan `remove_frequency_ratio` paling kecil.

![Kontribusi per kelompok fitur](gambar/utama_importance_kelompok.png)

![SHAP summary plot](gambar/utama_shap_summary.png)

![SHAP waterfall, satu pool](gambar/utama_shap_waterfall.png)

---

## 10. Hasil Eksperimen

Tiga proses dijalankan dengan skrip yang sama, berbeda pada pembagian data dan perlakuan token pasangan.

### 10.1 Hasil utama: split berkelompok, tanpa token pasangan

70.275 baris. Latih 56.220, uji 14.055.

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | PR-AUC | CV PR-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost | 0,742 | 0,573 | 0,747 | 0,649 | 0,817 | **0,694** | 0,703 |
| LightGBM | 0,740 | 0,570 | 0,756 | 0,650 | 0,817 | 0,693 | 0,704 |
| Random Forest | 0,742 | 0,574 | 0,738 | 0,646 | 0,813 | 0,688 | 0,699 |
| Logistic Regression | 0,590 | 0,414 | 0,692 | 0,518 | 0,669 | 0,484 | 0,515 |

Matriks konfusi XGBoost: TP 3.345, FP 2.492, TN 7.085, FN 1.133.

Pengamatan:

- Skor CV (0,703) dan skor uji (0,694) konsisten, sehingga tidak ada tanda *overfitting* atau split yang timpang.
- Tiga model berbasis pohon nyaris sama. Selisih 0,001–0,006 PR-AUC **belum diuji signifikansinya**.
- Precision 0,57 berarti sekitar 43 dari 100 pool yang ditandai sebenarnya Active.

![Kurva PR dan ROC, hasil utama](gambar/utama_kurva_pr_roc.png)

### 10.2 Uji ketahanan: split temporal

Latih 2021–2023 (6.144 baris, Inactive 53,3%), uji 2024 (62.168 baris, Inactive 30,7%).

| Model | CV PR-AUC | Uji PR-AUC | AUC-ROC | F1 |
|---|---|---|---|---|
| XGBoost | 0,742 | 0,478 | 0,621 | 0,415 |
| LightGBM | 0,739 | 0,480 | 0,629 | 0,426 |
| Random Forest | 0,740 | 0,495 | 0,619 | 0,419 |
| Logistic Regression | 0,694 | **0,510** | **0,670** | 0,408 |

Skor jatuh dari sekitar 0,74 (CV) ke sekitar 0,48 (uji). Penyebab yang masuk akal: data latih kecil, proporsi kelas berbeda jauh (53% vs 31%), dan pola penipuan berubah antar tahun (paper mencatat lonjakan token inactive di 2023–2024). Logistic Regression terbaik di sini, yang wajar bila terjadi pergeseran distribusi. Interpretasi pada skenario ini kurang dapat dipercaya (ablation sebagian negatif atau nyaris nol).

![Kurva PR dan ROC, uji temporal](gambar/temporal_kurva_pr_roc.png)

### 10.3 Sensitivitas: dengan token pasangan

109.668 baris, Inactive 24,1% (latih) vs 12,7% (uji).

| Model | PR-AUC uji | CV PR-AUC |
|---|---|---|
| XGBoost | 0,827 | 0,645 |
| LightGBM | 0,820 | 0,644 |
| Random Forest | 0,869 | 0,643 |
| Logistic Regression | 0,960 | 0,454 |

Skor naik tajam dan Logistic Regression "menang" (0,96), padahal skor CV-nya hanya 0,45. Selisih sebesar itu menandakan split yang timpang dan kasus mudah (token pasangan selalu Active), bukan kemampuan deteksi yang lebih baik. Kelompok dominan pun bergeser ke `total_added_liquidity` (ablation 0,65), yang kemungkinan besar mencerminkan skala volume token pasangan. Ini membenarkan keputusan mengeluarkannya.

### 10.4 Ringkasan tiga proses

| Proses | Peran | XGBoost PR-AUC (uji) |
|---|---|---|
| Grouped, tanpa token pasangan | **Hasil utama** | **0,694** |
| Temporal | Uji ketahanan | 0,478 |
| Grouped, dengan token pasangan | Sensitivitas | 0,827 (menggelembung) |

---

## 11. Perbedaan terhadap Proposal (Bab III)

| Bagian | Proposal | Skrip / keputusan akhir | Alasan |
|---|---|---|---|
| Dedup | Berdasarkan `liquidity_pool_address` | Berdasarkan (pool, mint); lintas file ambil yang terbaru | Satu pool bisa punya beberapa mint |
| Fitur rekayasa | 4 fitur (termasuk `pool_duration`, `swap_inactivity_window`) | 2 fitur (`net_liquidity_ratio`, `remove_frequency_ratio`) | Risiko leakage label dan keputusan Skenario A |
| Imputasi `last_swap_ts` | Ada | Tidak diperlukan | Fitur waktu tidak dipakai |
| Data | Seluruh dataset | Tanpa SOL, USDC, USDT | Token pasangan bukan objek rug pull dan menimbulkan bias |
| Ambang korelasi | \|ρ\| > 0,95 | \|ρ\| > 0,8 | Menjawab kritik multikolinearitas |
| Split | Stratified acak 80:20 | Stratified 80:20 berkelompok per MINT, plus uji temporal | Menghindari token yang sama di latih dan uji |
| CV | 5-fold stratified | 5-fold stratified-group | Alasan sama |
| Interpretasi | SHAP | SHAP + kelompok fitur + permutation + ablation + stabilitas | Menjawab kritik dosen |
| Sifat label | "Terverifikasi" | Sinyal inaktivitas | Pernyataan eksplisit di paper SolRPDS |

Kesalahan penomoran persamaan yang ditemukan di proposal: pada 3.6 tertulis "Persamaan 3.4 dan 3.5" untuk ε, padahal seharusnya 3.7 dan 3.8; XGBoost disebut "Persamaan 3.6", padahal bernomor 3.9; bagian "Keterangan" persamaan 3.4 muncul sebelum rumusnya.

---

## 12. Pembahasan dan Keterbatasan

### 12.1 Yang dapat diklaim

- Model berbasis pohon dapat mengenali pola inaktivitas mencurigakan pada pool Solana dengan PR-AUC ± 0,69 dan AUC-ROC ± 0,82 pada data uji berkelompok.
- Kelompok fitur likuiditas (net ratio dan total added) paling berpengaruh pada performa.
- Multikolinearitas di dataset ini nyata dan terukur (VIF sampai ± 64.000), dan penanganannya mengubah interpretasi.

### 12.2 Yang belum dapat diklaim

- **XGBoost paling unggul.** Selisihnya dengan LightGBM dan Random Forest sangat kecil dan belum diuji secara statistik.
- **Model dapat memprediksi masa depan.** Uji temporal menunjukkan penurunan besar.
- **Model mendeteksi rug pull.** Label hanyalah inaktivitas.

### 12.3 Keterbatasan

1. **Label proksi.** Inaktivitas tidak selalu berarti rug pull. Pool bisa mati karena ditinggalkan atau gagal bersaing.
2. **Sensor pada cutoff.** Pool yang lahir mendekati 1 November 2024 bisa berlabel Active hanya karena belum sempat berhenti.
3. **Fitur terbatas.** Hanya empat fitur non-temporal setelah seleksi. `num_liquidity_removes` terbuang karena berkorelasi 0,827 dengan jumlah add, padahal paper menyebut jumlah penarikan sebagai fitur penting.
4. **Hasil temporal lemah**, dengan data latih hanya 6.144 baris.
5. **Tidak ada data off-chain** (alamat pembuat, kepemilikan token, kode kontrak).
6. **Ambang klasifikasi 0,5 tetap**, belum dioptimalkan untuk biaya kesalahan.
7. **Hasil berbeda dari paper SolRPDS** (AUC sampai 0,987), yang memakai data dengan token pasangan, fitur dan skema evaluasi lain. Perbedaan perlu dijelaskan terbuka.

### 12.4 Pekerjaan lanjutan

- Uji signifikansi antar-model (misalnya McNemar atau bootstrap).
- Skenario B: tambah fitur `pool_duration` (data 2024 utuh kini tersedia) dengan analisis leakage.
- Fitur tambahan dan model graph atau sekuensial.
- Optimasi ambang berbasis biaya, serta ALE atau metode interpretasi lain sebagai pembanding.

---

## 13. Antisipasi Pertanyaan Penguji

**1. Apakah inaktivitas sama dengan rug pull?**
Tidak selalu. Paper SolRPDS sendiri menyebutnya sinyal, bukan bukti. Penelitian ini mendeteksi *pola inaktivitas mencurigakan*, dan hal itu dinyatakan sebagai batasan.

**2. Mengapa SHAP saja tidak cukup?**
Fitur berkorelasi membuat atribusi terbagi tidak stabil. Maka dipakai pengelompokan fitur, permutation importance, ablation, dan uji stabilitas. Hasil menunjukkan SHAP dan permutation memberi peringkat berbeda, sehingga triangulasi memang diperlukan.

**3. Mengapa fitur waktu tidak dipakai?**
Label dibuat dari timestamp swap dan penarikan, sehingga fitur waktu hampir sama dengan definisi label (leakage). Paper SolRPDS juga tidak memakainya.

**4. Mengapa token pasangan dikeluarkan?**
SOL, USDC, dan USDT muncul di hampir semua pool, selalu Active, dan bukan objek rug pull. Mempertahankannya membuat split timpang dan skor menggelembung (bukti di Bagian 10.3).

**5. Mengapa hasil lebih rendah dari paper?**
Paper memakai data yang menyertakan token pasangan, fitur dan skema evaluasi lain. Eksperimen sensitivitas menunjukkan skor naik tajam begitu token pasangan dimasukkan.

**6. Apakah XGBoost terbaik?**
Belum terbukti. Pada split utama XGBoost setara dengan LightGBM dan Random Forest. Yang jelas hanyalah ia di atas Logistic Regression.

**7. Apakah model bisa dipakai untuk deteksi dini?**
Belum. Uji temporal menunjukkan kinerja turun ke PR-AUC ± 0,48. Penelitian ini bersifat retrospektif.

**8. Bagaimana kebocoran data dicegah?**
Semua statistik (korelasi, scaling, `scale_pos_weight`) dihitung hanya dari data latih. Tuning memakai CV di dalam data latih. Split berkelompok per MINT mencegah token yang sama ada di kedua partisi.

**9. Mengapa PR-AUC sebagai metrik utama?**
Kelas Inactive adalah minoritas (± 32%). Akurasi bisa tinggi walau model gagal mendeteksi kelas positif, sedangkan PR-AUC fokus pada kelas positif.

**10. Mengapa ambang korelasi 0,8, bukan 0,95?**
0,95 terlalu longgar untuk mengatasi atribusi bias. Ambang 0,7–0,8 lazim dipakai sebagai titik waspada. Sumber yang dapat ditelusuri: Dormann et al. (2013), *Collinearity: a review of methods to deal with it*. Verifikasi rujukan sebelum dikutip.

---

## 14. Cara Menjalankan Ulang dan Struktur Berkas

### 14.1 Menjalankan

```bash
cd /Users/delfisuryani/Noval/Thorqi
source .venv/bin/activate

python skenario_a.py                              # hasil utama (grouped, tanpa token pasangan)
python skenario_a.py --split temporal             # uji ketahanan
python skenario_a.py --keep-quote-mints           # sensitivitas dengan SOL/USDC/USDT
python skenario_a.py --corr-threshold 0.95        # mereplikasi ambang proposal
python skenario_a.py --n-iter 3 --no-extra        # uji cepat
```

Pemakaian penuh membutuhkan waktu puluhan menit per proses.

### 14.2 Struktur berkas

| Berkas / folder | Isi |
|---|---|
| `2021.csv`, `2022.csv`, `2023.csv`, `Jan_2024-Nov_2024.csv` | Dataset SolRPDS (dari GitHub DeFiLabX/SolRPDS) |
| `skenario_a.py` | Skrip pengolahan, pelatihan, evaluasi, dan interpretasi |
| `requirements.txt` | Daftar pustaka Python |
| `hasil_skenario_a/grouped/` | **Hasil utama** |
| `hasil_skenario_a/temporal/` | Uji ketahanan temporal |
| `hasil_skenario_a/grouped_dengan_token_pasangan/` | Analisis sensitivitas |
| `Penjelasan_Tugas_Akhir/` | Dokumen ini (Markdown dan HTML) |

Setiap folder hasil berisi: `ringkasan.md`, `hasil_evaluasi.csv`, `importance_per_fitur.csv`, `importance_per_kelompok.csv`, `korelasi_*.csv/png`, `vif.csv`, `kurva_pr_roc.png`, `shap_summary.png`, `shap_waterfall.png`, dan `importance_kelompok.png`.

Seed acak tetap (42). Hasil dapat sedikit berbeda antar versi pustaka.

---

## 15. Glosarium

| Istilah | Arti |
|---|---|
| **AMM** | *Automated Market Maker*; mekanisme DEX berbasis rasio cadangan di pool |
| **Ablation** | Melatih ulang model tanpa suatu fitur atau kelompok untuk melihat dampaknya |
| **AUC-ROC** | Luas di bawah kurva ROC; kemampuan memisahkan kelas |
| **Baseline** | Model pembanding |
| **Cost-sensitive learning** | Memberi bobot lebih pada kelas minoritas |
| **Cutoff** | Batas tanggal data (1 November 2024) |
| **DEX** | Bursa terdesentralisasi |
| **Leakage** | Informasi dari data uji atau label yang bocor ke pelatihan |
| **Liquidity pool** | Kumpulan dana dua token yang memungkinkan perdagangan di DEX |
| **Mint** | Alamat unik sebuah token di Solana |
| **On-chain** | Data yang tercatat langsung di blockchain |
| **PR-AUC** | Luas kurva Precision-Recall; metrik utama untuk data tidak seimbang |
| **Proxy ground truth** | Label pengganti yang dianggap mendekati kebenaran |
| **Rug pull** | Penarikan likuiditas oleh pelaku sehingga token tidak bernilai |
| **SHAP** | Metode atribusi fitur berbasis nilai Shapley |
| **Spearman** | Korelasi berbasis peringkat; menangkap hubungan monoton |
| **Token pasangan** | Token dasar (SOL, USDC, USDT) yang berpasangan dengan hampir semua token lain |
| **VIF** | *Variance Inflation Factor*; ukuran multikolinearitas (nilai tinggi berarti redundan) |
| **XAI** | *Explainable AI*; AI yang keputusannya dapat dijelaskan |
| **XGBoost** | *Extreme Gradient Boosting*; boosting pohon keputusan dengan regularisasi |

---

*Rujukan utama:* Alhaidari, A., Kalal, B., Palanisamy, B., & Sural, S. (2025). *SolRPDS: A Dataset for Analyzing Rug Pulls in Solana Decentralized Finance.* CODASPY '25, 293–298. Dataset: github.com/DeFiLabX/SolRPDS (CC BY 4.0). Rujukan lain mengikuti daftar pustaka skripsi; semua kutipan tambahan di dokumen ini harus diverifikasi sebelum dipakai.
