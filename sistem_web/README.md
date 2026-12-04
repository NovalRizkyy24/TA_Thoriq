# Sistem Web Deteksi Pola Inaktivitas Pool Solana

Aplikasi pengujian untuk model XGBoost hasil penelitian (Skenario A, split berkelompok, tanpa SOL/USDC/USDT).
Pengguna memasukkan alamat pool (atau token), sistem menampilkan hasil **1 = terindikasi mencurigakan** atau
**0 = wajar**, probabilitasnya, dan penjelasan SHAP per pool.

> Label model adalah sinyal inaktivitas pada data historis SolRPDS, bukan bukti rug pull.

## Fitur
- **Cari alamat:** alamat pool atau mint dicari di dataset SolRPDS (Februari 2021 sampai 1 November 2024).
  Hasil menampilkan label dataset, partisi model (data latih atau uji), prediksi, dan kontribusi fitur.
- **Input manual:** isi total likuiditas disetor dan ditarik serta jumlah transaksi tambah dan tarik.
- **Peringatan otomatis** untuk token pasangan (SOL, USDC, USDT, di luar cakupan model) dan untuk pool
  yang termasuk data latih (prediksinya bukan ukuran kinerja).

## Teknologi
FastAPI + Uvicorn (backend), pandas, XGBoost, SHAP (model dan penjelasan), HTML/CSS/JS murni (antarmuka, tanpa CDN).

## Menjalankan
Dari folder proyek (`Thorqi`), dengan lingkungan Python 3.11:

```bash
source .venv/bin/activate
pip install -r sistem_web/requirements.txt
cd sistem_web
uvicorn app.main:app --port 8000
```

Buka http://localhost:8000. Dokumentasi API otomatis: http://localhost:8000/docs.

Secara bawaan aplikasi membaca model dari `../model/` dan dataset (4 file CSV) dari folder induk. Ubah lewat
variabel lingkungan `MODEL_DIR` dan `DATA_DIR`. Tanpa dataset, hanya tab Input manual yang berfungsi.

## API
| Endpoint | Fungsi |
|---|---|
| `GET /api/info` | Informasi model, fitur, ambang, dan metrik uji |
| `GET /api/cari?q=<alamat>` | Cari pool atau token di dataset, kembalikan prediksi dan SHAP |
| `POST /api/prediksi` | Prediksi dari input manual (`total_added`, `total_removed`, `num_adds`, `num_removes`) |

## Batasan
- Hanya mencakup pool yang ada di dataset SolRPDS (sampai 1 November 2024). Pengambilan data langsung dari
  blockchain belum tersedia.
- Model retrospektif, bukan alat prediksi masa depan (uji temporal: PR-AUC sekitar 0,48).
- Precision model sekitar 0,57, sehingga hasil perlu dibaca sebagai indikasi awal.
