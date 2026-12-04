# TA_Thoriq

**Deteksi Manipulasi Likuiditas pada Ekosistem Solana Menggunakan XGBoost dan SHAP**
Thoriq Najmu Tsaqib (152022167), Informatika, Institut Teknologi Nasional Bandung.

Penelitian ini membangun model klasifikasi untuk mengenali pola inaktivitas mencurigakan pada
liquidity pool di jaringan Solana, memakai dataset publik
[SolRPDS](https://github.com/DeFiLabX/SolRPDS) (Alhaidari et al., CODASPY 2025), serta menjelaskan
keputusan model dengan SHAP, permutation importance, dan ablation per kelompok fitur.

> Label `INACTIVITY_STATUS` adalah sinyal inaktivitas, bukan bukti rug pull terkonfirmasi.

## Hasil ringkas (split berkelompok per MINT, tanpa SOL/USDC/USDT)

| Model | PR-AUC | AUC-ROC | F1 |
|---|---|---|---|
| XGBoost | 0,694 | 0,817 | 0,649 |
| LightGBM | 0,693 | 0,817 | 0,650 |
| Random Forest | 0,688 | 0,813 | 0,646 |
| Logistic Regression | 0,484 | 0,669 | 0,518 |

Pada uji temporal (latih 2021-2023, uji 2024) PR-AUC turun menjadi sekitar 0,48. Rincian dan
keterbatasan ada di [Penjelasan_Tugas_Akhir/](Penjelasan_Tugas_Akhir/penjelasan_tugas_akhir.md).

## Struktur

| Berkas | Isi |
|---|---|
| `2021.csv`, `2022.csv`, `2023.csv`, `Jan_2024-Nov_2024.csv` | Dataset SolRPDS (CC BY 4.0) |
| `skenario_a.py` | Pengolahan data, tuning, evaluasi, dan interpretasi (fitur non-temporal) |
| `prediksi.py` | Memuat model terlatih dan memprediksi file CSV berformat SolRPDS |
| `hasil_skenario_a/` | Hasil tiga proses: `grouped` (utama), `temporal`, `grouped_dengan_token_pasangan` |
| `Penjelasan_Tugas_Akhir/` | Penjelasan lengkap penelitian (Markdown dan HTML) |

## Menjalankan

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python skenario_a.py                       # hasil utama
python skenario_a.py --split temporal      # uji ketahanan temporal
python skenario_a.py --keep-quote-mints    # sensitivitas dengan SOL/USDC/USDT
python prediksi.py 2023.csv                # prediksi dengan model tersimpan
```

Seed acak tetap (42). Proses penuh memerlukan puluhan menit per skenario.
