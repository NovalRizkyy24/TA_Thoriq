# Ringkasan Skenario A (grouped)

## Data
- 2021.csv: 1702 baris (label kosong dibuang: 1)
- 2022.csv: 3694 baris (label kosong dibuang: 1)
- 2023.csv: 15476 baris (label kosong dibuang: 1)
- Jan_2024-Nov_2024.csv: 95432 baris (label kosong dibuang: 1)
- Dedup (pool, mint) lintas file, ambil file terbaru: 116304 -> 109668 baris (6636 dibuang)
- Token pasangan dikeluarkan (SOL, USDC, USDT): 39393 baris dibuang
- Total: 70275 baris, 33355 MINT unik, Inactive 31.86%

## Split (grouped)
- Stratified 80:20 berkelompok per MINT (tidak ada MINT di kedua partisi)
- Latih: 56220 (Inactive 31.86%) | Uji: 14055 (Inactive 31.86%)

## Multikolinearitas (Spearman, data latih)
- |rho|(total_added_liquidity, total_removed_liquidity) = 0.831 > 0.80 -> total_removed_liquidity dibuang
- |rho|(num_liquidity_adds, num_liquidity_removes) = 0.827 > 0.80 -> num_liquidity_removes dibuang
- |rho|(net_liquidity_ratio, add_to_remove_ratio) = 1.000 > 0.80 -> add_to_remove_ratio dibuang
- VIF sebelum: total_added_liquidity=5.5, total_removed_liquidity=5.9, num_liquidity_adds=10.9, num_liquidity_removes=10.0, net_liquidity_ratio=64155.8, remove_frequency_ratio=3.5, add_to_remove_ratio=64156.2
- VIF sesudah: total_added_liquidity=1.1, num_liquidity_adds=1.2, net_liquidity_ratio=1.1, remove_frequency_ratio=1.1
- Fitur dipakai: total_added_liquidity, num_liquidity_adds, net_liquidity_ratio, remove_frequency_ratio

## Pembobotan kelas
- scale_pos_weight = 2.139 (Neg/Pos, data latih)

## Tuning (RandomizedSearch, 5-fold stratified-group, skor PR-AUC, n_iter=30)
- XGBoost: CV PR-AUC 0.7032 | uji PR-AUC 0.6940 | F1 0.6486
- LogisticRegression: CV PR-AUC 0.5147 | uji PR-AUC 0.4840 | F1 0.5181
- RandomForest: CV PR-AUC 0.6988 | uji PR-AUC 0.6879 | F1 0.6460
- LightGBM: CV PR-AUC 0.7035 | uji PR-AUC 0.6928 | F1 0.6496

## Hasil data uji
|                    |   Accuracy |   Precision |   Recall |     F1 |   AUC-ROC |   PR-AUC |   TP |   FP |   TN |   FN |   CV_PR-AUC |
|:-------------------|-----------:|------------:|---------:|-------:|----------:|---------:|-----:|-----:|-----:|-----:|------------:|
| XGBoost            |     0.7421 |      0.5731 |   0.747  | 0.6486 |    0.8174 |   0.694  | 3345 | 2492 | 7085 | 1133 |      0.7032 |
| LogisticRegression |     0.5897 |      0.4139 |   0.6923 | 0.5181 |    0.6686 |   0.484  | 3100 | 4389 | 5188 | 1378 |      0.5147 |
| RandomForest       |     0.7422 |      0.5743 |   0.7383 | 0.646  |    0.8127 |   0.6879 | 3306 | 2451 | 7126 | 1172 |      0.6988 |
| LightGBM           |     0.7402 |      0.5695 |   0.7559 | 0.6496 |    0.8173 |   0.6928 | 3385 | 2559 | 7018 | 1093 |      0.7035 |

Parameter terbaik:
- XGBoost: {"subsample": 1.0, "reg_lambda": 5.0, "n_estimators": 500, "max_depth": 5, "learning_rate": 0.05, "gamma": 0.1, "colsample_bytree": 0.8}
- LogisticRegression: {"clf__C": 10.0}
- RandomForest: {"n_estimators": 300, "max_depth": 10}
- LightGBM: {"num_leaves": 31, "n_estimators": 300, "learning_rate": 0.05}

## Model tersimpan
- /Users/delfisuryani/Noval/Thorqi/hasil_skenario_a/grouped/model (xgboost.json + *.joblib + metadata.json)

## Interpretasi
- Kelompok fitur (klaster 1-|rho|, potong 0,3): total_added_liquidity | num_liquidity_adds | net_liquidity_ratio | remove_frequency_ratio

|                        |   SHAP_group |   perm_drop_PR_AUC |   perm_std |   ablation_drop_PR_AUC |   rank_mean_5seed |   rank_std_5seed |   share_mean_5seed |   share_std_5seed |
|:-----------------------|-------------:|-------------------:|-----------:|-----------------------:|------------------:|-----------------:|-------------------:|------------------:|
| num_liquidity_adds     |       0.5981 |             0.0967 |     0.003  |                 0.0093 |                 1 |                0 |             0.2948 |            0.0025 |
| total_added_liquidity  |       0.5814 |             0.1114 |     0.004  |                 0.046  |                 2 |                0 |             0.284  |            0.0027 |
| net_liquidity_ratio    |       0.5084 |             0.1933 |     0.0024 |                 0.0834 |                 3 |                0 |             0.2541 |            0.0018 |
| remove_frequency_ratio |       0.3403 |             0.0464 |     0.0019 |                 0.0153 |                 4 |                0 |             0.1672 |            0.0007 |
