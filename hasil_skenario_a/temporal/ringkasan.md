# Ringkasan Skenario A (temporal)

## Data
- 2021.csv: 1702 baris (label kosong dibuang: 1)
- 2022.csv: 3694 baris (label kosong dibuang: 1)
- 2023.csv: 15476 baris (label kosong dibuang: 1)
- Jan_2024-Nov_2024.csv: 95432 baris (label kosong dibuang: 1)
- Dedup (pool, mint) lintas file, ambil file terbaru: 116304 -> 109668 baris (6636 dibuang)
- Token pasangan dikeluarkan (SOL, USDC, USDT): 39393 baris dibuang
- Total: 70275 baris, 33355 MINT unik, Inactive 31.86%

## Split (temporal)
- Latih 2021-2023, uji 2024; 450 MINT tumpang tindih disaring dari data latih
- Latih: 6144 (Inactive 53.34%) | Uji: 62168 (Inactive 30.68%)

## Multikolinearitas (Spearman, data latih)
- |rho|(net_liquidity_ratio, add_to_remove_ratio) = 1.000 > 0.80 -> add_to_remove_ratio dibuang
- VIF sebelum: total_added_liquidity=6.0, total_removed_liquidity=6.4, num_liquidity_adds=9.9, num_liquidity_removes=7.1, net_liquidity_ratio=181888.1, remove_frequency_ratio=5.2, add_to_remove_ratio=181899.3
- VIF sesudah: total_added_liquidity=6.0, total_removed_liquidity=6.4, num_liquidity_adds=9.9, num_liquidity_removes=7.1, net_liquidity_ratio=3.0, remove_frequency_ratio=5.2
- Fitur dipakai: total_added_liquidity, total_removed_liquidity, num_liquidity_adds, num_liquidity_removes, net_liquidity_ratio, remove_frequency_ratio

## Pembobotan kelas
- scale_pos_weight = 0.875 (Neg/Pos, data latih)
- PERINGATAN: kelas positif mayoritas pada data latih

## Tuning (RandomizedSearch, 5-fold stratified-group, skor PR-AUC, n_iter=30)
- XGBoost: CV PR-AUC 0.7420 | uji PR-AUC 0.4781 | F1 0.4145
- LogisticRegression: CV PR-AUC 0.6941 | uji PR-AUC 0.5096 | F1 0.4076
- RandomForest: CV PR-AUC 0.7404 | uji PR-AUC 0.4953 | F1 0.4185
- LightGBM: CV PR-AUC 0.7393 | uji PR-AUC 0.4795 | F1 0.4257

## Hasil data uji
|                    |   Accuracy |   Precision |   Recall |     F1 |   AUC-ROC |   PR-AUC |   TP |    FP |    TN |    FN |   CV_PR-AUC |
|:-------------------|-----------:|------------:|---------:|-------:|----------:|---------:|-----:|------:|------:|------:|------------:|
| XGBoost            |     0.6641 |      0.4455 |   0.3875 | 0.4145 |    0.6208 |   0.4781 | 7391 |  9200 | 33894 | 11683 |      0.742  |
| LogisticRegression |     0.6993 |      0.5151 |   0.3372 | 0.4076 |    0.6695 |   0.5096 | 6431 |  6053 | 37041 | 12643 |      0.6941 |
| RandomForest       |     0.6693 |      0.4544 |   0.3878 | 0.4185 |    0.6192 |   0.4953 | 7397 |  8882 | 34212 | 11677 |      0.7404 |
| LightGBM           |     0.6436 |      0.4209 |   0.4305 | 0.4257 |    0.6292 |   0.4795 | 8211 | 11295 | 31799 | 10863 |      0.7393 |

Parameter terbaik:
- XGBoost: {"subsample": 0.7, "reg_lambda": 10.0, "n_estimators": 300, "max_depth": 5, "learning_rate": 0.01, "gamma": 1.0, "colsample_bytree": 1.0}
- LogisticRegression: {"clf__C": 1.0}
- RandomForest: {"n_estimators": 100, "max_depth": 5}
- LightGBM: {"num_leaves": 15, "n_estimators": 300, "learning_rate": 0.01}

## Interpretasi
- Kelompok fitur (klaster 1-|rho|, potong 0,3): total_added_liquidity+total_removed_liquidity | num_liquidity_adds | num_liquidity_removes | net_liquidity_ratio | remove_frequency_ratio

|                                               |   SHAP_group |   perm_drop_PR_AUC |   perm_std |   ablation_drop_PR_AUC |   rank_mean_5seed |   rank_std_5seed |   share_mean_5seed |   share_std_5seed |
|:----------------------------------------------|-------------:|-------------------:|-----------:|-----------------------:|------------------:|-----------------:|-------------------:|------------------:|
| net_liquidity_ratio                           |       0.4264 |             0.1044 |     0.0016 |                 0.0001 |                 1 |                0 |             0.361  |            0.0019 |
| total_added_liquidity+total_removed_liquidity |       0.3408 |             0.0513 |     0.0009 |                 0.0119 |                 2 |                0 |             0.2887 |            0.0021 |
| remove_frequency_ratio                        |       0.2807 |             0.0087 |     0.0014 |                -0.0062 |                 3 |                0 |             0.2412 |            0.0021 |
| num_liquidity_removes                         |       0.0962 |             0.0244 |     0.0013 |                 0.0049 |                 4 |                0 |             0.0778 |            0.0016 |
| num_liquidity_adds                            |       0.0365 |            -0.0006 |     0.0008 |                -0.0006 |                 5 |                0 |             0.0313 |            0.0011 |
