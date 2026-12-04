# Ringkasan Skenario A (grouped_dengan_token_pasangan)

## Data
- 2021.csv: 1702 baris (label kosong dibuang: 1)
- 2022.csv: 3694 baris (label kosong dibuang: 1)
- 2023.csv: 15476 baris (label kosong dibuang: 1)
- Jan_2024-Nov_2024.csv: 95432 baris (label kosong dibuang: 1)
- Dedup (pool, mint) lintas file, ambil file terbaru: 116304 -> 109668 baris (6636 dibuang)
- Total: 109668 baris, 33358 MINT unik, Inactive 20.42%

## Split (grouped)
- Stratified 80:20 berkelompok per MINT (tidak ada MINT di kedua partisi)
- Latih: 74287 (Inactive 24.11%) | Uji: 35381 (Inactive 12.65%)

## Multikolinearitas (Spearman, data latih)
- |rho|(total_added_liquidity, total_removed_liquidity) = 0.868 > 0.80 -> total_removed_liquidity dibuang
- |rho|(num_liquidity_adds, num_liquidity_removes) = 0.835 > 0.80 -> num_liquidity_removes dibuang
- |rho|(net_liquidity_ratio, add_to_remove_ratio) = 1.000 > 0.80 -> add_to_remove_ratio dibuang
- VIF sebelum: total_added_liquidity=7.0, total_removed_liquidity=7.3, num_liquidity_adds=11.5, num_liquidity_removes=10.7, net_liquidity_ratio=77730.0, remove_frequency_ratio=3.6, add_to_remove_ratio=77730.8
- VIF sesudah: total_added_liquidity=1.0, num_liquidity_adds=1.2, net_liquidity_ratio=1.1, remove_frequency_ratio=1.1
- Fitur dipakai: total_added_liquidity, num_liquidity_adds, net_liquidity_ratio, remove_frequency_ratio

## Pembobotan kelas
- scale_pos_weight = 3.147 (Neg/Pos, data latih)

## Tuning (RandomizedSearch, 5-fold stratified-group, skor PR-AUC, n_iter=30)
- XGBoost: CV PR-AUC 0.6447 | uji PR-AUC 0.8271 | F1 0.7722
- LogisticRegression: CV PR-AUC 0.4537 | uji PR-AUC 0.9601 | F1 0.8245
- RandomForest: CV PR-AUC 0.6425 | uji PR-AUC 0.8692 | F1 0.8335
- LightGBM: CV PR-AUC 0.6443 | uji PR-AUC 0.8204 | F1 0.7529

## Hasil data uji
|                    |   Accuracy |   Precision |   Recall |     F1 |   AUC-ROC |   PR-AUC |   TP |   FP |    TN |   FN |   CV_PR-AUC |
|:-------------------|-----------:|------------:|---------:|-------:|----------:|---------:|-----:|-----:|------:|-----:|------------:|
| XGBoost            |     0.9454 |      0.8184 |   0.7308 | 0.7722 |    0.9277 |   0.8271 | 3272 |  726 | 30178 | 1205 |      0.6447 |
| LogisticRegression |     0.9621 |      0.9943 |   0.7043 | 0.8245 |    0.9829 |   0.9601 | 3153 |   18 | 30886 | 1324 |      0.4537 |
| RandomForest       |     0.9632 |      0.974  |   0.7284 | 0.8335 |    0.9354 |   0.8692 | 3261 |   87 | 30817 | 1216 |      0.6425 |
| LightGBM           |     0.9393 |      0.7766 |   0.7306 | 0.7529 |    0.9236 |   0.8204 | 3271 |  941 | 29963 | 1206 |      0.6443 |

Parameter terbaik:
- XGBoost: {"subsample": 1.0, "reg_lambda": 5.0, "n_estimators": 500, "max_depth": 5, "learning_rate": 0.05, "gamma": 0.1, "colsample_bytree": 0.8}
- LogisticRegression: {"clf__C": 10.0}
- RandomForest: {"n_estimators": 300, "max_depth": 10}
- LightGBM: {"num_leaves": 63, "n_estimators": 300, "learning_rate": 0.05}

## Interpretasi
- Kelompok fitur (klaster 1-|rho|, potong 0,3): total_added_liquidity | num_liquidity_adds | net_liquidity_ratio | remove_frequency_ratio

|                        |   SHAP_group |   perm_drop_PR_AUC |   perm_std |   ablation_drop_PR_AUC |   rank_mean_5seed |   rank_std_5seed |   share_mean_5seed |   share_std_5seed |
|:-----------------------|-------------:|-------------------:|-----------:|-----------------------:|------------------:|-----------------:|-------------------:|------------------:|
| total_added_liquidity  |       1.074  |             0.6611 |     0.0014 |                 0.6523 |                 1 |                0 |             0.4891 |            0.0027 |
| num_liquidity_adds     |       0.4958 |             0.0859 |     0.0021 |                 0.0308 |                 2 |                0 |             0.2331 |            0.0031 |
| net_liquidity_ratio    |       0.3547 |             0.3354 |     0.0064 |                 0.0121 |                 3 |                0 |             0.15   |            0.0022 |
| remove_frequency_ratio |       0.2919 |             0.0282 |     0.0019 |                -0.0173 |                 4 |                0 |             0.1278 |            0.0023 |
