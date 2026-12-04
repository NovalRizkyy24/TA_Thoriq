# Model terlatih (Skenario A, hasil utama)

Dilatih dengan split berkelompok per MINT, tanpa token pasangan (SOL, USDC, USDT).
Label 1 = Inactive (sinyal inaktivitas, bukan rug pull terkonfirmasi).

| Berkas | Isi |
|---|---|
| `xgboost.json` | Model XGBoost (format asli XGBoost) |
| `xgboost.joblib` | Model XGBoost (dipakai `prediksi.py`) |
| `lightgbm.joblib` | Model LightGBM |
| `randomforest.joblib` | Model Random Forest (28 MB, tidak ikut Git) |
| `logisticregression.joblib` | Pipeline Logistic Regression |
| `metadata.json` | Fitur, parameter terbaik, ambang, dan metrik uji |

Pemakaian:

```bash
python prediksi.py 2023.csv --dir model --model xgboost
```
