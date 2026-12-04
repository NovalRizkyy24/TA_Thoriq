"""
Memuat model terlatih dan memprediksi pool dari file CSV berformat SolRPDS.

    python prediksi.py <file.csv> [--model xgboost] [--dir hasil_skenario_a/grouped/model] [--out hasil.csv]

Keluaran: kolom LIQUIDITY_POOL_ADDRESS, MINT, proba_inactive, prediksi (1 = Inactive).
Catatan: label = sinyal inaktivitas, bukan rug pull terkonfirmasi.
"""
import argparse, json, os
import joblib, numpy as np, pandas as pd

EPS = 1e-6

def features(df):
    a = df["TOTAL_ADDED_LIQUIDITY"].astype(float); r = df["TOTAL_REMOVED_LIQUIDITY"].astype(float)
    na = df["NUM_LIQUIDITY_ADDS"].astype(float); nr = df["NUM_LIQUIDITY_REMOVES"].astype(float)
    X = pd.DataFrame({"total_added_liquidity": a, "total_removed_liquidity": r,
                      "num_liquidity_adds": na, "num_liquidity_removes": nr,
                      "net_liquidity_ratio": (a - r) / (a + EPS),
                      "remove_frequency_ratio": nr / (na + nr + EPS),
                      "add_to_remove_ratio": df["ADD_TO_REMOVE_RATIO"].astype(float)})
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--model", default="xgboost",
                    choices=["xgboost", "lightgbm", "randomforest", "logisticregression"])
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "hasil_skenario_a", "grouped", "model"))
    ap.add_argument("--out", default="prediksi_hasil.csv")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.dir, "metadata.json")))
    model = joblib.load(os.path.join(a.dir, a.model + ".joblib"))
    df = pd.read_csv(a.csv)
    X = features(df)[meta["features"]]
    p = model.predict_proba(X)[:, 1]
    out = df[["LIQUIDITY_POOL_ADDRESS", "MINT"]].copy()
    out["proba_inactive"] = p
    out["prediksi"] = (p >= meta["threshold"]).astype(int)
    out.to_csv(a.out, index=False)
    print("Selesai: %d baris -> %s | diprediksi Inactive: %d" % (len(out), a.out, out["prediksi"].sum()))
