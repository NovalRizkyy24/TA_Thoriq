"""
Sistem web deteksi pola inaktivitas mencurigakan pada pool likuiditas Solana.

Model : XGBoost hasil Skenario A (split berkelompok, tanpa SOL/USDC/USDT)
Data  : SolRPDS (Alhaidari et al., CODASPY 2025)

Jalankan dari folder sistem_web:
    uvicorn app.main:app --port 8000
Variabel lingkungan (opsional): MODEL_DIR, DATA_DIR
"""
import json
import os
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT))

EPS = 1e-6
SEED = 42
MAX_RESULTS = 25
FILES = [("2021.csv", 2021), ("2022.csv", 2022), ("2023.csv", 2023), ("Jan_2024-Nov_2024.csv", 2024)]
USECOLS = ["LIQUIDITY_POOL_ADDRESS", "MINT", "TOTAL_ADDED_LIQUIDITY", "TOTAL_REMOVED_LIQUIDITY",
           "NUM_LIQUIDITY_ADDS", "NUM_LIQUIDITY_REMOVES", "ADD_TO_REMOVE_RATIO", "INACTIVITY_STATUS"]
QUOTE_MINTS = {
    "So11111111111111111111111111111111111111112": "SOL",
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": "USDT",
}
FEATURE_LABELS = {
    "total_added_liquidity": "Total likuiditas yang disetor",
    "num_liquidity_adds": "Jumlah transaksi penambahan likuiditas",
    "net_liquidity_ratio": "Rasio likuiditas bersih",
    "remove_frequency_ratio": "Rasio frekuensi penarikan",
}
DISCLAIMER = ("Hasil ini menandai pola inaktivitas yang mencurigakan berdasarkan data historis pool. "
              "Label dataset adalah sinyal inaktivitas, bukan bukti rug pull. "
              "Bukan nasihat keuangan.")

# ------------------------------------------------------------------ model
meta = json.loads((MODEL_DIR / "metadata.json").read_text())
FEATURES: List[str] = meta["features"]
THRESHOLD: float = float(meta.get("threshold", 0.5))
model = joblib.load(MODEL_DIR / "xgboost.joblib")
explainer = shap.TreeExplainer(model)
BASE_VALUE = float(np.ravel(explainer.expected_value)[0])


def build_features(a, r, na, nr) -> pd.DataFrame:
    a, r, na, nr = (np.asarray(x, dtype=float) for x in (a, r, na, nr))
    full = pd.DataFrame({
        "total_added_liquidity": a,
        "total_removed_liquidity": r,
        "num_liquidity_adds": na,
        "num_liquidity_removes": nr,
        "net_liquidity_ratio": (a - r) / (a + EPS),
        "remove_frequency_ratio": nr / (na + nr + EPS),
    })
    return full.replace([np.inf, -np.inf], np.nan).fillna(0.0)[FEATURES]


def explain(X: pd.DataFrame):
    proba = model.predict_proba(X)[:, 1]
    sv = np.asarray(explainer.shap_values(X))
    out = []
    for i in range(len(X)):
        contrib = [{"feature": f, "label": FEATURE_LABELS.get(f, f),
                    "value": float(X.iloc[i][f]), "shap": float(sv[i, j])}
                   for j, f in enumerate(FEATURES)]
        contrib.sort(key=lambda c: abs(c["shap"]), reverse=True)
        out.append((float(proba[i]), contrib))
    return out


# ------------------------------------------------------------------- data
def load_index():
    frames = []
    for fname, year in FILES:
        p = DATA_DIR / fname
        if p.exists():
            d = pd.read_csv(p, usecols=USECOLS)
            d["year"] = year
            frames.append(d)
    if not frames:
        return None, False
    df = pd.concat(frames, ignore_index=True)
    df = df[df["INACTIVITY_STATUS"].notna()]
    df = df.sort_values("year", kind="stable").drop_duplicates(
        ["LIQUIDITY_POOL_ADDRESS", "MINT"], keep="last").reset_index(drop=True)

    # Penanda partisi data latih/uji: mereplikasi skenario_a.py (hanya bila keempat file lengkap)
    df["partisi"] = "tidak diketahui"
    df.loc[df["MINT"].isin(QUOTE_MINTS), "partisi"] = "di luar cakupan"
    complete = len(frames) == len(FILES)
    if complete:
        sub = df[~df["MINT"].isin(QUOTE_MINTS)].reset_index()
        y = (sub["INACTIVITY_STATUS"].astype(str).str.lower() == "inactive").astype(int)
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        tr, te = next(sg.split(sub, y, groups=sub["MINT"]))
        if len(te) == meta.get("n_test") and len(tr) == meta.get("n_train"):
            df.loc[sub["index"].iloc[tr], "partisi"] = "data latih"
            df.loc[sub["index"].iloc[te], "partisi"] = "data uji"
    return df, complete


DATA, DATA_COMPLETE = load_index()
BY_POOL = DATA.set_index("LIQUIDITY_POOL_ADDRESS").sort_index() if DATA is not None else None
BY_MINT = DATA.set_index("MINT").sort_index() if DATA is not None else None


def to_results(rows: pd.DataFrame, pool_col: Optional[str], mint_col: Optional[str]):
    rows = rows.reset_index()
    X = build_features(rows["TOTAL_ADDED_LIQUIDITY"], rows["TOTAL_REMOVED_LIQUIDITY"],
                       rows["NUM_LIQUIDITY_ADDS"], rows["NUM_LIQUIDITY_REMOVES"])
    res = []
    for i, (p, contrib) in enumerate(explain(X)):
        r = rows.iloc[i]
        mint = r["MINT"]
        res.append({
            "pool": r["LIQUIDITY_POOL_ADDRESS"], "mint": mint,
            "token_pasangan": QUOTE_MINTS.get(mint),
            "dalam_cakupan": mint not in QUOTE_MINTS,
            "tahun_file": int(r["year"]), "partisi": r["partisi"],
            "label_dataset": str(r["INACTIVITY_STATUS"]),
            "proba": p, "prediksi": int(p >= THRESHOLD),
            "kontribusi": contrib,
        })
    return res


# -------------------------------------------------------------------- API
app = FastAPI(title="Deteksi Pola Inaktivitas Pool Solana", version="1.0")


class ManualInput(BaseModel):
    total_added: float = Field(..., gt=0, description="Total likuiditas yang disetor")
    total_removed: float = Field(..., ge=0, description="Total likuiditas yang ditarik")
    num_adds: int = Field(..., ge=0)
    num_removes: int = Field(..., ge=0)


@app.get("/api/info")
def info():
    return {
        "model": "XGBoost", "fitur": FEATURES, "ambang": THRESHOLD,
        "metrik_uji": meta["test_metrics"]["XGBoost"],
        "n_latih": meta.get("n_train"), "n_uji": meta.get("n_test"),
        "data_tersedia": DATA is not None, "data_lengkap": DATA_COMPLETE,
        "jumlah_baris_data": int(len(DATA)) if DATA is not None else 0,
        "label": meta.get("label"), "peringatan": DISCLAIMER,
        "nilai_dasar_shap": BASE_VALUE,
    }


@app.get("/api/cari")
def cari(q: str = Query(..., min_length=1, max_length=100)):
    if DATA is None:
        raise HTTPException(503, "Dataset tidak ditemukan. Atur DATA_DIR atau gunakan input manual.")
    q = q.strip()
    mode, rows = "pool", None
    if q in BY_POOL.index:
        rows = BY_POOL.loc[[q]]
    elif q in BY_MINT.index:
        mode, rows = "token", BY_MINT.loc[[q]].rename_axis("MINT").reset_index().set_index("LIQUIDITY_POOL_ADDRESS")
    if rows is None:
        raise HTTPException(404, "Alamat tidak ditemukan di dataset SolRPDS (2021 - 1 November 2024).")
    total = len(rows)
    rows = rows.head(MAX_RESULTS)
    if mode == "pool":
        rows = rows.rename_axis("LIQUIDITY_POOL_ADDRESS")
    return {"mode": mode, "total": total, "ditampilkan": len(rows),
            "hasil": to_results(rows, None, None), "peringatan": DISCLAIMER}


@app.post("/api/prediksi")
def prediksi(x: ManualInput):
    if x.num_adds + x.num_removes < 1:
        raise HTTPException(422, "Jumlah transaksi penambahan dan penarikan tidak boleh keduanya 0.")
    X = build_features([x.total_added], [x.total_removed], [x.num_adds], [x.num_removes])
    p, contrib = explain(X)[0]
    return {"proba": p, "prediksi": int(p >= THRESHOLD), "kontribusi": contrib,
            "fitur": {f: float(X.iloc[0][f]) for f in FEATURES}, "peringatan": DISCLAIMER}


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
