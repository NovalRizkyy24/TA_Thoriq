"""
Skenario A - Deteksi inaktivitas pool likuiditas Solana (SolRPDS)
Fitur NON-temporal, data 2021-2024 penuh.

Pemakaian:
    python skenario_a.py                      # split grouped stratified 80:20 (sesuai Bab III)
    python skenario_a.py --split temporal     # latih 2021-2023, uji 2024 (uji ketahanan)
    python skenario_a.py --corr-threshold 0.95   # replikasi ambang proposal
    python skenario_a.py --n-iter 3 --no-extra   # uji cepat

Keluaran: hasil_skenario_a/<split>/ (CSV, PNG, ringkasan.md)
"""
import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
EPS = 1e-6
FILES = [("2021.csv", 2021), ("2022.csv", 2022), ("2023.csv", 2023),
         ("Jan_2024-Nov_2024.csv", 2024)]
TARGET = "INACTIVITY_STATUS"
KEY = ["LIQUIDITY_POOL_ADDRESS", "MINT"]
QUOTE_MINTS = {  # token pasangan (wrapped SOL, USDC, USDT): bukan objek rug pull
    "So11111111111111111111111111111111111111112": "SOL",
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": "USDT",
}
VOLUME_COLS = ["total_added_liquidity", "total_removed_liquidity"]
LOG = []   # baris untuk ringkasan.md


def say(msg=""):
    print(msg)
    LOG.append(msg)


# ---------------------------------------------------------------- data
def load_data(data_dir, exclude_quote):
    frames = []
    say("## Data")
    for fname, year in FILES:
        df = pd.read_csv(os.path.join(data_dir, fname))
        df["year"] = year
        n0 = len(df)
        df = df[df[TARGET].notna()].copy()
        say("- %s: %d baris (label kosong dibuang: %d)" % (fname, len(df), n0 - len(df)))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    n0 = len(df)
    df = df.sort_values("year", kind="stable").drop_duplicates(KEY, keep="last").reset_index(drop=True)
    say("- Dedup (pool, mint) lintas file, ambil file terbaru: %d -> %d baris (%d dibuang)" % (n0, len(df), n0 - len(df)))

    if exclude_quote:
        q = df["MINT"].isin(QUOTE_MINTS)
        say("- Token pasangan dikeluarkan (%s): %d baris dibuang" % (", ".join(QUOTE_MINTS.values()), q.sum()))
        df = df[~q].reset_index(drop=True)
    df["y"] = (df[TARGET].astype(str).str.strip().str.lower() == "inactive").astype(int)
    say("- Total: %d baris, %d MINT unik, Inactive %.2f%%" % (len(df), df["MINT"].nunique(), 100 * df["y"].mean()))
    return df


def make_features(df):
    """Skenario A: tanpa timestamp dan tanpa swap_inactivity_window."""
    out = pd.DataFrame(index=df.index)
    a = df["TOTAL_ADDED_LIQUIDITY"].astype(float)
    r = df["TOTAL_REMOVED_LIQUIDITY"].astype(float)
    na = df["NUM_LIQUIDITY_ADDS"].astype(float)
    nr = df["NUM_LIQUIDITY_REMOVES"].astype(float)
    out["total_added_liquidity"] = a
    out["total_removed_liquidity"] = r
    out["num_liquidity_adds"] = na
    out["num_liquidity_removes"] = nr
    out["net_liquidity_ratio"] = (a - r) / (a + EPS)               # Persamaan 3.7
    out["remove_frequency_ratio"] = nr / (na + nr + EPS)            # Persamaan 3.8
    # kolom asli SolRPDS: dijaga sebagai kandidat agar seleksi korelasi membuktikan redundansinya
    out["add_to_remove_ratio"] = df["ADD_TO_REMOVE_RATIO"].astype(float)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ------------------------------------------------- multikolinearitas
def vif_table(X):
    """VIF dihitung pada fitur berperingkat (rank) agar konsisten dengan korelasi Spearman."""
    R = X.rank().values.astype(float)
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    out = {}
    for j, c in enumerate(X.columns):
        y, A = R[:, j], np.delete(R, j, axis=1)
        if A.shape[1] == 0:
            out[c] = 1.0
            continue
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - ((y - A @ beta) ** 2).sum() / ((y ** 2).sum() + 1e-12)
        out[c] = 1e6 if r2 >= 1 - 1e-9 else 1.0 / (1 - r2)
    return pd.Series(out, name="VIF")


def heatmap(corr, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, "%.2f" % corr.values[i, j], ha="center", va="center", fontsize=7)
    ax.set_title(title); fig.colorbar(im); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def select_features(X_train, threshold, outdir):
    say("\n## Multikolinearitas (Spearman, data latih)")
    corr0 = X_train.corr(method="spearman")
    vif0 = vif_table(X_train)
    corr0.to_csv(os.path.join(outdir, "korelasi_sebelum.csv"))
    heatmap(corr0, os.path.join(outdir, "korelasi_sebelum.png"), "Spearman sebelum seleksi")

    corr = corr0.abs()
    cols, drop = list(corr.columns), {}
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            if c1 not in drop and c2 not in drop and corr.loc[c1, c2] > threshold:
                drop[c2] = (c1, corr.loc[c1, c2])
    for c, (k, v) in drop.items():
        say("- |rho|(%s, %s) = %.3f > %.2f -> %s dibuang" % (k, c, v, threshold, c))
    if not drop:
        say("- tidak ada pasangan dengan |rho| > %.2f" % threshold)
    keep = [c for c in cols if c not in drop]

    corr1 = X_train[keep].corr(method="spearman")
    vif1 = vif_table(X_train[keep])
    corr1.to_csv(os.path.join(outdir, "korelasi_sesudah.csv"))
    heatmap(corr1, os.path.join(outdir, "korelasi_sesudah.png"), "Spearman sesudah seleksi")
    pd.concat([vif0.rename("VIF_sebelum"), vif1.rename("VIF_sesudah")], axis=1).to_csv(
        os.path.join(outdir, "vif.csv"))
    say("- VIF sebelum: " + ", ".join("%s=%.1f" % (k, v) for k, v in vif0.items()))
    say("- VIF sesudah: " + ", ".join("%s=%.1f" % (k, v) for k, v in vif1.items()))
    say("- Fitur dipakai: " + ", ".join(keep))
    return keep


# --------------------------------------------------------------- split
def split_data(df, mode):
    say("\n## Split (%s)" % mode)
    if mode == "temporal":
        train, test = df[df["year"] <= 2023], df[df["year"] == 2024]
        leak = set(train["MINT"]) & set(test["MINT"])
        train = train[~train["MINT"].isin(leak)]
        say("- Latih 2021-2023, uji 2024; %d MINT tumpang tindih disaring dari data latih" % len(leak))
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        tr, te = next(sgkf.split(df, df["y"], groups=df["MINT"]))
        train, test = df.iloc[tr], df.iloc[te]
        say("- Stratified 80:20 berkelompok per MINT (tidak ada MINT di kedua partisi)")
    say("- Latih: %d (Inactive %.2f%%) | Uji: %d (Inactive %.2f%%)" % (
        len(train), 100 * train["y"].mean(), len(test), 100 * test["y"].mean()))
    return train, test


# -------------------------------------------------------------- models
def log1p_fn(X):
    return np.log1p(np.clip(X, 0, None))


def build_models(spw, cols):
    vol_idx = [cols.index(c) for c in VOLUME_COLS if c in cols]
    lr_pre = ColumnTransformer([("log", FunctionTransformer(np.log1p), vol_idx)], remainder="passthrough")
    return {
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", scale_pos_weight=spw,
                          eval_metric="aucpr", tree_method="hist", random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200, 300, 500], "max_depth": [3, 5, 7, 9],
             "learning_rate": [0.01, 0.05, 0.1, 0.2], "subsample": [0.7, 0.8, 1.0],
             "colsample_bytree": [0.7, 0.8, 1.0], "gamma": [0, 0.1, 0.5, 1.0],
             "reg_lambda": [1.0, 5.0, 10.0]}),
        "LogisticRegression": (
            Pipeline([("pre", lr_pre), ("sc", StandardScaler()),
                      ("clf", LogisticRegression(penalty="l2", class_weight="balanced",
                                                 max_iter=2000, random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", criterion="gini",
                                   random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200, 300], "max_depth": [5, 10, 15, None]}),
        "LightGBM": (
            LGBMClassifier(scale_pos_weight=spw, random_state=SEED, n_jobs=-1, verbose=-1),
            {"n_estimators": [100, 200, 300], "learning_rate": [0.01, 0.05, 0.1],
             "num_leaves": [15, 31, 63]}),
    }


def evaluate(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "AUC-ROC": roc_auc_score(y, proba), "PR-AUC": average_precision_score(y, proba),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


# ------------------------------------------------------- interpretasi
def feature_groups(X, cut=0.3):
    """Klaster fitur: jarak 1-|Spearman|, average linkage."""
    if X.shape[1] == 1:
        return [list(X.columns)]
    dist = 1 - X.corr(method="spearman").abs().fillna(0).values
    np.fill_diagonal(dist, 0)
    lab = fcluster(linkage(squareform(dist, checks=False), method="average"), t=cut, criterion="distance")
    groups = {}
    for name, g in zip(X.columns, lab):
        groups.setdefault(int(g), []).append(name)
    return list(groups.values())


def group_shap(sv, cols, groups):
    return np.array([np.abs(sv[:, [cols.index(c) for c in g]].sum(axis=1)).mean() for g in groups])


def interpret(best_xgb, X_train, y_train, X_test, y_test, outdir, extra=True, max_shap=5000):
    import shap
    say("\n## Interpretasi")
    groups = feature_groups(X_train)
    gnames = ["+".join(g) for g in groups]
    say("- Kelompok fitur (klaster 1-|rho|, potong 0,3): " + " | ".join(gnames))
    cols = list(X_test.columns)

    Xs = X_test.sample(min(max_shap, len(X_test)), random_state=SEED)
    expl = shap.TreeExplainer(best_xgb)
    sv = expl.shap_values(Xs)
    plt.figure(); shap.summary_plot(sv, Xs, show=False)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "shap_summary.png"), dpi=150); plt.close()

    shap_feat = pd.Series(np.abs(sv).mean(axis=0), index=cols)
    shap_group = pd.Series(group_shap(sv, cols, groups), index=gnames)

    base = average_precision_score(y_test, best_xgb.predict_proba(X_test)[:, 1])
    rng = np.random.RandomState(SEED)
    perm = {}
    for g, name in zip(groups, gnames):
        d = []
        for _ in range(5):
            Xp = X_test.copy()
            Xp[g] = Xp[g].values[rng.permutation(len(Xp))]
            d.append(base - average_precision_score(y_test, best_xgb.predict_proba(Xp)[:, 1]))
        perm[name] = (np.mean(d), np.std(d))
    perm_df = pd.DataFrame(perm, index=["perm_drop_PR_AUC", "perm_std"]).T

    gain = pd.Series(best_xgb.get_booster().get_score(importance_type="gain")).reindex(cols).fillna(0)
    pd.concat([shap_feat.rename("SHAP_mean_abs"), gain.rename("XGB_gain")], axis=1).sort_values(
        "SHAP_mean_abs", ascending=False).to_csv(os.path.join(outdir, "importance_per_fitur.csv"))

    table = pd.concat([shap_group.rename("SHAP_group"), perm_df], axis=1)

    if extra:
        # ---- ablation per kelompok (latih ulang tanpa kelompok)
        abl = {}
        for g, name in zip(groups, gnames):
            rest = [c for c in cols if c not in g]
            if not rest:
                continue
            m = clone(best_xgb).fit(X_train[rest], y_train)
            abl[name] = base - average_precision_score(y_test, m.predict_proba(X_test[rest])[:, 1])
        table["ablation_drop_PR_AUC"] = pd.Series(abl)

        # ---- stabilitas SHAP: 5 seed model, peringkat kelompok
        Xst = X_test.sample(min(2000, len(X_test)), random_state=SEED)
        ranks, shares = [], []
        for s in range(5):
            m = clone(best_xgb).set_params(random_state=s).fit(X_train, y_train)
            gs = group_shap(shap.TreeExplainer(m).shap_values(Xst), cols, groups)
            shares.append(gs / gs.sum())
            ranks.append((-gs).argsort().argsort() + 1)
        table["rank_mean_5seed"] = np.mean(ranks, axis=0)
        table["rank_std_5seed"] = np.std(ranks, axis=0)
        table["share_mean_5seed"] = np.mean(shares, axis=0)
        table["share_std_5seed"] = np.std(shares, axis=0)

    table = table.sort_values("SHAP_group", ascending=False)
    table.to_csv(os.path.join(outdir, "importance_per_kelompok.csv"))
    say("\n" + table.round(4).to_markdown())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    table["SHAP_group"].iloc[::-1].plot.barh(ax=ax[0], title="SHAP per kelompok")
    table["perm_drop_PR_AUC"].iloc[::-1].plot.barh(ax=ax[1], title="Permutation (penurunan PR-AUC)")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "importance_kelompok.png"), dpi=150); plt.close()

    i = int(np.argmax(best_xgb.predict_proba(Xs)[:, 1]))
    ex = shap.Explanation(values=sv[i], base_values=expl.expected_value,
                          data=Xs.iloc[i].values, feature_names=cols)
    plt.figure(); shap.plots.waterfall(ex, show=False)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "shap_waterfall.png"), dpi=150); plt.close()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--split", choices=["grouped", "temporal"], default="grouped")
    ap.add_argument("--n-iter", type=int, default=30, help="iterasi RandomizedSearch")
    ap.add_argument("--corr-threshold", type=float, default=0.8)
    ap.add_argument("--keep-quote-mints", action="store_true",
                    help="pertahankan SOL/USDC/USDT (analisis sensitivitas)")
    ap.add_argument("--no-shap", action="store_true", help="lewati seluruh interpretasi")
    ap.add_argument("--no-extra", action="store_true", help="lewati ablation dan uji stabilitas")
    a = ap.parse_args()

    tag = a.split + ("_dengan_token_pasangan" if a.keep_quote_mints else "")
    outdir = os.path.join(a.data_dir, "hasil_skenario_a", tag)
    os.makedirs(outdir, exist_ok=True)

    df = load_data(a.data_dir, not a.keep_quote_mints)
    train_df, test_df = split_data(df, a.split)
    X_train, X_test = make_features(train_df), make_features(test_df)
    y_train, y_test = train_df["y"].values, test_df["y"].values
    g_train = train_df["MINT"].values

    keep = select_features(X_train, a.corr_threshold, outdir)
    X_train, X_test = X_train[keep], X_test[keep]

    spw = float((y_train == 0).sum()) / max(1, (y_train == 1).sum())
    say("\n## Pembobotan kelas\n- scale_pos_weight = %.3f (Neg/Pos, data latih)" % spw)
    if spw < 1:
        say("- PERINGATAN: kelas positif mayoritas pada data latih")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted, curves = {}, {}, {}
    say("\n## Tuning (RandomizedSearch, 5-fold stratified-group, skor PR-AUC, n_iter=%d)" % a.n_iter)
    for name, (est, space) in build_models(spw, keep).items():
        n_comb = int(np.prod([len(v) for v in space.values()]))
        search = RandomizedSearchCV(est, space, n_iter=min(a.n_iter, n_comb),
                                    scoring="average_precision",
                                    cv=list(cv.split(X_train, y_train, g_train)),
                                    random_state=SEED, n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        proba = search.predict_proba(X_test)[:, 1]
        res = evaluate(y_test, proba)
        res["CV_PR-AUC"] = search.best_score_
        res["best_params"] = json.dumps(search.best_params_, default=str)
        results[name], fitted[name], curves[name] = res, search.best_estimator_, proba
        say("- %s: CV PR-AUC %.4f | uji PR-AUC %.4f | F1 %.4f" % (name, search.best_score_, res["PR-AUC"], res["F1"]))

    res_df = pd.DataFrame(results).T
    res_df.to_csv(os.path.join(outdir, "hasil_evaluasi.csv"))
    say("\n## Hasil data uji\n" + res_df.drop(columns=["best_params"]).astype(float).round(4).to_markdown())
    say("\nParameter terbaik:\n" + "\n".join("- %s: %s" % (k, v["best_params"]) for k, v in results.items()))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, p in curves.items():
        pr, rc, _ = precision_recall_curve(y_test, p)
        ax[0].plot(rc, pr, label="%s (%.3f)" % (n, results[n]["PR-AUC"]))
        fpr, tpr, _ = roc_curve(y_test, p)
        ax[1].plot(fpr, tpr, label="%s (%.3f)" % (n, results[n]["AUC-ROC"]))
    ax[0].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    ax[1].set(title="ROC", xlabel="FPR", ylabel="TPR"); ax[1].plot([0, 1], [0, 1], "k--", lw=0.5)
    ax[0].legend(); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "kurva_pr_roc.png"), dpi=150); plt.close()

    # ---- simpan model terlatih + metadata
    mdir = os.path.join(outdir, "model")
    os.makedirs(mdir, exist_ok=True)
    fitted["XGBoost"].save_model(os.path.join(mdir, "xgboost.json"))
    for name, m in fitted.items():
        joblib.dump(m, os.path.join(mdir, name.lower() + ".joblib"))
    meta = {"split": a.split, "exclude_quote_mints": not a.keep_quote_mints,
            "corr_threshold": a.corr_threshold, "features": keep,
            "scale_pos_weight": spw, "threshold": 0.5, "n_train": int(len(y_train)),
            "n_test": int(len(y_test)), "label": "1 = Inactive (sinyal inaktivitas, bukan rug pull terkonfirmasi)",
            "best_params": {k: json.loads(v["best_params"]) for k, v in results.items()},
            "test_metrics": {k: {m: float(v[m]) for m in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC", "PR-AUC"]}
                             for k, v in results.items()}}
    with open(os.path.join(mdir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    say("\n## Model tersimpan\n- %s (xgboost.json + *.joblib + metadata.json)" % mdir)

    if not a.no_shap:
        interpret(fitted["XGBoost"], X_train, y_train, X_test, y_test, outdir, extra=not a.no_extra)

    with open(os.path.join(outdir, "ringkasan.md"), "w") as f:
        f.write("# Ringkasan Skenario A (%s)\n\n" % tag + "\n".join(LOG) + "\n")
    print("\nSelesai. Keluaran di:", outdir)


if __name__ == "__main__":
    main()
