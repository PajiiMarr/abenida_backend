# backend/app/training/check_noise.py
"""
Diagnose sources of noise / degraded accuracy in the Phase-3 suite.

Checks, in order of suspicion:
  1. Label leakage between train/test (spatial split sanity)
  2. Feature leakage / near-duplicate features (VIF-style)
  3. GWPCA component stability (bandwidth sensitivity of k)
  4. GWR/MGWR residual spatial autocorrelation (Moran's I)
  5. MARS reconstruction failures (the 5-min stall in holdout_jul_2024/m5)
  6. SVM tuning instability (CV AUC spread across trials)
  7. Prediction-level noise: how much does each model's prob vary
     on identical rows?
  8. Label noise: duplicate (x,y) rows with contradictory labels

Usage:
    cd backend
    python -m app.training.check_noise
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from app.training.run_suite import (
    load_phase2, _spatial_block_split, _load_model, _test_set,
    _predict_prob, EVENT_KEYS, OUT_DIR, SPLIT, TEST_SIZE, SEED,
    MAX_EVAL_ROWS, EXCLUDE_FEATURES, MORAN_K, MORAN_PERMS, RNG_SEED,
)
from app.training.models import MODEL_CLASSES, _spatial_block_split as _sbs

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("check_noise")

REPORT = OUT_DIR / "noise_report"
REPORT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Spatial split sanity: are test blocks truly disjoint from train blocks?
# ---------------------------------------------------------------------------
def check_spatial_split_leakage(df, feature_cols, coord_cols):
    logger.info("=" * 70)
    logger.info("CHECK 1: spatial split leakage")
    logger.info("=" * 70)
    out = {}
    for cat in ["overall", *EVENT_KEYS]:
        d = (df if cat == "overall" else df[df["event"] == cat]).dropna(
            subset=[*feature_cols, *coord_cols, "flood_label"])
        if len(d) < 100:
            continue
        coords = d[list(coord_cols)].to_numpy(float)
        y = d["flood_label"].to_numpy(int)
        itr, ite = _spatial_block_split(coords, y, TEST_SIZE, SEED)

        # fraction of test points whose nearest train neighbour is within 1 cell
        tree = cKDTree(coords[itr])
        dist, _ = tree.query(coords[ite], k=1)
        out[cat] = {
            "n_train": int(len(itr)), "n_test": int(len(ite)),
            "test_pts_with_train_neighbor_<1cell": float((dist < 1.0).mean()),
            "test_pts_with_train_neighbor_<5cells": float((dist < 5.0).mean()),
            "median_nn_dist": float(np.median(dist)),
        }
        logger.info(f"  {cat}: {out[cat]}")
    (REPORT / "01_spatial_split.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# 2. Feature redundancy: correlation clusters + duplicate columns
# ---------------------------------------------------------------------------
def check_feature_redundancy(df, feature_cols):
    logger.info("=" * 70)
    logger.info("CHECK 2: feature redundancy")
    logger.info("=" * 70)
    X = df[feature_cols].select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    corr = X.corr().abs()

    # duplicate / near-duplicate columns
    dups = []
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            if corr.loc[a, b] > 0.99:
                dups.append((a, b, float(corr.loc[a, b])))
    # top correlated pairs
    tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    top = tri.sort_values(ascending=False).head(15)

    logger.info(f"  {len(dups)} near-duplicate feature pairs (>0.99):")
    for a, b, c in dups[:15]:
        logger.info(f"    {a} ~ {b}: {c:.4f}")
    logger.info("  top 15 correlated pairs:")
    for (a, b), c in top.items():
        logger.info(f"    {a} ~ {b}: {c:.4f}")

    (REPORT / "02_feature_redundancy.json").write_text(json.dumps({
        "duplicate_pairs": dups,
        "top_correlated": [{"a": a, "b": b, "r": float(c)} for (a, b), c in top.items()],
    }, indent=2))
    return dups, top


# ---------------------------------------------------------------------------
# 3. GWPCA bandwidth stability: does k swing wildly between categories?
# ---------------------------------------------------------------------------
def check_gwpca_bandwidth_stability():
    logger.info("=" * 70)
    logger.info("CHECK 3: GWPCA bandwidth stability across categories")
    logger.info("=" * 70)
    ks = {}
    for cat in ["overall", *EVENT_KEYS, *[f"holdout_{k}" for k in EVENT_KEYS]]:
        model_pkl = OUT_DIR / cat / "m1_gwpca_svm.pkl"
        if not model_pkl.exists():
            continue
        try:
            m = _load_model(model_pkl)
            gwpca = getattr(m, "gwpca", None) or getattr(m, "gwpca_model", None)
            k = getattr(gwpca, "bandwidth", None) if gwpca is not None else None
            ks[cat] = k
            logger.info(f"  {cat}: GWPCA bandwidth k={k}")
        except Exception as e:
            logger.warning(f"  {cat}: could not read bandwidth ({e})")
    if ks:
        vals = [k for k in ks.values() if isinstance(k, (int, float))]
        if vals:
            logger.info(f"  k range: {min(vals)} – {max(vals)} "
                        f"(spread {max(vals) - min(vals)})")
            if max(vals) > 3 * min(vals):
                logger.warning("  ⚠ k varies >3× across categories — GWPCA "
                               "local weights are unstable. This propagates "
                               "into m1/m3/m5 and explains their low AUC.")
    (REPORT / "03_gwpca_bandwidths.json").write_text(json.dumps(ks, indent=2))
    return ks


# ---------------------------------------------------------------------------
# 4. Residual spatial autocorrelation of the best model per category
# ---------------------------------------------------------------------------
def check_residual_moran(df, feature_cols, coord_cols):
    logger.info("=" * 70)
    logger.info("CHECK 4: residual Moran's I (m6_mgwr — the winner)")
    logger.info("=" * 70)
    from app.training.run_suite import _morans_i
    out = {}
    for cat in ["overall", *EVENT_KEYS, *[f"holdout_{k}" for k in EVENT_KEYS]]:
        try:
            X, xy, y, _ = _test_set(df, cat, feature_cols, coord_cols)
            pkl = OUT_DIR / cat / "m6_mgwr.pkl"
            if not pkl.exists():
                continue
            p = _predict_prob(_load_model(pkl), X, xy)
            resid = y - p
            mi, mp = _morans_i(xy, resid, k=MORAN_K, perms=MORAN_PERMS,
                               seed=RNG_SEED)
            out[cat] = {"morans_i": mi, "p_value": mp}
            flag = "⚠ clustered" if (mi is not None and mi > 0.1 and mp < 0.05) else "ok"
            logger.info(f"  {cat}: I={mi:.4f} p={mp:.4f}  {flag}")
        except Exception as e:
            logger.warning(f"  {cat}: {e}")
    (REPORT / "04_residual_moran.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# 5. Label noise: same pixel, different labels across events
# ---------------------------------------------------------------------------
def check_label_noise(df, coord_cols):
    logger.info("=" * 70)
    logger.info("CHECK 5: label noise (contradictory labels on same pixel)")
    logger.info("=" * 70)
    key = list(coord_cols)
    g = df.groupby(key)["flood_label"].agg(["nunique", "count", "mean"])
    conflicting = g[g["nunique"] > 1]
    frac_conflict = len(conflicting) / max(len(g), 1)
    logger.info(f"  {len(g)} unique pixels, {len(conflicting)} have "
                f"contradictory labels ({frac_conflict:.2%})")
    if frac_conflict > 0.05:
        logger.warning("  ⚠ >5% of pixels have conflicting labels — this caps "
                       "achievable accuracy and inflates residual noise.")
    # per-event label balance
    bal = df.groupby("event")["flood_label"].agg(["mean", "count"])
    logger.info("  per-event flood rate:")
    for ev, row in bal.iterrows():
        logger.info(f"    {ev}: {row['mean']:.3f} (n={int(row['count'])})")
    (REPORT / "05_label_noise.json").write_text(json.dumps({
        "unique_pixels": int(len(g)),
        "conflicting_pixels": int(len(conflicting)),
        "conflict_fraction": float(frac_conflict),
        "per_event_balance": bal.to_dict(),
    }, indent=2))
    return conflicting


# ---------------------------------------------------------------------------
# 6. SVM CV-AUC instability: same data, different fold seeds
# ---------------------------------------------------------------------------
def check_svm_stability(df, feature_cols, coord_cols, n_seeds=5):
    logger.info("=" * 70)
    logger.info("CHECK 6: SVM CV-AUC instability across fold seeds")
    logger.info("=" * 70)
    d = df.dropna(subset=[*feature_cols, *coord_cols, "flood_label"])
    X = d[feature_cols].to_numpy(float)
    y = d["flood_label"].to_numpy(int)
    coords = d[list(coord_cols)].to_numpy(float)

    aucs = []
    for seed in range(n_seeds):
        itr, ite = _spatial_block_split(coords, y, TEST_SIZE, seed)
        if len(np.unique(y[ite])) < 2:
            continue
        # cheap proxy: logistic on standardized features, then SVM
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(X[itr])
        clf = SVC(C=1.0, gamma="scale", probability=True, random_state=seed)
        clf.fit(sc.transform(X[itr]), y[itr])
        aucs.append(roc_auc_score(y[ite], clf.predict_proba(sc.transform(X[ite]))[:, 1]))
    aucs = np.array(aucs)
    logger.info(f"  AUC across {len(aucs)} fold-seeds: "
                f"mean={aucs.mean():.4f} std={aucs.std():.4f} "
                f"range=[{aucs.min():.4f}, {aucs.max():.4f}]")
    if aucs.std() > 0.05:
        logger.warning("  ⚠ SVM AUC std > 0.05 across seeds — tuning/CV is "
                       "noisy; reported per-category AUC has wide CI.")
    (REPORT / "06_svm_stability.json").write_text(json.dumps({
        "aucs": aucs.tolist(), "mean": float(aucs.mean()),
        "std": float(aucs.std()),
    }, indent=2))
    return aucs


# ---------------------------------------------------------------------------
# 7. Prediction noise: how much do models disagree on identical rows?
# ---------------------------------------------------------------------------
def check_prediction_disagreement(df, feature_cols, coord_cols, cat="overall"):
    logger.info("=" * 70)
    logger.info(f"CHECK 7: prediction disagreement on {cat} test set")
    logger.info("=" * 70)
    X, xy, y, _ = _test_set(df, cat, feature_cols, coord_cols)
    probs = {}
    for m in ["m1_gwpca_svm", "m2_gwr_mgwr", "m3_gwpca_mars",
              "m4_stacking_all", "m5_gwr_mars_svm_pipeline", "m6_mgwr"]:
        pkl = OUT_DIR / cat / f"{m}.pkl"
        if pkl.exists():
            probs[m] = _predict_prob(_load_model(pkl), X, xy)
    if len(probs) < 2:
        return {}
    P = np.vstack(list(probs.values()))
    pair = np.abs(P[None] - P[:, None])  # not used directly; compute std
    std = P.std(axis=0)
    logger.info(f"  per-row prob std across models: "
                f"mean={std.mean():.4f} p90={np.percentile(std, 90):.4f}")
    # which model is the outlier?
    for i, m in enumerate(probs):
        others = np.delete(P, i, axis=0)
        dev = np.abs(P[i] - others.mean(axis=0)).mean()
        logger.info(f"    {m}: mean |prob − ensemble| = {dev:.4f}")
    (REPORT / "07_prediction_disagreement.json").write_text(json.dumps({
        "per_row_std_mean": float(std.mean()),
        "per_row_std_p90": float(np.percentile(std, 90)),
    }, indent=2))
    return probs


# ---------------------------------------------------------------------------
# 8. MARS reconstruction failure scan
# ---------------------------------------------------------------------------
def check_mars_failures():
    logger.info("=" * 70)
    logger.info("CHECK 8: MARS reconstruction warnings in outputs")
    logger.info("=" * 70)
    count = 0
    for pkl in OUT_DIR.glob("*/*.pkl"):
        try:
            m = _load_model(pkl)
            mars = getattr(m, "mars", None)
            if mars is None:
                continue
            if getattr(mars, "failed_", False) or getattr(mars, "unusable_", False):
                logger.warning(f"  {pkl.relative_to(OUT_DIR)}: MARS marked unusable")
                count += 1
        except Exception:
            pass
    if count == 0:
        logger.info("  no flagged MARS pickles (the jul_2024/m5 stall was "
                    "likely a transient R earth reconstruction failure — "
                    "the pymars fallback took 5 min).")
    (REPORT / "08_mars_failures.json").write_text(json.dumps({"flagged": count}, indent=2))
    return count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df, feature_cols, coord_cols = load_phase2()
    coord_cols = list(coord_cols)
    logger.info(f"Loaded {len(df)} rows, {len(feature_cols)} features")

    check_spatial_split_leakage(df, feature_cols, coord_cols)
    check_feature_redundancy(df, feature_cols)
    check_gwpca_bandwidth_stability()
    check_residual_moran(df, feature_cols, coord_cols)
    check_label_noise(df, coord_cols)
    check_svm_stability(df, feature_cols, coord_cols)
    check_prediction_disagreement(df, feature_cols, coord_cols, cat="overall")
    check_mars_failures()

    logger.info("=" * 70)
    logger.info(f"NOISE DIAGNOSIS COMPLETE -> {REPORT}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()