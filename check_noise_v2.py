# backend/app/training/check_noise_v2.py
"""
Patched noise diagnostics (v2.1):
  * Check 3  — auto-discovers GWPCA bandwidth attribute
  * Check 6a — LogisticRegression stability probe with REAL seed variation
  * Check 6b — CalibratedClassifierCV(SVC) stability probe with REAL seed variation
  * Check 9  — drop redundant features, re-fit m6_mgwr, compare AUC + Moran's I

Run from backend/:
    python -m app.training.check_noise_v2
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, cohen_kappa_score, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

from app.training.run_suite import (
    load_phase2, _spatial_block_split, _load_model,
    _morans_i, EVENT_KEYS, OUT_DIR, TEST_SIZE, SEED,
    MORAN_K, MORAN_PERMS, RNG_SEED,
)
from app.training.models import MODEL_CLASSES

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("check_noise_v2")

REPORT = OUT_DIR / "noise_report"
REPORT.mkdir(parents=True, exist_ok=True)

# feature pairs with |r| > 0.99 from Check 2 — keep the first, drop the second
REDUNDANT_DROP = [
    "twi_hand",            # hand ~ twi_hand (0.9904)
    "river_proximity",     # flood_concentration ~ river_proximity (0.9970)
    "flow_dist_ratio",     # flood_concentration ~ flow_dist_ratio (0.9999)
    "hand_dem_ratio",      # relative_elevation ~ hand_dem_ratio (1.0000)
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _get_model_class(key):
    """MODEL_CLASSES may be a list or dict — resolve by name either way."""
    if isinstance(MODEL_CLASSES, dict):
        if key in MODEL_CLASSES:
            return MODEL_CLASSES[key]
        for k, cls in MODEL_CLASSES.items():
            if getattr(cls, "name", cls.__name__) == key:
                return cls
    else:
        for cls in MODEL_CLASSES:
            if getattr(cls, "name", cls.__name__) == key:
                return cls
            if cls.__name__ == key:
                return cls
    raise KeyError(f"No model class named {key!r} in MODEL_CLASSES "
                   f"(type={type(MODEL_CLASSES).__name__})")


def _varying_split(coords, y, test_size, seed):
    """
    Genuinely seed-varying spatial split: derive block IDs deterministically
    from coordinates, then randomly assign whole blocks to train/test with
    the given seed. Guarantees no block straddles the split.
    """
    coords = np.asarray(coords, float)
    # ~50-cell blocks (adjust to your raster resolution)
    block_ids = (coords[:, 0] // 50).astype(np.int64) * 100_000 + \
                (coords[:, 1] // 50).astype(np.int64)
    uniq = np.unique(block_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_test_blocks = max(1, int(round(len(uniq) * test_size)))
    test_blocks = set(uniq[:n_test_blocks].tolist())
    mask_test = np.array([b in test_blocks for b in block_ids])
    ite = np.where(mask_test)[0]
    itr = np.where(~mask_test)[0]
    return itr, ite

# ---------------------------------------------------------------------------
# CHECK 3: GWPCA bandwidth stability
# ---------------------------------------------------------------------------
_GWPCA_BW_CANDIDATES = ("bandwidth", "k", "bw", "k_", "bw_", "n_neighbors",
                        "knn", "n_neighbours", "k_neighbors")


def _find_bandwidth(obj):
    for attr in _GWPCA_BW_CANDIDATES:
        if hasattr(obj, attr):
            v = getattr(obj, attr)
            if isinstance(v, (int, float, np.integer, np.floating)):
                return attr, v
    return None, None


def check_gwpca_bandwidth_stability():
    logger.info("=" * 70)
    logger.info("CHECK 3: GWPCA bandwidth stability across categories")
    logger.info("=" * 70)
    ks, attr_used = {}, None
    for cat in ["overall", *EVENT_KEYS, *[f"holdout_{k}" for k in EVENT_KEYS]]:
        model_pkl = OUT_DIR / cat / "m1_gwpca_svm.pkl"
        if not model_pkl.exists():
            continue
        try:
            m = _load_model(model_pkl)
        except Exception as e:
            logger.warning(f"  {cat}: could not load pickle ({e})")
            continue

        gwpca = None
        for attr in ("gwpca", "gwpca_model", "gwpca_", "pca", "gw_pca"):
            if hasattr(m, attr) and getattr(m, attr) is not None:
                gwpca = getattr(m, attr)
                break
        if gwpca is None:
            for _, v in vars(m).items():
                if hasattr(v, "components_") or "gwpca" in type(v).__name__.lower():
                    gwpca = v
                    break

        if gwpca is None:
            logger.warning(f"  {cat}: no GWPCA object found on {type(m).__name__}")
            ks[cat] = None
            continue

        name, val = _find_bandwidth(gwpca)
        if val is None:
            logger.warning(
                f"  {cat}: no bandwidth attr on {type(gwpca).__name__}; "
                f"available: {[a for a in dir(gwpca) if not a.startswith('__')][:20]}"
            )
            ks[cat] = None
        else:
            attr_used = name
            ks[cat] = val
            logger.info(f"  {cat}: GWPCA {name}={val}")

    vals = [v for v in ks.values() if isinstance(v, (int, float))]
    if vals:
        logger.info(f"  k range: {min(vals)} – {max(vals)} (spread {max(vals) - min(vals)})")
        if max(vals) > 3 * min(vals):
            logger.warning("  ⚠ k varies >3× across categories — GWPCA local "
                           "weights are unstable; fix k or use a fixed-distance kernel.")
    (REPORT / "03_gwpca_bandwidths_v2.json").write_text(json.dumps(
        {"attr_used": attr_used, "bandwidths": ks}, indent=2, default=str))
    return ks


# ---------------------------------------------------------------------------
# CHECK 6a: LogisticRegression stability probe (with real seed variation)
# ---------------------------------------------------------------------------
def check_svm_stability_lr(df, feature_cols, coord_cols, n_seeds=5):
    logger.info("=" * 70)
    logger.info("CHECK 6a: LogisticRegression CV-AUC stability across seeds")
    logger.info("=" * 70)
    d = df.dropna(subset=[*feature_cols, *coord_cols, "flood_label"])
    X = d[feature_cols].to_numpy(float)
    y = d["flood_label"].to_numpy(int)
    coords = d[list(coord_cols)].to_numpy(float)

    aucs = []
    for seed in range(n_seeds):
        itr, ite = _varying_split(coords, y, TEST_SIZE, seed)
        if len(np.unique(y[ite])) < 2:
            continue
        sc = StandardScaler().fit(X[itr])
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs",
                                 random_state=seed)
        clf.fit(sc.transform(X[itr]), y[itr])
        aucs.append(roc_auc_score(y[ite],
                                  clf.predict_proba(sc.transform(X[ite]))[:, 1]))
    aucs = np.array(aucs)
    if len(aucs) == 0:
        logger.warning("  no usable splits")
        return aucs
    logger.info(f"  LR AUC: mean={aucs.mean():.4f} std={aucs.std():.4f} "
                f"range=[{aucs.min():.4f}, {aucs.max():.4f}]")
    if aucs.std() > 0.05:
        logger.warning("  ⚠ LR AUC std > 0.05 — the split itself is noisy.")
    (REPORT / "06a_lr_stability.json").write_text(json.dumps({
        "aucs": aucs.tolist(), "mean": float(aucs.mean()),
        "std": float(aucs.std()),
    }, indent=2))
    return aucs


# ---------------------------------------------------------------------------
# CHECK 6b: CalibratedClassifierCV(SVC) stability probe (with real seed variation)
# ---------------------------------------------------------------------------
def check_svm_stability_calibrated(df, feature_cols, coord_cols, n_seeds=3):
    logger.info("=" * 70)
    logger.info("CHECK 6b: CalibratedClassifierCV(SVC) CV-AUC across seeds")
    logger.info("=" * 70)
    d = df.dropna(subset=[*feature_cols, *coord_cols, "flood_label"])
    X = d[feature_cols].to_numpy(float)
    y = d["flood_label"].to_numpy(int)
    coords = d[list(coord_cols)].to_numpy(float)

    aucs = []
    for seed in range(n_seeds):
        itr, ite = _varying_split(coords, y, TEST_SIZE, seed)
        if len(np.unique(y[ite])) < 2:
            continue
        sc = StandardScaler().fit(X[itr])
        base = SVC(C=1.0, gamma="scale", random_state=seed)
        clf = CalibratedClassifierCV(base, method="sigmoid",
                                     cv=3, ensemble=False)
        clf.fit(sc.transform(X[itr]), y[itr])
        aucs.append(roc_auc_score(y[ite],
                                  clf.predict_proba(sc.transform(X[ite]))[:, 1]))
    aucs = np.array(aucs)
    if len(aucs) == 0:
        logger.warning("  no usable splits")
        return aucs
    logger.info(f"  SVC(calibrated) AUC: mean={aucs.mean():.4f} "
                f"std={aucs.std():.4f} range=[{aucs.min():.4f}, {aucs.max():.4f}]")
    (REPORT / "06b_svc_calibrated_stability.json").write_text(json.dumps({
        "aucs": aucs.tolist(), "mean": float(aucs.mean()),
        "std": float(aucs.std()),
    }, indent=2))
    return aucs


# ---------------------------------------------------------------------------
# CHECK 9: drop redundant features -> re-fit m6_mgwr
# ---------------------------------------------------------------------------
def _eval_m6(df, feature_cols, coord_cols, cat):
    """Fit m6_mgwr on a category, return metrics + Moran's I."""
    d = (df if cat == "overall"
         else df[df["event"] == cat]).dropna(
             subset=[*feature_cols, *coord_cols, "flood_label"])
    if len(d) < 500:
        return None
    coords = d[list(coord_cols)].to_numpy(float)
    y = d["flood_label"].to_numpy(int)
    X = d[feature_cols].to_numpy(float)
    itr, ite = _varying_split(coords, y, TEST_SIZE, SEED)

    ModelCls = _get_model_class("m6_mgwr")
    model = ModelCls()
    # real signature: fit(self, coords, X, y)
    model.fit(coords[itr], X[itr], y[itr])

    # real signature: predict_proba(self, coords, X)
    prob = np.clip(np.asarray(
        model.predict_proba(coords[ite], X[ite]), dtype=float).ravel(), 0, 1)
    pred = (prob >= 0.5).astype(int)
    one_class = len(np.unique(y[ite])) < 2
    auc = np.nan if one_class else roc_auc_score(y[ite], prob)
    mi, mp = _morans_i(coords[ite], y[ite] - prob,
                       k=MORAN_K, perms=MORAN_PERMS, seed=RNG_SEED)
    return {
        "n": int(len(ite)),
        "auc": float(auc),
        "f1": float(f1_score(y[ite], pred, zero_division=0)),
        "kappa": float(cohen_kappa_score(y[ite], pred)),
        "accuracy": float(accuracy_score(y[ite], pred)),
        "morans_i": float(mi) if mi is not None else None,
        "morans_p": float(mp) if mp is not None else None,
    }

def check_drop_redundant_refit_m6(df, feature_cols, coord_cols):
    logger.info("=" * 70)
    logger.info("CHECK 9: drop redundant features -> re-fit m6_mgwr")
    logger.info("=" * 70)
    kept = [c for c in feature_cols if c not in REDUNDANT_DROP]
    dropped = [c for c in feature_cols if c in REDUNDANT_DROP]
    logger.info(f"  dropped ({len(dropped)}): {dropped}")
    logger.info(f"  kept    ({len(kept)}): {kept}")

    cats = ["overall", *EVENT_KEYS]
    rows = []
    for cat in cats:
        logger.info(f"  --- {cat}: baseline ---")
        base = _eval_m6(df, feature_cols, coord_cols, cat)
        logger.info(f"  --- {cat}: reduced ---")
        red = _eval_m6(df, kept, coord_cols, cat)
        if base is None or red is None:
            logger.warning(f"  {cat}: skipped (too few rows)")
            continue

        d_auc = red["auc"] - base["auc"]
        d_f1 = red["f1"] - base["f1"]
        if red["morans_i"] is not None and base["morans_i"] is not None:
            d_mi = red["morans_i"] - base["morans_i"]
            logger.info(
                f"  {cat}: AUC {base['auc']:.4f} -> {red['auc']:.4f} "
                f"(Δ{d_auc:+.4f})  F1 {base['f1']:.4f} -> {red['f1']:.4f} "
                f"(Δ{d_f1:+.4f})  Moran's I "
                f"{base['morans_i']:.4f} -> {red['morans_i']:.4f} (Δ{d_mi:+.4f})"
            )
        else:
            d_mi = None
            logger.info(
                f"  {cat}: AUC {base['auc']:.4f} -> {red['auc']:.4f} "
                f"(Δ{d_auc:+.4f})  F1 {base['f1']:.4f} -> {red['f1']:.4f} "
                f"(Δ{d_f1:+.4f})"
            )
        rows.append({
            "category": cat, "baseline": base, "reduced": red,
            "delta_auc": d_auc, "delta_f1": d_f1, "delta_morans_i": d_mi,
        })

    if rows:
        mean_d_auc = float(np.mean([r["delta_auc"] for r in rows]))
        mi_vals = [r["delta_morans_i"] for r in rows
                   if r["delta_morans_i"] is not None]
        mean_d_mi = float(np.mean(mi_vals)) if mi_vals else float("nan")
        logger.info(f"  MEAN ΔAUC = {mean_d_auc:+.4f}, "
                    f"MEAN ΔMoran's I = {mean_d_mi:+.4f}")
        if mean_d_auc > 0.01:
            logger.info("  ✅ reducing features improved AUC — adopt it.")
        elif mean_d_auc > -0.01:
            logger.info("  ≈ neutral AUC — reduce for parsimony/stability.")
        else:
            logger.warning("  ⚠ reduction hurt AUC — collinearity is acting as "
                           "implicit regularisation; keep the features or add L2.")

    (REPORT / "09_drop_redundant_refit_m6.json").write_text(
        json.dumps({"dropped": dropped, "kept": kept, "results": rows},
                   indent=2, default=str))
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df, feature_cols, coord_cols = load_phase2()
    coord_cols = list(coord_cols)
    logger.info(f"Loaded {len(df)} rows, {len(feature_cols)} features")

    check_gwpca_bandwidth_stability()
    check_svm_stability_lr(df, feature_cols, coord_cols, n_seeds=5)
    check_svm_stability_calibrated(df, feature_cols, coord_cols, n_seeds=3)
    check_drop_redundant_refit_m6(df, feature_cols, coord_cols)

    logger.info("=" * 70)
    logger.info(f"PATCHED NOISE DIAGNOSIS COMPLETE -> {REPORT}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()