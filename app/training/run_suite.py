# backend/app/training/run_suite.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import functools
import json
import logging
import os
import pickle
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split

# ---- readable fonts for every chart ---------------------------------------
plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 19,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.titlesize": 20,
    "axes.titleweight": "bold",
})
BAR_LABEL_FS = 11             # numbers printed on the bars

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

from app.training.models import (
    train_model_suite, MODEL_CLASSES, EVENT_KEYS, _spatial_block_split,
)
from app.training.suite_registry import (
    MODEL_LABELS, MODEL_COLORS, PROPOSED_MODEL, BENCHMARK_MODEL,
)

logger = logging.getLogger(__name__)


def _model_id(cls):
    """Resolve a stable model id from any of the attributes models.py might set."""
    return (
        getattr(cls, "MODEL_ID", None)
        or getattr(cls, "model_id", None)
        or getattr(cls, "name", None)
        or getattr(cls, "MODEL_NAME", None)
        or cls.__name__
    )


# TEMP: only train the proposed model (m5)
MODEL_CLASSES = [c for c in MODEL_CLASSES if "m5" in str(_model_id(c)).lower()]
logger.info(f"Filtered MODEL_CLASSES -> {[_model_id(c) for c in MODEL_CLASSES]}")

SPLIT = "spatial"             # "spatial" (block hold-out) or "random"
TEMPORAL_HOLDOUT = False       # add leave-one-event-out categories (holdout_<event>)

RUN_CATEGORIES = None
EXCLUDE_FEATURES = {"rainfall_mm"}

OUT_DIR = Path("outputs/phase3")
EVAL_DIR = OUT_DIR / "evaluation"
COMPARISON_CSV = OUT_DIR / "suite_model_comparison.csv"

PLOT_METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-Score", "roc_auc": "AUC", "kappa": "Kappa",
    "mae": "MAE", "mse": "MSE", "rmse": "RMSE", "r2": "R²",
    "morans_i": "Residual Moran's I",
}

EVAL_METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-Score", "roc_auc": "AUC", "kappa": "Kappa",
    "mae": "MAE", "mse": "MSE", "rmse": "RMSE", "r2": "R²",
    "morans_i": "Residual Moran's I",
}

EVAL_THRESHOLD = 0.5
MORAN_K = 8
MORAN_PERMS = 999
BOOTSTRAP_N = 2000
MAX_EVAL_ROWS = 3000
TEST_SIZE = 0.2
SEED = 42
RNG_SEED = 42


def _env_categories():
    new_event = os.environ.get("SUITE_NEW_EVENT")
    if new_event:
        cats = [new_event, "overall"]
        if TEMPORAL_HOLDOUT:
            cats += [f"holdout_{k}" for k in EVENT_KEYS]
        return list(dict.fromkeys(cats))
    raw = os.environ.get("SUITE_CATEGORIES")
    if raw:
        return [c.strip() for c in raw.split(",") if c.strip()]
    return None


def _fmt(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def _instrument_models(total_fits: int):
    state = {"done": 0, "t_start": time.perf_counter()}

    for cls in MODEL_CLASSES:
        if getattr(cls.fit, "_timed", False):
            continue
        orig = cls.fit

        @functools.wraps(orig)
        def timed_fit(self, *args, _orig=orig, **kwargs):
            name = _model_id(self.__class__)
            n = state["done"] + 1
            logger.info(f">>> [{n}/{total_fits}] {name}: fit started")
            t0 = time.perf_counter()
            try:
                return _orig(self, *args, **kwargs)
            finally:
                state["done"] += 1
                dt = time.perf_counter() - t0
                elapsed = time.perf_counter() - state["t_start"]
                avg = elapsed / state["done"]
                eta = avg * (total_fits - state["done"])
                logger.info(
                    f"<<< [{state['done']}/{total_fits}] {name}: fit finished in {_fmt(dt)} "
                    f"| elapsed {_fmt(elapsed)} | rough ETA {_fmt(eta)}"
                )

        timed_fit._timed = True
        cls.fit = timed_fit


def load_phase2(phase2_dir: Path = Path("outputs/phase2")):
    csv_candidates = [
        phase2_dir / "full_dataset_engineered.csv",
        phase2_dir / "full_dataset_engineered_standardized.csv",
    ]
    dataset_path = next((p for p in csv_candidates if p.exists()), None)
    if dataset_path is None:
        raise FileNotFoundError(f"No engineered dataset under {phase2_dir}")
    df = pd.read_csv(dataset_path)
    logger.info(f"Loaded {len(df)} rows from {dataset_path.name}")

    if "event" not in df.columns:
        shp = phase2_dir / "sample_points" / "sample_points.shp"
        if not shp.exists():
            raise FileNotFoundError(f"Missing {shp}")
        samples_df = pd.DataFrame(gpd.read_file(shp).drop(columns="geometry"))

        if len(df) == len(samples_df):
            df["event"] = samples_df["event"].values
            logger.info(f"Attached 'event' by row-index alignment "
                        f"({df['event'].notna().sum()}/{len(df)} matched)")
        elif "sample_id" in df.columns and "sample_id" in samples_df.columns:
            df = df.merge(samples_df[["sample_id", "event"]],
                          on="sample_id", how="left")
            logger.info("Attached 'event' by sample_id")
        else:
            dedup = samples_df.drop_duplicates(subset=["row", "col"], keep="first")
            df = df.merge(dedup[["row", "col", "event"]],
                          on=["row", "col"], how="left")
            logger.warning(
                f"Lossy (row,col) merge: {df['event'].notna().sum()}/{len(df)} matched. "
                f"Pixels spanning multiple events keep only the first."
            )
        if df["event"].notna().sum() == 0:
            raise ValueError("Zero rows matched to an event — check alignment/merge key.")

    if {"x", "y"}.issubset(df.columns):
        coord_cols = ("x", "y")
    elif {"row", "col"}.issubset(df.columns):
        df = df.rename(columns={"row": "x", "col": "y"})
        coord_cols = ("x", "y")
        logger.info("Renamed (row, col) -> (x, y)")
    else:
        raise ValueError(f"No coordinate columns in CSV: {df.columns.tolist()[:10]}")

    meta = {"flood_label", "event", "sample_id", "row", "col", "x", "y"}
    feature_cols = [c for c in df.columns
                    if c not in meta and c not in EXCLUDE_FEATURES]
    dropped = sorted(EXCLUDE_FEATURES & set(df.columns))
    if dropped:
        logger.info(f"Excluded from features: {dropped}")
    logger.info(f"Using {len(feature_cols)} feature columns: {feature_cols}")

    try:
        from app.preprocessing.config import ALL_FEATURES
        cfg_missing = set(ALL_FEATURES) - set(feature_cols)
        if cfg_missing:
            logger.warning(
                f"{len(cfg_missing)} config features absent from CSV "
                f"(older config, or dropped in preprocessing): {sorted(cfg_missing)}"
            )
    except Exception:
        pass

    return df, feature_cols, coord_cols


_SUMMARY_COLUMNS = [
    ("category", "Event",    False),
    ("model",    "Model",    False),
    *[(k, v, True) for k, v in EVAL_METRICS.items()],
]


def _build_performance_summary(results: pd.DataFrame) -> str:
    banner = "=" * 70
    title = f"{banner}\nMODEL PERFORMANCE SUMMARY\n{banner}"

    if results is None or results.empty:
        return f"{title}\n(no results)\n"

    df = results.copy()

    failed = pd.DataFrame()
    if "error" in df.columns:
        failed = df[df["error"].notna()]
        df = df[df["error"].isna()]

    cols = [c for c in _SUMMARY_COLUMNS if c[0] in df.columns]

    if df.empty or not {"category", "model"}.issubset(df.columns):
        body = "(no successful model fits to summarise)"
    else:
        sort_cols = ["category"] + (["roc_auc"] if "roc_auc" in df.columns else [])
        df = df.sort_values(sort_cols, ascending=[True, False][:len(sort_cols)])

        headers = [h for _, h, _ in cols]
        rows = [[f"{r[c]:.4f}" if numeric else str(r[c]) for c, _, numeric in cols]
                for _, r in df.iterrows()]

        widths = [max(len(h), *(len(row[i]) for row in rows)) + 2
                  for i, h in enumerate(headers)]
        sep = "+" + "+".join("-" * w for w in widths) + "+"

        def line(cells):
            return "|" + "|".join(c.center(w) for c, w in zip(cells, widths)) + "|"

        body = "\n".join([sep, line(headers), sep, *(line(r) for r in rows), sep])

    out = f"{title}\n{body}\n"

    if not failed.empty:
        out += "\nFAILED FITS:\n"
        for _, r in failed.iterrows():
            err = str(r["error"]).replace("\n", " ")
            out += f"  - {r.get('category', '?')} / {r.get('model', '?')}: {err[:120]}\n"

    return out


def _print_performance_summary(results: pd.DataFrame,
                               out_path: Path = OUT_DIR / "model_performance_summary.txt"):
    text = _build_performance_summary(results)
    print("\n" + text)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    except Exception as e:
        logger.warning(f"Could not save performance summary: {e}")


def _plot_metric(results: pd.DataFrame, metric: str, out_path: Path,
                 labels: dict = None):
    labels = labels or PLOT_METRICS
    df = results.copy()
    if "error" in df.columns:
        df = df[df["error"].isna()]
    if df.empty or metric not in df.columns or df[metric].notna().sum() == 0:
        logger.warning(f"No data for metric '{metric}'; plot skipped")
        return None

    pivot = df.pivot_table(index="category", columns="model", values=metric)
    models = [m for m in MODEL_LABELS if m in pivot.columns]
    order = [*EVENT_KEYS, "overall"]
    cats = [c for c in order if c in pivot.index]
    cats += sorted(c for c in pivot.index
                   if c not in order and not c.startswith("holdout"))
    cats += sorted(c for c in pivot.index if c.startswith("holdout"))
    pivot = pivot.loc[cats, models]

    fig, ax = plt.subplots(figsize=(15, 2.2 * len(cats) + 3.5))
    h = 0.8 / len(models)
    for i, m in enumerate(models):
        ys = [k + (i - (len(models) - 1) / 2) * h for k in range(len(cats))]
        vals = pivot[m].fillna(0)
        bars = ax.barh(ys, vals, height=h * 0.92,
                       color=MODEL_COLORS[i % len(MODEL_COLORS)],
                       label=MODEL_LABELS[m])
        for b, v in zip(bars, vals):
            ax.text(v + (0.006 if v >= 0 else -0.006),
                    b.get_y() + b.get_height() / 2, f"{v:.3f}",
                    va="center", ha="left" if v >= 0 else "right",
                    fontsize=BAR_LABEL_FS)

    ax.invert_yaxis()
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats)
    ax.set_xlabel(labels[metric])
    ax.set_title(f"Model performance by category ({labels[metric]})", loc="left")
    if metric == "roc_auc":
        ax.axvline(0.5, color="#999", lw=1.0, ls="--")
    if metric in ("r2", "morans_i"):
        ax.axvline(0.0, color="#999", lw=1.0, ls="--")
    ax.margins(x=0.12)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=min(len(models), 3), frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_plots(results: pd.DataFrame, out_dir: Path = OUT_DIR):
    for metric in PLOT_METRICS:
        try:
            _plot_metric(results, metric,
                         out_dir / f"model_comparison_{metric}.png")
        except Exception as e:
            logger.warning(f"Plot for '{metric}' failed: {e}")


def _load_model(path: Path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


def _test_set(df, category, feature_cols, coord_cols):
    need = [*feature_cols, *coord_cols, "flood_label"]
    if category.startswith("holdout_"):
        known = df[df["event"].isin(EVENT_KEYS)]
        part = known[known["event"] == category[len("holdout_"):]].dropna(subset=need)
        basis = "leave-one-event-out test set"
    else:
        d = (df if category == "overall"
             else df[df["event"] == category]).dropna(subset=need)
        coords = d[list(coord_cols)].to_numpy(float)
        y = d["flood_label"].to_numpy(int)
        if SPLIT == "spatial":
            _, ite = _spatial_block_split(coords, y, TEST_SIZE, SEED)
        else:
            _, ite = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      stratify=y, random_state=SEED)
        part = d.iloc[ite]
        basis = f"{SPLIT} hold-out test set (reproduced)"
    if len(part) > MAX_EVAL_ROWS:
        part = part.sample(MAX_EVAL_ROWS, random_state=SEED)
    return (part[feature_cols].to_numpy(float),
            part[list(coord_cols)].to_numpy(float),
            part["flood_label"].to_numpy(int), basis)


def _predict_prob(model, X, coords):
    return np.clip(np.asarray(model.predict_proba(coords, X), dtype=float).ravel(),
                   0.0, 1.0)


def _morans_i(xy: np.ndarray, resid: np.ndarray, k=MORAN_K, perms=MORAN_PERMS,
              seed=RNG_SEED):
    n = len(resid)
    if n <= k + 1 or np.allclose(resid, resid[0]):
        return np.nan, np.nan
    _, nbr = cKDTree(xy).query(xy, k=k + 1)
    nbr = nbr[:, 1:]
    z = resid - resid.mean()
    denom = float((z ** 2).sum())

    def stat(zv):
        return float((zv * zv[nbr].mean(axis=1)).sum() / denom)

    obs = stat(z)
    rng = np.random.default_rng(seed)
    sims = np.array([stat(rng.permutation(z)) for _ in range(perms)])
    p = (1 + (np.abs(sims) >= abs(obs)).sum()) / (perms + 1)
    return obs, float(p)


_TEST_CACHE = {}
_THR = {}


def _get_predictions(category, model_key, df, feature_cols, coord_cols):
    if category not in _TEST_CACHE:
        _TEST_CACHE[category] = _test_set(df, category, feature_cols, coord_cols)
    X, xy, y, basis = _TEST_CACHE[category]
    pkl = OUT_DIR / category / f"{model_key}.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"no pickle at {pkl}")
    model = _load_model(pkl)
    prob = _predict_prob(model, X, xy)
    if hasattr(model, "flood_rate_"):
        _THR[(category, model_key)] = float(np.quantile(prob, 1 - model.flood_rate_))
    else:
        _THR[(category, model_key)] = getattr(model, "threshold_", EVAL_THRESHOLD)
    return y, prob, xy, basis


def _compute_metrics(y, prob, xy, thr=EVAL_THRESHOLD):
    pred = (prob >= thr).astype(int)
    one_class = len(np.unique(y)) < 2
    mse = mean_squared_error(y, prob)
    mi, mp = _morans_i(xy, y - prob)
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": np.nan if one_class else roc_auc_score(y, prob),
        "kappa": cohen_kappa_score(y, pred),
        "mae": mean_absolute_error(y, prob),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": np.nan if one_class else r2_score(y, prob),
        "morans_i": mi,
        "morans_p": mp,
    }


def _benchmark_significance(y, p_new, p_ref, rng):
    n = len(y)
    pred_new = p_new >= EVAL_THRESHOLD
    pred_ref = p_ref >= EVAL_THRESHOLD
    ok_new, ok_ref = pred_new == y, pred_ref == y
    b, c = int((ok_new & ~ok_ref).sum()), int((~ok_new & ok_ref).sum())
    mcnemar_p = binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else np.nan

    diffs = []
    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_new[idx]) -
                     roc_auc_score(y[idx], p_ref[idx]))
    diffs = np.array(diffs)
    d_obs = roc_auc_score(y, p_new) - roc_auc_score(y, p_ref)
    if len(diffs):
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_boot = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    else:
        lo = hi = p_boot = np.nan
    return {
        "auc_proposed": roc_auc_score(y, p_new),
        "auc_benchmark": roc_auc_score(y, p_ref),
        "auc_diff": d_obs, "auc_diff_ci_low": lo, "auc_diff_ci_high": hi,
        "bootstrap_p": p_boot,
        "mcnemar_b_proposed_only_correct": b,
        "mcnemar_c_benchmark_only_correct": c,
        "mcnemar_p": mcnemar_p,
        "significant_at_0.05": bool((p_boot < 0.05) or (mcnemar_p < 0.05)),
    }


def _plot_roc(cat, preds, out_path):
    fig, ax = plt.subplots(figsize=(9, 9))
    drawn = False
    for i, m in enumerate(MODEL_LABELS):
        if (cat, m) not in preds:
            continue
        y, p, _, _ = preds[(cat, m)]
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=MODEL_COLORS[i], lw=2.6,
                label=f"{MODEL_LABELS[m]} (AUC {roc_auc_score(y, p):.3f})")
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1.2)
    ax.set_xlabel("False Positive Rate (1 − specificity)")
    ax.set_ylabel("True Positive Rate (sensitivity)")
    ax.set_title(f"ROC curves — {cat}", loc="left")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion(cat, preds, out_path):
    models = [m for m in MODEL_LABELS if (cat, m) in preds]
    if not models:
        return None
    ncol = min(3, len(models))
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 5.2 * nrow),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, m in zip(axes.ravel(), models):
        y, p, _, _ = preds[(cat, m)]
        cm = confusion_matrix(y, (p >= EVAL_THRESHOLD).astype(int), labels=[0, 1])
        ax.axis("on")
        ax.imshow(cm, cmap="Blues")
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, str(v), ha="center", va="center", fontsize=22,
                    fontweight="bold",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-flood", "Flood"])
        ax.set_yticklabels(["Non-flood", "Flood"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(MODEL_LABELS[m], fontsize=16)
    fig.suptitle(f"Confusion matrices — {cat}", x=0.02, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_significance(sig: pd.DataFrame, out_path):
    if sig.empty:
        return None
    fig, ax = plt.subplots(figsize=(12, 0.9 * len(sig) + 3.5))
    ys = np.arange(len(sig))
    d = sig["auc_diff"].to_numpy()
    err = np.vstack([d - sig["auc_diff_ci_low"].to_numpy(),
                     sig["auc_diff_ci_high"].to_numpy() - d])
    colors = ["#2a9d8f" if s else "#8c8c8c" for s in sig["significant_at_0.05"]]
    ax.barh(ys, d, xerr=err, color=colors, capsize=5,
            error_kw={"lw": 1.8})
    ax.axvline(0, color="#444", lw=1.0)
    ax.set_yticks(ys)
    ax.set_yticklabels(sig["category"])
    ax.invert_yaxis()
    ax.set_xlabel(f"AUC difference\n({MODEL_LABELS[PROPOSED_MODEL]} − "
                  f"{MODEL_LABELS[BENCHMARK_MODEL]}), 95% bootstrap CI")
    ax.set_title("Benchmark significance (green = significant at 0.05)",
                 loc="left")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _run_evaluation(results: pd.DataFrame, df: pd.DataFrame,
                    feature_cols, coord_cols):
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    ok = results.copy()
    if "error" in ok.columns:
        ok = ok[ok["error"].isna()]
    pairs = ok[["category", "model"]].drop_duplicates().itertuples(index=False)

    preds, rows = {}, []
    for cat, model in pairs:
        if model not in MODEL_LABELS:
            continue
        try:
            y, p, xy, basis = _get_predictions(cat, model, df, feature_cols, coord_cols)
            preds[(cat, model)] = (y, p, xy, basis)
            rows.append({"category": cat, "model": model, "eval_basis": basis,
                **_compute_metrics(y, p, xy, _THR[(cat, model)])})
        except Exception as e:
            logger.warning(f"Evaluation failed for {cat}/{model}: {e}")
            rows.append({"category": cat, "model": model, "error": str(e)[:200]})

    metrics = pd.DataFrame(rows)
    metrics.to_csv(EVAL_DIR / "evaluation_metrics.csv", index=False)

    good = metrics[metrics["error"].isna()] if "error" in metrics.columns else metrics
    if not good.empty:
        cols = ["category", "model", "eval_basis", "n", *[k for k in EVAL_METRICS],
                "morans_p"]
        txt = good[[c for c in cols if c in good.columns]] \
            .sort_values(["category", "roc_auc"], ascending=[True, False]) \
            .to_string(index=False, float_format=lambda v: f"{v:.4f}")
        (EVAL_DIR / "evaluation_summary.txt").write_text(txt, encoding="utf-8")

    for metric in EVAL_METRICS:
        try:
            _plot_metric(metrics, metric,
                         EVAL_DIR / f"evaluation_{metric}.png", labels=EVAL_METRICS)
        except Exception as e:
            logger.warning(f"Evaluation plot '{metric}' failed: {e}")

    for cat in sorted({c for c, _ in preds}):
        for fn, name in ((_plot_roc, "roc_curves"), (_plot_confusion, "confusion_matrices")):
            try:
                fn(cat, preds, EVAL_DIR / f"{name}_{cat}.png")
            except Exception as e:
                logger.warning(f"{name} plot failed for {cat}: {e}")

    if "morans_i" in good.columns:
        good[["category", "model", "morans_i", "morans_p"]].to_csv(
            EVAL_DIR / "residual_spatial_autocorrelation.csv", index=False)

    sig_rows = []
    for cat in sorted({c for c, _ in preds}):
        a, b = preds.get((cat, PROPOSED_MODEL)), preds.get((cat, BENCHMARK_MODEL))
        if a is None or b is None or len(a[0]) != len(b[0]) \
                or not np.array_equal(a[0], b[0]) or len(np.unique(a[0])) < 2:
            continue
        try:
            sig_rows.append({"category": cat,
                             **_benchmark_significance(a[0], a[1], b[1], rng)})
        except Exception as e:
            logger.warning(f"Significance test failed for {cat}: {e}")
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(EVAL_DIR / "benchmark_significance.csv", index=False)
    try:
        _plot_significance(sig, EVAL_DIR / "benchmark_significance.png")
    except Exception as e:
        logger.warning(f"Significance plot failed: {e}")

    logger.info(f"Extended evaluation complete -> {EVAL_DIR}")
    return metrics, sig


def main():
    t_total = time.perf_counter()
    logger.info("STARTING PHASE 3: MODEL SUITE TRAINING")

    df, feature_cols, coord_cols = load_phase2()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "suite_features.json").write_text(
        json.dumps({"features": feature_cols, "coords": list(coord_cols)}, indent=2)
    )

    if os.environ.get("SUITE_EVAL_ONLY") == "1":
        if not COMPARISON_CSV.exists():
            raise FileNotFoundError(f"{COMPARISON_CSV} not found; run training first.")
        results = pd.read_csv(COMPARISON_CSV)
        _save_plots(results)
        _run_evaluation(results, df, feature_cols, coord_cols)
        logger.info(f"EVAL-ONLY run finished in {_fmt(time.perf_counter() - t_total)}")
        return

    run_categories = list(RUN_CATEGORIES) if RUN_CATEGORIES else _env_categories()
    if run_categories:
        categories = run_categories
    else:
        categories = list(EVENT_KEYS) + ["overall"]
        if TEMPORAL_HOLDOUT:
            categories += [f"holdout_{k}" for k in EVENT_KEYS]

    total_fits = len(categories) * len(MODEL_CLASSES)
    logger.info(f"Categories ({len(categories)}): {categories}")
    logger.info(f"Active model classes: {[_model_id(c) for c in MODEL_CLASSES]}")
    logger.info(f"Total fits: {total_fits}")

    _instrument_models(total_fits)

    previous = pd.read_csv(COMPARISON_CSV) if COMPARISON_CSV.exists() else None

    # --- Pass the filtered model classes into train_model_suite if it accepts it,
    #     otherwise rely on patching models.MODEL_CLASSES below.
    train_kwargs = dict(
        df=df,
        feature_cols=feature_cols,
        coord_cols=coord_cols,
        label_col="flood_label",
        event_col="event",
        out_dir=str(OUT_DIR),
        max_spatial_samples=2000,
        split=SPLIT,
        temporal_holdout=TEMPORAL_HOLDOUT,
        run_categories=run_categories,
    )
    try:
        import inspect
        sig = inspect.signature(train_model_suite)
        if "model_classes" in sig.parameters:
            train_kwargs["model_classes"] = MODEL_CLASSES
        elif "models" in sig.parameters:
            train_kwargs["models"] = MODEL_CLASSES
    except Exception:
        pass

    results = train_model_suite(**train_kwargs)

    # Defensive post-filter: keep only rows whose model id resolves to an m5 class
    if "model" in results.columns:
        m5_ids = {_model_id(c) for c in MODEL_CLASSES}
        # also accept the canonical m5 id from suite_registry if present
        m5_ids.update({PROPOSED_MODEL, "m5_gwr_mars_svm_pipeline"})
        before = len(results)
        results = results[results["model"].isin(m5_ids)].copy()
        if len(results) != before:
            logger.info(f"Filtered results to m5 only: {before} -> {len(results)} rows")

    if run_categories and previous is not None and not results.empty:
        kept = previous[~previous["category"].isin(results["category"].unique())]
        results = pd.concat([kept, results], ignore_index=True)
        results.to_csv(COMPARISON_CSV, index=False)

    _print_performance_summary(results)
    _save_plots(results)

    try:
        _run_evaluation(results, df, feature_cols, coord_cols)
    except Exception as e:
        logger.warning(f"Extended evaluation failed (training results are intact): {e}")

    print(f"\n{len(results)} model/category rows -> {COMPARISON_CSV}")

    n_failed = int(results["error"].notna().sum()) if "error" in results.columns else 0
    logger.info(f"PHASE 3 COMPLETED in {_fmt(time.perf_counter() - t_total)} "
                f"({len(results) - n_failed} ok, {n_failed} failed)")


if __name__ == "__main__":
    main()