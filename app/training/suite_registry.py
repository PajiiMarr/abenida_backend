# backend/app/training/suite_registry.py
"""
Suite registry: model metadata and tuning defaults (single source of truth).

Tuning only changes hyper-parameter search effort/ranges. The methodology
(GWPCA -> GWR/MGWR/MARS/SVM, spatial-block validation, m5 pipeline) is fixed.
Any key also defined in config.py (SVM_TUNING, MARS_TUNING, GWPCA_TUNING,
MGWR_TUNING, SPATIAL_CV) overrides the defaults below.
"""

# ---- model metadata -------------------------------------------------------
MODEL_REGISTRY = {
    "m1_gwpca_svm":             {"label": "m1 GWPCA-SVM",        "color": "#8c8c8c"},
    "m2_gwr_mgwr":              {"label": "m2 GWR/MGWR",         "color": "#2a9d8f"},
    "m3_gwpca_mars":            {"label": "m3 GWPCA-MARS",       "color": "#e9c46a"},
    "m4_stacking_all":          {"label": "m4 Stacking",         "color": "#264653"},
    "m5_gwr_mars_svm_pipeline": {"label": "m5 GWR-MARS-SVM",     "color": "#e76f51"},
    "m6_mgwr":                  {"label": "m6 MGWR (benchmark)", "color": "#7b5ea7"},
}

MODEL_LABELS = {k: v["label"] for k, v in MODEL_REGISTRY.items()}
MODEL_COLORS = [v["color"] for v in MODEL_REGISTRY.values()]

PROPOSED_MODEL = "m5_gwr_mars_svm_pipeline"
BENCHMARK_MODEL = "m6_mgwr"

# ---- tuning defaults ------------------------------------------------------
SVM_TUNING = {
    "n_trials": 50,
    "cv_folds": 5,
    "max_tune_samples": 8000,
    "C_range": (1e-2, 1e2),
    "gamma_range": (1e-5, 1e1),
    "stack_trials": 30,
}

MARS_TUNING = {
    "enabled": True,
    "max_tune_samples": 8000,
    "cv_folds": 5,
    "penalties": [2.0, 3.0, 5.0, 7.0, 10.0],
    "max_terms": [11, 21, 31, 41, 51, 61],
}

GWPCA_TUNING = {
    "n_cv": 600,                  # leave-one-out CV points for bandwidth search
    "k_tol": 3,                   # golden-section stopping tolerance (neighbours)
    "max_k": 3000,
}

MGWR_TUNING = {
    "fracs": [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.28, 0.45, 0.7, 0.99],
    "ridge": 1e-2,
    "max_iter": 60,
    "tol": 1e-4,
}

SPATIAL_CV = {
    "blocks_per_axis": 12,
}