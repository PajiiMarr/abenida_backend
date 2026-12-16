# Save as backend/compute_breaks_all.py and run from backend/:
#   python compute_breaks_all.py
#
# For every model pickle found, writes
#   outputs/phase3/<category>/risk_breaks_<model>.json
# (the files main.py reads). Old files are backed up as *.json.bak.

import json
import shutil
import numpy as np
from pathlib import Path

from app.training.run_suite import load_phase2, _load_model
from app.training.models import EVENT_KEYS

MODELS = [
    "m1_gwpca_svm",
    "m2_gwr_mgwr",
    "m3_gwpca_mars",
    "m4_stacking_all",
    "m5_gwr_mars_svm_pipeline",
    "m6_mgwr",
]
PHASE3 = Path("outputs/phase3")

# Share of flood-able pixels in each class: Low | Medium | High | Very High.
# [0.25, 0.50, 0.75] -> 25% of pixels per class. Edit to taste, e.g.
# [0.50, 0.75, 0.90] makes High / Very High rarer.
QUANTILES = [0.25, 0.50, 0.75]

N_MAX = 15000          # pixels scored per category (GWPCA scoring is per-point)
HAND_MIN, HAND_MAX, SLOPE_MAX = 0.0, 15.0, 5.0   # same gate main.py applies

df, feats, coords = load_phase2()
df = df.dropna(subset=[*feats, *coords])

# Only flood-able terrain is classified by the breaks (everything else is
# returned as Low/0.0 by the API), so compute breaks on those pixels only.
# NOTE: assumes 'hand' and 'slope' are in raw units in this CSV.
if {"hand", "slope"}.issubset(df.columns):
    gate = df["hand"].between(HAND_MIN, HAND_MAX) & (df["slope"] <= SLOPE_MAX)
    if gate.sum() >= 500:
        df = df[gate]
    else:
        print(f"WARNING: only {int(gate.sum())} rows pass the HAND/slope gate; "
              "using all rows. Check that hand/slope are not standardized.")

categories = [*EVENT_KEYS, "overall", *[f"holdout_{k}" for k in EVENT_KEYS]]

# one fixed pixel sample per category, shared by every model (fair comparison)
samples = {}
for cat in categories:
    part = df[df["event"] == cat] if cat in EVENT_KEYS else df
    if len(part) > N_MAX:
        part = part.sample(N_MAX, random_state=42)
    samples[cat] = (part[list(coords)].to_numpy(float), part[feats].to_numpy(float))

print(f"{'category':18s} {'model':26s} {'n':>6s}  {'p range':>13s}  breaks")
for model_name in MODELS:
    for cat in categories:
        pkl = PHASE3 / cat / f"{model_name}.pkl"
        if not pkl.exists():
            continue
        try:
            xy, X = samples[cat]
            p = np.clip(_load_model(pkl).predict_proba(xy, X), 0, 1)
            b = [float(x) for x in np.quantile(p, QUANTILES)]
            if not (b[0] < b[1] < b[2]):
                print(f"{cat:18s} {model_name:26s} SKIPPED: breaks not strictly "
                      f"increasing {b}")
                continue
            out = PHASE3 / cat / f"risk_breaks_{model_name}.json"
            if out.exists():
                shutil.copy(out, out.with_suffix(".json.bak"))
            out.write_text(json.dumps(
                {"model": model_name, "event": cat, "breaks": b}, indent=2))
            print(f"{cat:18s} {model_name:26s} {len(p):6d}  "
                  f"{p.min():.3f}-{p.max():.3f}  {[round(x, 4) for x in b]}")
        except Exception as e:
            print(f"{cat:18s} {model_name:26s} FAILED: {type(e).__name__}: {e}")