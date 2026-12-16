import numpy as np
from app.training.run_suite import load_phase2, _test_set, _load_model

df, feats, coords = load_phase2()
X, xy, y, _ = _test_set(df, "overall", feats, coords)   # held-out only
m = _load_model("outputs/phase3/overall/m5_gwr_mars_svm_pipeline.pkl")
p = m.predict_proba(xy, X)

# natural Low/Medium boundary: the model's own flood decision rule
b1 = np.quantile(p, 1 - m.flood_rate_)
# or match the old model's class shares, e.g. Low 39% / Med 15% / High 22% / VH 24%
# (those shares are from my 41-point sample; use your old model's real raster shares)
b1, b2, b3 = np.quantile(p, np.cumsum([0.39, 0.15, 0.22]))
print(b1, b2, b3)