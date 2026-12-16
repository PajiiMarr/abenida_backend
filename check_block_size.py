# check_block_size.py  (run from backend/: python check_block_size.py)
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from app.training.run_suite import load_phase2

df, feats, cc = load_phase2()
d = df[df["event"] == "oct_2022"].dropna(subset=[*feats, *cc, "flood_label"])
d = d.sample(min(4000, len(d)), random_state=42)    # one event: no duplicate coords

xy = d[list(cc)].to_numpy(float)
y = d["flood_label"].to_numpy(int)
X = StandardScaler().fit_transform(d[feats].to_numpy(float))

# residuals of a non-spatial model = what the features leave unexplained
res = y - LogisticRegression(max_iter=1000).fit(X, y).predict_proba(X)[:, 1]

dist = pdist(xy)
gamma = 0.5 * pdist(res[:, None], "sqeuclidean")    # pairwise semivariance
edges = np.linspace(0, dist.max() / 2, 31)          # use half the max distance
idx = np.digitize(dist, edges) - 1
sv = np.array([gamma[idx == i].mean() for i in range(30) if (idx == i).any()])
lag = edges[:len(sv)] + np.diff(edges)[0] / 2

sill = sv[-5:].mean()
eff_range = lag[np.argmax(sv >= 0.95 * sill)]       # distance where it levels off

ext = xy.max(0) - xy.min(0)
block_side = ext / 12                               # SPATIAL_CV blocks_per_axis
print(f"effective range : {eff_range:.1f}")
print(f"block side (x,y): {block_side.round(1)}")