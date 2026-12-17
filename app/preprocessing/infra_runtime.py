"""
Runtime lookup of infra features for a single (x, y) UTM point + event.
Mirrors `infra_features.add_infra_features` for one point.
"""

import logging
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import FLOOD_EVENTS, INFRA_LAYERS
from .infra_features import _load, RADIUS_M

logger = logging.getLogger(__name__)

# Cache: (layer_name, event_base) -> cKDTree
_TREES: dict = {}


def _event_base(event: str) -> str:
    """Strip the 'holdout_' prefix so holdout_* maps to its source event."""
    return event[len("holdout_"):] if event.startswith("holdout_") else event


def _get_tree(name: str, spec: dict, event: str):
    base = _event_base(event)
    key = (name, base)
    if key in _TREES:
        return _TREES[key]

    projects = _load(**spec)
    if base in FLOOD_EVENTS:
        cutoff = pd.Timestamp(FLOOD_EVENTS[base]["date"])
        built = projects[projects.done < cutoff]
    elif base == "overall":
        # 'overall' aggregates all events -> include every finished project
        built = projects
    else:
        raise ValueError(f"Unknown event '{event}' — not in FLOOD_EVENTS")

    if built.empty:
        raise ValueError(f"No '{name}' projects completed before {event}")

    tree = cKDTree(built[["x", "y"]].values)
    _TREES[key] = tree
    return tree


def infra_at_utm(x: float, y: float, event: str) -> dict:
    """
    Return {dist_to_<name>_m, <name>_count_1km} for a single point.
    If a layer cannot be loaded, both values are NaN so downstream
    feature builders can still run (they treat NaN as 'missing').
    """
    pt = np.array([[x, y]])
    out = {}
    for name, spec in INFRA_LAYERS.items():
        try:
            tree = _get_tree(name, spec, event)
            dist, _ = tree.query(pt)
            count = tree.query_ball_point(pt, RADIUS_M, return_length=True)
            out[f"dist_to_{name}_m"] = float(dist[0])
            out[f"{name}_count_1km"] = float(count[0])
        except Exception as e:
            logger.warning(f"infra '{name}' unavailable for event '{event}': {e}")
            out[f"dist_to_{name}_m"] = float("nan")
            out[f"{name}_count_1km"] = float("nan")
    return out