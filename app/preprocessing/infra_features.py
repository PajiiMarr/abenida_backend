"""
Infrastructure features at sample points, using only projects finished before each event.
"""

import logging

import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio.transform import xy
from scipy.spatial import cKDTree

from .config import BASE_DIR, TARGET_CRS, FLOOD_EVENTS, INFRA_LAYERS

logger = logging.getLogger(__name__)
INFRA_DIR = BASE_DIR / "INFRA_DATA"
RADIUS_M = 1000


def _event_base(event: str) -> str:
    return event[len("holdout_"):] if event.startswith("holdout_") else event


def _load(filename, coord_col, date_col, name_col, exclude):
    df = pd.read_csv(INFRA_DIR / filename)
    df.columns = df.columns.str.strip()

    if exclude:
        df = df[~df[name_col].str.contains(exclude, case=False)]

    ll = df[coord_col].str.extract(
        r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)"
    ).astype(float)
    df = df.assign(
        lat=ll[0],
        lon=ll[1],
        done=pd.to_datetime(df[date_col], format="mixed", errors="coerce"),
    )

    # Drop missing coordinates/dates and projects outside Zamboanga City
    df = df[df.lat.between(6.8, 7.6) & df.lon.between(121.8, 122.4) & df.done.notna()]

    to_utm = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    x, y = to_utm.transform(df.lon.values, df.lat.values)
    return df.assign(x=x, y=y)


def add_infra_features(coords, events, transform):
    """
    coords: (n, 2) array of row, col on the aligned grid.
    Returns a DataFrame with dist_to_<name>_m and <name>_count_1km for each layer.
    """
    px, py = xy(transform, coords[:, 0].astype(int), coords[:, 1].astype(int))
    points = np.column_stack([px, py])
    events = np.asarray(events)
    out = {}

    for name, spec in INFRA_LAYERS.items():
        try:
            projects = _load(**spec)
        except Exception as e:
            logger.warning(f"infra '{name}' load failed: {e}")
            out[f"dist_to_{name}_m"] = np.full(len(points), np.nan)
            out[f"{name}_count_1km"] = np.full(len(points), np.nan)
            continue

        dist = np.full(len(points), np.nan)
        count = np.full(len(points), np.nan)

        for ev in np.unique(events):
            base = _event_base(ev)

            if base in FLOOD_EVENTS:
                cutoff = pd.Timestamp(FLOOD_EVENTS[base]["date"])
                built = projects[projects.done < cutoff]
            elif base == "overall":
                built = projects
            else:
                logger.warning(f"Event '{ev}' not in FLOOD_EVENTS; skipping layer '{name}'")
                continue

            if built.empty:
                logger.warning(f"No '{name}' projects completed before {ev}")
                continue

            mask = events == ev
            tree = cKDTree(built[["x", "y"]].values)
            dist[mask] = tree.query(points[mask])[0]
            count[mask] = tree.query_ball_point(points[mask], RADIUS_M, return_length=True)
            logger.info(f"  {name} / {ev}: {len(built)} projects")

        out[f"dist_to_{name}_m"] = dist
        out[f"{name}_count_1km"] = count

    return pd.DataFrame(out)