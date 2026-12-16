"""Infrastructure features at sample points, using only projects finished before each event."""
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


def _load(filename, coord_col, date_col, name_col, exclude):
    df = pd.read_csv(INFRA_DIR / filename)
    df.columns = df.columns.str.strip()

    if exclude:
        df = df[~df[name_col].str.contains(exclude, case=False)]

    ll = df[coord_col].str.extract(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)").astype(float)
    df = df.assign(lat=ll[0], lon=ll[1],
                   done=pd.to_datetime(df[date_col], format="mixed", errors="coerce"))

    # drop missing coordinates/dates and projects outside Zamboanga City
    df = df[df.lat.between(6.8, 7.6) & df.lon.between(121.8, 122.4) & df.done.notna()]

    to_utm = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    x, y = to_utm.transform(df.lon.values, df.lat.values)
    return df.assign(x=x, y=y)


def add_infra_features(coords, events, transform):
    """coords: (n, 2) array of row, col on the aligned grid. Returns a DataFrame."""
    px, py = xy(transform, coords[:, 0].astype(int), coords[:, 1].astype(int))
    points = np.column_stack([px, py])
    events = np.asarray(events)
    out = {}

    for name, spec in INFRA_LAYERS.items():
        projects = _load(**spec)
        dist = np.full(len(points), np.nan)
        count = np.full(len(points), np.nan)

        for ev in np.unique(events):
            if ev not in FLOOD_EVENTS:
                raise ValueError(f"No date for event '{ev}' in FLOOD_EVENTS")
            built = projects[projects.done < FLOOD_EVENTS[ev]["date"]]
            if built.empty:
                raise ValueError(f"No '{name}' projects completed before {ev}")

            mask = events == ev
            tree = cKDTree(built[["x", "y"]].values)
            dist[mask] = tree.query(points[mask])[0]
            count[mask] = tree.query_ball_point(points[mask], RADIUS_M, return_length=True)
            logger.info(f"  {name} / {ev}: {len(built)} projects")

        out[f"dist_to_{name}_m"] = dist
        out[f"{name}_count_1km"] = count

    return pd.DataFrame(out)