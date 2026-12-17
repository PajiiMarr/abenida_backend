# backend/app/preprocessing/config.py
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime, timedelta


load_dotenv()

BASE_DIR = Path(os.getenv('BASE_DIR', './datas/FOR TRAINING'))
PREPROCESS_DIR = Path(os.getenv('PREPROCESS_DIR', './outputs/phase2'))
OUTPUT_DIR = Path(os.getenv('OUTPUT_DIR', './outputs/phase2'))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOPOGRAPHIC = {
    "dem": BASE_DIR / "TOPOGRAPHIC DATAS/qgis/Zamboanga_DEM_Filled.tiff",
    "slope": BASE_DIR / "TOPOGRAPHIC DATAS/qgis/Zamboanga_Slope.tiff",
    "aspect": BASE_DIR / "TOPOGRAPHIC DATAS/qgis/Zamboanga_Aspect.tiff",
    "twi": BASE_DIR / "TOPOGRAPHIC DATAS/qgis/Zamboanga_TWI.tif",
    "hand": BASE_DIR / "TOPOGRAPHIC DATAS/qgis/Zamboanga_HAND.tif",
    "flow_accumulation": BASE_DIR / "TOPOGRAPHIC DATAS/qgis/Zamboanga_Flow_Accumulation_Log.tif",
}

HYDROLOGICAL = {
    "distance_to_river": BASE_DIR / "HYDROLOGICAL DATAS/qgis/Zamboanga_Distance_to_river_1.tiff",
    "distance_to_shore": BASE_DIR / "HYDROLOGICAL DATAS/qgis/Zamboanga_Distance_to_Shore.tif",
    "drainage_density": BASE_DIR / "HYDROLOGICAL DATAS/qgis/Zamboanga_Drainage_Density_1.tif",
    "river_network": BASE_DIR / "HYDROLOGICAL DATAS/spatialdata/ZC_RiverCreeksnew.shp",
    "watersheds": BASE_DIR / "HYDROLOGICAL DATAS/spatialdata/Watershed_Areas.shp",
    "phl_rivers": BASE_DIR / "HYDROLOGICAL DATAS/phl_rivl_250k_namria/phl_rivl_250k_NAMRIA.shp",
}


HYDROLOGICAL_RASTERS = {
    "distance_to_river": HYDROLOGICAL["distance_to_river"],
    "distance_to_shore": HYDROLOGICAL["distance_to_shore"],
    "drainage_density": HYDROLOGICAL["drainage_density"],
}

CLIMATIC = {
    "chirps": BASE_DIR / "CLIMATIC DATAS/qgis/Zamboanga_CHIRPS_Resampled.tiff",
    "gpm": BASE_DIR / "CLIMATIC DATAS/Zamboanga_GPM_V07_2021_2026.tif",
    "chirps_daily": BASE_DIR / "CLIMATIC DATAS/Zamboonga_CHIRPS_Daily_2021_2026.csv",
    "gpm_daily": BASE_DIR / "CLIMATIC DATAS/Zamboonga_GPM_V07_Daily_2021_2026.csv",
}

INFRA_LAYERS = {
    "flood_structure": dict(
        filename="INFRA-DATA - Flood and Drainage.csv",
        coord_col="LOCATION",
        date_col="ACTUAL COMPLETION DATE",
        name_col="PROJECT DESCRIPTION",
        exclude=None,
    ),
    # "road_project": dict(
    #     filename="Zamboanga_City_Road_Projects_2021_2025.csv",
    #     coord_col="Map Coordinates",
    #     date_col="Actual Completion Date",
    #     name_col="Project Name",
    #     exclude=None,
    # ),
}

# Event rainfall is DERIVED from the CHIRPS / GPM IMERG daily series (see
# event_rainfall.py); it is no longer hard-coded. 'metric' is the statistic
# averaged over the two products to form the `rainfall_mm` event index:
#   'max_3day' (wettest 3-day accumulation), 'max_daily', or 'total'.
RAINFALL_EVENT = {"metric": "max_3day"}


def __getattr__(name):
    """Lazy backwards-compat: `from .config import EVENT_RAINFALL` still works,
    but the values are computed from the daily CSVs instead of hard-coded."""
    if name == "EVENT_RAINFALL":
        from .event_rainfall import get_event_rainfall_mm
        return get_event_rainfall_mm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


POPULATION = {
    "census": Path(os.getenv("POPULATION_XLSX", "./data/population/Region-IX_0.xlsx")),
    "sheet": "City of Zamboanga",
    "barangays": Path("./data/boundaries/zamboanga_city_barangays.geojson"),
    "name_field": "adm4_name",
    "max_unmatched_frac": 0.05,   # fail if more than 5% of barangays can't be matched
}

CLIMATIC_RASTERS = {
    "chirps": CLIMATIC["chirps"],
    "gpm": CLIMATIC["gpm"],
}

REGISTERED_SAR_DIR = Path("./outputs/phase2/registered_sar")

SAR_REGISTERED = {
    # "may_2021": {
    #     "flood_map": REGISTERED_SAR_DIR / "may_2021_flood_map_registered.tif",
    #     "ndfi": REGISTERED_SAR_DIR / "may_2021_ndfi_registered.tif",
    #     "vh": REGISTERED_SAR_DIR / "may_2021_vh_registered.tif",
    # },
    "oct_2022": {
        "flood_map": REGISTERED_SAR_DIR / "oct_2022_flood_map_registered.tif",
        "ndfi": REGISTERED_SAR_DIR / "oct_2022_ndfi_registered.tif",
        "vh": REGISTERED_SAR_DIR / "oct_2022_vh_registered.tif",
        "diff_db": REGISTERED_SAR_DIR / "oct_2022_diff_db_registered.tif",
    },
    "jan_2023": {
        "flood_map": REGISTERED_SAR_DIR / "jan_2023_flood_map_registered.tif",
        "ndfi":      REGISTERED_SAR_DIR / "jan_2023_ndfi_registered.tif",
        "diff_db":   REGISTERED_SAR_DIR / "jan_2023_diff_db_registered.tif",
    },
    # "jan31_2023": {
    #     "flood_map": REGISTERED_SAR_DIR / "jan31_2023_flood_map_registered.tif",
    #     "ndfi":      REGISTERED_SAR_DIR / "jan31_2023_ndfi_registered.tif",
    #     "diff_db":   REGISTERED_SAR_DIR / "jan31_2023_diff_db_registered.tif",
    # },
    # "aug_2023": {
    #     "flood_map": REGISTERED_SAR_DIR / "aug_2023_flood_map_registered.tif",
    #     "ndfi":      REGISTERED_SAR_DIR / "aug_2023_ndfi_registered.tif",
    #     "diff_db":   REGISTERED_SAR_DIR / "aug_2023_diff_db_registered.tif",
    # },
    # "jun_2024": {
    #     "flood_map": REGISTERED_SAR_DIR / "jun_2024_flood_map_registered.tif",
    #     "ndfi":      REGISTERED_SAR_DIR / "jun_2024_ndfi_registered.tif",
    #     "diff_db":   REGISTERED_SAR_DIR / "jun_2024_diff_db_registered.tif",
    # },
    # "jul_2024": {
    #     "flood_map": REGISTERED_SAR_DIR / "jul_2024_flood_map_registered.tif",
    #     "ndfi":      REGISTERED_SAR_DIR / "jul_2024_ndfi_registered.tif",
    #     "diff_db":   REGISTERED_SAR_DIR / "jul_2024_diff_db_registered.tif",
    # },
}

FLOOD_EVENTS = {
    "oct_2022": {
        "name": "October 27, 2022 (Typhoon Paeng)",
        "date": datetime(2022, 10, 27),
        "sar_key": "oct_2022",
        "pre_date": datetime(2022, 10, 20),
        "post_date": datetime(2022, 11, 1),
        "days_before": 7,
        "days_after": 5,
    },
    "jan_2023": {
        "name": "January 11, 2023 (LPA & Shearline)",
        "date": datetime(2023, 1, 11),
        "sar_key": "jan_2023",
        "pre_date": datetime(2022, 12, 31),
        "post_date": datetime(2023, 1, 12),
        "days_before": 11,
        "days_after": 1,
    },
    # "jul_2024": {
    #     "name": "July 12, 2024 (Habagat)",
    #     "date": datetime(2024, 7, 12),
    #     "sar_key": "jul_2024",
    #     "pre_date": datetime(2024, 7, 5),
    #     "post_date": datetime(2024, 7, 17),
    #     "days_before": 7,
    #     "days_after": 5,
    # },
}

AVAILABLE_EVENTS = list(FLOOD_EVENTS.keys())
_BUILTIN_EVENTS = set(FLOOD_EVENTS)

ACTIVE_EVENT = "oct_2022"

# ---- Events added through the upload API ------------------------------------
# Persisted so earlier uploads stay in the dataset and in the model suite
# (AVAILABLE_EVENTS drives EVENT_KEYS in app/training/models.py).
# File format: {"may_2026": "2026-05-12", ...}. The old list-of-names format
# is still readable, but events without a date cannot get an infra/rainfall entry.
DYNAMIC_EVENTS_FILE = OUTPUT_DIR / "dynamic_events.json"

def _load_dynamic_events():
    try:
        for name, meta in json.loads(DYNAMIC_EVENTS_FILE.read_text()).items():
            FLOOD_EVENTS.setdefault(name, meta)
    except FileNotFoundError:
        pass


def _read_dynamic_event_dates() -> dict:
    """name -> ISO date string (or None when unknown)."""
    try:
        data = json.loads(DYNAMIC_EVENTS_FILE.read_text())
    except Exception:
        return {}
    if isinstance(data, dict):
        return {str(k): (str(v) if v else None) for k, v in data.items()}
    return {str(n): None for n in data}


def _read_dynamic_events():
    return list(_read_dynamic_event_dates())


def register_dynamic_event(name: str, date: str):
    FLOOD_EVENTS[name] = {"date": date, "name": name}   # match your existing entry shape
    DYNAMIC_EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(DYNAMIC_EVENTS_FILE.read_text()) if DYNAMIC_EVENTS_FILE.exists() else {}
    data[name] = FLOOD_EVENTS[name]
    DYNAMIC_EVENTS_FILE.write_text(json.dumps(data, indent=2))


def unregister_dynamic_event(name: str) -> None:
    events = _read_dynamic_event_dates()
    events.pop(name, None)
    DYNAMIC_EVENTS_FILE.write_text(json.dumps(events, indent=2))


DYNAMIC_EVENT_NAME = os.getenv('DYNAMIC_EVENT_NAME')   # event being processed right now
DYNAMIC_EVENT_DATE = os.getenv('DYNAMIC_EVENT_DATE')   # its ISO date (YYYY-MM-DD)

_dynamic_dates = _read_dynamic_event_dates()
if DYNAMIC_EVENT_NAME and DYNAMIC_EVENT_DATE:
    _dynamic_dates[DYNAMIC_EVENT_NAME] = DYNAMIC_EVENT_DATE
elif DYNAMIC_EVENT_NAME:
    _dynamic_dates.setdefault(DYNAMIC_EVENT_NAME, None)

DYNAMIC_EVENTS = list(_dynamic_dates)

for _name, _iso in _dynamic_dates.items():
    if _name in _BUILTIN_EVENTS:      # re-upload of a built-in event keeps its entry
        continue
    SAR_REGISTERED[_name] = {
        "flood_map": REGISTERED_SAR_DIR / f"{_name}_flood_map_registered.tif",
        "ndfi": REGISTERED_SAR_DIR / f"{_name}_ndfi_registered.tif",
        "diff_db": REGISTERED_SAR_DIR / f"{_name}_diff_db_registered.tif",
    }
    if _name not in AVAILABLE_EVENTS:
        AVAILABLE_EVENTS.append(_name)

    # Give the event a FLOOD_EVENTS entry so infra features and rainfall can use it
    if _iso:
        try:
            _d = datetime.fromisoformat(_iso)
        except ValueError:
            continue
        FLOOD_EVENTS[_name] = {
            "name": f"{_d:%B} {_d.day}, {_d.year}",
            "date": _d,
            "sar_key": _name,
            "pre_date": _d - timedelta(days=7),
            "post_date": _d + timedelta(days=5),
            "days_before": 7,
            "days_after": 5,
        }

if DYNAMIC_EVENT_NAME:
    ACTIVE_EVENT = DYNAMIC_EVENT_NAME

SOCIO = {
    "census": BASE_DIR / "SOCIO DEMOGRAPHIC DATAS/Region-IX_0.xlsx",
    "zc_boundary": BASE_DIR / "SOCIO DEMOGRAPHIC DATAS/zamboanga_city_boundary_UTM.shp",
}

VECTOR_DATA = {
    "city_boundary": BASE_DIR / "SOCIO DEMOGRAPHIC DATAS/zamboanga_city_boundary.geojson",
    "city_boundary_shapefile": BASE_DIR / "SOCIO DEMOGRAPHIC DATAS/zamboanga_city_boundary_UTM.shp",
}

TARGET_CRS = "EPSG:32651"

TARGET_RESOLUTION = 12.5

RAW_FEATURES_TO_EXTRACT = [
    "dem",
    "slope",
    "aspect",
    "twi",
    "hand",
    "flow_accumulation",
    "distance_to_river",
    "distance_to_shore",
    # "drainage_density",
    "chirps",
    "gpm",
    "population_density",   # persons/km2, PSA 2024 census, barangay level
]

ENGINEERED_FEATURES_ENABLED = True

ENGINEERED_FEATURES = [
    "wetness_index",              # 0.008 — moderate, kept
    # "saturation_index",         # 0.003 — near-zero importance
    # "flood_concentration",      # 0.051 — kept below
    "flood_concentration",        # 0.051 — strong predictor
    # "drainage_capacity",        # <0.006 — negligible
    "twi_hand_ratio",             # 0.020 — moderate
    # "terrain_roughness",        # 0.006 — negligible
    "northness",                  # 0.009 — weak but retained
    "eastness",                   # 0.008 — weak but retained
    "relative_elevation",         # 0.024 — moderate
    "slope_aspect",               # 0.008 — weak, kept for interaction
    "river_proximity",            # 0.054 — strong
    # "river_influence",          # 0.000 — zero importance (constant?)
    "floodplain_index",           # 0.056 — top 3
    "rainfall_intensity",         # 0.054 — strong
    "rainfall_ratio",             # 0.051 — strong
    "rainfall_wetness",           # 0.044 — strong
    "rainfall_flow",              # 0.046 — strong
    # "flood_susceptibility_index",  # 0.049 — SUSPICIOUS: name suggests target leakage; drop
    # "flash_flood_potential",     # 0.006 — negligible
    # "water_logging_potential",   # 0.007 — negligible
    "twi_hand",                   # 0.020 — moderate
    # "slope_flow",               # 0.006 — negligible
    # "dist_slope",               # 0.007 — negligible
    # "drainage_rainfall",        # 0.000 — zero importance
    "dem_river_ratio",            # 0.049 — strong
    "hand_dem_ratio",             # 0.025 — moderate
    # "twi_slope_ratio",          # 0.007 — negligible
    "flow_dist_ratio",            # 0.055 — top 5
    # "twi_squared",              # 0.007 — redundant with twi
    # "flow_acc_squared",         # 0.007 — redundant with flow_accumulation
    # "hand_squared",             # 0.018 — kept below
    "hand_squared",               # 0.018 — moderate
    # "slope_squared",            # 0.006 — redundant with slope
    # "log_twi",                  # 0.008 — redundant with twi
    # "log_flow_acc",             # 0.007 — redundant with flow_accumulation
    # "log_hand",                 # 0.003 — redundant with hand
    # "log_slope",                # 0.006 — redundant with slope
    # "dist_center_norm",         # 0.074 — TOP-1 but ARTIFACT (sampling bias, no physics); drop
]

_load_dynamic_events()  


ALL_FEATURES = RAW_FEATURES_TO_EXTRACT + ENGINEERED_FEATURES

FEATURES_TO_EXTRACT = RAW_FEATURES_TO_EXTRACT


SAMPLE_PARAMS = {
    "flood_points": 10000,
    "non_flood_points": 10000,
    "random_seed": 42,
    "test_size": 0.2,
}


GWPCA_PARAMS = {
    "variance_threshold": 0.85,
    "bandwidth_method": "golden_loocv",
}


LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# ALL_FEATURES = RAW_FEATURES_TO_EXTRACT + ENGINEERED_FEATURES + ["rainfall_mm"]


SVM_TUNING = {"n_trials": 50, "cv_folds": 5, "max_tune_samples": 5000}