# backend/app/main.py
"""
Flood Susceptibility API Server
FastAPI backend serving the run_suite.py model suite (m1-m5 per event / overall).
"""

from datetime import date as date_cls
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import json
import logging
import os
import urllib.parse
import urllib.request

import io, tarfile
from azure.storage.blob import BlobClient


def _fetch_climatic_data():
    sas = os.environ.get("BLOB_SAS_URL", "")
    if not sas:
        return
    base, token = sas.split("?", 1)
    root = Path(os.environ.get("BASE_DIR", "datas/FOR TRAINING"))
    files = {   # local path under BASE_DIR : blob name in container
        "CLIMATIC DATAS/Zamboonga_CHIRPS_Daily_2021_2026.csv":
            "CLIMATIC DATAS/Zamboonga_CHIRPS_Daily_2021_2026.csv",
        "CLIMATIC DATAS/Zamboonga_GPM_V07_Daily_2021_2026.csv":
            "CLIMATIC DATAS/Zamboonga_GPM_V07_Daily_2021_2026.csv",
        "INFRA_DATA/INFRA-DATA - Flood and Drainage.csv":
            "INFRA-DATA - Flood and Drainage.csv",
    }
    for local_rel, blob_name in files.items():
        dest = root / local_rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(
                f"{base}/{urllib.parse.quote(blob_name)}?{token}", dest)
        except Exception as e:
            print(f"[fetch] could not get '{blob_name}': {e}", flush=True)

_fetch_climatic_data()


def _persist_blob():
    base, sas = os.environ["BLOB_SAS_URL"].split("?", 1)
    return BlobClient.from_blob_url(f"{base}/persist/outputs.tgz?{sas}")

def restore_outputs():
    if not os.environ.get("BLOB_SAS_URL"):
        return
    try:
        data = _persist_blob().download_blob().readall()
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            t.extractall(".")
        print("[persist] restored outputs from blob", flush=True)
    except Exception as e:
        print(f"[persist] nothing restored: {e}", flush=True)

def save_outputs():
    if not os.environ.get("BLOB_SAS_URL"):
        return
    def keep(ti):
        n = ti.name
        return None if (n.endswith(".tif") or "/aligned" in n) else ti
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for d in ("outputs/phase2", "outputs/phase3"):
            if Path(d).exists():
                t.add(d, filter=keep)
    buf.seek(0)
    _persist_blob().upload_blob(buf, overwrite=True)

restore_outputs()


import secrets
import subprocess
import sys
import threading
import asyncio

import geopandas as gpd
import numpy as np
import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, UploadFile, File, Form, BackgroundTasks
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# External Integrations
from supabase import create_client, Client
from azure.storage.blob import BlobClient

from app.models.suite_registry import (
    DEFAULT_MODEL,
    MODELS,
    PHASE2_DIR,
    PHASE3_DIR,
    available_events,
    load_model,
    model_path,
    predict_proba,
    resolve_model,
    safe_event,
    suite_features,
)
from app.preprocessing.config import register_dynamic_event, FLOOD_EVENTS
from app.models.feature_engineering import build_feature_matrix
from app.models.feature_service import sample_raw_features, pixel_at
from app.models.raster_predict import (
    predict_full_raster,
    classify_raster,
    quantile_breaks,
    class_meta,
    save_geotiff,
    HAND_MIN,
    HAND_MAX,
    SLOPE_MAX,
    CHANNEL_BUFFER_M,
    OUTSIDE_VALUE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Flood Susceptibility API",
    description="Zamboanga City Flood Susceptibility Mapping System",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://fsizc.vercel.app",
        "http://localhost:5173",
    ],
    allow_credentials=False,
    allow_origin_regex=r"https://fsizc-.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Risk-Breaks"],
)

# ---------- API key auth ----------
_FSI_API_KEY_ENV = os.environ.get("FSI_API_KEY")
if _FSI_API_KEY_ENV:
    API_KEY = _FSI_API_KEY_ENV
    logger.info("FSI_API_KEY loaded from environment.")
else:
    API_KEY = secrets.token_urlsafe(32)
    logger.warning(
        "FSI_API_KEY not set in environment; generated a random one for "
        f"this session: {API_KEY}"
    )

def require_key(x_api_key: str = Header(..., description="API key")):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

# ---------- Database & Storage Setup ----------
SUPABASE_URL = os.environ.get("VITE_SUPABASE_URL", "https://xflhynxdadwlrloxiogv.supabase.co")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
BLOB_SAS_URL = os.environ.get("BLOB_SAS_URL", "")

if not SUPABASE_KEY or not BLOB_SAS_URL:
    logger.warning("Missing Supabase or Azure credentials in environment variables. Upload endpoint may fail.")

try:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
except Exception as e:
    logger.error(f"Failed to initialize Supabase client: {e}")
    supabase = None

MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _event_sort_key(event_name: str):
    if event_name == "overall":
        return (0, 0, 0, "")
    parts = event_name.rsplit("_", 1)
    if len(parts) == 2:
        month_abbr, year_str = parts
        try:
            year = int(year_str)
            try:
                month = MONTH_ABBR.index(month_abbr.lower()) + 1
            except ValueError:
                month = 0
            return (1, year, month, "")
        except ValueError:
            pass
    return (2, 0, 0, event_name)


def upload_to_azure(file_bytes: bytes, blob_name: str):
    if not BLOB_SAS_URL:
        raise ValueError("BLOB_SAS_URL is not configured.")
    base_url, sas_token = BLOB_SAS_URL.split("?", 1)
    blob_url = f"{base_url}/{blob_name}?{sas_token}"
    blob_client = BlobClient.from_blob_url(
        blob_url,
        max_block_size=4 * 1024 * 1024,
        max_single_put_size=4 * 1024 * 1024,
    )
    blob_client.upload_blob(
        file_bytes,
        overwrite=True,
        max_concurrency=2,
        connection_timeout=60,
        timeout=600,
    )
    return f"{base_url}/{blob_name}"

# ---------- Paths & Data ----------
OUTPUT_DIR = PHASE2_DIR
COMPARISON_CSV = PHASE3_DIR / "suite_model_comparison.csv"

try:
    X_train = np.load(OUTPUT_DIR / "preprocessed/X_train.npy")
    X_test = np.load(OUTPUT_DIR / "preprocessed/X_test.npy")
    y_train = np.load(OUTPUT_DIR / "preprocessed/y_train.npy")
    y_test = np.load(OUTPUT_DIR / "preprocessed/y_test.npy")
    with open(OUTPUT_DIR / "preprocessed/feature_names.json") as f:
        phase2_feature_names = json.load(f)
    logger.info(f"Phase 2 arrays: X_train {X_train.shape}")
except Exception as e:
    logger.warning(f"Phase 2 preprocessed data not found: {e}")
    X_train = X_test = y_train = y_test = None
    phase2_feature_names = []

try:
    sample_points = gpd.read_file(OUTPUT_DIR / "sample_points/sample_points.shp")
    logger.info(f"Loaded {len(sample_points)} sample points")
except Exception:
    sample_points = None

# ---------- Request schemas ----------
class PredictPointRequest(BaseModel):
    lat: float
    lng: float
    model: str = DEFAULT_MODEL
    event: str = "overall"
    features: Optional[dict] = None
    explain: bool = True

class PredictBatchRequest(BaseModel):
    points: List[dict]
    model: str = DEFAULT_MODEL
    event: str = "overall"
    explain: bool = False
    simulation_override: Optional[Dict[str, float]] = None

class GenerateRasterRequest(BaseModel):
    model: str = DEFAULT_MODEL
    event: str = "overall"

# ---------- Model / event resolution ----------
def _resolve(event: str, model: str) -> str:
    try:
        m = resolve_model(model)
        path = model_path(event, m)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not path.exists():
        raise HTTPException(404, f"Model '{m}' for event '{event}' not found")
    return m

def _load(event: str, model: str):
    try:
        return load_model(event, model)
    except Exception as e:
        raise HTTPException(500, f"Could not load model '{model}' for '{event}': {e}")

# ---------- Risk classification ----------
DEFAULT_BREAKS = [0.40, 0.55, 0.70]

RISK_LEVELS = [
    {"index": 0, "label": "Low Risk",       "color": "#91bfdb"},
    {"index": 1, "label": "Medium Risk",    "color": "#fee090"},
    {"index": 2, "label": "High Risk",      "color": "#fc8d59"},
    {"index": 3, "label": "Very High Risk", "color": "#d73027"},
]

_BREAKS_CACHE: Dict[Path, tuple] = {}

def _breaks_path(event: str, model: str) -> Path:
    return PHASE3_DIR / event / f"risk_breaks_{model}.json"

def _load_breaks(event: str = "overall", model: str = DEFAULT_MODEL) -> List[float]:
    path = _breaks_path(event, model)
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return list(DEFAULT_BREAKS)
    hit = _BREAKS_CACHE.get(path)
    if hit is None or hit[0] != mtime:
        try:
            b = [float(x) for x in json.loads(path.read_text())["breaks"]]
            if len(b) != 3:
                raise ValueError(f"expected 3 breaks, got {len(b)}")
        except Exception as e:
            logger.warning(f"Could not read {path}: {e}; using defaults")
            b = list(DEFAULT_BREAKS)
        _BREAKS_CACHE[path] = (mtime, b)
    return list(_BREAKS_CACHE[path][1])

def classify_risk(p: float, event: str = "overall", model: str = DEFAULT_MODEL) -> dict:
    p = float(np.clip(p, 0.0, 1.0))
    idx = int(np.digitize(p, _load_breaks(event, model), right=False))
    return RISK_LEVELS[idx]

def _risk_payload(p: float, event: str = "overall", model: str = DEFAULT_MODEL) -> dict:
    r = classify_risk(p, event, model)
    return {
        "probability": float(p),
        "risk_class": r["label"],
        "risk_index": r["index"],
        "color": r["color"],
    }

def _risk_mapping(event: str = "overall", model: str = DEFAULT_MODEL) -> List[dict]:
    b = _load_breaks(event, model)
    lowers = [0.0] + b
    uppers = b + [1.0]
    return [
        {**r, "lower": lo, "upper": hi}
        for r, lo, hi in zip(RISK_LEVELS, lowers, uppers)
    ]

# ---------- Flood-able terrain gating ----------
def _domain_check(raw: Dict[str, float]) -> Tuple[Optional[str], Optional[str]]:
    d = raw.get("distance_to_river")
    hand = raw.get("hand")
    slope = raw.get("slope")

    if d is not None and np.isfinite(d) and d <= CHANNEL_BUFFER_M:
        return "channel", "River channel (not modelled)"

    if hand is None or slope is None or not np.isfinite(hand) or not np.isfinite(slope):
        return None, None

    if not (HAND_MIN <= hand <= HAND_MAX) or slope > SLOPE_MAX:
        return (
            "outside",
            f"Outside flood-able terrain (HAND {HAND_MIN:.0f}-{HAND_MAX:.0f} m and "
            f"slope <= {SLOPE_MAX:.0f} deg required)",
        )
    return None, None

def _special_payload(kind: str, note: str, event: str, model: str) -> dict:
    if kind == "channel":
        return {
            "probability": None,
            "risk_class": "River channel",
            "risk_index": -1,
            "color": "#4575b4",
            "in_domain": False,
            "note": note,
        }
    return {**_risk_payload(OUTSIDE_VALUE, event, model), "in_domain": False, "note": note}

def _vector_from_raw(raw: Dict[str, float], names: List[str]) -> np.ndarray:
    vec = build_feature_matrix(raw, names)
    return np.asarray(vec, dtype=np.float32).reshape(1, -1)

# ---------- Feature attribution ----------
_BASELINE: Optional[np.ndarray] = None

def _baseline(names: List[str]) -> np.ndarray:
    global _BASELINE
    if _BASELINE is None or len(_BASELINE) != len(names):
        try:
            df = pd.read_csv(OUTPUT_DIR / "full_dataset_engineered.csv")
            _BASELINE = df[names].mean().to_numpy(dtype=np.float64)
        except Exception as e:
            logger.warning(f"Could not compute attribution baseline ({e}); using 0.0")
            _BASELINE = np.zeros(len(names), dtype=np.float64)
    return _BASELINE

def _feature_attributions(model, coords, x, names, top_k: int = 5):
    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    k = min(len(names), x.shape[1])
    base = _baseline(names)

    X = np.repeat(x, k + 1, axis=0)
    for i in range(k):
        X[i + 1, i] = base[i]
    p = predict_proba(model, np.repeat(coords, k + 1, axis=0), X)

    contributions = []
    for i in range(k):
        c = float(p[0] - p[i + 1])
        if np.isfinite(c):
            contributions.append({
                "feature": names[i],
                "contribution": c,
                "direction": "increases" if c > 0 else "decreases",
            })

    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
    return contributions[:top_k]

# ---------- Raster generation ----------
def _build_susceptibility(model: str, event: str) -> Tuple[np.ndarray, List[float], Path, Path]:
    mdl = _load(event, model)
    raster, meta = predict_full_raster(mdl, suite_features(), event)

    event_dir = PHASE3_DIR / event
    out_proba = event_dir / f"susceptibility_{model}.tif"
    save_geotiff(raster, meta, out_proba)

    breaks = [float(b) for b in quantile_breaks(raster)]
    _breaks_path(event, model).write_text(
        json.dumps({"model": model, "event": event, "breaks": breaks}, indent=2)
    )

    out_classes = event_dir / f"risk_classes_{model}.tif"
    save_geotiff(classify_raster(raster, breaks), class_meta(meta), out_classes)
    return raster, breaks, out_proba, out_classes

# ---------- Retraining on new events ----------
_RETRAIN_LOCK = threading.Lock()
_RASTER_LOCK = threading.Lock()
_RETRAIN_STATUS: Dict[str, str] = {}
_RETRAIN_LOGS: Dict[str, List[str]] = {}


def _is_finished(status: Optional[str]) -> bool:
    return status == "done" or (status or "").startswith("Failed")


def _hidden_events() -> set:
    # Events whose retraining hasn't finished: hidden from the API until done
    return {e for e, s in _RETRAIN_STATUS.items() if not _is_finished(s)}


def _visible_events() -> Dict[str, List[str]]:
    # available_events() minus events (and their holdouts) still being trained
    hidden = _hidden_events()
    hidden |= {f"holdout_{e}" for e in hidden}
    return {e: m for e, m in (available_events() or {}).items() if e not in hidden}


def _ensure_incoming(event: str) -> Path:
    d = Path(f"./data/incoming/{event}")
    d.mkdir(parents=True, exist_ok=True)
    base, sas = BLOB_SAS_URL.split("?", 1)
    for n in ("flood_map.tif", "diff_db.tif", "ndfi.tif"):
        p = d / n
        if not p.exists():
            urllib.request.urlretrieve(f"{base}/events/{event}/{n}?{sas}", p)
    return d


def _raster_is_stale(event: str, model_id: str) -> bool:
    # Missing, or older than the model file it was built from
    tif = PHASE3_DIR / event / f"susceptibility_{model_id}.tif"
    if not tif.exists():
        return True
    mp = model_path(event, model_id)
    return mp.exists() and tif.stat().st_mtime < mp.stat().st_mtime


def run_retraining_pipeline(new_flood_map_path: str, new_diff_db_path: str,
                            new_ndfi_path: str, event_name: str, event_date: str,
                            only_steps: Optional[set] = None):
    with _RETRAIN_LOCK:
        _RETRAIN_STATUS[event_name] = "running"
        _RETRAIN_LOGS[event_name] = ["[System] Starting retraining pipeline..."]
        logger.info(f"Starting retraining for event: {event_name}")

        try:
            register_dynamic_event(event_name, event_date)
            _RETRAIN_LOGS[event_name].append(
                f"[System] Registered event '{event_name}' ({event_date})"
            )
        except Exception as e:
            logger.error(f"Could not register event {event_name}: {e}")
            _RETRAIN_STATUS[event_name] = f"Failed: could not register event: {e}"
            _RETRAIN_LOGS[event_name].append(f"\n[Error] {e}")
            return

        env = {
            **os.environ,
            "DYNAMIC_EVENT_NAME": event_name,
            "DYNAMIC_EVENT_DATE": event_date,
            "SUITE_NEW_EVENT": event_name,
            "SUITE_SKIP_OVERALL": "1" if only_steps else "0",
            "PYTHONUNBUFFERED": "1",
        }

        steps = [
            (1, ["register_sar_to_dem.py", "--event", event_name,
                 "--flood", new_flood_map_path, "--diff", new_diff_db_path,
                 "--ndfi", new_ndfi_path]),
            (2, ["-m", "app.preprocessing.pipeline", "--standardize"]),
            (3, ["-m", "app.training.run_suite"]),
        ]

        try:
            for step_num, step_cmd in steps:
                if only_steps and step_num not in only_steps:
                    continue
                label = step_cmd[1] if step_cmd[0] == "-m" else step_cmd[0]
                _RETRAIN_LOGS[event_name].append(
                    f"\n--- Running Step {step_num}/3: {label} ---"
                )
                process = subprocess.Popen(
                    [sys.executable, *step_cmd],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, env=env, bufsize=1,
                )
                for line in process.stdout:
                    _RETRAIN_LOGS[event_name].append(line.rstrip())
                process.wait()
                if process.returncode != 0:
                    _RETRAIN_STATUS[event_name] = f"Failed at {label}"
                    _RETRAIN_LOGS[event_name].append(
                        f"\n[Error] Step failed with exit code {process.returncode}"
                    )
                    return

            _RETRAIN_LOGS[event_name].append("\n[System] Regenerating rasters...")
            _RETRAIN_STATUS[event_name] = "Regenerating rasters..."

            failed = []
            for ev in dict.fromkeys([event_name, "overall"]):
                try:
                    with _RASTER_LOCK:
                        _build_susceptibility(DEFAULT_MODEL, ev)
                    _RETRAIN_LOGS[event_name].append(
                        f"[System] Raster generated: {ev}/{DEFAULT_MODEL}"
                    )
                except Exception as e:
                    failed.append(f"{ev}/{DEFAULT_MODEL}")
                    _RETRAIN_LOGS[event_name].append(
                        f"[Warn] Raster skipped for {ev}/{DEFAULT_MODEL}: {e}"
                    )

            try:
                save_outputs()
                _RETRAIN_LOGS[event_name].append("[System] Outputs backed up to blob")
            except Exception as e:
                _RETRAIN_LOGS[event_name].append(f"[Warn] Backup failed: {e}")

            _RETRAIN_LOGS[event_name].append(
                "\n[System] Retraining complete!"
                + (f" (rasters pending: {', '.join(failed)})" if failed else "")
            )
            # Last: the event only becomes visible once everything is built
            _RETRAIN_STATUS[event_name] = "done"
            logger.info(f"Retraining completed for {event_name}")
        except Exception as e:
            logger.error(f"Error during retraining: {e}")
            _RETRAIN_STATUS[event_name] = f"Failed: {str(e)}"
            _RETRAIN_LOGS[event_name].append(f"\n[Error] {e}")


def _dataset_rows() -> int:
    # Row count of full_dataset_engineered.csv (header excluded)
    path = OUTPUT_DIR / "full_dataset_engineered.csv"
    try:
        with open(path, "rb") as f:
            return max(sum(1 for _ in f) - 1, 0)
    except Exception:
        return 0

@app.get("/")
async def root():
    return {
        "message": "Flood Susceptibility API",
        "version": "3.0.0",
        "endpoints": [
            "/api/status",
            "/api/models",
            "/api/metrics",
            "/api/sample_points",
            "/api/features",
            "/api/sar_summary",
            "/api/gwpca",
            "/api/predict/point",
            "/api/predict/batch",
            "/api/generate_susceptibility",
            "/api/susceptibility/at",
            "/api/download/{file_type}",
            "/api/events/upload",
            "/api/events/models",
            "/api/events/retrain/{event}",
        ],
    }

@app.get("/api/status")
async def get_status():
    try:
        n_features = len(suite_features())
    except Exception:
        n_features = 0
    return {
        "status": "online",
        "phase2_loaded": X_train is not None,
        "n_train_samples": int(len(X_train)) if X_train is not None else 0,
        "n_test_samples": int(len(X_test)) if X_test is not None else 0,
        "phase2_feature_names": len(phase2_feature_names),
        "models_loaded": _visible_events(),
        "active_feature_count": n_features,
        "sample_points_loaded": sample_points is not None,
        "dataset_rows": _dataset_rows(),
        "training_active": _RETRAIN_LOCK.locked(),
    }

@app.get("/api/models")
async def list_models(event: str = "overall", model: str = DEFAULT_MODEL):
    try:
        names = suite_features()
    except Exception:
        names = []
    try:
        m = resolve_model(model)
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))
    events = _visible_events()
    return {
        "models": MODELS,
        "default_model": DEFAULT_MODEL,
        "events": events,
        "is_ready": bool(events),
        "feature_names": names,
        "n_features": len(names),
        "risk_mapping": _risk_mapping(event, m),
        "flood_able_terrain": {
            "hand_min_m": HAND_MIN,
            "hand_max_m": HAND_MAX,
            "slope_max_deg": SLOPE_MAX,
            "channel_buffer_m": CHANNEL_BUFFER_M,
        },
    }

def _comparison() -> Optional[pd.DataFrame]:
    if not COMPARISON_CSV.exists():
        return None
    return pd.read_csv(COMPARISON_CSV)

def _records(df: pd.DataFrame) -> List[dict]:
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")

@app.get("/api/events/models")
async def list_event_models():
    events = _visible_events()
    if not events:
        return {"events": []}

    df = _comparison()
    out = []
    for event, models in events.items():
        metrics = []
        if df is not None and "category" in df.columns:
            metrics = _records(df[df["category"] == event])
        out.append({
            "event": event,
            "available_models": models,
            "model_labels": {m: MODELS[m] for m in models},
            "metrics": metrics,
        })

    out.sort(key=lambda x: _event_sort_key(x["event"]))
    return {"events": out}

@app.get("/api/events/retrain/{event}")
async def retrain_status(event: str):
    try:
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"event": event, "status": _RETRAIN_STATUS.get(event, "unknown")}

@app.get("/api/events/logs/{event}")
async def stream_retrain_logs(event: str):
    try:
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))

    async def log_generator():
        last_idx = 0
        last_status = None
        ticks = 0
        while True:
            status = _RETRAIN_STATUS.get(event)

            # No run tracked (e.g. server reloaded): end the stream instead of looping forever
            if status is None:
                yield f"data: {json.dumps({'status': 'Failed: no active run (server restarted)'})}\n\n"
                break

            logs = _RETRAIN_LOGS.get(event, [])
            for line in logs[last_idx:]:
                yield f"data: {json.dumps({'log': line})}\n\n"
            last_idx = len(logs)

            # Push every status change (queued -> running -> ...), not just the final one
            finished = _is_finished(status)
            if finished or status != last_status:
                yield f"data: {json.dumps({'status': status})}\n\n"
                last_status = status
            if finished:
                break
            await asyncio.sleep(0.5)
            ticks += 1
            if ticks % 30 == 0:
                yield ": ping\n\n"

    return StreamingResponse(log_generator(), media_type="text/event-stream")

@app.get("/api/metrics")
async def get_metrics():
    df = _comparison()
    if df is None:
        raise HTTPException(404, "Phase 3 metrics not found")
    return JSONResponse(_records(df))

@app.get("/api/sample_points")
async def get_sample_points(format: str = Query("geojson")):
    if sample_points is None:
        raise HTTPException(404, "Sample points not found")
    if format == "csv":
        df = pd.DataFrame(sample_points.drop(columns=["geometry"]))
        return JSONResponse(df.to_dict(orient="records"))
    return JSONResponse(json.loads(sample_points.to_json()))

@app.get("/api/features")
async def get_features():
    try:
        stats = pd.read_csv(OUTPUT_DIR / "feature_statistics.csv")
        return JSONResponse(stats.to_dict(orient="records"))
    except Exception as e:
        raise HTTPException(404, f"Feature stats not found: {e}")

@app.get("/api/sar_summary")
async def get_sar_summary():
    try:
        df = pd.read_csv(OUTPUT_DIR / "sar_summary.csv")
        return JSONResponse(df.to_dict(orient="records"))
    except Exception as e:
        raise HTTPException(404, f"SAR summary not found: {e}")

@app.get("/api/gwpca")
async def get_gwpca_results():
    try:
        loadings = pd.read_csv(OUTPUT_DIR / "gwpca/component_loadings.csv")
        with open(OUTPUT_DIR / "gwpca/params.json") as f:
            params = json.load(f)
        return {"loadings": loadings.to_dict(orient="records"), "params": params}
    except Exception as e:
        raise HTTPException(404, f"GWPCA results not found: {e}")

@app.post("/api/events/upload")
async def upload_flood_event(
    background_tasks: BackgroundTasks,
    eventName: str = Form(...),
    month: int = Form(...),
    year: int = Form(...),
    day: int = Form(...),
    rainfallDetails: Optional[str] = Form(None),
    affectedBarangays: Optional[str] = Form(None),
    affectedFamilies: Optional[str] = Form(None),
    affectedIndividuals: Optional[str] = Form(None),
    casualties: Optional[str] = Form(None),
    infrastructureDamages: Optional[str] = Form(None),
    totalCostDamaged: Optional[str] = Form(None),
    houseDamagesDetails: Optional[str] = Form(None),
    livestockDamages: Optional[str] = Form(None),
    agriculturalDamages: Optional[str] = Form(None),
    powerSupplyDamages: Optional[str] = Form(None),
    floodMap: UploadFile = File(...),
    diffDb: UploadFile = File(...),
    ndfi: UploadFile = File(...),
):
    if not supabase:
        raise HTTPException(500, "Supabase client not configured.")

    try:
        if not 1 <= month <= 12:
            raise HTTPException(422, "Month must be between 1 and 12.")
        if not 2000 <= year <= 2100:
            raise HTTPException(422, "Year must be between 2000 and 2100.")
        try:
            date_cls(year, month, day)
        except ValueError:
            raise HTTPException(422, "Invalid day for the selected month and year.")

        safe_event_name = f"{MONTH_ABBR[month - 1]}_{year}"
        if (
            safe_event_name in FLOOD_EVENTS
            or safe_event_name in (available_events() or {})
            or safe_event_name in _hidden_events()
        ):
            raise HTTPException(409, f"Event '{safe_event_name}' already exists.")

        flood_map_bytes = await floodMap.read()
        diff_db_bytes = await diffDb.read()
        ndfi_bytes = await ndfi.read()

        logger.info(f"Uploading files for event: {safe_event_name} to Azure Blob...")
        flood_url = upload_to_azure(flood_map_bytes, f"events/{safe_event_name}/flood_map.tif")
        diff_url = upload_to_azure(diff_db_bytes, f"events/{safe_event_name}/diff_db.tif")
        ndfi_url = upload_to_azure(ndfi_bytes, f"events/{safe_event_name}/ndfi.tif")

        db_payload = {
            "event_name": eventName,
            "month": month,
            "year": year,
            "day": day,
            "rainfall_details": rainfallDetails,
            "affected_barangays": int(affectedBarangays) if affectedBarangays else None,
            "affected_families": int(affectedFamilies) if affectedFamilies else None,
            "affected_individuals": int(affectedIndividuals) if affectedIndividuals else None,
            "casualties": int(casualties) if casualties else None,
            "infrastructure_damages": int(infrastructureDamages) if infrastructureDamages else None,
            "total_cost_damaged": float(totalCostDamaged) if totalCostDamaged else None,
            "house_damages_details": houseDamagesDetails,
            "livestock_damages": float(livestockDamages) if livestockDamages else None,
            "agricultural_damages": float(agriculturalDamages) if agriculturalDamages else None,
            "power_supply_damages": float(powerSupplyDamages) if powerSupplyDamages else None,
            "flood_map_url": flood_url,
            "diff_db_url": diff_url,
            "ndfi_url": ndfi_url,
        }

        response = supabase.table("flood_events").insert(db_payload).execute()
        if not response.data:
            raise Exception("Failed to insert data into Supabase (empty response).")

        local_dir = Path(f"./data/incoming/{safe_event_name}")
        local_dir.mkdir(parents=True, exist_ok=True)

        local_flood_map = local_dir / "flood_map.tif"
        local_diff_db = local_dir / "diff_db.tif"
        local_ndfi = local_dir / "ndfi.tif"

        local_flood_map.write_bytes(flood_map_bytes)
        local_diff_db.write_bytes(diff_db_bytes)
        local_ndfi.write_bytes(ndfi_bytes)

        _RETRAIN_STATUS[safe_event_name] = "queued"
        _RETRAIN_LOGS[safe_event_name] = []
        # register_dynamic_event()
        background_tasks.add_task(
            run_retraining_pipeline,
            str(local_flood_map),
            str(local_diff_db),
            str(local_ndfi),
            safe_event_name,
            date_cls(year, month, day).isoformat(),
        )

        return {
            "status": "success",
            "message": f"Event '{eventName}' saved successfully. Model retraining has started in the background.",
            "event_id": response.data[0].get("id"),
            "event_key": safe_event_name,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading event: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/point")
async def predict_point(req: PredictPointRequest):
    logger.info("NaN guard v2 active")   # first line of predict_batch and predict_point
    model_id = _resolve(req.event, req.model)
    model = _load(req.event, model_id)
    names = suite_features()

    try:
        row, col = pixel_at(req.lat, req.lng)
    except Exception as e:
        raise HTTPException(422, f"Point is outside the model grid: {e}")
    coords = np.array([[row, col]], dtype=np.float64)

    if req.features is not None:
        missing = [k for k in names if k not in req.features]
        if missing:
            raise HTTPException(
                422,
                f"Provided features are missing required keys: {missing[:5]}"
                + ("..." if len(missing) > 5 else ""),
            )
        x = np.array([[float(req.features[k]) for k in names]], dtype=np.float32)
    else:
        try:
            raw = sample_raw_features(req.lat, req.lng, req.event)
        except Exception as e:
            raise HTTPException(422, f"Could not sample features at point: {e}")

        kind, note = _domain_check(raw)
        if kind is not None:
            return {
                "lat": req.lat,
                "lng": req.lng,
                "model": model_id,
                "event": req.event,
                **_special_payload(kind, note, req.event, model_id),
            }

        try:
            x = _vector_from_raw(raw, names)
        except Exception as e:
            raise HTTPException(422, f"Could not build feature vector at point: {e}")

        if not np.isfinite(x).all():
            bad = [names[j] for j in np.where(~np.isfinite(x[0]))[0][:5]]
            raise HTTPException(422, f"Non-finite features at point: {bad}")

    try:
        proba = float(predict_proba(model, coords, x)[0])
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {e}")

    if not np.isfinite(proba):
        raise HTTPException(
            500,
            "Model returned a non-finite probability. Likely NaN/Inf in "
            "the feature vector; check the aligned rasters at this point.",
        )

    payload = {
        "lat": req.lat,
        "lng": req.lng,
        "model": model_id,
        "event": req.event,
        "in_domain": True,
        **_risk_payload(proba, req.event, model_id),
    }

    if req.explain:
        try:
            payload["top_factors"] = _feature_attributions(model, coords, x, names, top_k=5)
        except Exception as e:
            logger.warning(f"Feature attribution failed: {e}")
            payload["top_factors"] = []

    # <-- added: persist risk_breaks changes / any side-effects from this call
    try:
        save_outputs()
    except Exception as e:
        logger.warning(f"Backup failed after predict_point: {e}")

    return payload


@app.post("/api/predict/batch")
async def predict_batch(req: PredictBatchRequest):
    logger.info("NaN guard v2 active")
    model_id = _resolve(req.event, req.model)
    model = _load(req.event, model_id)
    names = suite_features()

    rows, crd, row_idx = [], [], []
    errors: Dict[int, str] = {}
    special: Dict[int, dict] = {}
    for i, p in enumerate(req.points):
        try:
            raw = sample_raw_features(p["lat"], p["lng"], req.event)
            r, c = pixel_at(p["lat"], p["lng"])

            if req.simulation_override:
                for key, delta in req.simulation_override.items():
                    if key in raw and raw[key] is not None:
                        raw[key] += delta

            kind, note = _domain_check(raw)
            if kind is not None:
                special[i] = _special_payload(kind, note, req.event, model_id)
                continue

            vec = _vector_from_raw(raw, names).ravel()
            bad = ~np.isfinite(vec)
            if bad.any():
                missing = [names[j] for j in np.where(bad)[0][:5]]
                raise ValueError(f"non-finite features: {missing}")

            rows.append(vec)
            crd.append((r, c))
            row_idx.append(i)
        except Exception as e:
            errors[i] = str(e)

    if not rows and not special:
        raise HTTPException(422, f"No points could be sampled: {errors}")

    probas = np.array([])
    X = np.empty((0, len(names)))
    C = np.empty((0, 2))
    if rows:
        X = np.vstack(rows)
        C = np.asarray(crd, dtype=np.float64)
        try:
            probas = predict_proba(model, C, X)
        except Exception as e:
            raise HTTPException(500, f"Prediction failed: {e}")

    results = [None] * len(req.points)
    for local_i, original_i in enumerate(row_idx):
        p = req.points[original_i]
        proba = float(probas[local_i])
        if not np.isfinite(proba):
            results[original_i] = {"lat": p["lat"], "lng": p["lng"], "error": "non-finite probability"}
            continue

        entry: Dict[str, Any] = {
            "lat": p["lat"],
            "lng": p["lng"],
            "in_domain": True,
            **_risk_payload(proba, req.event, model_id),
        }

        if req.explain:
            try:
                entry["top_factors"] = _feature_attributions(
                    model, C[local_i:local_i + 1], X[local_i:local_i + 1], names, top_k=5,
                )
            except Exception as e:
                logger.warning(f"Feature attribution failed at point {original_i}: {e}")
                entry["top_factors"] = []

        results[original_i] = entry

    for i, payload in special.items():
        p = req.points[i]
        results[i] = {"lat": p["lat"], "lng": p["lng"], **payload}

    for i, msg in errors.items():
        p = req.points[i]
        results[i] = {"lat": p["lat"], "lng": p["lng"], "error": msg}

    # <-- added
    try:
        save_outputs()
    except Exception as e:
        logger.warning(f"Backup failed after predict_batch: {e}")

    return {
        "model": model_id,
        "event": req.event,
        "count": len(results),
        "n_ok": len(row_idx) + len(special),
        "n_out_of_domain": len(special),
        "n_failed": len(errors),
        "results": results,
    }

@app.post(
    "/api/generate_susceptibility",
    dependencies=[Depends(require_key)],
)
def generate_susceptibility(req: GenerateRasterRequest):
    model_id = _resolve(req.event, req.model)

    try:
        with _RASTER_LOCK:
            raster, breaks, out_proba, out_classes = _build_susceptibility(model_id, req.event)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Raster prediction failed: {e}")

    # <-- added: persist risk_breaks_*.json + any non-.tif artifacts
    try:
        save_outputs()
    except Exception as e:
        logger.warning(f"Backup failed after generate_susceptibility: {e}")

    finite = raster[np.isfinite(raster)]
    flood_able = raster[np.isfinite(raster) & (raster > OUTSIDE_VALUE)]
    return {
        "model": model_id,
        "event": req.event,
        "probability_raster": str(out_proba),
        "risk_class_raster": str(out_classes),
        "risk_breaks": breaks,
        "shape": list(raster.shape),
        "valid_pixels": int(finite.size),
        "flood_able_pixels": int(flood_able.size),
        "probability_min": float(flood_able.min()) if flood_able.size else None,
        "probability_max": float(flood_able.max()) if flood_able.size else None,
        "probability_mean": float(flood_able.mean()) if flood_able.size else None,
    }


@app.get("/api/susceptibility/at")
async def susceptibility_at(lat: float, lng: float, model: str = DEFAULT_MODEL, event: str = "overall"):
    import pyproj
    import rasterio
    from rasterio.transform import rowcol
    from app.preprocessing.config import TARGET_CRS

    try:
        model_id = resolve_model(model)
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))

    tif = PHASE3_DIR / event / f"susceptibility_{model_id}.tif"
    if not tif.exists():
        raise HTTPException(404, "Run /api/generate_susceptibility first")

    transformer = pyproj.Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    x, y = transformer.transform(lng, lat)

    with rasterio.open(tif) as src:
        row, col = rowcol(src.transform, x, y)
        if not (0 <= row < src.height and 0 <= col < src.width):
            raise HTTPException(422, "Point outside raster extent")
        proba = float(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])

    if not np.isfinite(proba):
        raise HTTPException(422, "No data at that pixel (sea or river channel)")

    payload = {
        "lat": lat,
        "lng": lng,
        "model": model_id,
        "event": event,
        "in_domain": proba > OUTSIDE_VALUE,
        **_risk_payload(proba, event, model_id),
    }
    if proba <= OUTSIDE_VALUE:
        payload["note"] = (
            f"Outside flood-able terrain (HAND {HAND_MIN:.0f}-{HAND_MAX:.0f} m and "
            f"slope <= {SLOPE_MAX:.0f} deg required)"
        )

    # <-- added
    try:
        save_outputs()
    except Exception as e:
        logger.warning(f"Backup failed after susceptibility_at: {e}")

    return payload


@app.get(
    "/api/download/{file_type}",
    dependencies=[Depends(require_key)],
)
async def download_file(file_type: str):
    files = {
        "features": OUTPUT_DIR / "features.csv",
        "sample_points": OUTPUT_DIR / "sample_points/sample_points.csv",
        "scores": OUTPUT_DIR / "gwpca/scores.npy",
        "train_data": OUTPUT_DIR / "preprocessed/X_train.npy",
        "test_data": OUTPUT_DIR / "preprocessed/X_test.npy",
    }
    if file_type not in files:
        raise HTTPException(404, f"File type '{file_type}' not found")
    path = files[file_type]
    if not path.exists():
        raise HTTPException(404, f"File '{file_type}' not on disk")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_ready": bool(_visible_events()),
    }

@app.get("/api/raster/{event}/{model}")
async def get_raster(event: str, model: str):
    try:
        model_id = resolve_model(model)
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))

    # Events still training are not served until their rasters are built
    if event in _hidden_events() or event in {f"holdout_{h}" for h in _hidden_events()}:
        raise HTTPException(404, f"Event '{event}' is still training")

    path = PHASE3_DIR / event / f"susceptibility_{model_id}.tif"

    # Never rebuild mid-training: models on disk are half-written and would produce garbage
    rebuilt = False   # <-- added
    if (not _RETRAIN_LOCK.locked() and model_id == DEFAULT_MODEL
            and _raster_is_stale(event, model_id)):
        def _rebuild():
            with _RASTER_LOCK:
                if _raster_is_stale(event, model_id):   # another request may have built it
                    _build_susceptibility(model_id, event)
        try:
            await run_in_threadpool(_rebuild)
            rebuilt = True
        except Exception as e:
            if not path.exists():
                raise HTTPException(404, f"Raster for {event}/{model_id} could not be generated: {e}")
            logger.warning(f"Rebuild failed for {event}/{model_id}, serving existing raster: {e}")

    if not path.exists():
        raise HTTPException(404, f"Raster for {event}/{model_id} not generated yet")

    # <-- added: only persist if we actually regenerated the raster
    if rebuilt:
        try:
            save_outputs()
        except Exception as e:
            logger.warning(f"Backup failed after raster rebuild: {e}")

    breaks = _load_breaks(event, model_id)
    return FileResponse(
        path,
        media_type="image/tiff",
        headers={"X-Risk-Breaks": ",".join(f"{b:.6f}" for b in breaks)},
    )
    
    
@app.post("/api/events/rebuild/{event}", dependencies=[Depends(require_key)])
def rebuild_event(event: str, event_date: str):   # e.g. ?event_date=2024-07-12
    try:
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))

    register_dynamic_event(event, event_date)
    with _RASTER_LOCK:
        _build_susceptibility(DEFAULT_MODEL, event)

    try:
        save_outputs()
    except Exception as e:
        logger.warning(f"Backup failed after rebuild: {e}")

    return {"event": event, "status": "rebuilt"}


@app.post("/api/events/retrain/{event}", dependencies=[Depends(require_key)])
async def retrain_event(event: str, background_tasks: BackgroundTasks,
                        event_date: str, steps: str = "3"):
    try:
        safe_event(event)
    except ValueError as e:
        raise HTTPException(422, str(e))

    try:
        step_set = {int(s) for s in steps.split(",")}
        if not step_set <= {1, 2, 3}:
            raise ValueError
    except ValueError:
        raise HTTPException(422, "steps must be a comma list of 1, 2, 3")

    try:
        d = await run_in_threadpool(_ensure_incoming, event)
    except Exception as e:
        raise HTTPException(404, f"Event files not found in blob: {e}")

    _RETRAIN_STATUS[event] = "queued"
    _RETRAIN_LOGS[event] = []
    background_tasks.add_task(
        run_retraining_pipeline,
        str(d / "flood_map.tif"), str(d / "diff_db.tif"), str(d / "ndfi.tif"),
        event, event_date, step_set,
    )
    return {"event": event, "status": "queued", "steps": sorted(step_set)}


@app.post("/api/admin/backup", dependencies=[Depends(require_key)])
def backup_outputs():
    save_outputs()
    return {"status": "saved"}

@app.on_event("startup")
def _register_saved_events():
    if not supabase:
        return
    try:
        rows = supabase.table("flood_events").select("month,year,day").execute().data or []
        for r in rows:
            name = f"{MONTH_ABBR[r['month'] - 1]}_{r['year']}"
            if name not in FLOOD_EVENTS:
                register_dynamic_event(
                    name, date_cls(r["year"], r["month"], r["day"]).isoformat()
                )
    except Exception as e:
        logger.warning(f"Could not register saved events: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)