"""
Predict flood susceptibility at a point by loading the saved model directly
(no API server, no curl). Mirrors the logic of POST /api/predict/point.

Save as backend/predict_point_local.py and run from the backend/ folder so the
relative paths (outputs/phase2, outputs/phase3) and the `app` package resolve:

    python predict_point_local.py --lat 6.9214 --lng 122.0790
    python predict_point_local.py --lat 6.9214 --lng 122.0790 --model m5 --event overall
    python predict_point_local.py --lat 6.9214 --lng 122.0790 --no-explain
    python predict_point_local.py --lat 6.9214 --lng 122.0790 --model m5 --event overall --threshold 0.6

Or import it:

    from predict_point_local import predict_point
    result = predict_point(6.9214, 122.0790, model="m4", event="overall")
    result["probability"]       # 0.63   -> raw flood chance (0..1)
    result["probability_pct"]   # 63.0   -> flood chance in percent
    result["flood_class"]       # 1      -> 1 = flood, 0 = no flood
    result["confidence_pct"]    # 63.0   -> confidence in the called class
    result["risk_class"]        # "High Risk"
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.models.suite_registry import (
    DEFAULT_MODEL,
    PHASE2_DIR,
    PHASE3_DIR,
    load_model,
    model_path,
    predict_proba,
    resolve_model,
    safe_event,
    suite_features,
)
from app.models.feature_engineering import build_feature_matrix
from app.models.feature_service import sample_raw_features, pixel_at
from app.models.raster_predict import (
    HAND_MIN,
    HAND_MAX,
    SLOPE_MAX,
    CHANNEL_BUFFER_M,
    OUTSIDE_VALUE,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Risk classification (same breaks the API uses: per event + model)
# ---------------------------------------------------------------------------
DEFAULT_BREAKS = [0.40, 0.55, 0.70]

# Binary cut-off for P(flood_label = 1) -> flood_class in {0, 1}
FLOOD_THRESHOLD = 0.5

RISK_LEVELS = [
    {"index": 0, "label": "Low Risk",       "color": "#91bfdb"},
    {"index": 1, "label": "Medium Risk",    "color": "#fee090"},
    {"index": 2, "label": "High Risk",      "color": "#fc8d59"},
    {"index": 3, "label": "Very High Risk", "color": "#d73027"},
]


def _load_breaks(event: str, model: str) -> List[float]:
    path = PHASE3_DIR / event / f"risk_breaks_{model}.json"
    try:
        b = [float(x) for x in json.loads(path.read_text())["breaks"]]
        if len(b) != 3:
            raise ValueError(f"expected 3 breaks, got {len(b)}")
        return b
    except FileNotFoundError:
        logger.warning(f"{path} not found; using default breaks {DEFAULT_BREAKS}")
    except Exception as e:
        logger.warning(f"Could not read {path}: {e}; using default breaks")
    return list(DEFAULT_BREAKS)


def _risk_payload(p: float, event: str, model: str,
                  threshold: float = FLOOD_THRESHOLD) -> Dict[str, Any]:
    p = float(np.clip(p, 0.0, 1.0))
    idx = int(np.digitize(p, _load_breaks(event, model), right=False))
    r = RISK_LEVELS[idx]

    flood_class = int(p >= threshold)
    probability_pct = round(100.0 * p, 2)
    # confidence in the called class:
    #   flood   -> chance of flooding (= p)
    #   noflood -> chance of NOT flooding (= 1 - p)
    confidence_pct = round(100.0 * (p if flood_class == 1 else (1.0 - p)), 2)

    return {
        "probability": p,
        "probability_pct": probability_pct,   # 0..100, raw flood chance
        "flood_class": flood_class,           # 0 = no flood, 1 = flood
        "confidence_pct": confidence_pct,     # 0..100, confidence in flood_class
        "risk_class": r["label"],
        "risk_index": r["index"],
        "color": r["color"],
    }


# ---------------------------------------------------------------------------
# Flood-able terrain gating (same rules as the API)
# ---------------------------------------------------------------------------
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


def _special_payload(kind: str, note: str, event: str, model: str,
                     threshold: float = FLOOD_THRESHOLD) -> Dict[str, Any]:
    if kind == "channel":
        return {
            "probability": None,
            "probability_pct": None,
            "flood_class": None,
            "confidence_pct": None,
            "risk_class": "River channel",
            "risk_index": -1,
            "color": "#4575b4",
            "in_domain": False,
            "note": note,
        }
    # outside flood-able terrain -> definitively not flooded
    payload = _risk_payload(OUTSIDE_VALUE, event, model, threshold=threshold)
    payload.update({
        "probability_pct": round(100.0 * OUTSIDE_VALUE, 2),
        "flood_class": 0,
        "confidence_pct": round(100.0 * (1.0 - OUTSIDE_VALUE), 2),
        "in_domain": False,
        "note": note,
    })
    return payload


# ---------------------------------------------------------------------------
# Feature attribution (ablate each feature to its dataset mean, re-predict)
# ---------------------------------------------------------------------------
_BASELINE: Optional[np.ndarray] = None


def _baseline(names: List[str]) -> np.ndarray:
    global _BASELINE
    if _BASELINE is None or len(_BASELINE) != len(names):
        try:
            df = pd.read_csv(PHASE2_DIR / "full_dataset_engineered.csv")
            _BASELINE = df[names].mean().to_numpy(dtype=np.float64)
        except Exception as e:
            logger.warning(f"Could not compute attribution baseline ({e}); using 0.0")
            _BASELINE = np.zeros(len(names), dtype=np.float64)
    return _BASELINE


def _feature_attributions(model, coords: np.ndarray, x: np.ndarray,
                          names: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    k = min(len(names), x.shape[1])
    base = _baseline(names)

    X = np.repeat(x, k + 1, axis=0)  # row 0 = original, row i+1 = feature i ablated
    for i in range(k):
        X[i + 1, i] = base[i]
    p = predict_proba(model, np.repeat(coords, k + 1, axis=0), X)

    out = []
    for i in range(k):
        c = float(p[0] - p[i + 1])
        if np.isfinite(c):
            out.append({
                "feature": names[i],
                "contribution": c,
                "direction": "increases" if c > 0 else "decreases",
            })
    out.sort(key=lambda c: abs(c["contribution"]), reverse=True)
    return out[:top_k]


# ---------------------------------------------------------------------------
# Main prediction function (same steps as predict_point in main.py)
# ---------------------------------------------------------------------------
def predict_point(lat: float, lng: float,
                  model: str = DEFAULT_MODEL,
                  event: str = "overall",
                  features: Optional[Dict[str, float]] = None,
                  explain: bool = True,
                  threshold: float = FLOOD_THRESHOLD) -> Dict[str, Any]:
    # 1. Resolve and load the saved model (outputs/phase3/<event>/<model>.pkl)
    model_id = resolve_model(model)
    safe_event(event)
    path = model_path(event, model_id)
    if not path.exists():
        raise FileNotFoundError(f"Model '{model_id}' for event '{event}' not found at {path}")
    mdl = load_model(event, model_id)
    names = suite_features()

    # 2. Convert lat/lng to a grid cell (row, col): the coords the model expects
    try:
        row, col = pixel_at(lat, lng)
    except Exception as e:
        raise ValueError(f"Point is outside the model grid: {e}")
    coords = np.array([[row, col]], dtype=np.float64)

    # 3. Get the feature vector
    base_info = {"lat": lat, "lng": lng, "model": model_id, "event": event,
                 "grid_cell": {"row": int(row), "col": int(col)}}

    if features is not None:
        missing = [k for k in names if k not in features]
        if missing:
            raise ValueError(
                f"Provided features are missing required keys: {missing[:5]}"
                + ("..." if len(missing) > 5 else "")
            )
        x = np.array([[float(features[k]) for k in names]], dtype=np.float32)
        raw = None
    else:
        raw = sample_raw_features(lat, lng)

        kind, note = _domain_check(raw)
        if kind is not None:
            return {**base_info, "raw_features": raw,
                    **_special_payload(kind, note, event, model_id,
                                       threshold=threshold)}

        vec = build_feature_matrix(raw, names)
        x = np.asarray(vec, dtype=np.float32).reshape(1, -1)

    # 4. Predict the probability with the model itself
    proba = float(predict_proba(mdl, coords, x)[0])
    if not np.isfinite(proba):
        raise RuntimeError(
            "Model returned a non-finite probability. Likely NaN/Inf in the "
            "feature vector; check the aligned rasters at this point."
        )

    # 5. Classify the risk with the saved quantile breaks (also emits flood_class,
    #    probability_pct and confidence_pct)
    result = {**base_info, "in_domain": True,
              **_risk_payload(proba, event, model_id, threshold=threshold)}
    if raw is not None:
        result["raw_features"] = raw

    # 6. Optional: top contributing features
    if explain:
        try:
            result["top_factors"] = _feature_attributions(mdl, coords, x, names, top_k=5)
        except Exception as e:
            logger.warning(f"Feature attribution failed: {e}")
            result["top_factors"] = []

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _to_jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serializable: {type(o)}")


def main():
    ap = argparse.ArgumentParser(description="Predict flood susceptibility at a point using the saved model.")
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lng", type=float, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="m1..m6 or full id (default: %(default)s)")
    ap.add_argument("--event", default="overall",
                    help="overall, oct_2022, jan_2023, jul_2024, ... (default: %(default)s)")
    ap.add_argument("--features-json", default=None,
                    help="Path to a JSON file of feature values to use instead of the raster lookup")
    ap.add_argument("--no-explain", action="store_true", help="Skip the top-factors step")
    ap.add_argument("--threshold", type=float, default=FLOOD_THRESHOLD,
                    help="probability cut-off for flood_class (default: %(default)s)")
    args = ap.parse_args()

    feats = None
    if args.features_json:
        feats = json.loads(Path(args.features_json).read_text())

    result = predict_point(args.lat, args.lng, model=args.model, event=args.event,
                           features=feats, explain=not args.no_explain,
                           threshold=args.threshold)

    print(json.dumps(result, indent=2, default=_to_jsonable))

    if result.get("probability") is not None:
        fc = result["flood_class"]
        label = "FLOOD" if fc == 1 else "NO FLOOD"
        print(f"\n{result['risk_class']}  (probability w= {result['probability']:.4f})")
        print(f"  flood_class   = {fc}  ({label})")
        print(f"  probability   = {result['probability_pct']:.2f} % chance of flooding")
        print(f"  confidence    = {result['confidence_pct']:.2f} % in '{label}' call")
        print(f"  threshold     = {args.threshold}")
        for f in result.get("top_factors", []):
            print(f"  {f['feature']:<28} {f['direction']:<10} {f['contribution']:+.4f}")
    else:
        print(f"\n{result.get('risk_class')}: {result.get('note')}")


if __name__ == "__main__":
    main()