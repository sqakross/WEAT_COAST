"""WCCR Mobile V37 Geofence Policy."""
import json
import math
import os
import tempfile
from pathlib import Path
from threading import RLock
from flask import current_app

CONFIG_VERSION = 1
DEFAULT_POLICY = {
    "version": 1,
    "enabled": False,
    "latitude": None,
    "longitude": None,
    "radius_m": 100,
    "accuracy_max_m": 35,
}
_POLICY_LOCK = RLock()

class GeofencePolicyError(ValueError):
    pass

def _path():
    return Path(current_app.instance_path) / "mobile_geofence_policy_v37.json"

def _number(value, name, minimum, maximum):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise GeofencePolicyError("Invalid " + name)
    if not minimum <= value <= maximum:
        raise GeofencePolicyError(name + " outside allowed range")
    return float(value)

def validate_policy(values):
    if not isinstance(values, dict) or set(values) != set(DEFAULT_POLICY):
        raise GeofencePolicyError("Invalid policy structure")
    if type(values["version"]) is not int or values["version"] != 1:
        raise GeofencePolicyError("Unsupported version")
    if type(values["enabled"]) is not bool:
        raise GeofencePolicyError("Invalid enabled flag")
    radius = values["radius_m"]
    accuracy = values["accuracy_max_m"]
    if type(radius) is not int or not 25 <= radius <= 1000:
        raise GeofencePolicyError("Invalid radius")
    if type(accuracy) is not int or not 1 <= accuracy <= 100:
        raise GeofencePolicyError("Invalid GPS accuracy")
    lat, lon = values["latitude"], values["longitude"]
    if values["enabled"] and (lat is None or lon is None):
        raise GeofencePolicyError("Coordinates required")
    if lat is not None:
        lat = _number(lat, "latitude", -90, 90)
    if lon is not None:
        lon = _number(lon, "longitude", -180, 180)
    return {
        "version": 1, "enabled": values["enabled"],
        "latitude": lat, "longitude": lon,
        "radius_m": radius, "accuracy_max_m": accuracy
    }

def load_policy():
    path = _path()
    with _POLICY_LOCK:
        if not path.exists():
            return dict(DEFAULT_POLICY)
        try:
            return validate_policy(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            raise GeofencePolicyError("Stored policy is invalid") from exc

def save_policy(values):
    policy = validate_policy(values)
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _POLICY_LOCK:
        if path.exists():
            load_policy()
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=str(path.parent),
                prefix=".mobile_geofence_v37_", suffix=".tmp",
                delete=False
            ) as handle:
                temp_name = handle.name
                json.dump(policy, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
    return policy
