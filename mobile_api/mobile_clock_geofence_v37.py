"""WCCR V37 Mobile Clock Geofence.

STAGED ONLY. No routes and no database writes.
"""

import math
from mobile_api.geofence_policy_v37 import load_policy


class MobileClockGeofenceError(ValueError):
    pass


def _number(value, minimum, maximum, name):
    if type(value) not in (int, float):
        raise MobileClockGeofenceError("Invalid " + name)

    if not math.isfinite(value):
        raise MobileClockGeofenceError("Invalid " + name)

    if not minimum <= value <= maximum:
        raise MobileClockGeofenceError(name + " out of range")

    return float(value)


def distance_m(lat1, lon1, lat2, lon2):
    lat1 = _number(lat1, -90, 90, "latitude")
    lat2 = _number(lat2, -90, 90, "latitude")
    lon1 = _number(lon1, -180, 180, "longitude")
    lon2 = _number(lon2, -180, 180, "longitude")

    radius = 6371000.0

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2)
        * math.sin(dl / 2) ** 2
    )

    a = max(0.0, min(1.0, a))
    return radius * 2 * math.asin(math.sqrt(a))


def validate_clock_location(data, policy=None):
    if not isinstance(data, dict):
        raise MobileClockGeofenceError("Invalid location request")

    if policy is None:
        policy = load_policy()

    if not isinstance(policy, dict):
        raise MobileClockGeofenceError("Invalid geofence policy")

    if policy.get("enabled") is not True:
        raise MobileClockGeofenceError(
            "Mobile geofence is not configured or enabled"
        )

    latitude = _number(
        data.get("latitude"), -90, 90, "latitude"
    )
    longitude = _number(
        data.get("longitude"), -180, 180, "longitude"
    )
    accuracy = _number(
        data.get("accuracy_m"), 0, 10000, "accuracy"
    )

    if accuracy <= 0:
        raise MobileClockGeofenceError("Invalid GPS accuracy")

    allowed_accuracy = _number(
        policy.get("accuracy_max_m"), 1, 100, "policy accuracy"
    )

    if accuracy > allowed_accuracy:
        raise MobileClockGeofenceError(
            "GPS accuracy insufficient"
        )

    center_lat = _number(
        policy.get("latitude"), -90, 90, "center latitude"
    )
    center_lon = _number(
        policy.get("longitude"), -180, 180, "center longitude"
    )
    radius = _number(
        policy.get("radius_m"), 25, 1000, "radius"
    )

    distance = distance_m(
        latitude, longitude, center_lat, center_lon
    )

    if distance + accuracy > radius:
        raise MobileClockGeofenceError(
            "Outside permitted work location"
        )

    return {
        "allowed": True,
        "distance_m": round(distance, 2),
        "accuracy_m": accuracy,
        "radius_m": radius,
    }
