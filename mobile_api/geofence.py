"""WCCR single-site geofence validation.

Pure calculations only. No database or network access.
GPS authenticity must be verified separately.
"""
from dataclasses import dataclass
from math import asin, cos, isfinite, radians, sin, sqrt


class GeofenceError(ValueError):
    pass


@dataclass(frozen=True)
class GeofencePolicy:
    latitude: float
    longitude: float
    radius_m: float = 100.0
    max_accuracy_m: float = 35.0

    def __post_init__(self):
        for name, low, high in (
            ("latitude", -90, 90),
            ("longitude", -180, 180),
            ("radius_m", 1, 100000),
            ("max_accuracy_m", 1, 100000),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not low <= value <= high
            ):
                raise GeofenceError("Invalid geofence policy: " + name)


@dataclass(frozen=True)
class GeofenceResult:
    allowed: bool
    reason: str
    distance_m: float


def distance_m(lat1, lon1, lat2, lon2):
    a1, a2 = radians(lat1), radians(lat2)
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(a1) * cos(a2) * sin(dlon / 2) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 6371000.0 * 2 * asin(sqrt(a))


def verify_location(policy, latitude, longitude, accuracy_m):
    if not isinstance(policy, GeofencePolicy):
        raise GeofenceError("Geofence policy required")

    for name, value, low, high in (
        ("latitude", latitude, -90, 90),
        ("longitude", longitude, -180, 180),
        ("accuracy_m", accuracy_m, 0, 100000),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not low <= value <= high
        ):
            raise GeofenceError("Invalid " + name)

    distance = distance_m(
        policy.latitude, policy.longitude,
        latitude, longitude
    )

    if accuracy_m > policy.max_accuracy_m:
        return GeofenceResult(
            False, "GPS_ACCURACY_INSUFFICIENT", distance
        )

    # Conservative acceptance:
    # reported uncertainty must fit inside allowed radius.
    if distance + accuracy_m > policy.radius_m:
        return GeofenceResult(
            False, "LOCATION_NOT_CONFIRMED", distance
        )

    return GeofenceResult(True, "LOCATION_VERIFIED", distance)