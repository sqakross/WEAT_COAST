"""Strict request contracts for future WCCR mobile attendance API.

This module does not authenticate users, verify location,
or create attendance records.
"""
from dataclasses import dataclass
from math import isfinite
from uuid import UUID


class MobileValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ClockRequest:
    event_id: str
    action: str
    latitude: float
    longitude: float
    accuracy_m: float


def parse_clock_request(data):
    if not isinstance(data, dict):
        raise MobileValidationError("Invalid request")

    required = {
        "event_id", "action", "latitude",
        "longitude", "accuracy_m"
    }

    if set(data) != required:
        raise MobileValidationError("Invalid request fields")

    event_id = data["event_id"]
    if not isinstance(event_id, str):
        raise MobileValidationError("Invalid event ID")

    try:
        parsed = UUID(event_id)
    except (ValueError, AttributeError):
        raise MobileValidationError("Invalid event ID") from None

    if parsed.version != 4 or str(parsed) != event_id:
        raise MobileValidationError("UUIDv4 required")

    action = data["action"]
    if action not in ("clock_in", "clock_out"):
        raise MobileValidationError("Invalid action")

    def number(key, low, high):
        value = data[key]
        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise MobileValidationError("Invalid " + key)

        try:
            value = float(value)
        except (ValueError, OverflowError):
            raise MobileValidationError("Invalid " + key) from None

        if not isfinite(value) or not low <= value <= high:
            raise MobileValidationError("Invalid " + key)

        return value

    latitude = number("latitude", -90, 90)
    longitude = number("longitude", -180, 180)
    accuracy = number("accuracy_m", 0, 100000)

    return ClockRequest(
        event_id=str(parsed),
        action=action,
        latitude=latitude,
        longitude=longitude,
        accuracy_m=accuracy,
    )