"""WCCR V37 staged offline event validation.

This module does not authorize or write attendance.
The server must independently verify device signature,
active session, biometrics policy and geofence evidence.

Device time is untrusted. Validation limits are safety
checks, not proof of the real event time.
"""

import hashlib
import json
import uuid
from datetime import datetime, timezone, timedelta

MAX_OFFLINE_SECONDS = 86400
MAX_FUTURE_SECONDS = 90
MAX_BATCH = 100


class OfflineClockError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def parse_utc(value):
    if not isinstance(value, str) or len(value) > 64:
        raise OfflineClockError("Invalid event timestamp")
    try:
        result = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise OfflineClockError(
            "Invalid event timestamp"
        ) from exc
    if result.tzinfo is None:
        raise OfflineClockError(
            "Timezone offset required"
        )
    return result.astimezone(timezone.utc)


def normalize_operation_id(value):
    if not isinstance(value, str):
        raise OfflineClockError("Invalid operation ID")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as exc:
        raise OfflineClockError(
            "Invalid operation ID"
        ) from exc
    if str(parsed) != value.lower():
        raise OfflineClockError(
            "Noncanonical operation ID"
        )
    return str(parsed)


def validate_event(event, received_at=None):
    if not isinstance(event, dict):
        raise OfflineClockError("Invalid event")

    required = {
        "operation_id", "action", "recorded_at",
        "device_id", "latitude", "longitude",
        "accuracy_m",
    }

    if set(event) != required:
        raise OfflineClockError(
            "Unexpected or missing event fields"
        )

    operation_id = normalize_operation_id(
        event["operation_id"]
    )

    action = event["action"]
    if action not in ("in", "out"):
        raise OfflineClockError("Invalid clock action")

    device_id = event["device_id"]
    if (
        not isinstance(device_id, str)
        or not 1 <= len(device_id) <= 128
    ):
        raise OfflineClockError("Invalid device ID")

    for name, minimum, maximum in (
        ("latitude", -90, 90),
        ("longitude", -180, 180),
        ("accuracy_m", 0, 10000),
    ):
        value = event[name]
        if (
            type(value) not in (int, float)
            or not minimum <= value <= maximum
        ):
            raise OfflineClockError(
                "Invalid " + name
            )

    recorded = parse_utc(event["recorded_at"])

    if received_at is None:
        received_at = datetime.now(timezone.utc)

    if (
        not isinstance(received_at, datetime)
        or received_at.tzinfo is None
    ):
        raise OfflineClockError(
            "Invalid server timestamp"
        )

    received = received_at.astimezone(timezone.utc)
    age = (received - recorded).total_seconds()

    if age < -MAX_FUTURE_SECONDS:
        raise OfflineClockError(
            "Event timestamp is in the future", 409
        )

    if age > MAX_OFFLINE_SECONDS:
        raise OfflineClockError(
            "Offline event exceeds allowed age", 409
        )

    normalized = {
        "operation_id": operation_id,
        "action": action,
        "recorded_at": recorded.isoformat(),
        "device_id": device_id,
        "latitude": event["latitude"],
        "longitude": event["longitude"],
        "accuracy_m": event["accuracy_m"],
    }

    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return {
        "operation_id": operation_id,
        "action": action,
        "device_id": device_id,
        "recorded_at": recorded,
        "age_seconds": age,
        "payload_hash": hashlib.sha256(
            canonical
        ).hexdigest(),
        "normalized": normalized,
    }


def validate_batch(events, received_at=None):
    if (
        not isinstance(events, list)
        or not 1 <= len(events) <= MAX_BATCH
    ):
        raise OfflineClockError(
            "Invalid offline batch size"
        )

    if received_at is None:
        received_at = datetime.now(timezone.utc)

    results = []
    seen = set()
    last_time = None
    last_action = None
    device = None

    for event in events:
        result = validate_event(
            event, received_at=received_at
        )

        operation_id = result["operation_id"]

        if operation_id in seen:
            raise OfflineClockError(
                "Duplicate operation in batch", 409
            )

        if (
            device is not None
            and result["device_id"] != device
        ):
            raise OfflineClockError(
                "Mixed devices in batch", 409
            )

        if (
            last_time is not None
            and result["recorded_at"] < last_time
        ):
            raise OfflineClockError(
                "Events out of chronological order", 409
            )

        if (
            last_action is not None
            and result["action"] == last_action
        ):
            raise OfflineClockError(
                "Repeated action in batch", 409
            )

        seen.add(operation_id)
        device = result["device_id"]
        last_time = result["recorded_at"]
        last_action = result["action"]
        results.append(result)

    return results
