"""WCCR V37 staged warehouse-only offline clock guard.

Fail closed: policy must be explicitly enabled.
This is server-side validation of claimed location data,
NOT proof of physical presence or biometric authentication.

The caller must independently verify cryptographic signatures,
device enrollment, biometric authorization, event freshness,
and trusted location evidence before accepting attendance.
No Flask routes or production database writes.
"""

from mobile_api.mobile_clock_offline_v37 import (
    validate_event,
    validate_batch,
    OfflineClockError,
)
from mobile_api.mobile_clock_guard_v37 import check_location


class OfflineWarehouseError(ValueError):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


def _check_warehouse(event, policy):
    if not isinstance(policy, dict):
        raise OfflineWarehouseError(
            "Warehouse geofence policy unavailable"
        )

    if policy.get("enabled") is not True:
        raise OfflineWarehouseError(
            "Warehouse geofence is disabled"
        )

    location = {
        "latitude": event["latitude"],
        "longitude": event["longitude"],
        "accuracy_m": event["accuracy_m"],
    }

    try:
        decision = check_location(location, policy=policy)
    except Exception as exc:
        raise OfflineWarehouseError(
            "Warehouse location verification failed"
        ) from exc

    if (
        not isinstance(decision, dict)
        or decision.get("allowed") is not True
    ):
        raise OfflineWarehouseError(
            "Clock action outside permitted warehouse area"
        )

    return decision


def validate_warehouse_event(
    event, *,
    policy,
    received_at=None,
):
    """Validate offline format and claimed warehouse location.

    This function is not an authorization decision by itself.
    """
    validated = validate_event(
        event, received_at=received_at
    )

    location = _check_warehouse(
        validated["normalized"], policy
    )

    return {
        "operation_id": validated["operation_id"],
        "action": validated["action"],
        "device_id": validated["device_id"],
        "recorded_at": validated["recorded_at"],
        "payload_hash": validated["payload_hash"],
        "location": location,
        "warehouse_claim_valid": True,
        "physical_presence_verified": False,
        "biometric_verified": False,
        "device_signature_verified": False,
        "authorized_for_attendance": False,
    }


def validate_warehouse_batch(
    events, *,
    policy,
    received_at=None,
):
    """Reject entire batch if any event fails geofence."""
    validated = validate_batch(
        events, received_at=received_at
    )

    results = []

    for event, item in zip(events, validated):
        location = _check_warehouse(
            item["normalized"], policy
        )

        results.append({
            "operation_id": item["operation_id"],
            "action": item["action"],
            "device_id": item["device_id"],
            "recorded_at": item["recorded_at"],
            "payload_hash": item["payload_hash"],
            "location": location,
            "warehouse_claim_valid": True,
            "physical_presence_verified": False,
            "biometric_verified": False,
            "device_signature_verified": False,
            "authorized_for_attendance": False,
        })

    return results
