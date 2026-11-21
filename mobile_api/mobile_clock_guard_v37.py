"""WCCR V37 mobile clock guard.

STAGED ONLY. No routes, no database writes.
"""

from mobile_api.geofence_policy_v37 import load_policy, validate_policy
from mobile_api.mobile_clock_geofence_v37 import (
    validate_clock_location,
    MobileClockGeofenceError,
)
from mobile_api.mobile_clock_security_v37 import (
    validate_request_metadata,
    canonical_clock_message,
    verify_clock_signature,
)


class MobileClockGuardError(ValueError):
    pass


def check_location(data, policy=None):
    if not isinstance(data, dict):
        raise MobileClockGuardError("Invalid request")

    if policy is None:
        policy = load_policy()

    try:
        policy = validate_policy(policy)
    except (ValueError, TypeError) as exc:
        raise MobileClockGuardError(
            "Invalid geofence configuration"
        ) from exc

    if policy["enabled"] is False:
        return {
            "status": "disabled",
            "allowed": False,
            "location_verified": False,
        }

    try:
        result = validate_clock_location(data, policy)
    except MobileClockGeofenceError as exc:
        raise MobileClockGuardError(str(exc)) from exc

    return {
        "status": "verified",
        "allowed": True,
        "location_verified": True,
        "distance_m": result["distance_m"],
        "accuracy_m": result["accuracy_m"],
        "radius_m": result["radius_m"],
    }


def check_signed_request(
    method, path, user_id, device_id,
    timestamp, nonce, token, body,
    algorithm, public_key, signature
):
    if not validate_request_metadata(
        timestamp, nonce, signature
    ):
        raise MobileClockGuardError(
            "Invalid request metadata"
        )

    try:
        message = canonical_clock_message(
            method, path, user_id, device_id,
            timestamp, nonce, token, body
        )
    except (ValueError, TypeError) as exc:
        raise MobileClockGuardError(
            "Invalid canonical request"
        ) from exc

    if not verify_clock_signature(
        algorithm, public_key, message, signature
    ):
        raise MobileClockGuardError(
            "Invalid device signature"
        )

    return {
        "signature_verified": True,
        "nonce": nonce,
        "request_hash": __import__("hashlib").sha256(
            message
        ).hexdigest(),
    }
