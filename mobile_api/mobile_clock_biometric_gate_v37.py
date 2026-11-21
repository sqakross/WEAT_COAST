"""WCCR V37 biometric authorization boundary - STAGED ONLY.

No Flask registration. No database access. No production activation.

A signed request from a registered device does not, by itself,
establish that biometric authentication occurred for this action.

This gate intentionally fails closed until a separately tested,
server-verifiable, per-action biometric proof protocol is integrated.
Do not replace this check with a client-provided boolean.
"""

class MobileBiometricGateError(PermissionError):
    def __init__(self, message="Biometric proof unavailable", status=403):
        super().__init__(message)
        self.status = status


CLIENT_ASSERTION_FIELDS = frozenset({
    "biometric_verified",
    "biometric_success",
    "biometric_passed",
    "face_id_verified",
    "fingerprint_verified",
    "device_authenticated",
    "verified_authorized",
    "verified_eligible",
})


def reject_client_authorization_flags(data):
    """Reject client attempts to assert trusted authorization state."""
    if type(data) is not dict:
        raise MobileBiometricGateError("Invalid request", 400)

    forbidden = CLIENT_ASSERTION_FIELDS.intersection(data)
    if forbidden:
        raise MobileBiometricGateError(
            "Client authorization assertions are forbidden", 400
        )
    return True


def require_biometric_proof(
    *, conn, user_id, device_id, action, operation_id,
    request_body, token, issued_at_ms, signature_b64
):
    """Verify action-bound signature using an active registered key.

    This does not establish hardware attestation by itself.
    Only a separately verified attestation flow may activate keys.
    """
    from mobile_api.mobile_clock_auth_registry_v37 import get_active_key
    from mobile_api.mobile_clock_auth_proof_v37 import (
        verify_proof, ClockAuthProofError
    )

    if type(user_id) is not int or user_id <= 0:
        raise MobileBiometricGateError("Invalid user", 400)
    if not isinstance(device_id, str) or not device_id:
        raise MobileBiometricGateError("Invalid device", 400)
    if action not in ("in", "out"):
        raise MobileBiometricGateError("Invalid action", 400)
    if not isinstance(operation_id, str) or not operation_id:
        raise MobileBiometricGateError("Invalid operation", 400)
    if type(request_body) is not bytes or not request_body:
        raise MobileBiometricGateError("Invalid request body", 400)
    if not isinstance(token, str) or not token:
        raise MobileBiometricGateError("Invalid session", 401)

    registered = get_active_key(
        conn, user_id=user_id, device_id=device_id
    )
    if registered is None:
        raise MobileBiometricGateError(
            "No active attested biometric key", 403
        )

    try:
        verify_proof(
            registered_public_key_b64=registered["public_key_b64"],
            signature_b64=signature_b64,
            user_id=user_id,
            action="Clock In" if action == "in" else "Clock Out",
            operation_id=operation_id,
            issued_at_ms=issued_at_ms,
            token=token,
        )
    except (ClockAuthProofError, TypeError, ValueError) as exc:
        raise MobileBiometricGateError(
            "Invalid biometric operation proof", 403
        ) from exc

    return True
