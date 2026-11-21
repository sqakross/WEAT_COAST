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


def require_biometric_proof(*, user_id, device_id, action,
                            operation_id, request_body):
    """Fail closed until server-verifiable action-bound proof exists.

    A biometric prompt result, Android-supplied boolean, or ordinary
    device signature must never satisfy this function by itself.
    """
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

    raise MobileBiometricGateError(
        "Server-verifiable biometric proof not yet integrated", 403
    )
