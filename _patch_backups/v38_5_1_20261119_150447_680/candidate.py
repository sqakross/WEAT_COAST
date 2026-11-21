"""WCCR V38.5.1 - Fail-closed server clock authorization.

Do not accept client-supplied authorization flags.
No production clock authorization until hardware proof is verified.
"""

import uuid


class ClockBridgeError(ValueError):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


def execute_verified_clock(
    conn, *,
    operation_id,
    user_id,
    device_id,
    action,
    signed_request_body,
    authorization=None,
    auto_lunch=False,
):
    if authorization is not None:
        raise ClockBridgeError(
            "Client authorization flags are forbidden"
        )

    if type(user_id) is not int or user_id <= 0:
        raise ClockBridgeError("Invalid employee", 400)

    if not isinstance(device_id, str) or not device_id:
        raise ClockBridgeError("Invalid device", 400)

    if action not in ("in", "out"):
        raise ClockBridgeError("Invalid action", 400)

    try:
        parsed = uuid.UUID(operation_id)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ClockBridgeError("Invalid operation ID", 400) from exc

    if parsed.version != 4 or str(parsed) != operation_id:
        raise ClockBridgeError("UUIDv4 operation ID required", 400)

    if not isinstance(signed_request_body, bytes):
        raise ClockBridgeError("Signed body required", 400)

    if not 0 < len(signed_request_body) <= 4096:
        raise ClockBridgeError("Invalid signed body", 400)

    if type(auto_lunch) is not bool:
        raise ClockBridgeError("Invalid lunch setting", 400)

    raise ClockBridgeError(
        "Hardware clock authorization not yet activated",
        503,
    )


def self_test():
    import sqlite3
    from unittest.mock import patch

    conn = sqlite3.connect(":memory:")
    kwargs = {
        "operation_id": str(uuid.uuid4()),
        "user_id": 17,
        "device_id": "test-device",
        "action": "in",
        "signed_request_body": b'{"action":"in"}',
        "auto_lunch": False,
    }

    try:
        for action in ("in", "out"):
            kwargs["action"] = action

            try:
                execute_verified_clock(
                    conn,
                    **kwargs,
                    authorization={
                        "session_verified": True,
                        "device_verified": True,
                        "hardware_key_verified": True,
                        "biometric_operation_verified": True,
                        "location_verified": True,
                        "employee_eligible": True,
                        "production_authorized": True,
                    },
                )
            except ClockBridgeError as exc:
                assert exc.status == 403
            else:
                raise AssertionError("Authorization bypass")

        print("PASS: Client authorization flags rejected")

        for action in ("in", "out"):
            kwargs["action"] = action

            try:
                execute_verified_clock(conn, **kwargs)
            except ClockBridgeError as exc:
                assert exc.status == 503
            else:
                raise AssertionError("Unverified operation accepted")

        print("PASS: Clock In blocked without hardware proof")
        print("PASS: Clock Out blocked without hardware proof")
        print("PASS: Isolated security tests")
        print("PRODUCTION DATABASE MODIFIED: NO")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()