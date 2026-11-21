"""WCCR V38.5 - Server-only clock authorization boundary.

Production clock operations are deliberately unavailable until
a verified, attested, per-operation hardware signature is integrated.
Never accept authorization flags supplied by an HTTP client.
"""

import hashlib
import uuid

from mobile_api.mobile_clock_shift_adapter_v37 import (
    execute_mobile_shift,
)


class ClockBridgeError(ValueError):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


class _ServerClockPermit:
    __slots__ = (
        "_operation_id",
        "_user_id",
        "_device_id",
        "_action",
        "_request_hash",
    )

    def __init__(self, *args, **kwargs):
        raise ClockBridgeError(
            "Direct construction of clock permits is forbidden"
        )


def _issue_server_clock_permit(*args, **kwargs):
    """No permit issuer until hardware authorization is complete."""
    raise ClockBridgeError(
        "Verified hardware authorization is not yet available",
        503,
    )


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
    """Fail closed: no client-controlled authorization accepted."""

    if authorization is not None:
        raise ClockBridgeError(
            "Client-provided authorization is forbidden"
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
        raise ClockBridgeError(
            "Invalid operation ID", 400
        ) from exc

    if parsed.version != 4 or str(parsed) != operation_id:
        raise ClockBridgeError(
            "UUIDv4 operation ID required", 400
        )

    if not isinstance(signed_request_body, bytes):
        raise ClockBridgeError(
            "Signed request body required", 400
        )

    if not 0 < len(signed_request_body) <= 4096:
        raise ClockBridgeError(
            "Invalid signed request body", 400
        )

    if type(auto_lunch) is not bool:
        raise ClockBridgeError(
            "Invalid lunch setting", 400
        )

    # Never reach attendance writes without a server-issued
    # authorization permit. The issuer currently fails closed.
    _issue_server_clock_permit(
        operation_id=operation_id,
        user_id=user_id,
        device_id=device_id,
        action=action,
        request_hash=hashlib.sha256(
            signed_request_body
        ).hexdigest(),
    )

    raise ClockBridgeError(
        "Clock authorization unavailable", 503
    )


def self_test():
    import sqlite3
    from unittest.mock import patch

    conn = sqlite3.connect(":memory:")
    operation_id = str(uuid.uuid4())

    kwargs = {
        "operation_id": operation_id,
        "user_id": 17,
        "device_id": "test-device",
        "action": "in",
        "signed_request_body": b'{"action":"in"}',
        "auto_lunch": False,
    }

    try:
        with patch(
            __name__ + ".execute_mobile_shift"
        ) as adapter:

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
                except ClockBridgeError:
                    pass
                else:
                    raise AssertionError(
                        "Client authorization bypass"
                    )

            print("PASS: Client authorization rejected")

            for action in ("in", "out"):
                kwargs["action"] = action

                try:
                    execute_verified_clock(conn, **kwargs)
                except ClockBridgeError as exc:
                    assert exc.status == 503
                else:
                    raise AssertionError(
                        "Unverified clock operation accepted"
                    )

            print("PASS: Unverified Clock In rejected")
            print("PASS: Unverified Clock Out rejected")

            try:
                _ServerClockPermit()
            except ClockBridgeError:
                print("PASS: Direct permit creation rejected")
            else:
                raise AssertionError(
                    "Direct permit creation accepted"
                )

            adapter.assert_not_called()
            print("PASS: Attendance adapter never invoked")

        print("DATABASE MODIFIED: NO")
        print("CLOCK ROUTES ACTIVATED: NO")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()