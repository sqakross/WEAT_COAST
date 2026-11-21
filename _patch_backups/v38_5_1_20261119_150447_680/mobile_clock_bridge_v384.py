"""WCCR V38.4 - Fail-closed mobile clock bridge.

No Flask routes. No automatic production activation.
The caller must provide independently verified authorization.
"""

import hashlib
import json
import uuid

from mobile_api.mobile_clock_shift_adapter_v37 import (
    execute_mobile_shift,
    MobileShiftError,
)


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
    authorization,
    auto_lunch=False,
):
    """Execute only after every security gate has been verified."""

    if not isinstance(authorization, dict):
        raise ClockBridgeError("Authorization missing")

    required = (
        "session_verified",
        "device_verified",
        "hardware_key_verified",
        "biometric_operation_verified",
        "location_verified",
        "employee_eligible",
    )

    if any(authorization.get(key) is not True for key in required):
        raise ClockBridgeError("Clock authorization incomplete")

    if authorization.get("production_authorized") is not True:
        raise ClockBridgeError("Production authorization disabled")

    if type(user_id) is not int or user_id < 1:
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
        raise ClockBridgeError("Signed request body required", 400)

    if not signed_request_body or len(signed_request_body) > 4096:
        raise ClockBridgeError("Invalid signed body", 400)

    if not conn.in_transaction:
        raise ClockBridgeError("Atomic transaction required", 500)

    request_hash = hashlib.sha256(signed_request_body).hexdigest()

    return execute_mobile_shift(
        conn,
        operation_id=operation_id,
        user_id=user_id,
        device_id=device_id,
        action=action,
        request_hash=request_hash,
        auto_lunch=auto_lunch,
    )


def self_test():
    import sqlite3
    from unittest.mock import patch

    conn = sqlite3.connect(":memory:", isolation_level=None)

    try:
        operation_id = str(uuid.uuid4())

        kwargs = {
            "operation_id": operation_id,
            "user_id": 17,
            "device_id": "test-device",
            "action": "in",
            "signed_request_body": b'{"action":"in"}',
            "authorization": {},
            "auto_lunch": False,
        }

        try:
            execute_verified_clock(conn, **kwargs)
        except ClockBridgeError:
            print("PASS: Missing authorization rejected")
        else:
            raise AssertionError("Authorization bypass")

        kwargs["authorization"] = {
            "session_verified": True,
            "device_verified": True,
            "hardware_key_verified": True,
            "biometric_operation_verified": True,
            "location_verified": True,
            "employee_eligible": True,
            "production_authorized": False,
        }

        try:
            execute_verified_clock(conn, **kwargs)
        except ClockBridgeError:
            print("PASS: Production disabled by default")
        else:
            raise AssertionError("Production gate bypass")

        kwargs["authorization"]["production_authorized"] = True

        try:
            execute_verified_clock(conn, **kwargs)
        except ClockBridgeError:
            print("PASS: Missing transaction rejected")
        else:
            raise AssertionError("Transaction requirement bypass")

        with patch(
            __name__ + ".execute_mobile_shift",
            return_value={"success": True, "action": "in"},
        ) as mocked:
            conn.execute("BEGIN IMMEDIATE")
            result = execute_verified_clock(conn, **kwargs)
            conn.rollback()

            assert result["success"] is True
            assert mocked.call_count == 1

        print("PASS: Authorized transaction reaches adapter")
        print("PASS: Isolated tests")
        print("PRODUCTION DATABASE MODIFIED: NO")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()