"""Canonical fingerprint terminal attendance payload.

Validation only. Does not authenticate a terminal,
verify signatures, authorize attendance or write records.
"""

import json
import hmac

VERSION = 1
MAX_SIGNED_BYTES = 1024

ACTIONS = {
    "attendance.identify": "ATTENDANCE_IDENTIFY",
    "attendance.clock_in": "ATTENDANCE_CLOCK_IN",
    "attendance.clock_out": "ATTENDANCE_CLOCK_OUT",
}

MAX_SHIFT_ID = 9223372036854775807


class AttendancePayloadRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise AttendancePayloadRejected(
            "Attendance payload rejected"
        )


def normalize(action, payload):
    require(type(action) is str)
    require(action in ACTIONS)
    require(type(payload) is dict)

    fields = {"fingerprint_id"}

    if action == "attendance.clock_out":
        fields.add("expected_shift_id")

    require(set(payload) == fields)

    fingerprint_id = payload["fingerprint_id"]

    require(type(fingerprint_id) is int)
    require(1 <= fingerprint_id <= 65534)

    result = {
        "fingerprint_id": fingerprint_id,
    }

    if action == "attendance.clock_out":
        shift_id = payload["expected_shift_id"]

        require(type(shift_id) is int)
        require(1 <= shift_id <= MAX_SHIFT_ID)

        result["expected_shift_id"] = shift_id

    return result


def canonical_bytes(action, payload):
    normalized = normalize(action, payload)

    document = {
        "version": VERSION,
        "action": action,
        "payload": normalized,
    }

    return json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def reject_duplicates(pairs):
    result = {}

    for key, value in pairs:
        require(key not in result)
        result[key] = value

    return result


def reject_constant(value):
    raise AttendancePayloadRejected(
        "Invalid JSON constant"
    )


def decode_signed(action, raw):
    require(type(action) is str)
    require(action in ACTIONS)
    require(type(raw) is bytes)
    require(0 < len(raw) <= MAX_SIGNED_BYTES)

    try:
        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )

    except (
        ValueError,
        UnicodeError,
        RecursionError,
    ) as exc:
        raise AttendancePayloadRejected(
            "Invalid signed attendance document"
        ) from exc

    require(type(document) is dict)

    require(
        set(document) == {
            "version",
            "action",
            "payload",
        }
    )

    require(type(document["version"]) is int)
    require(document["version"] == VERSION)
    require(document["action"] == action)

    payload = normalize(
        action,
        document["payload"],
    )

    require(
        hmac.compare_digest(
            raw,
            canonical_bytes(action, payload),
        )
    )

    return payload
