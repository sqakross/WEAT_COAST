"""Canonical WCCR enrollment payload V1.

Payload validation and canonical encoding only.
Does not authenticate requests or establish scanner evidence.
"""

import hashlib
import json


class EnrollmentPayloadRejected(ValueError):
    pass


ACTIONS = frozenset((
    "enrollment.get",
    "enrollment.confirm",
    "enrollment.recovery",
))


RECOVERY_REASONS = frozenset((
    "scanner_disconnected",
    "scanner_id_occupied",
    "scanner_operation_failed",
    "confirmation_uncertain",
    "enrollment_interrupted",
))


def require(condition):

    if not condition:
        raise EnrollmentPayloadRejected(
            "Invalid enrollment payload"
        )


def valid_id(value):

    return (
        type(value) is int
        and 1 <= value <= 2147483647
    )


def normalize(action, payload):

    require(
        type(action) is str
        and action in ACTIONS
    )

    require(type(payload) is dict)

    if action == "enrollment.get":

        require(not payload)
        return {}

    if action == "enrollment.confirm":

        require(
            set(payload) == {
                "binding_id",
                "fingerprint_id",
                "scanner_result"
            }
        )

        require(valid_id(payload["binding_id"]))
        require(valid_id(payload["fingerprint_id"]))

        result = payload["scanner_result"]

        require(type(result) is dict)

        require(
            set(result) == {
                "empty_before",
                "enroll_ack",
                "occupied_after"
            }
        )

        for key in (
            "empty_before",
            "enroll_ack",
            "occupied_after"
        ):
            require(result[key] is True)

        return {
            "binding_id": payload["binding_id"],
            "fingerprint_id": payload["fingerprint_id"],
            "scanner_result": {
                "empty_before": True,
                "enroll_ack": True,
                "occupied_after": True
            }
        }

    require(
        set(payload) == {
            "binding_id",
            "reason"
        }
    )

    require(valid_id(payload["binding_id"]))

    require(
        type(payload["reason"]) is str
        and payload["reason"] in RECOVERY_REASONS
    )

    return {
        "binding_id": payload["binding_id"],
        "reason": payload["reason"]
    }


def canonical_bytes(action, payload):

    document = {
        "version": 1,
        "action": action,
        "payload": normalize(action, payload)
    }

    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False
    ).encode("ascii")

    require(len(encoded) <= 1024)

    return encoded


def payload_sha256(action, payload):

    return hashlib.sha256(
        canonical_bytes(action, payload)
    ).hexdigest()
