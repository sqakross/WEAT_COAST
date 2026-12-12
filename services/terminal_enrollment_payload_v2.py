"""Canonical WCCR enrollment payload V2.

Validation and deterministic encoding only.
Authentication belongs to the guarded session API.
"""

import hashlib
import json
import re

from services.terminal_enrollment_payload_v1 import (
    ACTIONS,
    RECOVERY_REASONS,
    EnrollmentPayloadRejected,
    normalize as normalize_v1,
    require,
)

from services.terminal_enrollment_allocator_v1 import (
    validate_inventory,
    validate_id,
    ScannerInventoryRejected,
)

VERSION = 2
MAX_INVENTORY_IDS = 256
MAX_CANONICAL_BYTES = 3072

NONCE_PATTERN = re.compile(r"[0-9a-f]{64}")


def validate_nonce(value):
    require(
        type(value) is str
        and NONCE_PATTERN.fullmatch(value) is not None
    )
    return value


def normalize(action, payload):

    require(
        type(action) is str
        and action in ACTIONS
    )

    require(type(payload) is dict)

    if action == "enrollment.get":

        # WCCR_ADDRESSED_RECOVERY_GET_V1
        require(
            set(payload) in (
                {"physical_inventory"},
                {
                    "physical_inventory",
                    "recovery_binding_id"
                }
            )
        )

        if "recovery_binding_id" in payload:
            binding_id = payload["recovery_binding_id"]

            require(
                type(binding_id) is int
                and 1 <= binding_id <= 9223372036854775807
            )

        inventory = payload["physical_inventory"]

        require(type(inventory) is list)
        require(len(inventory) <= MAX_INVENTORY_IDS)

        try:
            occupied = validate_inventory(inventory)
        except ScannerInventoryRejected as exc:
            raise EnrollmentPayloadRejected(
                "Invalid physical inventory"
            ) from exc

        result = {
            "physical_inventory": sorted(occupied)
        }

        if "recovery_binding_id" in payload:
            result["recovery_binding_id"] = (
                payload["recovery_binding_id"]
            )

        return result

    if action == "enrollment.confirm":

        require(
            set(payload) == {
                "binding_id",
                "nonce",
                "fingerprint_id",
                "scanner_result"
            }
        )

        nonce = validate_nonce(payload["nonce"])

        legacy = normalize_v1(
            action,
            {
                "binding_id": payload["binding_id"],
                "fingerprint_id": payload["fingerprint_id"],
                "scanner_result": payload["scanner_result"]
            }
        )

        try:
            validate_id(legacy["fingerprint_id"])
        except ScannerInventoryRejected as exc:
            raise EnrollmentPayloadRejected(
                "Invalid fingerprint ID"
            ) from exc

        return {
            **legacy,
            "nonce": nonce
        }

    require(
        set(payload) == {
            "binding_id",
            "nonce",
            "reason"
        }
    )

    nonce = validate_nonce(payload["nonce"])

    legacy = normalize_v1(
        action,
        {
            "binding_id": payload["binding_id"],
            "reason": payload["reason"]
        }
    )

    return {
        **legacy,
        "nonce": nonce
    }


def canonical_bytes(action, payload):

    document = {
        "version": VERSION,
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

    require(
        len(encoded) <= MAX_CANONICAL_BYTES
    )

    return encoded


def payload_sha256(action, payload):

    return hashlib.sha256(
        canonical_bytes(action, payload)
    ).hexdigest()