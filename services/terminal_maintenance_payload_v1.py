
"""Canonical signed scanner maintenance payload.

Administrative identity originates exclusively from
the server-side approval record.

No HTTP registration or scanner commands.
"""

import json
import re
import hmac

from services.terminal_maintenance_policy_v1 import (
    inventory,
)

VERSION = 1

ACTIONS = {
    "maintenance.dispatch": "MAINTENANCE_DISPATCH",
    "maintenance.confirm": "MAINTENANCE_CONFIRM",
    "maintenance.reconcile": "MAINTENANCE_RECONCILE",
}

FIELDS = frozenset((
    "approval_id",
    "physical_inventory",
))


class MaintenancePayloadRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise MaintenancePayloadRejected(
            "Invalid maintenance payload"
        )


def normalize(action, payload):

    require(type(action) is str)
    require(action in ACTIONS)
    require(type(payload) is dict)
    require(set(payload) == FIELDS)

    approval_id = payload["approval_id"]

    require(type(approval_id) is str)

    require(
        re.fullmatch(
            r"[0-9a-f]{64}",
            approval_id
        ) is not None
    )

    try:

        ids = inventory(
            payload["physical_inventory"]
        )

    except (ValueError, TypeError) as exc:

        raise MaintenancePayloadRejected(
            "Invalid physical inventory"
        ) from exc

    return {
        "approval_id": approval_id,
        "physical_inventory": list(ids),
    }


def canonical_bytes(action, payload):

    normalized = normalize(action, payload)

    return json.dumps(
        {
            "version": VERSION,
            "action": action,
            "payload": normalized,
        },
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
    raise MaintenancePayloadRejected(
        "Invalid JSON constant"
    )


def decode_signed(action, raw):

    require(type(raw) is bytes)
    require(0 < len(raw) <= 8192)

    try:

        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )

    except (
        UnicodeError,
        ValueError,
        RecursionError
    ) as exc:

        raise MaintenancePayloadRejected(
            "Invalid signed document"
        ) from exc

    require(type(document) is dict)

    require(
        set(document) == {
            "version",
            "action",
            "payload"
        }
    )

    require(type(document["version"]) is int)
    require(document["version"] == VERSION)
    require(document["action"] == action)

    payload = normalize(
        action,
        document["payload"]
    )

    require(
        hmac.compare_digest(
            raw,
            canonical_bytes(action, payload)
        )
    )

    return payload
