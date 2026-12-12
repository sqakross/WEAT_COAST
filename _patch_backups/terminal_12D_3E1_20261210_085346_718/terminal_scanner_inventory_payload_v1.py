
import json

from services.terminal_maintenance_policy_v1 import (
    inventory,
)

VERSION = 1

ACTION = "inventory.snapshot"

SIGNED_ACTION = "INVENTORY_SNAPSHOT"

MAX_PAYLOAD_BYTES = 8192

MAX_CAPTURE_AGE_SECONDS = 30


def require(condition):

    if not condition:

        raise ValueError(
            "Invalid scanner inventory snapshot"
        )


def positive_integer(value):

    require(
        type(value) is int
        and value > 0
        and value <= 9223372036854775807
    )

    return value


def normalize(payload):

    require(type(payload) is dict)

    require(
        set(payload)=={
            "physical_inventory",
            "physical_count",
            "captured_at",
        }
    )

    ids = list(
        inventory(
            payload["physical_inventory"]
        )
    )

    count = payload["physical_count"]

    require(
        type(count) is int
        and 0 <= count <= 256
        and count == len(ids)
    )

    captured_at = positive_integer(
        payload["captured_at"]
    )

    return {
        "physical_inventory":ids,
        "physical_count":count,
        "captured_at":captured_at,
    }


def canonical_bytes(payload):

    document = {
        "version":VERSION,
        "action":ACTION,
        "payload":normalize(payload),
    }

    encoded = json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",",":"),
        sort_keys=True,
    ).encode("ascii")

    require(
        0 < len(encoded) <= MAX_PAYLOAD_BYTES
    )

    return encoded


def unique_object(pairs):

    result = {}

    for key,value in pairs:

        require(key not in result)

        result[key] = value

    return result


def reject_constant(value):

    raise ValueError(
        "Non-finite JSON value"
    )


def decode_signed(raw):

    require(
        type(raw) is bytes
        and 0 < len(raw) <= MAX_PAYLOAD_BYTES
    )

    document = json.loads(
        raw.decode("ascii"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )

    require(type(document) is dict)

    require(
        set(document)=={
            "version",
            "action",
            "payload",
        }
    )

    require(
        type(document["version"]) is int
        and document["version"]==VERSION
    )

    require(
        document["action"]==ACTION
    )

    payload = normalize(
        document["payload"]
    )

    require(
        canonical_bytes(payload)==raw
    )

    return payload


def validate_freshness(
    payload,
    *,
    issued_at,
    accepted_at,
):

    normalized = normalize(payload)

    issued_at = positive_integer(issued_at)

    accepted_at = positive_integer(accepted_at)

    captured_at = normalized["captured_at"]

    require(
        captured_at <= issued_at <= accepted_at
    )

    require(
        accepted_at - captured_at
        <= MAX_CAPTURE_AGE_SECONDS
    )

    return normalized
