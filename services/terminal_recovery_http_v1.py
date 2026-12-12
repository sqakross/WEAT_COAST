"""WCCR terminal recovery HTTP adapter V1.

Confirms an existing active device key only.
Does not activate a terminal or create employee sessions.
No automatic Flask route registration.
"""

import re

from flask import request, current_app
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from services.terminal_activation_http_v1 import (
    response,
    transport_peer,
    read_body,
    production_guard,
    production_connection,
    HttpRejected
)

from services.terminal_activation_gateway_v1 import (
    decode_json,
    exact_fields,
    terminal_identity,
    binary_hex,
    GatewayRejected,
    GatewayRateLimited,
    GatewayBusy
)

from services.terminal_activation_persistent_guard_v1 import (
    GuardUnavailable
)

from services.terminal_device_trust_v1 import (
    production_policy,
    TerminalTrustPolicy
)

from services.terminal_activation_recovery_v1 import (
    TerminalRecoveryService,
    RecoveryRejected,
    canonical_uuid,
    validate_identity
)

CHALLENGE_PATH = "/api/mobile/v2/terminal/recovery/challenge"
COMPLETE_PATH = "/api/mobile/v2/terminal/recovery/complete"

MAX_REQUEST_BYTES = 1024


def failure(status):

    result = response(
        {"error": "Recovery unavailable"},
        status
    )

    if status == 429:
        result.headers["Retry-After"] = "60"

    return result


def require_policy():

    policy = production_policy()

    if (
        type(policy) is not TerminalTrustPolicy
        or policy.enabled is not True
    ):
        raise HttpRejected(503)


def require_https():

    original = request.environ.get(
        "werkzeug.proxy_fix.orig"
    )

    if original is not None:

        if type(original) is not dict:
            raise HttpRejected(403)

        scheme = original.get("wsgi.url_scheme")

    else:

        scheme = request.environ.get(
            "wsgi.url_scheme"
        )

    if scheme != "https":
        raise HttpRejected(403)


def parse_challenge(raw):

    value = decode_json(
        raw,
        max_bytes=MAX_REQUEST_BYTES
    )

    exact_fields(
        value,
        {
            "terminal_uid",
            "scanner_uid",
            "key_sha256"
        }
    )

    terminal_identity(value["terminal_uid"])

    validate_identity(
        value["terminal_uid"],
        value["scanner_uid"],
        value["key_sha256"]
    )

    return value


def parse_complete(raw):

    value = decode_json(
        raw,
        max_bytes=MAX_REQUEST_BYTES
    )

    exact_fields(
        value,
        {
            "terminal_uid",
            "recovery_id",
            "signature_hex"
        }
    )

    terminal_identity(value["terminal_uid"])

    canonical_uuid(value["recovery_id"])

    signature = binary_hex(
        value["signature_hex"],
        max_bytes=256
    )

    return {
        "terminal_uid": value["terminal_uid"],
        "recovery_id": value["recovery_id"],
        "signature_der": signature
    }


def challenge_operation(conn, parsed):

    require_policy()

    service = TerminalRecoveryService(conn)

    result = service.challenge(
        parsed["terminal_uid"],
        parsed["scanner_uid"],
        parsed["key_sha256"]
    )

    if (
        type(result) is not dict
        or set(result) != {
            "recovery_id",
            "terminal_uid",
            "scanner_uid",
            "key_sha256",
            "nonce_hex",
            "expires_at"
        }
    ):
        raise RuntimeError("Unexpected recovery result")

    for field in (
        "terminal_uid",
        "scanner_uid",
        "key_sha256"
    ):

        if result[field] != parsed[field]:
            raise RuntimeError("Recovery identity mismatch")

    canonical_uuid(result["recovery_id"])

    if (
        type(result["nonce_hex"]) is not str
        or re.fullmatch(
            r"[0-9a-f]{64}",
            result["nonce_hex"]
        ) is None
        or type(result["expires_at"]) is not int
        or result["expires_at"] <= 0
    ):
        raise RuntimeError("Invalid recovery challenge")

    return result


def complete_operation(conn, parsed):

    require_policy()

    row = conn.execute(
        """
        SELECT terminal_uid
        FROM wccr_terminal_recovery_v1
        WHERE recovery_id=?
        """,
        (parsed["recovery_id"],)
    ).fetchone()

    if (
        row is None
        or row[0] != parsed["terminal_uid"]
    ):
        raise RecoveryRejected(
            "Recovery unavailable"
        )

    service = TerminalRecoveryService(conn)

    result = service.complete(
        parsed["recovery_id"],
        parsed["signature_der"]
    )

    if (
        type(result) is not dict
        or set(result) != {
            "status",
            "terminal_uid",
            "key_id"
        }
        or result["status"] != "active"
        or result["terminal_uid"]
            != parsed["terminal_uid"]
    ):
        raise RuntimeError("Unexpected recovery result")

    canonical_uuid(result["key_id"])

    return result


def dispatch(parser, operation):

    try:

        # Reject before body, guard or database access.

        require_policy()

        require_https()

        peer = transport_peer()

        guard = production_guard()

        # Malformed requests also count toward
        # the persistent peer admission limit.

        guard.admit_peer(peer_ip=peer)

        raw = read_body(MAX_REQUEST_BYTES)

        parsed = parser(raw)

        guard.admit_terminal(
            terminal_uid=parsed["terminal_uid"]
        )

        with guard.activation_slot():

            require_policy()

            with production_connection() as conn:

                result = operation(conn, parsed)

        require_policy()

        return response(result)

    except HttpRejected as exc:
        return failure(exc.status)

    except RequestEntityTooLarge:
        return failure(413)

    except BadRequest:
        return failure(400)

    except (GatewayRateLimited, GatewayBusy):
        return failure(429)

    except GuardUnavailable:
        return failure(503)

    except (GatewayRejected, RecoveryRejected):
        return failure(403)

    except Exception:

        current_app.logger.error(
            "WCCR terminal recovery service unavailable"
        )

        return failure(503)


def challenge_http():

    return dispatch(
        parse_challenge,
        challenge_operation
    )


def complete_http():

    return dispatch(
        parse_complete,
        complete_operation
    )
