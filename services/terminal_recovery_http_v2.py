
"""WCCR authenticated recovery HTTP gateway V2."""

from pathlib import Path

from flask import current_app

from werkzeug.exceptions import (
    BadRequest,
    RequestEntityTooLarge
)

from services.terminal_activation_http_v1 import (
    response,
    transport_peer,
    read_body,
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
    PersistentActivationGuard,
    GuardUnavailable
)

from services.terminal_device_trust_v1 import (
    production_policy,
    TerminalTrustPolicy
)

from services.terminal_activation_recovery_v1 import (
    RecoveryRejected,
    canonical_uuid,
    validate_identity
)

from services.terminal_recovery_http_v1 import (
    require_https
)

from services.terminal_recovery_proof_v1 import (
    verify_request_proof
)

from services.terminal_recovery_admission_v1 import (
    TerminalRecoveryAdmission
)

from services.terminal_recovery_completion_v1 import (
    TerminalRecoveryCompletion
)


CHALLENGE_PATH = (
    "/api/mobile/v2/terminal/recovery/challenge"
)

COMPLETE_PATH = (
    "/api/mobile/v2/terminal/recovery/complete"
)

MAX_BODY_BYTES = 2048


def require(condition):
    if not condition:
        raise RecoveryRejected("Recovery unavailable")


def require_policy():
    policy = production_policy()

    if (
        type(policy) is not TerminalTrustPolicy
        or policy.enabled is not True
    ):
        raise HttpRejected(503)


def failure(status):
    result = response(
        {"error": "Recovery unavailable"},
        status
    )

    if status == 429:
        result.headers["Retry-After"] = "60"

    return result


def recovery_guard():
    directory = (
        Path(__file__).resolve().parent.parent
        / "instance"
        / "terminal_security"
        / "recovery_gateway_v1"
    )

    return PersistentActivationGuard(directory)


def parse_challenge(raw):
    data = decode_json(
        raw,
        max_bytes=MAX_BODY_BYTES
    )

    exact_fields(
        data,
        {
            "terminal_uid",
            "scanner_uid",
            "key_sha256",
            "request_id",
            "issued_at",
            "signature_hex"
        }
    )

    terminal = terminal_identity(
        data["terminal_uid"]
    )

    scanner = data["scanner_uid"]
    key_hash = data["key_sha256"]

    validate_identity(
        terminal,
        scanner,
        key_hash
    )

    request_id = data["request_id"]

    canonical_uuid(request_id)

    issued_at = data["issued_at"]

    require(
        type(issued_at) is int
        and 0 < issued_at <= 9223372036854775807
    )

    signature = binary_hex(
        data["signature_hex"],
        max_bytes=256
    )

    require(
        type(signature) is bytes
        and 1 <= len(signature) <= 256
    )

    return {
        "terminal_uid": terminal,
        "scanner_uid": scanner,
        "key_sha256": key_hash,
        "request_id": request_id,
        "issued_at": issued_at,
        "signature_der": signature
    }


def parse_complete(raw):
    data = decode_json(
        raw,
        max_bytes=MAX_BODY_BYTES
    )

    exact_fields(
        data,
        {
            "terminal_uid",
            "recovery_id",
            "signature_hex"
        }
    )

    terminal = terminal_identity(
        data["terminal_uid"]
    )

    recovery_id = data["recovery_id"]

    canonical_uuid(recovery_id)

    signature = binary_hex(
        data["signature_hex"],
        max_bytes=256
    )

    require(
        type(signature) is bytes
        and 1 <= len(signature) <= 256
    )

    return {
        "terminal_uid": terminal,
        "recovery_id": recovery_id,
        "signature_der": signature
    }


def challenge_operation(conn, guard, parsed):

    # Authenticate before charging the terminal quota.
    verify_request_proof(
        conn,
        **parsed
    )

    guard.admit_terminal(
        terminal_uid=parsed["terminal_uid"]
    )

    # Revalidate proof and state inside the atomic transaction.
    result = TerminalRecoveryAdmission(
        conn
    ).challenge(**parsed)

    require(
        type(result) is dict
        and set(result) == {
            "recovery_id",
            "terminal_uid",
            "scanner_uid",
            "key_sha256",
            "nonce_hex",
            "expires_at"
        }
    )

    canonical_uuid(result["recovery_id"])

    for name in (
        "terminal_uid",
        "scanner_uid",
        "key_sha256"
    ):
        require(result[name] == parsed[name])

    nonce = result["nonce_hex"]

    require(
        type(nonce) is str
        and len(nonce) == 64
        and all(c in "0123456789abcdef" for c in nonce)
    )

    require(
        type(result["expires_at"]) is int
        and result["expires_at"] > 0
    )

    return result


def complete_operation(conn, guard, parsed):

    # Invalid completion signatures must not charge
    # another terminal's individual quota.
    # Peer, global and slot limits still apply.

    result = TerminalRecoveryCompletion(
        conn
    ).complete(**parsed)

    require(
        type(result) is dict
        and set(result) == {
            "status",
            "terminal_uid",
            "key_id"
        }
        and result["status"] == "active"
        and result["terminal_uid"] == parsed["terminal_uid"]
    )

    canonical_uuid(result["key_id"])

    return result


def dispatch(parser, operation):
    try:
        require_policy()
        require_https()

        peer = transport_peer()

        guard = recovery_guard()

        guard.admit_peer(peer_ip=peer)

        raw = read_body(MAX_BODY_BYTES)

        parsed = parser(raw)

        with guard.activation_slot():

            require_policy()

            with production_connection() as conn:

                result = operation(
                    conn,
                    guard,
                    parsed
                )

            require_policy()

            return response(result, 200)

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

    except (
        GatewayRejected,
        RecoveryRejected,
        ValueError,
        TypeError
    ):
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
