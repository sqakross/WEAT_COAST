"""WCCR terminal activation HTTP adapter V1.

No automatic Flask registration.
No employee session creation.
No attendance operations.

Production trust remains controlled exclusively by the
server-side terminal device trust policy.
"""

import sqlite3

from pathlib import Path
from contextlib import closing, contextmanager

from flask import jsonify, request, current_app

from werkzeug.exceptions import (
    BadRequest,
    RequestEntityTooLarge
)

from services.terminal_activation_v1 import (
    ActivationRejected
)

from services.terminal_activation_gateway_v1 import (
    GatewayRejected,
    GatewayRateLimited,
    GatewayBusy,
    MAX_BODY_BYTES,
    MAX_CHALLENGE_BODY_BYTES,
    canonical_ip,
    parse_complete_request
)

from services.terminal_activation_persistent_guard_v1 import (
    PersistentActivationGuard,
    GuardUnavailable
)

from services.terminal_activation_challenge_v1 import (
    TerminalChallengeService,
    ChallengeRejected
)

from services.terminal_activation_coordinator_v1 import (
    TerminalActivationCoordinator
)

from services.terminal_activation_authorization_v1 import (
    TerminalActivationAuthorization
)

from services.terminal_device_trust_v1 import (
    production_policy,
    TerminalTrustPolicy,
    DeviceTrustRejected
)

from services.terminal_activation_trust_bridge_v1 import (
    TrustBridgeRejected
)

from services.terminal_attestation_v1 import (
    AttestationRejected
)

CHALLENGE_PATH = (
    "/api/mobile/v2/terminal/activation/challenge"
)

COMPLETE_PATH = (
    "/api/mobile/v2/terminal/activation/complete"
)

SECURITY_DIRECTORY = (
    Path(__file__).resolve().parent.parent /
    "instance" /
    "terminal_security"
)


class HttpRejected(ValueError):

    def __init__(self, status):

        self.status = status
        super().__init__("Activation unavailable")


def response(payload, status=200):

    result = jsonify(payload)

    result.status_code = status

    result.headers["Cache-Control"] = (
        "no-store, no-cache, max-age=0"
    )

    result.headers["Pragma"] = "no-cache"

    result.headers["Expires"] = "0"

    result.headers["X-Content-Type-Options"] = (
        "nosniff"
    )

    return result


def failure(status):

    result = response(
        {"error": "Activation unavailable"},
        status
    )

    if status == 429:

        result.headers["Retry-After"] = "60"

    return result


def transport_peer():

    # Do not trust X-Forwarded-For or request JSON.
    # Prefer the original WSGI socket address if
    # Werkzeug ProxyFix has rewritten REMOTE_ADDR.

    original = request.environ.get(
        "werkzeug.proxy_fix.orig"
    )

    if original is not None:

        if type(original) is not dict:

            raise HttpRejected(400)

        peer = original.get("REMOTE_ADDR")

    else:

        peer = request.environ.get("REMOTE_ADDR")

    try:

        return canonical_ip(peer)

    except (ValueError, TypeError):

        raise HttpRejected(400)


def validate_headers(maximum):

    if request.mimetype != "application/json":

        raise HttpRejected(415)

    if request.headers.get(
        "Content-Encoding", ""
    ).lower() not in ("", "identity"):

        raise HttpRejected(415)

    if request.headers.get("Transfer-Encoding"):

        raise HttpRejected(400)

    length = request.content_length

    if type(length) is not int or length <= 0:

        raise HttpRejected(400)

    if length > maximum:

        raise HttpRejected(413)

    return length


def read_body(maximum):

    length = validate_headers(maximum)

    raw = request.stream.read(length + 1)

    if (
        type(raw) is not bytes
        or len(raw) != length
        or len(raw) > maximum
    ):

        raise HttpRejected(400)

    return raw


def read_server_secret():

    path = (
        SECURITY_DIRECTORY /
        "activation_hmac_v1.key"
    )

    with path.open("rb") as handle:

        secret = handle.read(33)

    if len(secret) != 32:

        raise RuntimeError(
            "Invalid activation secret storage"
        )

    return secret


def production_guard():

    return PersistentActivationGuard(
        SECURITY_DIRECTORY /
        "activation_gateway_v1"
    )


@contextmanager
def production_connection():

    from models import db

    from services.terminal_catalog_http_v1 import (
        terminal_database_path
    )

    path = terminal_database_path(
        db.session()
    )

    with closing(sqlite3.connect(
        path.as_uri() + "?mode=rw",
        uri=True,
        timeout=3
    )) as conn:

        conn.execute(
            "PRAGMA foreign_keys=ON"
        )

        conn.execute(
            "PRAGMA recursive_triggers=ON"
        )

        if conn.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0].lower() != "wal":

            raise RuntimeError(
                "Expected ERP WAL database"
            )

        yield conn


def challenge_operation(*, peer, raw):

    guard = production_guard()

    with production_connection() as conn:

        service = TerminalChallengeService(
            conn,
            server_secret=read_server_secret(),
            authorize=TerminalActivationAuthorization(
                conn
            ),
            guard=guard
        )

        # Public service performs persistent peer
        # and terminal admission internally.

        return service.lookup(
            peer_ip=peer,
            raw=raw
        )


def complete_operation(*, peer, raw):

    guard = production_guard()

    guard.admit_peer(
        peer_ip=peer
    )

    parsed = parse_complete_request(raw)

    guard.admit_terminal(
        terminal_uid=parsed["terminal_uid"]
    )

    with guard.activation_slot():

        with production_connection() as conn:

            coordinator = TerminalActivationCoordinator(
                conn,
                server_secret=read_server_secret(),
                authorize=TerminalActivationAuthorization(
                    conn
                )
            )

            result = coordinator.complete(
                **parsed
            )

            if (
                type(result) is not dict
                or result.get("status") != "active"
            ):

                raise RuntimeError(
                    "Unexpected activation result"
                )

            # Never expose internal numeric ERP IDs.

            return {
                "status": "active",
                "terminal_uid": result["terminal_uid"],
                "key_id": result["key_id"]
            }


def dispatch(operation, maximum):

    try:

        # Disabled policy rejects before reading the
        # request body or accessing any database.

        policy = production_policy()

        if (
            type(policy) is not TerminalTrustPolicy
            or policy.enabled is not True
        ):

            return failure(503)

        # WCCR_ACTIVATION_HTTPS_V2
        # Enforce the original WSGI transport.
        # Never trust client-supplied forwarding headers.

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

        peer = transport_peer()

        raw = read_body(maximum)

        result = operation(
            peer=peer,
            raw=raw
        )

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

    except (
        GatewayRejected,
        ChallengeRejected,
        ActivationRejected,
        PermissionError,
        DeviceTrustRejected,
        TrustBridgeRejected,
        AttestationRejected
    ):

        return failure(403)

    except Exception:

        # Never log request bodies, activation codes,
        # certificates, signatures or exception text.

        current_app.logger.error(
            "WCCR terminal activation service unavailable"
        )

        return failure(503)


def challenge_http():

    return dispatch(
        challenge_operation,
        MAX_CHALLENGE_BODY_BYTES
    )


def complete_http():

    return dispatch(
        complete_operation,
        MAX_BODY_BYTES
    )
