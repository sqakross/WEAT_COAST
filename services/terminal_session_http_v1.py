"""WCCR secure terminal session HTTPS adapter.

No public route registration.
No employee attendance operations.
No bearer-only authorization.
"""

from flask import request, jsonify, current_app
from werkzeug.exceptions import (
    BadRequest,
    RequestEntityTooLarge
)

from services import terminal_session_crypto_v1 as crypto
from services import terminal_session_policy_v1 as policy

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionService,
    GuardedTerminalSessionAuthorization
)

from services.terminal_activation_http_v1 import (
    transport_peer,
    read_body,
    production_connection,
    HttpRejected
)

from services.terminal_recovery_http_v1 import (
    require_https
)

from services.terminal_recovery_http_v2 import (
    recovery_guard
)

from services.terminal_activation_persistent_guard_v1 import (
    GuardUnavailable
)

from services.terminal_activation_gateway_v1 import (
    decode_json,
    exact_fields,
    binary_hex,
    GatewayRejected,
    GatewayRateLimited,
    GatewayBusy
)


CHALLENGE_PATH = (
    "/api/mobile/v2/terminal/session/challenge"
)

COMPLETE_PATH = (
    "/api/mobile/v2/terminal/session/complete"
)

STATUS_PATH = (
    "/api/mobile/v2/terminal/session/status"
)

MAX_REQUEST_BYTES = 4096


def response(value, status):
    result = jsonify(value)
    result.status_code = status

    result.headers["Cache-Control"] = (
        "no-store, no-cache, max-age=0"
    )

    result.headers["Pragma"] = "no-cache"
    result.headers["Expires"] = "0"

    result.headers["X-Content-Type-Options"] = (
        "nosniff"
    )

    if status == 429:
        result.headers["Retry-After"] = "60"

    return result


def reject(status):
    messages = {
        400: "invalid_request",
        403: "request_rejected",
        405: "method_not_allowed",
        413: "request_too_large",
        415: "unsupported_media_type",
        429: "temporarily_busy",
        503: "service_unavailable",
    }

    if status not in messages:
        status = 503

    return response(
        {"error": messages[status]},
        status
    )


def require(condition):
    if not condition:
        raise crypto.SessionRejected(
            "Session request rejected"
        )


def signature(value):
    result = binary_hex(
        value,
        max_bytes=80
    )

    require(
        type(result) is bytes
        and 1 <= len(result) <= 80
    )

    return result


def parse_challenge(raw):
    value = decode_json(
        raw,
        max_bytes=MAX_REQUEST_BYTES
    )

    exact_fields(value, {
        "terminal_uid",
        "scanner_uid",
        "key_sha256",
        "request_id",
        "issued_at",
        "signature_hex",
    })

    crypto.terminal_identity(
        value["terminal_uid"]
    )

    crypto.scanner_identity(
        value["scanner_uid"]
    )

    crypto.key_fingerprint(
        value["key_sha256"]
    )

    crypto.canonical_uuid(
        value["request_id"]
    )

    crypto.positive_time(
        value["issued_at"]
    )

    return {
        "terminal_uid": value["terminal_uid"],
        "scanner_uid": value["scanner_uid"],
        "key_sha256": value["key_sha256"],
        "request_id": value["request_id"],
        "issued_at": value["issued_at"],
        "signature_der": signature(
            value["signature_hex"]
        ),
    }


def parse_complete(raw):
    value = decode_json(
        raw,
        max_bytes=MAX_REQUEST_BYTES
    )

    exact_fields(value, {
        "terminal_uid",
        "challenge_id",
        "signature_hex",
    })

    crypto.terminal_identity(
        value["terminal_uid"]
    )

    crypto.canonical_uuid(
        value["challenge_id"]
    )

    return {
        "terminal_uid": value["terminal_uid"],
        "challenge_id": value["challenge_id"],
        "signature_der": signature(
            value["signature_hex"]
        ),
    }


def parse_status(raw):
    value = decode_json(
        raw,
        max_bytes=MAX_REQUEST_BYTES
    )

    exact_fields(value, {
        "session_id",
        "terminal_uid",
        "scanner_uid",
        "key_id",
        "session_token",
        "request_id",
        "issued_at",
        "signature_hex",
    })

    crypto.canonical_uuid(
        value["session_id"]
    )

    crypto.terminal_identity(
        value["terminal_uid"]
    )

    crypto.scanner_identity(
        value["scanner_uid"]
    )

    crypto.canonical_uuid(
        value["key_id"]
    )

    crypto.token_digest(
        value["session_token"]
    )

    crypto.canonical_uuid(
        value["request_id"]
    )

    crypto.positive_time(
        value["issued_at"]
    )

    return {
        "session_id": value["session_id"],
        "terminal_uid": value["terminal_uid"],
        "scanner_uid": value["scanner_uid"],
        "key_id": value["key_id"],
        "session_token": value["session_token"],
        "request_id": value["request_id"],
        "issued_at": value["issued_at"],
        "signature_der": signature(
            value["signature_hex"]
        ),
        "action": "SESSION_STATUS",
        "payload": b"{}",
    }


def challenge_operation(conn, data):
    return GuardedTerminalSessionService(
        conn
    ).challenge(**data)


def complete_operation(conn, data):
    return GuardedTerminalSessionService(
        conn
    ).complete(**data)


# WCCR_RESERVED_RECOVERY_DISCOVERY_V1

# WCCR_MAINTENANCE_STATUS_HINT_V1
# Advisory only. Never authorizes physical deletion.

def _wccr_maintenance_pending_v1(connection, context):
    return connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1
        WHERE terminal_id=?
          AND scanner_uid=?
          AND key_id=?
          AND state='approved'
          AND created_at<=?
          AND expires_at>?
          AND dispatched_at IS NULL
          AND completed_at IS NULL
        LIMIT 1
        """,
        (
            context["terminal_id"],
            context["scanner_uid"],
            context["key_id"],
            context["accepted_at"],
            context["accepted_at"],
        )
    ).fetchone() is not None

def status_operation(
    conn,
    data,
    *,
    include_enrollment=False,
    include_inventory=False, include_maintenance=False
):

    def operation(connection, context, payload):

        require(payload == b"{}")

        row = connection.execute(
            "SELECT expires_at "
            "FROM wccr_terminal_sessions_v1 "
            "WHERE session_id=? "
            "AND revoked_at IS NULL",
            (context["session_id"],)
        ).fetchone()

        require(row is not None)

        # WCCR_TRUSTED_TERMINAL_ID_V1
        terminal_id = context["terminal_id"]
        require(
            type(terminal_id) is int
            and 0 < terminal_id <= 9223372036854775807
        )
        result = {
            "terminal_id": terminal_id,
            "status": "active",
            "terminal_uid": context["terminal_uid"],
            "session_id": context["session_id"],
            "expires_at": row[0],
            "server_time": context["accepted_at"],
        }

        # WCCR_ENROLLMENT_STATUS_HINT_V1
        # Advisory only. Never authorizes enrollment.
        # Existing signed SESSION_STATUS remains unchanged.

        if include_enrollment is True:

            remaining = (
                row[0] - context["accepted_at"]
            )

            pending = False

            if remaining >= 450:

                pending = connection.execute(
                    """
                    SELECT 1
                    FROM wccr_terminal_enrollment_intent_v1
                    WHERE terminal_id=?
                      
AND (
    (state='queued' AND binding_id IS NULL)
    OR
    (state='reserved' AND binding_id IS NOT NULL)
)

                    LIMIT 1
                    """,
                    (terminal_id,)
                ).fetchone() is not None


            # WCCR_RECOVERY_STATUS_HINT_V1
            # Advisory only: the signed GET operation
            # independently verifies recovery authorization.

            if remaining >= 450 and not pending:

                pending = connection.execute(
                    """
                    SELECT 1
                    FROM wccr_terminal_recovery_approval_v1 a
                    JOIN wccr_terminal_enrollment_intent_v1 i
                      ON i.binding_id=a.binding_id
                     AND i.terminal_id=a.terminal_id
                    JOIN wccr_terminal_fingerprint_v1 f
                      ON f.id=i.binding_id
                     AND f.terminal_id=i.terminal_id
                     AND f.user_id=i.user_id
                    JOIN wccr_terminal_enrollment_binding_v1 b
                      ON b.binding_id=i.binding_id
                     AND b.terminal_id=i.terminal_id
                     AND b.user_id=i.user_id
                    WHERE a.terminal_id=?
                      AND a.consumed_at IS NULL
                      AND a.created_at<=?
                      AND a.expires_at>?
                      AND i.state='recovery_required'
                      AND f.state='recovery_required'
                      AND b.key_id=?
                      AND b.scanner_uid=?
                    LIMIT 1
                    """,
                    (
                        terminal_id,
                        context["accepted_at"],
                        context["accepted_at"],
                        context["key_id"],
                        context["scanner_uid"]
                    )
                ).fetchone() is not None

            result["enrollment_pending"] = pending

        # WCCR_INVENTORY_STATUS_HINT_V1
        # Advisory only. Does not authorize scanner maintenance.
        if include_inventory is True:

            inventory_pending = False

            request_storage = connection.execute(
                """
                SELECT 1 FROM sqlite_master
                WHERE type='table'
                  AND name='wccr_terminal_inventory_request_v1'
                """
            ).fetchone()

            if request_storage is not None:
                from services.terminal_inventory_request_v1 import (
                    pending as pending_inventory_request,
                )

                inventory_pending = (
                    pending_inventory_request(
                        connection,
                        terminal_id=terminal_id,
                        now=context["accepted_at"],
                    ) is not None
                )

            result["inventory_pending"] = inventory_pending

        if include_maintenance is True:
            result["maintenance_pending"] = (
                _wccr_maintenance_pending_v1(
                    connection, context
                )
            )

        return result

    return GuardedTerminalSessionAuthorization(
        conn
    ).execute(
        **data,
        expected_action="SESSION_STATUS",
        operation=operation
    )


def dispatch(parser, operation):

    try:
        if request.method != "POST":
            return reject(405)

        require_https()

        if not policy.trust_enabled():
            # Reconcile previously enabled session policy
            # when trust is unavailable.
            with production_connection() as conn:
                policy.GlobalSessionPolicyController(
                    conn,
                    authorize=lambda: False
                ).reconcile_disabled_trust()

            return reject(503)

        # Reject globally disabled service before
        # consuming shared gateway admission capacity.
        with production_connection() as conn:
            if not policy.read_state(conn)["enabled"]:
                return reject(503)

        peer = transport_peer()

        gateway = recovery_guard()

        # WCCR_SESSION_ADMISSION_BUDGET_V1
        gateway.admit_session_peer(
            peer_ip=peer
        )

        raw = read_body(MAX_REQUEST_BYTES)

        data = parser(raw)

        with gateway.activation_slot():

            with production_connection() as conn:
                result = operation(conn, data)

        return response(result, 200)

    except HttpRejected as exc:
        return reject(exc.status)

    except RequestEntityTooLarge:
        return reject(413)

    except BadRequest:
        return reject(400)

    except (GatewayRateLimited, GatewayBusy):
        return reject(429)

    except (
        GuardUnavailable,
        policy.PolicyRejected
    ):
        return reject(503)

    except (
        GatewayRejected,
        crypto.SessionRejected,
        PermissionError
    ):
        return reject(403)

    except Exception:
        # Never log request data, tokens or signatures.
        current_app.logger.error(
            "Terminal secure session operation failed"
        )

        return reject(503)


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


def status_http():

    if request.headers.get(
        "X-WCCR-Status-Format"
    ) == "maintenance-v1":

        return dispatch(
            parse_status,
            lambda conn, data: status_operation(
                conn,
                data,
                include_enrollment=True,
                include_inventory=True,
                include_maintenance=True
            )
        )



    status_format = request.headers.get(
        "X-WCCR-Status-Format"
    )

    include_enrollment = status_format in (
        "enrollment-v1",
        "inventory-v1",
    )

    include_inventory = (
        status_format == "inventory-v1"
    )

    return dispatch(
        parse_status,
        lambda conn, data: status_operation(
            conn,
            data,
            include_enrollment=include_enrollment,
            include_inventory=include_inventory
        )
    )
