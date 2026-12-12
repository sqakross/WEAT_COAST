
import json

from services.terminal_maintenance_http_v1 import SESSION_FIELDS

from services import terminal_session_http_v1 as session_http

from services import terminal_session_crypto_v1 as crypto

from services.terminal_scanner_inventory_payload_v1 import (
    ACTION,
    SIGNED_ACTION,
    canonical_bytes,
)

from services.terminal_scanner_inventory_runtime_v1 import (
    store_verified,
)

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_recovery_v1 import (
    housekeeping,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
)

import sqlite3

ACTIONS = {
    ACTION: SIGNED_ACTION,
}

def _parse_inventory_request(raw):
    action = 'inventory.snapshot'
    crypto.require(action in ACTIONS)
    value = session_http.decode_json(raw, max_bytes=session_http.MAX_REQUEST_BYTES)
    session_http.exact_fields(value, SESSION_FIELDS | {'payload'})
    envelope = {key: value[key] for key in SESSION_FIELDS}
    data = session_http.parse_status(json.dumps(envelope, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    try:
        data['payload'] = canonical_bytes(value['payload'])
    except (ValueError, TypeError) as exc:
        raise crypto.SessionRejected('Maintenance payload rejected') from exc
    data['action'] = ACTIONS[action]
    return data

def pending_maintenance(connection, context):

    crypto.require(connection.in_transaction)

    terminal_id = context["terminal_id"]

    now = context["accepted_at"]

    housekeeping(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    cursor = connection.execute(
        "SELECT approval_id, action, state, target_id, "
        "created_at, expires_at, dispatched_at "
        "FROM " + APPROVAL_TABLE +
        " WHERE terminal_id=? "
        "AND scanner_uid=? "
        "AND key_id=? "
        "AND state IN "
        "('approved','dispatched','recovery_required') "
        "ORDER BY created_at",
        (
            terminal_id,
            context["scanner_uid"],
            context["key_id"],
        ),
    )

    rows = cursor.fetchall()

    crypto.require(len(rows) <= 1)

    if not rows:
        return None

    row = dict(
        zip(
            [item[0] for item in cursor.description],
            rows[0],
        )
    )

    # This is a notification only.
    # It never authorizes a scanner command.

    return row


class ScannerInventoryHttpService:

    def execute(self, conn, data):

        crypto.require(type(data) is dict)

        request = dict(data)

        crypto.require(
            request.get("action") == SIGNED_ACTION
        )

        issued_at = request["issued_at"]

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)

            try:

                result = store_verified(
                    connection,
                    context=context,
                    signed_payload=signed_payload,
                    issued_at=issued_at,
                )

                result["maintenance"] = pending_maintenance(
                    connection,
                    context,
                )

                return result

            except (
                ValueError,
                TypeError,
                KeyError,
                sqlite3.IntegrityError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Scanner inventory rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=SIGNED_ACTION,
            operation=operation,
        )

    def inventory_http(self):

        return session_http.dispatch(
            _parse_inventory_request,
            self.execute,
        )
