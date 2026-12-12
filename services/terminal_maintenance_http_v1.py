
"""Signed terminal scanner maintenance HTTP runtime.

All mutations run inside the existing guarded terminal
session transaction. No standalone authentication path.
"""

import json

from services import terminal_session_http_v1 as session_http
from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_payload_v1 import (
    ACTIONS,
    canonical_bytes,
    decode_signed,
)

from services.terminal_maintenance_approval_v1 import (
    load,
    match_context,
    transaction,
)

from services.terminal_maintenance_recovery_v1 import (
    housekeeping,
)

# WCCR_EMPLOYEE_DELETE_HTTP_ROUTER_V1
from services.terminal_employee_delete_router_v1 import (
    dispatch,
    complete,
    reconcile,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

DISPATCH_PATH = "/api/mobile/v2/terminal/maintenance/dispatch"
CONFIRM_PATH = "/api/mobile/v2/terminal/maintenance/confirm"
RECONCILE_PATH = "/api/mobile/v2/terminal/maintenance/reconcile"

SESSION_FIELDS = frozenset((
    "session_id",
    "terminal_uid",
    "scanner_uid",
    "key_id",
    "session_token",
    "request_id",
    "issued_at",
    "signature_hex",
))


def parse_request(raw, action):

    crypto.require(action in ACTIONS)

    value = session_http.decode_json(
        raw,
        max_bytes=session_http.MAX_REQUEST_BYTES,
    )

    session_http.exact_fields(
        value,
        SESSION_FIELDS | {"payload"},
    )

    envelope = {
        key: value[key]
        for key in SESSION_FIELDS
    }

    data = session_http.parse_status(
        json.dumps(
            envelope,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )

    try:

        data["payload"] = canonical_bytes(
            action,
            value["payload"],
        )

    except (ValueError, TypeError) as exc:

        raise crypto.SessionRejected(
            "Maintenance payload rejected"
        ) from exc

    data["action"] = ACTIONS[action]

    return data


class MaintenanceHttpService:

    def execute(self, conn, data, action):

        crypto.require(action in ACTIONS)

        expected_action = ACTIONS[action]

        crypto.require(
            data.get("action") == expected_action
        )

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)

            transaction(connection)

            crypto.require(
                context.get("action") == expected_action
            )

            try:

                payload = decode_signed(
                    action,
                    signed_payload,
                )

                approval_id = payload["approval_id"]

                physical_inventory = payload[
                    "physical_inventory"
                ]

                row = load(
                    connection,
                    approval_id,
                )

                now = match_context(
                    row,
                    context,
                    expected_action,
                )

                issued_at = data["issued_at"]

                crypto.require(
                    type(issued_at) is int
                    and row["created_at"] <= issued_at <= now
                    and now - issued_at <= 60
                )

                housekeeping(connection, terminal_id=context['terminal_id'], now=now)

                row = load(
                    connection,
                    approval_id,
                )

                if action == "maintenance.dispatch":

                    authorize = authorization(
                        connection,
                        row["actor_id"],
                    )

                    return dispatch(
                        connection,
                        approval_id=approval_id,
                        context=context,
                        physical_inventory=physical_inventory,
                        authorize=authorize,
                    )

                dispatched_at = row["dispatched_at"]

                crypto.require(
                    type(dispatched_at) is int
                    and issued_at >= dispatched_at
                )

                if action == "maintenance.confirm":

                    return complete(
                        connection,
                        approval_id=approval_id,
                        context=context,
                        physical_inventory=physical_inventory,
                    )

                return reconcile(connection, approval_id=approval_id, context=dict(context, issued_at=data['issued_at']), physical_inventory=physical_inventory)

            except (
                ValueError,
                TypeError,
                PermissionError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Maintenance operation rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **data,
            expected_action=expected_action,
            operation=operation,
        )

    def dispatch_http(self, action):

        crypto.require(action in ACTIONS)

        return session_http.dispatch(
            lambda raw: parse_request(raw, action),
            lambda conn, data: self.execute(
                conn,
                data,
                action,
            ),
        )

    def maintenance_dispatch_http(self):

        return self.dispatch_http(
            "maintenance.dispatch"
        )

    def maintenance_confirm_http(self):

        return self.dispatch_http(
            "maintenance.confirm"
        )

    def maintenance_reconcile_http(self):

        return self.dispatch_http(
            "maintenance.reconcile"
        )

# WCCR_MAINTENANCE_CALL_CONTRACT_FIX_V2
