"""WCCR signed terminal administration HTTP protocol.

No standalone authentication.
No Flask login or attendance mutation.
No route registration by this module.
"""

import json

from services import terminal_session_http_v1 as session_http
from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_http_v1 import (
    SESSION_FIELDS,
)

from services.terminal_admin_session_v1 import (
    admin_sessions,
    digest,
)

from services.terminal_admin_identity_v1 import (
    AdminIdentityRejected,
)


ACTIONS = {
    "admin.begin": "ADMIN_BEGIN",
    "admin.complete": "ADMIN_COMPLETE",
    "admin.close": "ADMIN_CLOSE",
}

PATHS = {
    "admin.begin":
        "/api/mobile/v2/terminal/admin/begin",

    "admin.complete":
        "/api/mobile/v2/terminal/admin/complete",

    "admin.close":
        "/api/mobile/v2/terminal/admin/close",
}

PAYLOAD_FIELDS = {
    "admin.begin": set(),

    "admin.complete": {
        "challenge",
        "fingerprint_id",
    },

    "admin.close": {
        "session_token",
    },
}


def normalize(action, payload):

    crypto.require(action in ACTIONS)

    crypto.require(type(payload) is dict)

    crypto.require(
        set(payload) == PAYLOAD_FIELDS[action]
    )

    if action == "admin.complete":

        try:

            digest(payload["challenge"])

        except AdminIdentityRejected as exc:

            raise crypto.SessionRejected(
                "Invalid challenge"
            ) from exc

        fingerprint_id = payload["fingerprint_id"]

        crypto.require(
            type(fingerprint_id) is int
            and 1 <= fingerprint_id <= 65534
        )

    elif action == "admin.close":

        try:

            digest(payload["session_token"])

        except AdminIdentityRejected as exc:

            raise crypto.SessionRejected(
                "Invalid admin session"
            ) from exc

    return dict(payload)


def canonical_bytes(action, payload):

    value = {
        "version": 1,
        "action": action,
        "payload": normalize(action, payload),
    }

    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def decode_signed(action, raw):

    crypto.require(type(raw) is bytes)

    value = session_http.decode_json(
        raw,
        max_bytes=4096,
    )

    session_http.exact_fields(
        value,
        {"version", "action", "payload"},
    )

    crypto.require(
        type(value["version"]) is int
        and value["version"] == 1
    )

    crypto.require(value["action"] == action)

    payload = normalize(
        action,
        value["payload"],
    )

    crypto.require(
        raw == canonical_bytes(action, payload)
    )

    return payload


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

    data["payload"] = canonical_bytes(
        action,
        value["payload"],
    )

    data["action"] = ACTIONS[action]

    return data


from services.terminal_admin_session_binding_v1 import bound_admin_sessions

# WCCR_ADMIN_HTTP_BOUND_SESSION_V1

class AdminHttpService:

    def __init__(
        self,
        *,
        account_active,
        sessions=bound_admin_sessions,
    ):

        if not callable(account_active):

            raise TypeError(
                "Trusted account resolver required"
            )

        self.account_active = account_active
        self.sessions = sessions

    def execute(self, conn, data, action):

        crypto.require(action in ACTIONS)
        crypto.require(type(data) is dict)

        request = dict(data)

        expected_action = ACTIONS[action]

        crypto.require(
            request.get("action") == expected_action
        )

        def operation(
            connection,
            context,
            signed_payload,
        ):

            crypto.require(connection is conn)

            crypto.require(
                connection.in_transaction
            )

            payload = decode_signed(
                action,
                signed_payload,
            )

            # Terminal identity comes from the signed
            # envelope, verified by the existing guard.

            crypto.require(type(context) is dict)

            for field in (
                "terminal_uid",
                "scanner_uid",
                "key_id",
                "session_id",
            ):
                crypto.require(
                    context.get(field) == request.get(field)
                )

            try:

                if action == "admin.begin":

                    return self.sessions.begin(
                        context=context,
                    )

                if action == "admin.complete":

                    return self.sessions.complete(
                        connection,
                        context=context,
                        challenge=payload["challenge"],
                        fingerprint_id=payload[
                            "fingerprint_id"
                        ],
                        account_active=lambda uid: (
                            self.account_active(
                                connection,
                                uid,
                            )
                        ),
                    )

                if action == "admin.close":

                    return {
                        "closed": self.sessions.close(
                            context=context,
                            session_token=payload[
                                "session_token"
                            ],
                        )
                    }

            except AdminIdentityRejected as exc:

                raise crypto.SessionRejected(
                    "Administration access denied"
                ) from exc

            raise crypto.SessionRejected(
                "Unknown administration action"
            )

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )

    def dispatch(self, action):

        crypto.require(action in ACTIONS)

        return session_http.dispatch(
            lambda raw: parse_request(raw, action),
            lambda conn, data: self.execute(
                conn,
                data,
                action,
            ),
        )

    def begin_http(self):

        return self.dispatch("admin.begin")

    def complete_http(self):

        return self.dispatch("admin.complete")

    def close_http(self):

        return self.dispatch("admin.close")

# WCCR_SIGNED_NATIVE_ADMIN_HTTP_V1

from services.terminal_admin_employee_catalog_v1 import (
    employee_catalog,
)

from services.terminal_admin_employee_operations_v1 import (
    register_fingerprint,
    delete_fingerprint,
    reregister_fingerprint,
)

NATIVE_ACTIONS = {
    "admin.catalog": "ADMIN_CATALOG",
    "admin.register": "ADMIN_REGISTER",
    "admin.delete": "ADMIN_DELETE",
    "admin.reregister": "ADMIN_REREGISTER",
}

NATIVE_OPERATIONS = frozenset((
    "admin.register",
    "admin.delete",
    "admin.reregister",
))

ACTIONS.update(NATIVE_ACTIONS)

PATHS.update({
    action: "/api/mobile/v2/terminal/admin/"
        + action.split(".", 1)[1]
    for action in NATIVE_ACTIONS
})

_original_normalize = normalize


def normalize(action, payload):

    if action not in NATIVE_ACTIONS:
        return _original_normalize(action, payload)

    crypto.require(type(payload) is dict)

    fields = {"session_token"}

    if action in NATIVE_OPERATIONS:
        fields.update(("user_id", "finger_slot"))

    crypto.require(set(payload) == fields)

    token = payload["session_token"]

    crypto.require(
        type(token) is str
        and len(token) == 64
        and all(c in "0123456789abcdef" for c in token)
    )

    result = {"session_token": token}

    if action in NATIVE_OPERATIONS:

        user_id = payload["user_id"]
        finger_slot = payload["finger_slot"]

        crypto.require(
            type(user_id) is int
            and 0 < user_id <= 9223372036854775807
        )

        crypto.require(
            type(finger_slot) is int
            and finger_slot in (1, 2)
        )

        result.update({
            "user_id": user_id,
            "finger_slot": finger_slot,
        })

    return result


def execute_native_operation(
    service,
    connection,
    *,
    context,
    action,
    payload,
):

    crypto.require(action in NATIVE_ACTIONS)

    crypto.require(
        isinstance(context, dict)
        and context.get("action") == ACTIONS[action]
        and connection.in_transaction
    )

    payload = normalize(action, payload)

    common = {
        "context": context,
        "session_token": payload["session_token"],
        "account_active": lambda uid:
            service.account_active(connection, uid),
        "sessions": service.sessions,
    }

    if action == "admin.catalog":

        return employee_catalog(
            connection,
            **common,
        )

    handlers = {
        "admin.register": register_fingerprint,
        "admin.delete": delete_fingerprint,
        "admin.reregister": reregister_fingerprint,
    }

    return handlers[action](
        connection,
        user_id=payload["user_id"],
        finger_slot=payload["finger_slot"],
        **common,
    )


class NativeAdminHttpService(AdminHttpService):

    def execute(self, conn, data, action):

        if action not in NATIVE_ACTIONS:
            return super().execute(conn, data, action)

        crypto.require(type(data) is dict)

        request = dict(data)

        expected_action = ACTIONS[action]

        crypto.require(
            request.get("action") == expected_action
        )

        def operation(
            connection,
            context,
            signed_payload,
        ):

            crypto.require(
                connection is conn
                and connection.in_transaction
            )

            crypto.require(
                isinstance(context, dict)
            )

            for field in (
                "terminal_uid",
                "scanner_uid",
                "key_id",
                "session_id",
            ):

                crypto.require(
                    context.get(field) == request.get(field)
                )

            payload = decode_signed(
                action,
                signed_payload,
            )

            try:

                return execute_native_operation(
                    self,
                    connection,
                    context=context,
                    action=action,
                    payload=payload,
                )

            except (
                PermissionError,
                ValueError,
                TypeError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Native administration rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )

    def catalog_http(self):

        return self.dispatch("admin.catalog")

    def register_http(self):

        return self.dispatch("admin.register")

    def delete_http(self):

        return self.dispatch("admin.delete")

    def reregister_http(self):

        return self.dispatch("admin.reregister")


PAYLOAD_FIELDS.update({
    "admin.catalog": {"session_token"},
    "admin.register": {
        "session_token", "user_id", "finger_slot"
    },
    "admin.delete": {
        "session_token", "user_id", "finger_slot"
    },
    "admin.reregister": {
        "session_token", "user_id", "finger_slot"
    },
})


# WCCR_ADMIN_TRANSACTION_SAFETY_V1

class TransactionSafeAdminHttpService(
    NativeAdminHttpService
):

    def execute(self, conn, data, action):

        sessions = self.sessions

        # The session lock serializes administrative
        # state changes through the signed transaction.

        with sessions._lock:

            entered = False
            verified_uid = None
            activity_completed = False

            original_guard = (
                GuardedTerminalSessionAuthorization
            )

            # No global monkey patch is used.
            # Both legacy and native actions use the
            # same transaction boundary.

            crypto.require(action in ACTIONS)
            crypto.require(type(data) is dict)

            request = dict(data)
            expected_action = ACTIONS[action]

            crypto.require(
                request.get("action") == expected_action
            )

            def operation(
                connection,
                context,
                signed_payload,
            ):

                nonlocal entered
                nonlocal verified_uid
                nonlocal activity_completed

                crypto.require(
                    connection is conn
                    and connection.in_transaction
                    and isinstance(context, dict)
                )

                for field in (
                    "terminal_uid",
                    "scanner_uid",
                    "key_id",
                    "session_id",
                ):

                    crypto.require(
                        context.get(field)
                        == request.get(field)
                    )

                crypto.require(
                    context.get("action")
                    == expected_action
                )

                payload = decode_signed(
                    action,
                    signed_payload,
                )

                active = lambda uid: (
                    self.account_active(connection, uid)
                )

                try:

                    if action == "admin.begin":

                        verified_uid = context[
                            "terminal_uid"
                        ]

                        entered = True

                        return sessions.begin(
                            context=context,
                        )

                    if action == "admin.complete":

                        # A rejected or consumed challenge
                        # must not invalidate an existing
                        # successfully authenticated session.

                        result = sessions.complete(
                            connection,
                            context=context,
                            challenge=payload["challenge"],
                            fingerprint_id=payload[
                                "fingerprint_id"
                            ],
                            account_active=active,
                        )

                        # Only successful creation of a new
                        # session permits rollback invalidation.

                        verified_uid = context[
                            "terminal_uid"
                        ]

                        entered = True

                        return result

                    # Authenticate the exact bound admin
                    # token before any mutation or
                    # rollback invalidation is permitted.

                    sessions.authorize(
                        connection,
                        context=context,
                        session_token=payload[
                            "session_token"
                        ],
                        account_active=active,
                        activity=False,
                    )

                    verified_uid = context[
                        "terminal_uid"
                    ]

                    entered = True

                    if action == "admin.close":

                        return {
                            "closed": sessions.close(
                                context=context,
                                session_token=payload[
                                    "session_token"
                                ],
                            )
                        }


                    if action == "admin.activity":

                        sessions.authorize(
                            connection,
                            context=context,
                            session_token=payload[
                                "session_token"
                            ],
                            account_active=active,
                            activity=True,
                        )

                        activity_completed = True

                        return {
                            "active": True,
                            "idle_timeout": 30,
                        }

                    result = execute_native_operation(
                        self,
                        connection,
                        context=context,
                        action=action,
                        payload=payload,
                    )

                    if action in NATIVE_OPERATIONS:

                        sessions.authorize(
                            connection,
                            context=context,
                            session_token=payload[
                                "session_token"
                            ],
                            account_active=active,
                            activity=True,
                        )

                        activity_completed = True

                    return result

                except (
                    PermissionError,
                    ValueError,
                    TypeError,
                ) as exc:

                    raise crypto.SessionRejected(
                        "Administration rejected"
                    ) from exc

            try:

                return original_guard(conn).execute(
                    **request,
                    expected_action=expected_action,
                    operation=operation,
                )

            except BaseException:

                # Fail closed only after a verified
                # operation entered the transaction.
                # Unverified signatures and foreign
                # tokens cannot invalidate sessions.

                if entered and verified_uid is not None:

                    sessions._sessions.pop(
                        verified_uid,
                        None,
                    )

                    sessions._challenges.pop(
                        verified_uid,
                        None,
                    )

                raise


# WCCR_NATIVE_ADMIN_ACTIVITY_V1

ACTIONS["admin.activity"] = "ADMIN_ACTIVITY"

PATHS["admin.activity"] = (
    "/api/mobile/v2/terminal/admin/activity"
)

PAYLOAD_FIELDS["admin.activity"] = {
    "session_token",
}

_wccr_previous_admin_normalize_v1 = normalize


def normalize(action, payload):

    if action != "admin.activity":

        return _wccr_previous_admin_normalize_v1(
            action,
            payload,
        )

    crypto.require(type(payload) is dict)

    crypto.require(
        set(payload) == {"session_token"}
    )

    token = payload["session_token"]

    crypto.require(
        type(token) is str
        and len(token) == 64
        and all(
            c in "0123456789abcdef"
            for c in token
        )
    )

    return {"session_token": token}


# END WCCR_NATIVE_ADMIN_ACTIVITY_V1
