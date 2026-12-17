import ast
import hashlib
import importlib.util
import sqlite3
import sys

from pathlib import Path
from unittest.mock import patch
from contextlib import closing

root = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

http = root / "services" / "terminal_admin_http_v1.py"

routes = (
    root / "mobile_api" / "enrollment_http_v27.py"
)

HTTP_HASH = (
    "A1D64CA90EE797EB5303A4517006BF4A27"
    "E615763BA4719EA38A385F8D70508F"
)

ROUTES_HASH = (
    "95D0FEF36C6B5EA0406F1C24DAE0B676"
    "84ABBE2AAC558BCC55ED0AE656C05205"
)


def check(condition, label):

    if not condition:
        raise RuntimeError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def rejected(callback, label):

    try:

        callback()

    except admin.crypto.SessionRejected:

        print("PASS:", label, flush=True)

    else:

        raise AssertionError(label)


print("=" * 76)
print("WCCR TERMINAL - STEP 24.9A")
print("MODE: STAGING + ISOLATED CORE")
print("=" * 76)

print("\nCORE 1: VERIFIED PRODUCTION CHECKPOINTS")

check(
    sha(http) == HTTP_HASH,
    "Installed HTTP checkpoint",
)

check(
    sha(routes) == ROUTES_HASH,
    "Installed blueprint checkpoint",
)

protected = {
    p: sha(p)
    for p in (root / "services").glob("terminal_*.py")
}

protected[routes] = sha(routes)
protected[root / "app.py"] = sha(root / "app.py")

source = http.read_text(encoding="utf-8-sig")

check(
    "WCCR_NATIVE_ADMIN_ACTIVITY_V1" not in source,
    "Activity extension not installed",
)

tree = ast.parse(source)

classes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "TransactionSafeAdminHttpService"
]

check(
    len(classes) == 1,
    "Exact transaction-safe service located",
)

service_class = classes[0]

methods = [
    node for node in service_class.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "execute"
]

check(
    len(methods) == 1,
    "Exact signed execute method located",
)

execute = methods[0]

print("\nCORE 2: BUILD ACTIVITY CANDIDATE")

# Insert activity handling inside the existing
# signed transaction and session lock.
#
# Do not create a separate authorization mechanism.

needle = (
    "                    result = execute_native_operation(\n"
    "                        self,\n"
    "                        connection,\n"
    "                        context=context,\n"
    "                        action=action,\n"
    "                        payload=payload,\n"
    "                    )"
)

check(
    source.count(needle) == 1,
    "Unique authenticated operation boundary",
)

activity_branch = '''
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

'''

candidate_source = source.replace(
    needle,
    activity_branch + needle,
    1,
)

extension = '''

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
'''

candidate_source += extension

route_source = routes.read_text(
    encoding="utf-8-sig"
)

route_extension = '''

# WCCR_NATIVE_ADMIN_ACTIVITY_ROUTE_V1

@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/admin/activity",
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_activity_v1():

    return _wccr_native_admin_service_v1().dispatch(
        "admin.activity"
    )

# END WCCR_NATIVE_ADMIN_ACTIVITY_ROUTE_V1
'''

check(
    "/api/mobile/v2/terminal/admin/activity"
    not in route_source,
    "Activity route not previously installed",
)

candidate_routes = route_source + route_extension

compile(
    candidate_source,
    str(http),
    "exec",
)

compile(
    candidate_routes,
    str(routes),
    "exec",
)

candidate_dir = stage / "candidate"
candidate_dir.mkdir()

candidate_http = (
    candidate_dir / http.name
)

candidate_route = (
    candidate_dir / routes.name
)

candidate_http.write_bytes(
    candidate_source.encode("utf-8")
)

candidate_route.write_bytes(
    candidate_routes.encode("utf-8")
)

check(
    candidate_source.replace(
        activity_branch + needle,
        needle,
        1,
    ).removesuffix(extension) == source,
    "All original HTTP logic preserved",
)

check(
    candidate_routes.removesuffix(
        route_extension
    ) == route_source,
    "All existing routes preserved",
)

print("\nCORE 3: ACTUAL CANDIDATE PROTOCOL")

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate_http,
)

admin = importlib.util.module_from_spec(spec)

sys.modules[qualified] = admin

spec.loader.exec_module(admin)

from services import (
    terminal_admin_session_binding_v1 as binding
)

check(
    admin.ACTIONS["admin.activity"]
    == "ADMIN_ACTIVITY",
    "Distinct signed activity action",
)

check(
    len(admin.ACTIONS) == 8,
    "All eight admin actions available",
)

token = "a" * 64

payload = {"session_token": token}

raw = admin.canonical_bytes(
    "admin.activity",
    payload,
)

check(
    admin.decode_signed(
        "admin.activity",
        raw,
    ) == payload,
    "Canonical activity payload round trip",
)

rejected(
    lambda: admin.decode_signed(
        "admin.catalog",
        raw,
    ),
    "Activity cannot be replayed as catalog",
)

for invalid in (
    {},
    {"session_token": ""},
    {"session_token": "A" * 64},
    {"session_token": True},
    {"session_token": token, "user_id": 101},
):

    rejected(
        lambda value=invalid:
            admin.canonical_bytes(
                "admin.activity",
                value,
            ),
        "Invalid activity payload rejected",
    )

print("\nCORE 4: ACTUAL BOUND SESSION ACTIVITY")

clock = [1000.0]

sessions = binding.BoundAdminSessions(
    clock=lambda: clock[0],
)

context = {
    "terminal_id": 1,
    "terminal_uid": "TERMINAL-TEST-01",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": "11111111-1111-4111-8111-111111111111",
    "session_id": "22222222-2222-4222-8222-222222222222",
}

uid = context["terminal_uid"]

allowed = {101}

mode = {
    "reject_signature": False,
    "rollback": False,
}


def identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    check(
        connection.in_transaction,
        "Identity checked inside transaction",
    )

    if (
        fingerprint_id != 7
        or not account_active(101)
    ):

        raise binding.AdminIdentityRejected(
            "Access denied"
        )

    return {
        "user_id": 101,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }


class GuardFixture:

    def __init__(self, connection):

        self.connection = connection

    def execute(
        self,
        *,
        expected_action,
        operation,
        **request,
    ):

        if mode["reject_signature"]:

            raise admin.crypto.SessionRejected(
                "Rejected signature fixture"
            )

        self.connection.execute(
            "BEGIN IMMEDIATE"
        )

        try:

            signed_context = dict(
                context,
                action=expected_action,
            )

            result = operation(
                self.connection,
                signed_context,
                request["payload"],
            )

            if mode["rollback"]:

                raise admin.crypto.SessionRejected(
                    "Injected rollback"
                )

            self.connection.commit()

            return result

        except BaseException:

            self.connection.rollback()
            raise


def catalog_handler(
    connection,
    *,
    context,
    session_token,
    account_active,
    sessions,
):

    sessions.authorize(
        connection,
        context=context,
        session_token=session_token,
        account_active=account_active,
        activity=False,
    )

    return {"employees": []}


with closing(sqlite3.connect(":memory:")) as db:

    db.execute("PRAGMA foreign_keys=ON")

    service = admin.TransactionSafeAdminHttpService(
        account_active=lambda conn, user_id:
            user_id in allowed,
        sessions=sessions,
    )

    def send(action, payload):

        data = dict(context)

        data["action"] = admin.ACTIONS[action]

        data["payload"] = admin.canonical_bytes(
            action,
            payload,
        )

        return service.execute(
            db,
            data,
            action,
        )

    def open_session():

        challenge = send(
            "admin.begin",
            {},
        )["challenge"]

        return send(
            "admin.complete",
            {
                "challenge": challenge,
                "fingerprint_id": 7,
            },
        )["session_token"]

    def activity(session_token):

        return send(
            "admin.activity",
            {"session_token": session_token},
        )

    def catalog(session_token):

        return send(
            "admin.catalog",
            {"session_token": session_token},
        )

    def deadline():

        return sessions._sessions[uid][
            "idle_expires"
        ]

    with (
        patch.object(
            admin,
            "GuardedTerminalSessionAuthorization",
            GuardFixture,
        ),
        patch.object(
            binding,
            "resolve_admin_identity",
            identity,
        ),
        patch.object(
            admin,
            "employee_catalog",
            catalog_handler,
        ),
    ):

        session_token = open_session()

        check(
            deadline() == 1030.0,
            "Initial timeout exactly 30 seconds",
        )

        clock[0] = 1020.0

        catalog(session_token)

        check(
            deadline() == 1030.0,
            "Catalog polling does not refresh timeout",
        )

        result = activity(session_token)

        check(
            result == {
                "active": True,
                "idle_timeout": 30,
            },
            "Activity response contract",
        )

        check(
            deadline() == 1050.0,
            "Activity refreshes idle timeout",
        )

        clock[0] = 1040.0

        rejected(
            lambda: activity("b" * 64),
            "Foreign admin token rejected",
        )

        check(
            deadline() == 1050.0,
            "Foreign token cannot extend session",
        )

        mode["reject_signature"] = True

        rejected(
            lambda: activity(session_token),
            "Rejected signature cannot refresh",
        )

        mode["reject_signature"] = False

        check(
            deadline() == 1050.0,
            "Rejected signature preserves deadline",
        )

        clock[0] = 1049.0

        catalog(session_token)

        check(
            deadline() == 1050.0,
            "Background polling still does not refresh",
        )

        clock[0] = 1050.0

        rejected(
            lambda: activity(session_token),
            "Expired session cannot be revived",
        )

        session_token = open_session()

        clock[0] += 5

        allowed.clear()

        rejected(
            lambda: activity(session_token),
            "Revoked administrator rejected",
        )

        allowed.add(101)

        session_token = open_session()

        mode["rollback"] = True

        rejected(
            lambda: activity(session_token),
            "Activity transaction rollback rejected",
        )

        mode["rollback"] = False

        check(
            uid not in sessions._sessions,
            "Rollback invalidates refreshed session",
        )

        check(
            not db.in_transaction,
            "No dangling SQLite transaction",
        )

        session_token = open_session()

        result = send(
            "admin.close",
            {"session_token": session_token},
        )

        check(
            result == {"closed": True},
            "Existing close behavior preserved",
        )

        rejected(
            lambda: activity(session_token),
            "Closed session cannot be refreshed",
        )

        check(
            db.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0] == "ok",
            "Isolated database integrity",
        )

print("\nCORE 5: ISOLATED FLASK ROUTING")

from flask import Flask, Blueprint, jsonify

blueprint = Blueprint(
    "activity_core",
    __name__,
)

service = admin.TransactionSafeAdminHttpService(
    account_active=lambda conn, user_id: True,
)

namespace = {
    "mobile_enrollment_v27_bp": blueprint,
    "_wccr_native_admin_service_v1":
        lambda: service,
}

exec(
    compile(
        route_extension,
        "<activity-route>",
        "exec",
    ),
    namespace,
)

app = Flask("activity_core")

app.register_blueprint(blueprint)

path = admin.PATHS["admin.activity"]

with app.test_client() as client:

    def dispatch_probe(self, action):

        return jsonify({"action": action})

    with patch.object(
        admin.TransactionSafeAdminHttpService,
        "dispatch",
        dispatch_probe,
    ):

        response = client.post(
            path,
            json={},
        )

        check(
            response.status_code == 200
            and response.get_json()
            == {"action": "admin.activity"},
            "Activity route dispatches exact action",
        )

    check(
        client.get(path).status_code == 405,
        "Activity endpoint is POST only",
    )

print("\nCORE 6: PRODUCTION PROTECTION")

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

print("\nCANDIDATE HTTP:", candidate_http)
print("CANDIDATE HTTP SHA256:", sha(candidate_http))

print("\nCANDIDATE ROUTES:", candidate_route)
print("CANDIDATE ROUTES SHA256:", sha(candidate_route))

print("\nACTIVITY HTTP EXTENSION:")
print(activity_branch)
print(extension)

print("\nACTIVITY ROUTE EXTENSION:")
print(route_extension)

print("=" * 76)
print("ACTIVITY PROTOCOL CORE: PASS")
print("BOUND SESSION TIMEOUT CORE: PASS")
print("CATALOG NON-REFRESH CORE: PASS")
print("ROLLBACK INVALIDATION CORE: PASS")
print("ISOLATED FLASK ROUTING: PASS")
print("PRODUCTION SOURCE PROTECTION: PASS")
print("REAL ECDSA ACTIVITY TEST: PENDING")
print("PRODUCTION INSTALLATION: NOT PERFORMED")
print("RESULT: STEP 24.9A STAGING PASS")
print("=" * 76)