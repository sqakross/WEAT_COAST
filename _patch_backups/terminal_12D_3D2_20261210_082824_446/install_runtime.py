import ast
import hashlib
import pathlib
import sys
import types
import json
import sqlite3
import inspect

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()
services = root / "services"

sys.path.insert(0, str(root))

checks = 0

def ok(value, message):
    global checks

    if not value:
        raise AssertionError(message)

    checks += 1
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = {
    "terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",
    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",
    "terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",
    "terminal_enrollment_http_v2.py":
        "1D131F97AD7F1F82F25F29F53F2350C02CD217EF54318401AD6815D84B6FE512",
}

for name, digest in expected.items():

    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

target = services / "terminal_maintenance_http_v1.py"

ok(not target.exists(), "New HTTP runtime target absent")

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
}

candidate = '''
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
    dispatch,
    complete,
    match_context,
    transaction,
)

from services.terminal_maintenance_recovery_v1 import (
    reconcile,
    housekeeping,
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

                housekeeping(
                    connection,
                    context["terminal_id"],
                    now,
                )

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

                return reconcile(
                    connection,
                    approval_id,
                    context,
                    physical_inventory,
                )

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
'''

ast.parse(candidate)

ok(True, "Candidate Python syntax")

module = types.ModuleType(
    "services._maintenance_http_candidate"
)

module.__package__ = "services"

exec(
    compile(candidate, str(target), "exec"),
    module.__dict__
)

ok(True, "Actual runtime dependencies imported")

guard = module.GuardedTerminalSessionAuthorization

ok(
    "expected_action" in inspect.signature(
        guard.execute
    ).parameters,
    "Existing session action guard available"
)

ok(
    "operation" in inspect.signature(
        guard.execute
    ).parameters,
    "Existing guarded operation callback available"
)

# Verify the actual installed maintenance function contracts.

contracts = (
    (
        module.dispatch,
        {
            "approval_id",
            "context",
            "physical_inventory",
            "authorize",
        },
    ),
    (
        module.complete,
        {
            "approval_id",
            "context",
            "physical_inventory",
        },
    ),
    (
        module.reconcile,
        {
            "approval_id",
            "context",
            "physical_inventory",
        },
    ),
    (
        module.housekeeping,
        {"terminal_id", "now"},
    ),
)

for function, required in contracts:

    ok(
        required.issubset(
            inspect.signature(function).parameters
        ),
        "Actual contract: " + function.__name__
    )

ok(
    len(set(module.ACTIONS.values())) == 3,
    "Three distinct signed maintenance actions"
)

ok(
    len({
        module.DISPATCH_PATH,
        module.CONFIRM_PATH,
        module.RECONCILE_PATH,
    }) == 3,
    "Three independent maintenance routes"
)

# Isolated adapter tests.
# No production database or physical scanner.
# A test guard verifies callback wiring only.

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("BEGIN IMMEDIATE")

calls = []

approval_id = "a" * 64

base_context = {
    "terminal_id": 1,
    "scanner_uid": "CC:35:5A:00:4B:FB",
    "key_id": "b" * 64,
    "accepted_at": 1000,
}

row = {
    "approval_id": approval_id,
    "actor_id": 1,
    "terminal_id": 1,
    "scanner_uid": base_context["scanner_uid"],
    "key_id": base_context["key_id"],
    "created_at": 900,
    "dispatched_at": 950,
}

class TestGuard:

    def __init__(self, connection):

        self.connection = connection

    def execute(
        self,
        *,
        expected_action,
        operation,
        **data
    ):

        calls.append(
            ("guard", expected_action)
        )

        context = {
            **base_context,
            "action": expected_action,
        }

        return operation(
            self.connection,
            context,
            data["payload"],
        )

originals = {
    name: getattr(module, name)
    for name in (
        "GuardedTerminalSessionAuthorization",
        "load",
        "housekeeping",
        "authorization",
        "dispatch",
        "complete",
        "reconcile",
    )
}

def fake_load(connection, identity):

    if identity != approval_id:
        raise ValueError("Unknown approval")

    return dict(row)

def fake_housekeeping(connection, terminal_id, now):

    calls.append(
        ("housekeeping", terminal_id, now)
    )

def fake_authorization(connection, actor_id):

    calls.append(
        ("authorization", actor_id)
    )

    return lambda *args: False

def fake_dispatch(connection, **kwargs):

    calls.append(
        ("dispatch", kwargs)
    )

    return {"state": "test_dispatch"}

def fake_complete(connection, **kwargs):

    calls.append(
        ("confirm", kwargs)
    )

    return {"state": "test_confirm"}

def fake_reconcile(
    connection,
    identity,
    context,
    physical_inventory
):

    calls.append(
        (
            "reconcile",
            identity,
            physical_inventory,
        )
    )

    return {"state": "test_reconcile"}

module.GuardedTerminalSessionAuthorization = TestGuard
module.load = fake_load
module.housekeeping = fake_housekeeping
module.authorization = fake_authorization
module.dispatch = fake_dispatch
module.complete = fake_complete
module.reconcile = fake_reconcile

service = module.MaintenanceHttpService()

def request(action, ids, issued_at=999):

    return {
        "action": module.ACTIONS[action],
        "issued_at": issued_at,
        "payload": module.canonical_bytes(
            action,
            {
                "approval_id": approval_id,
                "physical_inventory": ids,
            }
        ),
    }

def rejected(operation, message):

    try:
        operation()
    except (
        ValueError,
        PermissionError,
        RuntimeError,
    ):
        ok(True, message)
        return

    raise AssertionError(message)

try:

    for action, expected_state in (
        ("maintenance.dispatch", "test_dispatch"),
        ("maintenance.confirm", "test_confirm"),
        ("maintenance.reconcile", "test_reconcile"),
    ):

        calls.clear()

        result = service.execute(
            db,
            request(action, [3,1,2]),
            action,
        )

        ok(
            result["state"] == expected_state,
            "Guarded adapter routing: " + action
        )

        ok(
            calls[0] == (
                "guard",
                module.ACTIONS[action],
            ),
            "Session guard invoked first: " + action
        )

        ok(
            ("housekeeping",1,1000) in calls,
            "Housekeeping invoked: " + action
        )

        if action == "maintenance.dispatch":

            ok(
                ("authorization",row["actor_id"])
                in calls,
                "Administrator resolved from approval"
            )

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1]),
            "maintenance.confirm",
        ),
        "Cross-action request rejected"
    )

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1],899),
            "maintenance.dispatch",
        ),
        "Request predating approval rejected"
    )

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1],1001),
            "maintenance.dispatch",
        ),
        "Future request rejected"
    )

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1],939),
            "maintenance.dispatch",
        ),
        "Stale request rejected"
    )

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.confirm",[],949),
            "maintenance.confirm",
        ),
        "Confirmation predating dispatch rejected"
    )

    row["terminal_id"] = 2

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1]),
            "maintenance.dispatch",
        ),
        "Cross-terminal approval rejected"
    )

    row["terminal_id"] = 1

    row["scanner_uid"] = "00:11:22:33:44:55"

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1]),
            "maintenance.dispatch",
        ),
        "Cross-scanner approval rejected"
    )

    row["scanner_uid"] = base_context["scanner_uid"]

    row["key_id"] = "c" * 64

    rejected(
        lambda: service.execute(
            db,
            request("maintenance.dispatch",[1]),
            "maintenance.dispatch",
        ),
        "Cross-key approval rejected"
    )

    row["key_id"] = base_context["key_id"]

    invalid = request(
        "maintenance.dispatch",
        [1]
    )

    invalid["payload"] += b" "

    rejected(
        lambda: service.execute(
            db,
            invalid,
            "maintenance.dispatch",
        ),
        "Noncanonical signed payload rejected"
    )

finally:

    for name, original in originals.items():

        setattr(module, name, original)

    db.rollback()
    db.close()

ok(
    module.GuardedTerminalSessionAuthorization is guard,
    "Actual session guard restored"
)

ok(
    all(
        sha(path) == digest
        for path,digest in protected.items()
    ),
    "All existing sources unchanged during tests"
)

staged = work / (
    "terminal_maintenance_http_v1.py.candidate"
)

staged.write_bytes(
    candidate.encode("utf-8")
)

installed = False

try:

    with target.open("xb") as output:

        installed = True
        output.write(staged.read_bytes())

    ok(
        sha(target) == sha(staged),
        "Installed HTTP runtime verified"
    )

    ast.parse(
        target.read_text(encoding="utf-8")
    )

    ok(True, "Installed Python syntax")

    ok(
        all(
            sha(path) == digest
            for path,digest in protected.items()
        ),
        "All original service modules preserved"
    )

except BaseException:

    if installed:

        target.unlink(missing_ok=True)

        print("ROLLBACK: New runtime removed")

    raise

print("INSTALLED:", target)
print("SHA256:", sha(target))
print("PROTECTED_SERVICE_FILES:", len(protected))
print("CORE_TESTS_PASS=" + str(checks))
print("MAINTENANCE_HTTP_RUNTIME_INSTALLED=YES")
print("GUARDED_ADAPTER_TEST=PASS")
print("REAL_ECDSA_INTEGRATION_TEST=PENDING")
print("HTTP_ROUTES_REGISTERED=NO")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")