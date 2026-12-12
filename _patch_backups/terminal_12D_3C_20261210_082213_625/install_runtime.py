import ast
import hashlib
import pathlib
import sqlite3
import sys
import types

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
    "terminal_permission_registry_v1.py":
        "A58507203159D5B3B683C63AB5B30383A5599E287388E57517842778A84F4F5C",
    "erp_permission_registry.py":
        "4920D4DFE9582EA01A9CF6E082A0F844932B583CD33C4F228A4DDA9793C6F185",
    "terminal_erp_bridge_v1.py":
        "0FEF3BDB85EF5D7B66000AFB402EF7F8E4D0E88CF5B8FEE7C4507ECADB5C719A",
    "terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

target = services / "terminal_maintenance_admin_v1.py"

ok(
    not target.exists(),
    "New runtime target absent"
)

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
}

candidate = '''
"""Trusted administrative scanner maintenance authorization.

Initial rollout is restricted to Primary Superadmin.
No employee identity substitution.
No HTTP registration or physical scanner commands.
"""

from services.terminal_erp_bridge_v1 import TerminalErpBridge
from services.primary_superadmin_v1 import is_primary_superadmin
from services.erp_permission_registry import ERP_PERMISSION_INDEX

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
    required_permissions,
)

from services.terminal_enrollment_admin_v1 import (
    require_actor,
    require_id,
)

from services.terminal_maintenance_approval_v1 import (
    transaction,
)

ACTIONS = {
    "delete_one": "maintenance_delete_one",
    "delete_all": "maintenance_delete_all",
}


def authorization(connection, authenticated_actor_id):

    transaction(connection)
    require_id(authenticated_actor_id)

    def account_active(uid):
        return connection.execute(
            'SELECT 1 FROM "user" WHERE id=?',
            (uid,)
        ).fetchone() is not None

    bridge = TerminalErpBridge(
        connection,
        authenticated_actor_id=authenticated_actor_id,
        account_active=account_active,
        permission_registered=lambda code: (
            code in PERMISSION_CODES
            and code in ERP_PERMISSION_INDEX
        ),
        runtime_enabled=True,
    )

    def authorize(actor_id, terminal_id, action):

        try:

            transaction(connection)

            require_id(actor_id)
            require_id(terminal_id)

            if actor_id != authenticated_actor_id:
                return False

            if type(action) is not str:
                return False

            permission_action = ACTIONS.get(action)

            if permission_action is None:
                return False

            actor = bridge.load_user(actor_id)

            if actor is None:
                return False

            if actor.is_active is not True:
                return False

            if actor.is_authenticated is not True:
                return False

            if is_primary_superadmin(actor) is not True:
                return False

            if bridge.terminal_scope(
                actor,
                terminal_id,
                permission_action
            ) is not True:
                return False

            rights = required_permissions(
                permission_action
            )

            if not rights:
                return False

            for code in rights:

                if bridge.registered(code) is not True:
                    return False

                if bridge.explicit_effect(
                    actor, code
                ) == "DENY":
                    return False

                if bridge.operational_allowed(
                    actor, code
                ) is not True:
                    return False

            return True

        except Exception:
            return False

    return authorize


def authorize_admin(
    connection,
    *,
    actor,
    terminal_id,
    action,
):

    actor_id = require_actor(actor)

    require_id(terminal_id)

    if is_primary_superadmin(actor) is not True:
        raise PermissionError(
            "Primary Superadmin required"
        )

    authorize = authorization(
        connection,
        actor_id
    )

    if authorize(
        actor_id,
        terminal_id,
        action
    ) is not True:
        raise PermissionError(
            "Scanner maintenance denied"
        )

    return authorize
'''

ast.parse(candidate)
ok(True, "Runtime Python syntax")

module = types.ModuleType(
    "services._maintenance_admin_candidate"
)

module.__package__ = "services"

exec(
    compile(candidate, str(target), "exec"),
    module.__dict__
)

ok(True, "Actual ERP authorization imports verified")

# Isolated SQLite fixture.
# Uses real ERP bridge and real Primary resolver.
# Production database is not opened.

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")

db.executescript("""
CREATE TABLE "user" (
    id INTEGER PRIMARY KEY,
    role TEXT NOT NULL,
    employee_time_tracking_enabled INTEGER NOT NULL
);

CREATE TABLE wccr_terminals_v1 (
    id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL
);

CREATE TABLE erp_access_override (
    user_id INTEGER NOT NULL,
    permission_code TEXT NOT NULL,
    effect TEXT NOT NULL
);
""")

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?)',
    [
        (1, "superadmin", 0),
        (2, "superadmin", 0),
        (3, "admin", 0),
        (4, "user", 1),
    ]
)

db.executemany(
    "INSERT INTO wccr_terminals_v1 VALUES (?,?)",
    [(1,1),(2,0)]
)

db.commit()
db.execute("BEGIN IMMEDIATE")

def actor(uid, role, active=True, authenticated=True):

    return types.SimpleNamespace(
        id=uid,
        role=role,
        is_active=active,
        is_authenticated=authenticated,
        employee_time_tracking_enabled=False,
    )

# Discover the primary identity using the actual resolver,
# rather than hardcoding which superadmin is primary.

owners = [
    uid for uid in (1,2)
    if module.is_primary_superadmin(
        actor(uid,"superadmin")
    ) is True
]

ok(
    len(owners) == 1,
    "Unique Primary Superadmin resolved"
)

owner = owners[0]
other = 2 if owner == 1 else 1

delete_code = (
    "erp.attendance.terminal.delete_fingerprint"
)

clear_code = (
    "erp.attendance.terminal.clear_scanner"
)

authorize = module.authorization(db,owner)

ok(
    authorize(owner,1,"delete_one") is True,
    "Primary authorized for single deletion"
)

ok(
    authorize(owner,1,"delete_all") is True,
    "Primary authorized for full cleanup"
)

ok(
    authorize(owner,2,"delete_all") is False,
    "Disabled terminal rejected"
)

ok(
    authorize(owner,999,"delete_one") is False,
    "Unknown terminal rejected"
)

ok(
    authorize(other,1,"delete_all") is False,
    "Cross-actor substitution rejected"
)

ok(
    authorize(owner,1,"recover") is False,
    "Recovery action rejected"
)

ok(
    authorize(owner,1,"enroll") is False,
    "Enrollment action rejected"
)

ok(
    authorize(owner,1,None) is False,
    "Invalid action rejected"
)

ok(
    authorize(True,1,"delete_all") is False,
    "Boolean actor identity rejected"
)

ok(
    authorize(owner,True,"delete_all") is False,
    "Boolean terminal identity rejected"
)

ok(
    module.authorization(
        db,other
    )(other,1,"delete_all") is False,
    "Secondary Superadmin rejected"
)

db.executemany(
    "INSERT INTO erp_access_override VALUES (?,?,?)",
    [
        (3,delete_code,"ALLOW"),
        (3,clear_code,"ALLOW"),
    ]
)

ok(
    module.authorization(
        db,3
    )(3,1,"delete_one") is False,
    "Delegated administrator blocked in pilot"
)

ok(
    module.authorization(
        db,3
    )(3,1,"delete_all") is False,
    "Delegated full cleanup blocked in pilot"
)

db.execute(
    "INSERT INTO erp_access_override VALUES (?,?,?)",
    (owner,clear_code,"DENY")
)

ok(
    authorize(owner,1,"delete_all") is False,
    "Explicit full cleanup denial enforced"
)

ok(
    authorize(owner,1,"delete_one") is True,
    "Single deletion remains independent"
)

db.execute(
    "DELETE FROM erp_access_override WHERE user_id=?",
    (owner,)
)

ok(
    authorize(owner,1,"delete_all") is True,
    "Permission rechecked on each operation"
)

def rejected(operation, message):

    try:
        operation()
    except (PermissionError, ValueError, RuntimeError):
        ok(True,message)
        return

    raise AssertionError(message)

rejected(
    lambda: module.authorize_admin(
        db,
        actor=actor(
            owner,"superadmin",
            authenticated=False
        ),
        terminal_id=1,
        action="delete_all"
    ),
    "Unauthenticated administrator rejected"
)

rejected(
    lambda: module.authorize_admin(
        db,
        actor=actor(
            owner,"superadmin",
            active=False
        ),
        terminal_id=1,
        action="delete_all"
    ),
    "Inactive administrator rejected"
)

callback = module.authorize_admin(
    db,
    actor=actor(owner,"superadmin"),
    terminal_id=1,
    action="delete_all"
)

ok(
    callback(owner,1,"delete_all") is True,
    "Authenticated administrative callback verified"
)

db.execute(
    'UPDATE "user" SET role=? WHERE id=?',
    ("admin",owner)
)

ok(
    callback(owner,1,"delete_all") is False,
    "Role change invalidates authorization"
)

db.rollback()

ok(
    callback(owner,1,"delete_all") is False,
    "Authorization outside transaction rejected"
)

db.close()

ok(
    all(
        sha(path) == digest
        for path,digest in protected.items()
    ),
    "Existing service sources unchanged during tests"
)

staged = work / (
    "terminal_maintenance_admin_v1.py.candidate"
)

staged.write_bytes(candidate.encode("utf-8"))

installed = False

try:

    with target.open("xb") as output:

        installed = True

        output.write(staged.read_bytes())

    ok(
        sha(target) == sha(staged),
        "Installed runtime verified"
    )

    ast.parse(
        target.read_text(encoding="utf-8")
    )

    ok(True,"Installed Python syntax")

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
print("ADMIN_AUTHORIZATION_INSTALLED=YES")
print("PRIMARY_ONLY=YES")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")