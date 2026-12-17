import ast
import hashlib
import importlib.util
import inspect
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
previous = Path(sys.argv[3])
previous_test = Path(sys.argv[4])

sys.path.insert(0, str(root))

services = root / "services"
candidate = stage / "candidate"
original = stage / "original"

candidate.mkdir()
original.mkdir()

def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)

def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

safety_name = "terminal_admin_scanner_safety_v1.py"
catalog_name = "terminal_admin_employee_catalog_v1.py"
operations_name = "terminal_admin_employee_operations_v1.py"

protected = {
    catalog_name:
        "8D2BF54404864DB7E7955C8E783B780ACE3551D57BA43A30842EAC43D625382D",
    operations_name:
        "61699C098C68274DA530A9F5743C2B06E9A2B56987231FDE9B1738AD1D1BFB3B",
    "terminal_employee_delete_intent_v1.py":
        "A187563895EB0859AD16315F38B062D485136C0D0F5173B6C0CAA2BCD4420887",
    "terminal_employee_delete_router_v1.py":
        "C8C2E548185D9D1FD82A590543DCACB36E8486EE6A3A26EFCCA2C170E315BEB8",
    "terminal_admin_replacement_continuation_v1.py":
        "F2594B48DF69BD88CCF4F64048E0EF776285DD07391EF1FBEBB1D0D4CEB465F7",
    "terminal_admin_http_v1.py":
        "EE2D3D1120CADA2D84DA12C826FA754F245F42E59D11D36ACC9930E7C3F7158E",
}

candidate_hashes = {
    safety_name:
        "2343A33497E363B21E7E081FC6F1EED0275843704615B8181AC3D57F8DFF34E8",
    catalog_name:
        "CB73B640D361C895B8E1470579B9EFB78A9A4282E7E5F8AE653EC7304E84A6AF",
    operations_name:
        "DC6DB4BD53068E291BC300E6405DDDA265F0A8DCB9AD0E6A65D48B34C5D59107",
}

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Production checkpoint: " + name,
    )

check(
    not (services / safety_name).exists(),
    "New safety module target absent",
)

for name, expected in candidate_hashes.items():

    source = previous / "candidate" / name

    check(
        digest(source) == expected,
        "B4B candidate checkpoint: " + name,
    )

    shutil.copy2(source, candidate / name)

for name in (catalog_name, operations_name):

    shutil.copy2(
        services / name,
        original / name,
    )

    check(
        digest(original / name) == protected[name],
        "Original backup verified: " + name,
    )

from services import (
    terminal_employee_delete_intent_v1 as deletion,
)

from services import (
    terminal_maintenance_approval_v1 as maintenance,
)

maintenance_path = Path(maintenance.__file__)
maintenance_hash = digest(maintenance_path)

# ============================================================
# EXTRACT THE EXISTING MAINTENANCE EXPIRATION SQL
# ============================================================

approve_source = inspect.getsource(
    maintenance.approve
)

approve_tree = ast.parse(approve_source)

expiration_nodes = []

for node in ast.walk(approve_tree):

    if not isinstance(node, ast.Call):
        continue

    if ast.unparse(node.func) != "db.execute":
        continue

    if not node.args:
        continue

    sql = ast.unparse(node.args[0])

    if (
        "SET state='expired'" in sql
        and "state='approved'" in sql
        and "expires_at<=?" in sql
    ):
        expiration_nodes.append(node)

check(
    len(expiration_nodes) == 1,
    "Unique original maintenance expiration SQL",
)

expiration = expiration_nodes[0]

check(
    len(expiration.args) == 2
    and ast.unparse(expiration.args[1])
        == "(terminal_id, now)",
    "Exact original expiration parameters",
)

sql_node = expiration.args[0]

check(
    isinstance(sql_node, ast.JoinedStr),
    "Original maintenance SQL format",
)

sql_parts = []

for node in sql_node.values:

    if isinstance(node, ast.Constant):

        check(
            isinstance(node.value, str),
            "SQL literal segment",
        )

        sql_parts.append(node.value)

    elif (
        isinstance(node, ast.FormattedValue)
        and isinstance(node.value, ast.Name)
        and node.value.id == "TABLE"
        and node.conversion == -1
        and node.format_spec is None
    ):

        sql_parts.append(maintenance.TABLE)

    else:

        raise AssertionError(
            "Unexpected SQL interpolation"
        )

expiration_sql = "".join(sql_parts)

check(
    maintenance.TABLE
    == "wccr_terminal_maintenance_approval_v1",
    "Exact maintenance table",
)

print("ORIGINAL EXPIRATION SQL:")
print(expiration_sql)

# ============================================================
# COMPLETE SHARED HOUSEKEEPING
# ============================================================

safety_path = candidate / safety_name

source = safety_path.read_text(
    encoding="utf-8-sig"
)

anchor = """    expire_waiting(
        connection,
        terminal_id,
        int(time.time()),
    )"""

check(
    source.count(anchor) == 1,
    "Unique B4B housekeeping anchor",
)

replacement = """    now = int(time.time())

    connection.execute(
        "SAVEPOINT wccr_native_housekeeping_v1"
    )

    try:

        expire_waiting(
            connection,
            terminal_id,
            now,
        )

        connection.execute(
            MAINTENANCE_EXPIRATION_SQL,
            (terminal_id, now),
        )

        connection.execute(
            "RELEASE wccr_native_housekeeping_v1"
        )

    except BaseException:

        connection.execute(
            "ROLLBACK TO wccr_native_housekeeping_v1"
        )

        connection.execute(
            "RELEASE wccr_native_housekeeping_v1"
        )

        raise"""

replacement = replacement.replace(
    "MAINTENANCE_EXPIRATION_SQL",
    repr(expiration_sql),
)

source = source.replace(
    anchor,
    replacement,
    1,
)

compile(source, safety_name, "exec")

safety_path.write_bytes(
    source.encode("utf-8")
)

# ============================================================
# INTEGRATE AUTHORIZED CALLERS
# ============================================================

def replace_once(source, old, new, label):

    check(source.count(old) == 1, label)

    return source.replace(old, new, 1)

for name in (catalog_name, operations_name):

    path = candidate / name

    before = path.read_text(
        encoding="utf-8-sig"
    )

    if name == catalog_name:

        after = replace_once(
            before,
            "    busy = terminal_busy(connection, terminal_id)",
            (
                "    expire_native_waiting("
                "connection, terminal_id)\n"
                "    busy = terminal_busy("
                "connection, terminal_id)"
            ),
            "Catalog housekeeping integration",
        )

    else:

        after = replace_once(
            before,
            "    require(not terminal_busy(connection, terminal_id))",
            (
                "    expire_native_waiting("
                "connection, terminal_id)\n"
                "    require(not terminal_busy("
                "connection, terminal_id))"
            ),
            "Operations housekeeping integration",
        )

    after += """

# WCCR_NATIVE_HOUSEKEEPING_INTEGRATION_V1
from services.terminal_admin_scanner_safety_v1 import (
    expire_native_waiting,
)
"""

    compile(after, name, "exec")

    path.write_bytes(
        after.encode("utf-8")
    )

    print("PASS: Candidate syntax:", name)

# ============================================================
# LOAD ACTUAL SAFETY CANDIDATE
# ============================================================

qualified = (
    "services.terminal_admin_scanner_safety_v1"
)

spec = importlib.util.spec_from_file_location(
    qualified,
    safety_path,
)

safety = importlib.util.module_from_spec(spec)

sys.modules[qualified] = safety

spec.loader.exec_module(safety)

check(
    Path(safety.__file__).resolve()
    == safety_path.resolve(),
    "Actual housekeeping candidate loaded",
)

# ============================================================
# ISOLATED HOUSEKEEPING CORE TESTS
# ============================================================

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.executescript("""
CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    terminal_id INTEGER,
    state TEXT
);

CREATE TABLE wccr_terminal_fingerprint_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER,
    state TEXT
);

CREATE TABLE wccr_terminal_inventory_request_v1 (
    request_id TEXT PRIMARY KEY
);

INSERT INTO wccr_terminal_fingerprint_v1
VALUES (301,1,'active');

INSERT INTO wccr_terminal_inventory_request_v1
VALUES ('inventory-test');
""")

db.commit()
db.execute("BEGIN")

check(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Isolated SQLite memory only",
)

deletion.install_schema(db)

# Use the actual maintenance schema and state guards.

maintenance.transaction(db)

db.execute(maintenance.SCHEMA)
db.execute(maintenance.INDEX)

check(
    db.in_transaction,
    "Actual maintenance schema preserves transaction",
)

check(
    db.execute(
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type='table' AND name=?",
        (maintenance.TABLE,),
    ).fetchone()[0] == 1,
    "Actual maintenance table installed",
)

check(
    db.execute(
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type='index' "
        "AND name='wccr_terminal_maintenance_open_v1'"
    ).fetchone()[0] == 1,
    "Actual maintenance unique index installed",
)

now = int(time.time())

def insert_waiting(created):

    db.execute(
        """
        INSERT INTO wccr_terminal_employee_delete_intent_v1 (
            intent_id,
            terminal_id,
            actor_id,
            user_id,
            binding_id,
            binding_verified_at,
            finger_slot,
            target_id,
            inventory_request_id,
            reason,
            created_at,
            expires_at,
            state
        )
        VALUES (
            'intent-test',
            1,101,201,301,
            '2026-12-16T12:00:00',
            1,10,'inventory-test',
            'Isolated housekeeping test',
            ?,?,'waiting_inventory'
        )
        """,
        (created, created + 120),
    )

def insert_approval(
    approval_id,
    terminal_id,
    created,
):

    db.execute(
        """
        INSERT INTO wccr_terminal_maintenance_approval_v1 (
            approval_id,
            terminal_id,
            scanner_uid,
            key_id,
            actor_id,
            action,
            target_id,
            before_json,
            after_json,
            reason,
            created_at,
            expires_at,
            state
        )
        VALUES (
            ?,?,
            'scanner-test',
            'key-test',
            101,
            'delete_one',
            10,
            '[10]',
            '[]',
            'Isolated housekeeping test',
            ?,?,
            'approved'
        )
        """,
        (
            approval_id,
            terminal_id,
            created,
            created + maintenance.TTL_SECONDS,
        ),
    )

def approval_state(approval_id):

    return db.execute(
        """
        SELECT state
        FROM wccr_terminal_maintenance_approval_v1
        WHERE approval_id=?
        """,
        (approval_id,),
    ).fetchone()[0]

print("CORE 1: EXPIRED DELETE INTENT")

db.execute("SAVEPOINT case_one")

insert_waiting(now - 121)

check(
    safety.terminal_busy(db, 1),
    "Expired unresolved intent initially blocks",
)

safety.expire_native_waiting(db, 1)

check(
    deletion.get_intent(
        db, "intent-test"
    )["state"] == "expired",
    "Actual Delete Intent expired",
)

check(
    not safety.terminal_busy(db, 1),
    "Terminal released after intent expiration",
)

db.execute("ROLLBACK TO case_one")
db.execute("RELEASE case_one")

print("CORE 2: EXPIRED MAINTENANCE APPROVAL")

db.execute("SAVEPOINT case_two")

insert_approval(
    "expired-local",
    1,
    now - maintenance.TTL_SECONDS - 1,
)

insert_approval(
    "expired-foreign",
    2,
    now - maintenance.TTL_SECONDS - 1,
)

check(
    safety.terminal_busy(db, 1),
    "Expired approval initially blocks",
)

safety.expire_native_waiting(db, 1)

check(
    approval_state("expired-local") == "expired",
    "Expired approval released by original SQL",
)

check(
    not safety.terminal_busy(db, 1),
    "Terminal released after approval expiration",
)

check(
    approval_state("expired-foreign") == "approved",
    "Foreign terminal approval unchanged",
)

db.execute("ROLLBACK TO case_two")
db.execute("RELEASE case_two")

print("CORE 3: FRESH APPROVAL")

db.execute("SAVEPOINT case_three")

insert_approval(
    "fresh-local",
    1,
    now,
)

safety.expire_native_waiting(db, 1)

check(
    approval_state("fresh-local") == "approved",
    "Fresh approval preserved",
)

check(
    safety.terminal_busy(db, 1),
    "Fresh approval still blocks",
)

db.execute("ROLLBACK TO case_three")
db.execute("RELEASE case_three")

print("CORE 4: DISPATCHED AND RECOVERY PROTECTION")

for target_state in (
    "dispatched",
    "recovery_required",
):

    db.execute("SAVEPOINT recovery_case")

    created = (
        now - maintenance.TTL_SECONDS - 10
    )

    insert_approval(
        "physical-operation",
        1,
        created,
    )

    db.execute(
        """
        UPDATE wccr_terminal_maintenance_approval_v1
        SET state='dispatched',
            dispatched_at=?
        WHERE approval_id='physical-operation'
        """,
        (created + 1,),
    )

    if target_state == "recovery_required":

        db.execute(
            """
            UPDATE wccr_terminal_maintenance_approval_v1
            SET state='recovery_required'
            WHERE approval_id='physical-operation'
            """
        )

    safety.expire_native_waiting(db, 1)

    check(
        approval_state("physical-operation")
        == target_state,
        "Physical state preserved: " + target_state,
    )

    check(
        safety.terminal_busy(db, 1),
        "Physical operation remains blocked",
    )

    db.execute("ROLLBACK TO recovery_case")
    db.execute("RELEASE recovery_case")

print("CORE 5: ATOMIC HOUSEKEEPING FAILURE")

db.execute("SAVEPOINT failure_case")

insert_waiting(now - 121)

db.execute(
    """
    CREATE TEMP TRIGGER
    wccr_test_housekeeping_failure
    BEFORE UPDATE
    ON wccr_terminal_maintenance_approval_v1
    BEGIN
        SELECT RAISE(
            ABORT,
            'Injected housekeeping failure'
        );
    END
    """
)

insert_approval(
    "failure-approval",
    1,
    now - maintenance.TTL_SECONDS - 1,
)

try:

    safety.expire_native_waiting(db, 1)

except sqlite3.IntegrityError as exc:

    check(
        "Injected housekeeping failure" in str(exc),
        "Expected injected failure",
    )

else:

    raise AssertionError(
        "Injected failure was not raised"
    )

check(
    deletion.get_intent(
        db, "intent-test"
    )["state"] == "waiting_inventory",
    "Delete expiration rolled back atomically",
)

check(
    approval_state("failure-approval") == "approved",
    "Maintenance approval unchanged",
)

check(
    db.in_transaction,
    "Outer transaction preserved after failure",
)

db.execute("ROLLBACK TO failure_case")
db.execute("RELEASE failure_case")

print("CORE 6: INTEGRITY")

check(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity",
)

check(
    not db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    "SQLite foreign key integrity",
)

db.rollback()
db.close()

# ============================================================
# REUSE B4A INTEGRATED CALLER TEST
# ============================================================

check(
    previous_test.is_file(),
    "Previous integrated caller test available",
)

test_source = previous_test.read_text(
    encoding="utf-8-sig"
)

# Update only candidate checkpoints and fixture schema.
# Keep the original permission and operation tests.

for name in (
    safety_name,
    operations_name,
):

    old_hash = {
        safety_name:
            "48C0962F5364FC13A669496F765649B7ADE064B17394AA632B9F56291CDC5242",
        operations_name:
            "DC6DB4BD53068E291BC300E6405DDDA265F0A8DCB9AD0E6A65D48B34C5D59107",
    }[name]

    test_source = replace_once(
        test_source,
        old_hash,
        digest(candidate / name),
        "Integrated candidate checkpoint updated",
    )

old_schema = """CREATE TABLE wccr_terminal_employee_delete_intent_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    expires_at INTEGER
);"""

new_schema = """CREATE TABLE wccr_terminal_employee_delete_intent_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    expires_at INTEGER,
    finished_at INTEGER,
    error_code TEXT
);"""

test_source = replace_once(
    test_source,
    old_schema,
    new_schema,
    "Integrated fixture expiration columns",
)

old_assertion = """            result["terminal_busy"] is True,
            "Unresolved expired operation remains fail-closed","""

new_assertion = """            result["terminal_busy"] is False,
            "Expired undispatched operation released","""

test_source = replace_once(
    test_source,
    old_assertion,
    new_assertion,
    "Integrated expiration expectation updated",
)

# Confirm that the original test's candidate loader
# resolves the staged files and original backups.

test_path = stage / "test_integrated_housekeeping.py"

test_path.write_bytes(
    test_source.encode("utf-8")
)

compile(
    test_source,
    str(test_path),
    "exec",
)

print("=" * 76)
print("RUNNING INTEGRATED CALLER REGRESSION")

result = subprocess.run(
    [
        sys.executable,
        "-B",
        "-u",
        str(test_path),
        str(root),
        str(stage),
    ],
    cwd=str(root),
    capture_output=True,
    text=True,
    timeout=90,
)

print(result.stdout)

if result.stderr:
    print(result.stderr)

check(
    result.returncode == 0,
    "Integrated regression process",
)

check(
    "RESULT: B4A INTEGRATED CORE PASS"
    in result.stdout,
    "All original caller CORE tests passed",
)

check(
    result.stdout.count(
        "Expired undispatched operation released"
    ) == 2,
    "Both expiration paths verified through Catalog",
)

# ============================================================
# GUARDED INSTALLATION
# ============================================================

for name, expected in protected.items():

    check(
        digest(services / name) == expected,
        "Production unchanged before installation: " + name,
    )

check(
    digest(maintenance_path) == maintenance_hash,
    "Original maintenance service unchanged",
)

check(
    not (services / safety_name).exists(),
    "Safety target still absent",
)

install_order = (
    safety_name,
    operations_name,
    catalog_name,
)

final_hashes = {
    name: digest(candidate / name)
    for name in install_order
}

installed = []

try:

    for name in install_order:

        installed.append(name)

        shutil.copy2(
            candidate / name,
            services / name,
        )

        check(
            digest(services / name)
            == final_hashes[name],
            "Installed candidate verified: " + name,
        )

    for name, expected in protected.items():

        if name not in install_order:

            check(
                digest(services / name) == expected,
                "Protected source preserved: " + name,
            )

    check(
        digest(maintenance_path) == maintenance_hash,
        "Maintenance source preserved",
    )

except BaseException:

    print("INSTALLATION FAILED: ROLLBACK")

    for name in reversed(installed):

        target = services / name

        if name == safety_name:

            if target.exists():
                target.unlink()

            check(
                not target.exists(),
                "New safety module removed",
            )

        else:

            shutil.copy2(
                original / name,
                target,
            )

            check(
                digest(target) == protected[name],
                "Original restored: " + name,
            )

    raise

print("=" * 76)

for name in install_order:

    print("INSTALLED:", name)
    print("SHA256:", final_hashes[name])

print("BACKUP:", original)
print("HOUSEKEEPING CORE: PASS")
print("CATALOG / OPERATIONS REGRESSION: PASS")
print("RECOVERY PROTECTION: PASS")
print("HTTP ACTIVATION: PENDING")
print("PRODUCTION MIGRATION: PENDING")
print("RESULT: B4C GUARDED INSTALL PASS")