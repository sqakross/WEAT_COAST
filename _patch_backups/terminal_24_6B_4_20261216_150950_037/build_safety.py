import ast
import hashlib
import sqlite3
import sys
import shutil
import types
from pathlib import Path

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
services = root / "services"

def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

catalog_name = "terminal_admin_employee_catalog_v1.py"
operations_name = "terminal_admin_employee_operations_v1.py"
safety_name = "terminal_admin_scanner_safety_v1.py"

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

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Checkpoint: " + name,
    )

check(
    not (services / safety_name).exists(),
    "New safety module does not overwrite production",
)

original = stage / "original"
candidate = stage / "candidate"

original.mkdir()
candidate.mkdir()

for name in (catalog_name, operations_name):
    shutil.copy2(services / name, original / name)
    check(
        digest(original / name) == protected[name],
        "Backup verified: " + name,
    )

sys.path.insert(0, str(root))

from services import terminal_employee_delete_intent_v1 as deletion
from services import terminal_maintenance_approval_v1 as maintenance

check(
    isinstance(deletion.TABLE, str)
    and deletion.TABLE.startswith("wccr_"),
    "Actual employee delete intent table",
)

# Resolve the actual maintenance approval table from
# the installed production module, not a guessed name.

maintenance_source = (
    services / "terminal_maintenance_approval_v1.py"
).read_text(encoding="utf-8-sig")

maintenance_tree = ast.parse(maintenance_source)

tables = set()

for node in ast.walk(maintenance_tree):
    if isinstance(node, ast.Constant):
        value = node.value
        if (
            isinstance(value, str)
            and value.startswith("wccr_")
            and "approval" in value
            and value.replace("_", "").isalnum()
        ):
            tables.add(value)

check(
    len(tables) == 1,
    "Unique actual maintenance approval table",
)

maintenance_table = next(iter(tables))

print("DELETE TABLE:", deletion.TABLE)
print("MAINTENANCE TABLE:", maintenance_table)

safety = '''
"""WCCR native terminal administration safety checks."""

import sqlite3

BUSY_RULES = (
    (
        "wccr_terminal_enrollment_intent_v1",
        ("queued", "reserved", "recovery_required"),
    ),
    (
        "wccr_terminal_fingerprint_v1",
        ("pending", "recovery_required"),
    ),
    (
        DELETE_TABLE_PLACEHOLDER,
        ("waiting_inventory",),
    ),
    (
        MAINTENANCE_TABLE_PLACEHOLDER,
        ("approved", "dispatched", "recovery_required"),
    ),
)


def require_transaction(connection):

    if (
        not isinstance(connection, sqlite3.Connection)
        or not connection.in_transaction
        or connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1
    ):
        raise PermissionError("Invalid terminal transaction")


def valid_id(value):

    return type(value) is int and value > 0


def terminal_busy(connection, terminal_id):

    require_transaction(connection)

    if not valid_id(terminal_id):
        raise PermissionError("Invalid terminal identity")

    for table, states in BUSY_RULES:

        placeholders = ",".join("?" for _ in states)

        row = connection.execute(
            "SELECT 1 FROM " + table
            + " WHERE terminal_id=?"
            + " AND state IN (" + placeholders + ")"
            + " LIMIT 1",
            (terminal_id, *states),
        ).fetchone()

        if row is not None:
            return True

    return False


def slot_facts(connection, user_id, finger_slot):

    require_transaction(connection)

    if (
        not valid_id(user_id)
        or type(finger_slot) is not int
        or finger_slot not in (1, 2)
    ):
        raise PermissionError("Invalid employee slot")

    occupied = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state != 'revoked'
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone() is not None

    historical = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state='revoked'
          AND verified_at IS NOT NULL
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone() is not None

    return occupied, historical


def foreign_slot_occupied(
    connection, terminal_id, user_id, finger_slot
):

    require_transaction(connection)

    if (
        not valid_id(terminal_id)
        or not valid_id(user_id)
        or type(finger_slot) is not int
        or finger_slot not in (1, 2)
    ):
        raise PermissionError("Invalid employee slot")

    return connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id != ?
          AND user_id=?
          AND finger_slot=?
          AND state != 'revoked'
        LIMIT 1
        """,
        (terminal_id, user_id, finger_slot),
    ).fetchone() is not None
'''

safety = safety.replace(
    "DELETE_TABLE_PLACEHOLDER",
    repr(deletion.TABLE),
).replace(
    "MAINTENANCE_TABLE_PLACEHOLDER",
    repr(maintenance_table),
)

compile(safety, safety_name, "exec")

(candidate / safety_name).write_bytes(
    safety.encode("utf-8")
)

def replace_once(source, old, new, label):

    check(source.count(old) == 1, label)

    return source.replace(old, new, 1)


def functions(source):

    return {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


def replace_node(source, node, replacement):

    lines = source.splitlines(keepends=True)

    def offset(line, column):
        return (
            sum(len(x) for x in lines[:line - 1])
            + len(
                lines[line - 1].encode("utf-8")[:column]
                .decode("utf-8")
            )
        )

    start = offset(node.lineno, node.col_offset)
    end = offset(node.end_lineno, node.end_col_offset)

    return source[:start] + replacement + source[end:]


# ============================================================
# OPERATIONS
# ============================================================

operations_original = (
    original / operations_name
).read_text(encoding="utf-8-sig")

operations = operations_original

fn = functions(operations)["operation_context"]

returns = [
    node for node in ast.walk(fn)
    if isinstance(node, ast.Return)
]

check(
    len(returns) == 1
    and ast.unparse(returns[0].value)
        == "(actor_id, terminal_id, bridge)",
    "Exact shared operation context",
)

operations = replace_node(
    operations,
    returns[0],
    "require(not terminal_busy(connection, terminal_id))\n\n"
    "    return actor_id, terminal_id, bridge",
)

operations += '''

# WCCR_NATIVE_SCANNER_SAFETY_V1
from services.terminal_admin_scanner_safety_v1 import terminal_busy
'''

compile(operations, operations_name, "exec")

before = functions(operations_original)
after = functions(operations)

check(
    set(before) == set(after),
    "Operations function inventory preserved",
)

for name in before:
    if name != "operation_context":
        check(
            ast.dump(before[name]) == ast.dump(after[name]),
            "Original operation preserved: " + name,
        )

(candidate / operations_name).write_bytes(
    operations.encode("utf-8")
)

# ============================================================
# CATALOG
# ============================================================

catalog_original = (
    original / catalog_name
).read_text(encoding="utf-8-sig")

catalog = catalog_original

fn = functions(catalog)["employee_catalog"]

busy_nodes = [
    node for node in ast.walk(fn)
    if isinstance(node, ast.Assign)
    and len(node.targets) == 1
    and isinstance(node.targets[0], ast.Name)
    and node.targets[0].id == "busy"
]

check(
    len(busy_nodes) == 1,
    "Unique original catalog busy check",
)

catalog = replace_node(
    catalog,
    busy_nodes[0],
    "busy = terminal_busy(connection, terminal_id)",
)

anchor = '            state = item["state"]'

replacement = '''            state = item["state"]

            occupied, historical = slot_facts(
                connection, user_id, item["slot"]
            )

            foreign_occupied = foreign_slot_occupied(
                connection,
                terminal_id,
                user_id,
                item["slot"],
            )

            register_allowed = (
                not occupied
                and (
                    not historical
                    or (
                        replacement_allowed == 1
                        and can_replace
                    )
                )
            )

            delete_allowed = native_employee_authorization(
                connection,
                authenticated_actor_id=actor_id,
                terminal_id=terminal_id,
                user_id=user_id,
                account_active=account_active,
                replacement=False,
            )(actor_id, terminal_id, "delete_one") is True

            replacement_authorized = native_employee_authorization(
                connection,
                authenticated_actor_id=actor_id,
                terminal_id=terminal_id,
                user_id=user_id,
                account_active=account_active,
                replacement=True,
            )(actor_id, terminal_id, "delete_one") is True
'''

catalog = replace_once(
    catalog,
    anchor,
    replacement,
    "Unique catalog slot projection",
)

# Extend the existing boolean expressions by AST.
# Preserve all original conditions.

additions = {
    "can_register": "register_allowed",
    "can_reregister": (
        "can_enroll and can_revoke "
        "and replacement_authorized "
        "and not foreign_occupied"
    ),
    "can_delete": "delete_allowed",
}

for key, extra in additions.items():

    fn = functions(catalog)["employee_catalog"]

    matches = []

    for node in ast.walk(fn):

        if not isinstance(node, ast.Dict):
            continue

        for k, v in zip(node.keys, node.values):

            if (
                isinstance(k, ast.Constant)
                and k.value == key
            ):
                matches.append(v)

    check(
        len(matches) == 1,
        "Unique catalog flag: " + key,
    )

    old = matches[0]

    catalog = replace_node(
        catalog,
        old,
        "bool((" + ast.unparse(old)
        + ") and (" + extra + "))",
    )

catalog += '''

# WCCR_NATIVE_SCANNER_SAFETY_V1
from services.terminal_admin_scanner_safety_v1 import (
    terminal_busy,
    slot_facts,
    foreign_slot_occupied,
)
from services.terminal_employee_maintenance_authorization_v1 import (
    authorization as native_employee_authorization,
)
'''

compile(catalog, catalog_name, "exec")

(candidate / catalog_name).write_bytes(
    catalog.encode("utf-8")
)

check(True, "Complete candidate syntax")

# ============================================================
# ISOLATED CORE SAFETY TEST
# ============================================================

module = types.ModuleType(
    "services.terminal_admin_scanner_safety_v1"
)

exec(
    compile(safety, safety_name, "exec"),
    module.__dict__,
)

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")

for table, states in module.BUSY_RULES:

    if table == "wccr_terminal_fingerprint_v1":

        db.execute(
            "CREATE TABLE " + table + " ("
            "terminal_id INTEGER, "
            "state TEXT, "
            "user_id INTEGER, "
            "finger_slot INTEGER, "
            "verified_at TEXT)"
        )

    else:

        db.execute(
            "CREATE TABLE " + table + " ("
            "terminal_id INTEGER, state TEXT)"
        )

db.commit()

db.execute("BEGIN")

check(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Isolated SQLite memory",
)

check(
    module.terminal_busy(db, 1) is False,
    "Empty terminal available",
)

for table, states in module.BUSY_RULES:

    for state in states:

        db.execute("SAVEPOINT busy_test")

        db.execute(
            "INSERT INTO " + table
            + "(terminal_id,state) VALUES (?,?)",
            (1, state),
        )

        check(
            module.terminal_busy(db, 1) is True,
            "Busy blocked: " + table + "/" + state,
        )

        check(
            module.terminal_busy(db, 2) is False,
            "Other terminal unaffected",
        )

        db.execute("ROLLBACK TO busy_test")
        db.execute("RELEASE busy_test")

        check(
            module.terminal_busy(db, 1) is False,
            "Busy state cleared after rollback",
        )

fp = "wccr_terminal_fingerprint_v1"

db.execute(
    "INSERT INTO " + fp + " VALUES (?,?,?,?,?)",
    (2, "active", 201, 1, "verified"),
)

check(
    module.slot_facts(db, 201, 1) == (True, False),
    "Global occupied slot detected",
)

check(
    module.foreign_slot_occupied(db, 1, 201, 1),
    "Foreign terminal binding detected",
)

check(
    not module.foreign_slot_occupied(db, 2, 201, 1),
    "Local binding is not foreign",
)

check(
    module.slot_facts(db, 201, 2) == (False, False),
    "Independent second slot available",
)

db.execute(
    "UPDATE " + fp + " SET state='revoked'"
)

check(
    module.slot_facts(db, 201, 1) == (False, True),
    "Verified revoked history detected",
)

check(
    not module.foreign_slot_occupied(db, 1, 201, 1),
    "Revoked foreign binding does not occupy slot",
)

for invalid in (0, -1, True, None, "1"):

    try:
        module.terminal_busy(db, invalid)
    except PermissionError:
        check(True, "Invalid terminal rejected")
    else:
        raise AssertionError("Invalid terminal accepted")

db.execute("SAVEPOINT missing_schema")

db.execute(
    "DROP TABLE " + maintenance_table
)

try:
    module.terminal_busy(db, 1)
except sqlite3.OperationalError:
    check(True, "Missing schema fails closed")
else:
    raise AssertionError("Missing schema treated as safe")

db.execute("ROLLBACK TO missing_schema")
db.execute("RELEASE missing_schema")

db.rollback()

try:
    module.terminal_busy(db, 1)
except PermissionError:
    check(True, "Missing transaction rejected")
else:
    raise AssertionError("Missing transaction accepted")

check(
    db.execute("PRAGMA integrity_check").fetchone()[0]
        == "ok",
    "SQLite integrity",
)

db.close()

# ============================================================
# FINAL STAGING VERIFICATION
# ============================================================

for name, expected in protected.items():

    check(
        digest(services / name) == expected,
        "Production unchanged: " + name,
    )

for name in (
    safety_name,
    operations_name,
    catalog_name,
):

    path = candidate / name

    print("=" * 76)
    print("CANDIDATE:", name)
    print("SHA256:", digest(path))

    for i, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        print(f"{i:06d}: {line}")

print("=" * 76)
print("SCANNER SAFETY CORE: PASS")
print("CATALOG CANDIDATE: PREPARED")
print("OPERATIONS CANDIDATE: PREPARED")
print("INTEGRATED CALLER TESTS: PENDING")
print("PRODUCTION INSTALLATION: PENDING")
print("RESULT: B4 SAFETY STAGING PASS")