import ast
import hashlib
import pathlib
import sqlite3
import sys

root = pathlib.Path(sys.argv[1])
backup = pathlib.Path(sys.argv[2])

policy = root / "services" / "terminal_maintenance_policy_v1.py"

target = root / "services" / "terminal_employee_delete_policy_v1.py"

installed = False

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

try:
    print("WCCR TERMINAL - STEP 17.3A.1")
    print("MODE: EMPLOYEE DELETE POLICY")
    print("DATABASE MODIFIED: NO")
    print("ANDROID MODIFIED: NO")
    print("LIVE DELETE ENABLED: NO")
    print("=" * 80)

    require(
        policy.is_file(),
        "Existing maintenance policy available"
    )

    original = policy.read_bytes()

    tree = ast.parse(original)

    require(
        any(
            isinstance(node, ast.FunctionDef)
            and node.name == "plan_delete"
            for node in tree.body
        ),
        "Existing maintenance planner verified"
    )

    require(
        not target.exists(),
        "New employee policy target absent"
    )

    source = '''"""Employee-scoped fingerprint deletion policy.

Validation only. No authorization grants, database writes,
scanner commands or changes to existing maintenance policy.
"""

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    fingerprint_id,
    inventory,
)

import sqlite3


def plan_employee_delete(
    connection,
    *,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    physical_inventory,
):
    identity(terminal_id)
    identity(user_id)
    fingerprint_id(target_id)

    require(
        type(finger_slot) is int
        and finger_slot in (1, 2),
        "Invalid employee fingerprint slot"
    )

    require(
        isinstance(connection, sqlite3.Connection),
        "SQLite connection required"
    )

    require(
        connection.in_transaction,
        "Active transaction required"
    )

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1,
        "Foreign keys required"
    )

    before = inventory(physical_inventory)

    require(
        target_id in before,
        "Target fingerprint missing from scanner"
    )

    rows = connection.execute(
        """
        SELECT user_id, finger_slot, fingerprint_id,
               state, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state != 'revoked'
        """,
        (terminal_id,)
    ).fetchall()

    active = set()
    occupied = set()
    employee_slots = set()
    matched = []

    for owner, slot, fid, state, verified in rows:

        require(
            state in (
                "active",
                "pending",
                "recovery_required",
            ),
            "Unknown live fingerprint state"
        )

        require(
            state == "active",
            "Unfinished enrollment or recovery exists"
        )

        identity(owner)
        fingerprint_id(fid)

        require(
            type(slot) is int and slot in (1, 2),
            "Invalid live fingerprint slot"
        )

        require(
            fid not in occupied,
            "Conflicting live fingerprint ID"
        )

        require(
            (owner, slot) not in employee_slots,
            "Conflicting employee fingerprint slot"
        )

        occupied.add(fid)
        employee_slots.add((owner, slot))
        active.add(fid)

        if fid == target_id:

            require(
                owner == user_id,
                "Fingerprint belongs to another employee"
            )

            require(
                slot == finger_slot,
                "Fingerprint slot mismatch"
            )

            require(
                verified is not None,
                "Fingerprint binding not verified"
            )

            matched.append((owner, slot, fid))

    require(
        len(matched) == 1,
        "Unique active employee binding required"
    )

    require(
        active.issubset(set(before)),
        "Active ERP binding missing from scanner"
    )

    unfinished = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
          AND state IN (
              'queued',
              'reserved',
              'recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,)
    ).fetchone()

    require(
        unfinished is None,
        "Unfinished enrollment blocks employee deletion"
    )

    after = tuple(
        fid for fid in before
        if fid != target_id
    )

    require(
        (active - {target_id}).issubset(set(after)),
        "Another active fingerprint would be removed"
    )

    return {
        "terminal_id": terminal_id,
        "user_id": user_id,
        "finger_slot": finger_slot,
        "target_id": target_id,
        "action": "delete_one",
        "before": before,
        "expected_after": after,
    }
'''

    compile(source, str(target), "exec")

    sys.path.insert(0, str(root))

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    plan = namespace["plan_employee_delete"]

    # Isolated database. Never open production SQLite.

    db = sqlite3.connect(":memory:")

    db.execute("PRAGMA foreign_keys=ON")

    db.executescript("""
        CREATE TABLE wccr_terminal_fingerprint_v1 (
            terminal_id INTEGER,
            user_id INTEGER,
            finger_slot INTEGER,
            fingerprint_id INTEGER,
            state TEXT,
            verified_at TEXT
        );

        CREATE TABLE wccr_terminal_enrollment_intent_v1 (
            terminal_id INTEGER,
            state TEXT
        );
    """)

    db.execute("BEGIN")

    db.executemany(
        """
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (?,?,?,?,?,?)
        """,
        [
            (1,6,1,8,"active","verified"),
            (1,6,2,9,"active","verified"),
            (1,7,1,10,"active","verified"),
            (2,8,1,8,"active","verified"),
        ]
    )

    def execute(**changes):

        args = {
            "terminal_id": 1,
            "user_id": 6,
            "finger_slot": 1,
            "target_id": 8,
            "physical_inventory": [8,9,10,11],
        }

        args.update(changes)

        return plan(db, **args)

    def rejected(label, **changes):

        try:
            execute(**changes)

        except ValueError:
            print("PASS:", label)

        else:
            raise RuntimeError(
                "Unexpected acceptance: " + label
            )

    before_rows = db.execute(
        "SELECT * FROM wccr_terminal_fingerprint_v1"
    ).fetchall()

    result = execute()

    require(
        result["expected_after"] == (9,10,11),
        "Delete only selected employee fingerprint"
    )

    require(
        result["user_id"] == 6
        and result["finger_slot"] == 1,
        "Employee and slot identity preserved"
    )

    require(
        execute(
            finger_slot=2,
            target_id=9
        )["expected_after"] == (8,10,11),
        "Second fingerprint independently selectable"
    )

    rejected(
        "Other employee fingerprint rejected",
        target_id=10
    )

    rejected(
        "Wrong employee rejected",
        user_id=7
    )

    rejected(
        "Wrong slot rejected",
        finger_slot=2
    )

    rejected(
        "Invalid slot rejected",
        finger_slot=3
    )

    rejected(
        "Unassigned fingerprint rejected",
        target_id=11
    )

    rejected(
        "Missing physical target rejected",
        physical_inventory=[9,10,11]
    )

    rejected(
        "Missing unrelated active fingerprint rejected",
        physical_inventory=[8,9,11]
    )

    rejected(
        "Duplicate physical ID rejected",
        physical_inventory=[8,8,9,10]
    )

    require(
        db.execute(
            "SELECT * FROM wccr_terminal_fingerprint_v1"
        ).fetchall() == before_rows,
        "Planner performs no database writes"
    )

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET verified_at=NULL
        WHERE terminal_id=1 AND fingerprint_id=8
    """)

    rejected("Unverified target rejected")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET verified_at='verified'
        WHERE terminal_id=1 AND fingerprint_id=8
    """)

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='recovery_required'
        WHERE terminal_id=1 AND fingerprint_id=9
    """)

    rejected("Unresolved recovery blocks deletion")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='pending'
        WHERE terminal_id=1 AND fingerprint_id=9
    """)

    rejected("Pending fingerprint blocks deletion")

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='active'
        WHERE terminal_id=1 AND fingerprint_id=9
    """)

    db.execute("""
        INSERT INTO wccr_terminal_enrollment_intent_v1
        VALUES (1,'reserved')
    """)

    rejected("Reserved enrollment blocks deletion")

    db.execute("""
        DELETE FROM wccr_terminal_enrollment_intent_v1
    """)

    db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (1,7,2,8,'active','verified')
    """)

    rejected("Conflicting live binding rejected")

    db.rollback()
    db.close()

    require(
        policy.read_bytes() == original,
        "Original maintenance policy unchanged"
    )

    staged = backup / target.name
    staged.write_bytes(source.encode("utf-8"))

    compile(staged.read_bytes(), str(staged), "exec")

    require(
        not target.exists(),
        "Final installation guard"
    )

    with target.open("xb") as output:
        installed = True
        output.write(staged.read_bytes())

    require(
        target.read_bytes() == staged.read_bytes(),
        "Installed employee policy verified"
    )

    require(
        policy.read_bytes() == original,
        "Existing maintenance protection preserved"
    )

    print()
    print("SHA256:", sha(target.read_bytes()))
    print("EMPLOYEE DELETE POLICY: INSTALLED")
    print("EXISTING MAINTENANCE POLICY: UNCHANGED")
    print("LIVE DELETE ENABLED: NO")
    print("DATABASE MODIFIED: NO")
    print("ERP RESTART: NOT REQUIRED")
    print("RESULT: PASS")

except Exception as exc:

    print("FAIL:", repr(exc))

    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: VERIFIED")

    print("RESULT: FAIL")
    sys.exit(1)
