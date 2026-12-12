import hashlib
import pathlib
import sqlite3
import sys
import time

from services.terminal_maintenance_schema_v1 import (
    install as install_base,
)

from services.terminal_maintenance_recovery_v1 import (
    install as install_recovery,
    housekeeping,
    reconcile,
)

from services.terminal_maintenance_approval_v1 import (
    approve,
    dispatch,
    complete,
    load,
)

from services.terminal_maintenance_policy_v1 import (
    MaintenanceRejected,
    plan_delete,
)

source = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

copy_path = work / "migration_test.db"

assert source != copy_path
assert not copy_path.exists()

checks = 0


def ok(condition, name):
    global checks

    if not condition:
        raise AssertionError(name)

    checks += 1
    print("PASS:", name, flush=True)


def reject(fn, name):
    try:
        fn()
    except (
        MaintenanceRejected,
        sqlite3.IntegrityError,
    ):
        ok(True, name)
        return

    raise AssertionError(
        "Expected rejection: " + name
    )


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def schema(db):
    return dict(
        (
            (kind, name),
            (table, sql),
        )
        for kind, name, table, sql
        in db.execute("""
            SELECT type,name,tbl_name,sql
            FROM sqlite_master
            ORDER BY type,name
        """)
    )


def table_digest(db, table):
    digest = hashlib.sha256()
    count = 0

    cursor = db.execute(
        "SELECT * FROM " + quote(table)
    )

    for row in cursor:

        raw = repr(tuple(row)).encode(
            "utf-8",
            errors="backslashreplace"
        )

        digest.update(
            len(raw).to_bytes(8,"big")
        )

        digest.update(raw)

        count += 1

    return count, digest.hexdigest()


def snapshot(db, tables):
    return {
        table: table_digest(db,table)
        for table in tables
    }


def integrity(db):
    return db.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)]


def foreign_violations(db):
    return sorted(
        repr(tuple(row))
        for row in db.execute(
            "PRAGMA foreign_key_check"
        )
    )


def table_exists(db, name):
    return db.execute("""
        SELECT 1
        FROM sqlite_master
        WHERE type='table'
          AND name=?
    """,(name,)).fetchone() is not None


production = sqlite3.connect(
    source.as_uri() + "?mode=ro",
    uri=True,
    timeout=10,
)

try:

    production.execute(
        "PRAGMA query_only=ON"
    )

    ok(
        production.execute(
            "PRAGMA query_only"
        ).fetchone()[0] == 1,
        "Production connection is read only"
    )

    db = sqlite3.connect(
        str(copy_path),
        timeout=10,
    )

    production.backup(db)

finally:
    production.close()


ok(
    copy_path.exists(),
    "Consistent SQLite backup created"
)

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

ok(
    integrity(db),
    "Original database copy integrity"
)

baseline_fk = foreign_violations(db)

print(
    "BASELINE FOREIGN KEY VIOLATIONS:",
    len(baseline_fk)
)

revision = db.execute("""
    SELECT version_num
    FROM alembic_version
""").fetchall()

print("ALEMBIC REVISION:", revision)

ok(
    revision == [("wccrterminal11",)],
    "Expected migration revision"
)

old_schema = schema(db)

old_tables = [
    name
    for kind,name in old_schema
    if kind == "table"
]

old_data = snapshot(
    db,old_tables
)

print(
    "EXISTING TABLE COUNT:",
    len(old_tables)
)

approval_table = (
    "wccr_terminal_maintenance_approval_v1"
)

receipt_table = (
    "wccr_terminal_maintenance_recovery_receipt_v1"
)

ok(
    not table_exists(db,approval_table),
    "Maintenance approval table absent"
)

ok(
    not table_exists(db,receipt_table),
    "Maintenance recovery table absent"
)

# First migration: verify transactional rollback.

db.execute("BEGIN IMMEDIATE")

install_base(db)
install_recovery(db)

ok(
    table_exists(db,approval_table),
    "Approval table created"
)

ok(
    table_exists(db,receipt_table),
    "Recovery receipt table created"
)

db.rollback()

ok(
    schema(db) == old_schema,
    "Full schema rollback verified"
)

ok(
    snapshot(db,old_tables) == old_data,
    "Full data rollback verified"
)

# Second migration: commit on the COPY only.

db.execute("BEGIN IMMEDIATE")

install_base(db)
install_recovery(db)

db.commit()

new_schema = schema(db)

ok(
    all(
        new_schema.get(key) == value
        for key,value in old_schema.items()
    ),
    "All original database objects preserved"
)

ok(
    snapshot(db,old_tables) == old_data,
    "All original table contents preserved"
)

new_objects = set(new_schema) - set(old_schema)

new_triggers = [
    name
    for kind,name in new_objects
    if kind == "trigger"
]

ok(
    len(new_triggers) == 12,
    "All twelve maintenance triggers installed"
)

ok(
    integrity(db),
    "Migrated database integrity"
)

ok(
    foreign_violations(db) == baseline_fk,
    "No new foreign key violations"
)

ok(
    db.execute("""
        SELECT COUNT(*) FROM
        wccr_terminal_maintenance_approval_v1
    """).fetchone()[0] == 0,
    "Maintenance approval storage initially empty"
)

ok(
    db.execute("""
        SELECT COUNT(*) FROM
        wccr_terminal_maintenance_recovery_receipt_v1
    """).fetchone()[0] == 0,
    "Maintenance recovery storage initially empty"
)

# Validate the actual TEST terminal records.

terminal_id = 1
user_id = 6

rows = db.execute("""
    SELECT fingerprint_id,user_id,state
    FROM wccr_terminal_fingerprint_v1
    WHERE terminal_id=?
    ORDER BY fingerprint_id
""",(terminal_id,)).fetchall()

print("TEST TERMINAL ERP RECORDS:")

for row in rows:
    print(row)

active = [
    row for row in rows
    if row[2] == "active"
]

pending = [
    row for row in rows
    if row[2] == "pending"
]

recovery = [
    row for row in rows
    if row[2] == "recovery_required"
]

ok(
    len(active) == 0,
    "TEST terminal has no active bindings"
)

ok(
    len(pending) == 0,
    "TEST terminal has no pending fingerprints"
)

ok(
    all(row[1] == user_id for row in rows),
    "Existing TEST bindings belong to expected user"
)

ok(
    recovery == [(3,6,"recovery_required")],
    "Expected TEST recovery binding preserved"
)

unfinished = db.execute("""
    SELECT COUNT(*)
    FROM wccr_terminal_enrollment_intent_v1
    WHERE terminal_id=?
      AND state IN ('queued','reserved')
""",(terminal_id,)).fetchone()[0]

ok(
    unfinished == 0,
    "No queued or reserved enrollment"
)

# Test the actual database constraints using
# simulated terminal evidence.
#
# No real scanner commands.
# No production administrator authorization.

db.execute("BEGIN IMMEDIATE")

now = int(time.time())

def test_authorize(actor,terminal,action):
    return (
        actor == 1
        and terminal == 1
        and action == "delete_all"
    )


def create_approval(timestamp):
    return approve(
        db,
        actor_id=1,
        terminal_id=terminal_id,
        scanner_uid="COPY-TEST-SCANNER",
        key_id="COPY-TEST-KEY",
        action="delete_all",
        target_id=None,
        physical_inventory=[1,2,3],
        reason="Isolated migration test",
        now=timestamp,
        authorize=test_authorize,
    )


def context(action,timestamp):
    return {
        "terminal_id":terminal_id,
        "scanner_uid":"COPY-TEST-SCANNER",
        "key_id":"COPY-TEST-KEY",
        "action":action,
        "issued_at":timestamp,
        "accepted_at":timestamp,
    }


def send(aid,timestamp):
    return dispatch(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_DISPATCH",
            timestamp
        ),
        physical_inventory=[1,2,3],
        authorize=test_authorize,
    )


def recover(aid,timestamp,ids):
    return reconcile(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_RECONCILE",
            timestamp
        ),
        physical_inventory=ids,
    )


plan = plan_delete(
    db,
    terminal_id=terminal_id,
    physical_inventory=[1,2,3],
    action="delete_all",
)

ok(
    plan["expected_after"] == (),
    "TEST cleanup plan valid on real schema"
)

ok(
    plan["recovery_ids"] == (3,),
    "TEST recovery fingerprint identified"
)

aid = create_approval(now)

ok(
    load(db,aid)["state"] == "approved",
    "Approval created on migrated copy"
)

reject(
    lambda: create_approval(now),
    "Parallel maintenance approval rejected"
)

ok(
    send(aid,now+1)["expected_after"] == (),
    "Dispatch compatible with real database"
)

reject(
    lambda: send(aid,now+2),
    "Repeated dispatch rejected"
)

ok(
    housekeeping(
        db,
        terminal_id=terminal_id,
        now=now+121,
    )["recovery_required"] == 1,
    "Lost response enters recovery"
)

ok(
    recover(
        aid,
        now+122,
        [3]
    )["state"] == "recovery_required",
    "Incomplete physical cleanup remains blocked"
)

ok(
    recover(
        aid,
        now+123,
        []
    )["state"] == "completed",
    "Simulated empty inventory resolves maintenance"
)

ok(
    recover(
        aid,
        now+124,
        []
    )["state"] == "completed",
    "Lost recovery receipt safely retrieved"
)

ok(
    snapshot(db,old_tables) == old_data,
    "Maintenance workflow preserves existing ERP records"
)

db.rollback()

ok(
    db.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_maintenance_approval_v1
    """).fetchone()[0] == 0,
    "Simulated approval rolled back"
)

ok(
    db.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_maintenance_recovery_receipt_v1
    """).fetchone()[0] == 0,
    "Simulated recovery receipt rolled back"
)

ok(
    snapshot(db,old_tables) == old_data,
    "All original data preserved after workflow"
)

ok(
    integrity(db),
    "Final database copy integrity"
)

ok(
    foreign_violations(db) == baseline_fk,
    "Final foreign key verification"
)

ok(
    db.execute("""
        SELECT version_num FROM alembic_version
    """).fetchall() == revision,
    "Original Alembic revision preserved"
)

db.close()

print("COPY DATABASE:",copy_path)
print("CORE_TESTS_PASS="+str(checks))
print("MIGRATION_COPY_VERIFIED=YES")
print("PHYSICAL_INVENTORY_SIMULATED=YES")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")