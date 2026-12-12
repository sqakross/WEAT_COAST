import hashlib
import pathlib
import sqlite3
import sys
import time
import uuid

root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))

services = root / "services"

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
    "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    "terminal_scanner_inventory_payload_v1.py":
        "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",

    "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

    "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

protected = {
    path: sha(path)
    for directory in (
        services,
        root / "mobile_api",
        root / "inventory",
        root / "migrations",
    )
    for path in directory.rglob("*.py")
}

from services import terminal_scanner_inventory_runtime_v1 as runtime

from services.terminal_scanner_inventory_payload_v1 import (
    canonical_bytes,
    SIGNED_ACTION,
)

db_path = root / "instance" / "inventory.db"

ok(
    db_path.is_file(),
    "Production database located"
)

source = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

source.execute("PRAGMA query_only=ON")

ok(
    source.execute(
        "PRAGMA query_only"
    ).fetchone()[0] == 1,
    "Production connection is read-only"
)

db = sqlite3.connect(":memory:")

try:
    source.backup(db)
finally:
    source.close()

ok(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Independent memory database verified"
)

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

ok(
    db.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] == 1,
    "Foreign keys enabled"
)

ok(
    db.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] == 1,
    "Recursive triggers enabled"
)

revision = db.execute(
    "SELECT version_num FROM alembic_version"
).fetchall()

ok(
    revision == [("wccrterminal12",)],
    "Expected production migration revision"
)

def schema():
    return db.execute(
        """
        SELECT type, name, tbl_name, sql
        FROM sqlite_master
        ORDER BY type, name
        """
    ).fetchall()

original_schema = schema()

original_fk = sorted(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    key=repr,
)

print(
    "BASELINE_FOREIGN_KEY_VIOLATIONS:",
    len(original_fk)
)

def quote(name):
    return '"' + name.replace('"', '""') + '"'

original_tables = [
    row[1]
    for row in original_schema
    if row[0] == "table"
    and not row[1].startswith("sqlite_")
]

def table_digest(name):
    digest = hashlib.sha256()
    cursor = db.execute(
        "SELECT * FROM " + quote(name)
    )
    row_hashes = []
    for row in cursor:
        row_hashes.append(
            hashlib.sha256(
                repr(tuple(row)).encode("utf-8")
            ).digest()
        )
    for item in sorted(row_hashes):
        digest.update(item)
    return len(row_hashes), digest.hexdigest()

original_data = {
    name: table_digest(name)
    for name in original_tables
}

ok(
    runtime.TABLE not in original_tables,
    "Inventory table not previously installed"
)

terminal = db.execute(
    """
    SELECT id, terminal_uid, scanner_uid
    FROM wccr_terminals_v1
    WHERE id=1
      AND terminal_uid='WCCR-TERMINAL-01'
      AND enabled=1
    """
).fetchall()

ok(
    len(terminal) == 1,
    "Expected enabled pilot terminal"
)

terminal_id, terminal_uid, scanner_uid = terminal[0]

keys = db.execute(
    """
    SELECT key_id
    FROM wccr_terminal_device_keys_v1
    WHERE terminal_id=?
      AND status='active'
      AND revoked_at IS NULL
    """,
    (terminal_id,),
).fetchall()

ok(
    len(keys) == 1,
    "Unique active pilot key"
)

key_id = keys[0][0]

db.execute("BEGIN IMMEDIATE")

try:
    runtime.install(db)
    db.commit()
except BaseException:
    db.rollback()
    raise

ok(
    runtime.TABLE in [
        row[1]
        for row in schema()
        if row[0] == "table"
    ],
    "Inventory schema installed on production copy"
)

current_schema = schema()

ok(
    all(
        row in current_schema
        for row in original_schema
    ),
    "Every original schema object preserved"
)

new_objects = [
    row for row in current_schema
    if row not in original_schema
]

print("NEW_SCHEMA_OBJECTS:")

for row in new_objects:
    print(row[0], row[1])

ok(
    all(
        table_digest(name) == digest
        for name, digest in original_data.items()
    ),
    "Every original table preserved after schema installation"
)

now = int(time.time())

def context(accepted_at):
    return {
        "terminal_id": terminal_id,
        "terminal_uid": terminal_uid,
        "scanner_uid": scanner_uid,
        "key_id": key_id,
        "session_id": str(uuid.uuid4()),
        "request_id": str(uuid.uuid4()),
        "action": SIGNED_ACTION,
        "accepted_at": accepted_at,
    }

def store(ids, at):
    return runtime.store_verified(
        db,
        context=context(at),
        signed_payload=canonical_bytes({
            "physical_inventory": ids,
            "physical_count": len(ids),
            "captured_at": at,
        }),
        issued_at=at,
    )

db.execute("BEGIN IMMEDIATE")

try:
    result = store([1, 2, 3], now)

    ok(
        result["state"] == "accepted",
        "Inventory storage compatible with actual ERP schema"
    )

    snapshot = runtime.require_fresh_snapshot(
        db,
        terminal_id=terminal_id,
        now=now,
    )

    ok(
        snapshot["physical_inventory"] == [1, 2, 3],
        "Inventory round trip on production copy"
    )

    ok(
        snapshot["key_id"] == key_id,
        "Snapshot bound to actual registered key"
    )

    ok(
        snapshot["scanner_uid"] == scanner_uid,
        "Snapshot bound to actual scanner identity"
    )

    db.commit()

except BaseException:
    db.rollback()
    raise

# Inspect the actual fingerprint binding schema.
# Do not guess column names or modify bindings.

fingerprint_tables = []

for name in original_tables:

    if not name.startswith("wccr_terminal"):
        continue

    columns = {
        row[1]
        for row in db.execute(
            "PRAGMA table_info(" + quote(name) + ")"
        )
    }

    if {
        "terminal_id",
        "fingerprint_id",
        "user_id",
        "state",
    }.issubset(columns):

        fingerprint_tables.append(
            (name, "state")
        )

    elif {
        "terminal_id",
        "fingerprint_id",
        "user_id",
        "status",
    }.issubset(columns):

        fingerprint_tables.append(
            (name, "status")
        )

print("FINGERPRINT_TABLE_CANDIDATES:", fingerprint_tables)

ok(
    len(fingerprint_tables) == 1,
    "Unique actual fingerprint binding table"
)

binding_table, status_column = fingerprint_tables[0]

print("FINGERPRINT_BINDING_TABLE:", binding_table)

rows = db.execute(
    "SELECT fingerprint_id, user_id, "
    + quote(status_column)
    + " FROM " + quote(binding_table)
    + " WHERE terminal_id=?"
    + " ORDER BY fingerprint_id",
    (terminal_id,),
).fetchall()

print("ACTUAL_ERP_FINGERPRINT_BINDINGS:")

for row in rows:
    print(row)

# Comparison uses simulated scanner inventory.
# No physical scanner commands are performed.

physical = {1, 2, 3}

active = {
    fingerprint_id
    for fingerprint_id, user_id, status in rows
    if status == "active"
}

pending = {
    fingerprint_id
    for fingerprint_id, user_id, status in rows
    if status == "pending"
}

recovery = {
    fingerprint_id
    for fingerprint_id, user_id, status in rows
    if status == "recovery_required"
}

comparison = {
    "physical": sorted(physical),
    "active": sorted(active),
    "pending": sorted(pending),
    "recovery_required": sorted(recovery),
    "active_present": sorted(active & physical),
    "active_missing": sorted(active - physical),
    "recovery_present": sorted(recovery & physical),
    "recovery_missing": sorted(recovery - physical),
    "unassigned_physical": sorted(
        physical - active - pending - recovery
    ),
}

print()
print("SIMULATED_INVENTORY_COMPARISON:")

for name, values in comparison.items():
    print(name.upper() + ":", values)

ok(
    not (
        set(comparison["unassigned_physical"])
        & (active | pending | recovery)
    ),
    "Unassigned classification excludes protected bindings"
)

db.execute("BEGIN IMMEDIATE")

try:
    store([], now + 1)

    empty = runtime.require_fresh_snapshot(
        db,
        terminal_id=terminal_id,
        now=now + 1,
    )

    ok(
        empty["physical_count"] == 0
        and empty["physical_inventory"] == [],
        "Empty inventory compatible with production schema"
    )

    db.rollback()

except BaseException:
    db.rollback()
    raise

db.execute("BEGIN IMMEDIATE")

try:
    restored = runtime.require_fresh_snapshot(
        db,
        terminal_id=terminal_id,
        now=now + 1,
    )

    ok(
        restored["physical_inventory"] == [1, 2, 3],
        "Rollback preserves committed inventory"
    )

    db.rollback()

except BaseException:
    db.rollback()
    raise

ok(
    all(
        table_digest(name) == digest
        for name, digest in original_data.items()
    ),
    "Every original database table remains unchanged"
)

ok(
    all(
        row in schema()
        for row in original_schema
    ),
    "Every original database trigger and schema object preserved"
)

ok(
    sorted(
        db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        key=repr,
    ) == original_fk,
    "No new foreign key violations"
)

ok(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)],
    "Database integrity verified"
)

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "All protected production files unchanged"
)

db.close()

print()
print("=" * 76)
print("FINAL VERIFICATION")
print("=" * 76)

print("CORE_TESTS_PASS=" + str(checks))
print("PROTECTED_FILES:", len(protected))
print("ORIGINAL_TABLES_PRESERVED:", len(original_tables))
print("PRODUCTION_SCHEMA_COMPATIBILITY=PASS")
print("INVENTORY_STORAGE_ON_COPY=PASS")
print("INVENTORY_COMPARISON_PREVIEW=PASS")
print("DATABASE_INTEGRITY_TEST=PASS")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("REAL_SIGNED_INVENTORY_INTEGRATION=PENDING")
print("PRODUCTION_MIGRATION_APPLIED=NO")
print("LIVE_DELETE_ENABLED=NO")