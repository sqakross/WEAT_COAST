import ast
import hashlib
import os
import re
import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

target = root / "services/terminal_session_http_v1.py"
unified = root / "services/terminal_enrollment_unified_v1.py"

EXPECTED = (
    "531548C48EE07D746299092419005F2E9"
    "A065B3B8D43892B3BFFCCDC1F05F028"
)

EXPECTED_UNIFIED = (
    "5005BB5EE8C0DFB2F7A8F0904676FFAC"
    "3D3A3C26C5FC06DAB7EA79134B0F599A"
)

count = 0

def digest(data):
    return hashlib.sha256(data).hexdigest().upper()

def check(condition, label):
    global count
    if not condition:
        raise RuntimeError(label)
    count += 1
    print("PASS:", label, flush=True)

print("WCCR TERMINAL - STEP 2.28D.11A")
print("=" * 80)
print("MODE: RECOVERY DISCOVERY INSTALL + CORE TEST")
print("DATABASE MODIFICATION: NO")
print("PHYSICAL FINGERPRINT MUTATION: NO")

original = target.read_bytes()
unified_original = unified.read_bytes()

check(
    digest(original) == EXPECTED,
    "Approved STATUS checkpoint"
)

check(
    digest(unified_original) == EXPECTED_UNIFIED,
    "Approved recovery routing checkpoint"
)

raw = original.decode("utf-8")
newline = "\r\n" if "\r\n" in raw else "\n"
source = raw.replace("\r\n", "\n")

marker = "WCCR_RESERVED_RECOVERY_DISCOVERY_V1"

check(
    marker not in source,
    "Patch not previously installed"
)

tree = ast.parse(source)

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "status_operation"
]

check(
    len(nodes) == 1,
    "Unique STATUS operation"
)

operation = ast.get_source_segment(source, nodes[0])

check(
    "include_enrollment" in operation
    and "enrollment_pending" in operation,
    "Existing extended STATUS contract"
)

strings = [
    n.value for n in ast.walk(nodes[0])
    if isinstance(n, ast.Constant)
    and isinstance(n.value, str)
    and "wccr_terminal_enrollment_intent_v1" in n.value
    and "queued" in n.value
]

check(
    len(strings) == 1,
    "Unique pending enrollment query"
)

old_sql = strings[0]

pattern = (
    r"AND\s+state\s*=\s*'queued'"
    r"\s+AND\s+binding_id\s+IS\s+NULL"
)

replacement = """
AND (
    (state='queued' AND binding_id IS NULL)
    OR
    (state='reserved' AND binding_id IS NOT NULL)
)
"""

new_sql, changed = re.subn(
    pattern,
    replacement,
    old_sql,
    flags=re.IGNORECASE
)

check(
    changed == 1,
    "Exact queued-only predicate located"
)

check(
    source.count(old_sql) == 1,
    "Unique SQL source anchor"
)

candidate = source.replace(
    old_sql, new_sql, 1
)

candidate = candidate.replace(
    "def status_operation(",
    "# " + marker + "\n"
    "def status_operation(",
    1
)

compile(candidate, str(target), "exec")

check(True, "Candidate Python syntax")

reversed_source = candidate.replace(
    new_sql, old_sql, 1
).replace(
    "# " + marker + "\n", "", 1
)

check(
    reversed_source == source,
    "All unrelated STATUS logic preserved"
)

check(
    "recovery_required" in
    unified_original.decode("utf-8")
    and "scanner_id_occupied" in
    unified_original.decode("utf-8")
    and "enrollment_interrupted" in
    unified_original.decode("utf-8"),
    "Existing guarded recovery path available"
)

# Test actual candidate SQL in isolated SQLite.
# No production records are written.

db = sqlite3.connect(":memory:")

try:
    db.execute("""
        CREATE TABLE
        wccr_terminal_enrollment_intent_v1 (
            terminal_id INTEGER,
            state TEXT,
            binding_id INTEGER
        )
    """)

    def pending(terminal_id=1):
        return db.execute(
            new_sql,
            (terminal_id,)
        ).fetchone() is not None

    def scenario(label, rows, expected):
        db.execute(
            "DELETE FROM "
            "wccr_terminal_enrollment_intent_v1"
        )

        db.executemany(
            "INSERT INTO "
            "wccr_terminal_enrollment_intent_v1 "
            "VALUES (?,?,?)",
            rows
        )

        check(
            pending() is expected,
            label
        )

    scenario(
        "Empty queue returns false",
        [],
        False
    )

    scenario(
        "Queued enrollment remains discoverable",
        [(1, "queued", None)],
        True
    )

    scenario(
        "Reserved enrollment discoverable",
        [(1, "reserved", 1)],
        True
    )

    scenario(
        "Other terminal reservation isolated",
        [(2, "reserved", 1)],
        False
    )

    scenario(
        "Recovery-required job does not repeat",
        [(1, "recovery_required", 1)],
        False
    )

    scenario(
        "Completed job ignored",
        [(1, "completed", 1)],
        False
    )

    scenario(
        "Cancelled job ignored",
        [(1, "cancelled", None)],
        False
    )

    scenario(
        "Malformed reserved job ignored",
        [(1, "reserved", None)],
        False
    )

    scenario(
        "Malformed queued job ignored",
        [(1, "queued", 1)],
        False
    )

finally:
    db.close()

# Inspect existing TEST reservation read-only.

db_path = root / "instance/inventory.db"

db = sqlite3.connect(
    db_path.resolve().as_uri() + "?mode=ro",
    uri=True,
    timeout=5
)

try:
    db.execute("PRAGMA query_only=ON")

    print("\nEXISTING TEST JOB")

    rows = db.execute("""
        SELECT i.id,
               i.state,
               i.binding_id,
               b.fingerprint_id,
               b.expires_at,
               CAST(strftime('%s','now') AS INTEGER)
        FROM wccr_terminal_enrollment_intent_v1 i
        LEFT JOIN
            wccr_terminal_enrollment_binding_v1 b
            ON b.binding_id=i.binding_id
        WHERE i.terminal_id=?
          AND i.user_id=?
    """, (1, 6)).fetchall()

    for row in rows:
        print(
            "INTENT:", row[0],
            "STATE:", row[1],
            "BINDING:", row[2],
            "FINGERPRINT:", row[3],
            "EXPIRED:",
            row[4] is not None
            and row[4] <= row[5]
        )

    check(
        len(rows) == 1
        and rows[0][0] == 1,
        "Existing TEST intent identified"
    )

finally:
    db.close()

data = candidate.replace(
    "\n", newline
).encode("utf-8")

saved = backup / "terminal_session_http_v1.original.py"
saved.write_bytes(original)

check(
    saved.read_bytes() == original,
    "Rollback backup verified"
)

check(
    target.read_bytes() == original,
    "Production STATUS unchanged during tests"
)

check(
    unified.read_bytes() == unified_original,
    "Existing recovery service unchanged"
)

temp = target.with_name(
    target.name + ".wccr_recovery_tmp"
)

installed = False

try:
    if temp.exists():
        raise RuntimeError(
            "Unexpected temporary file"
        )

    temp.write_bytes(data)
    os.replace(temp, target)
    installed = True

    check(
        target.read_bytes() == data,
        "Recovery discovery installed"
    )

    compile(
        target.read_bytes(),
        str(target),
        "exec"
    )

    check(
        unified.read_bytes() == unified_original,
        "Original recovery authorization preserved"
    )

except BaseException:
    if installed and target.read_bytes() == data:
        restore = target.with_name(
            target.name + ".wccr_restore_tmp"
        )
        restore.write_bytes(original)
        os.replace(restore, target)
        print("ROLLBACK: COMPLETE")
    raise

finally:
    if temp.exists():
        temp.unlink()

print("\n" + "=" * 80)
print("CORE CHECKS:", count)
print("QUEUED DISCOVERY: ENABLED")
print("RESERVED DISCOVERY: ENABLED")
print("RECOVERY REQUIRED REPEAT: DISABLED")
print("ORIGINAL SESSION AUTHORIZATION: PRESERVED")
print("DATABASE MODIFIED: NO")
print("ANDROID MODIFIED: NO")
print("FINGERPRINTS MODIFIED: NO")
print("SHA256 AFTER:", digest(target.read_bytes()))
print("BACKUP:", backup)
print("ERP RESTART REQUIRED")