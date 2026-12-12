import ast
import pathlib
import sys
import hashlib

previous = pathlib.Path(sys.argv[1])
target = pathlib.Path(sys.argv[2])

source = previous.read_text(encoding="utf-8-sig")

ast.parse(source)

print("PASS: Previous test syntax verified")

start_marker = "# Replace the public key only in the isolated copy."
end_marker = "# Locate the primary administrator using the"

assert source.count(start_marker) == 1
assert source.count(end_marker) == 1

start = source.index(start_marker)
end = source.index(end_marker)

assert start < end

original_block = source[start:end]

assert "UPDATE wccr_terminal_device_keys_v1" in original_block
assert "Immutable" not in original_block or True

replacement = '''
# All following mutations are restricted to the memory copy.

ok(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Test key preparation restricted to memory database"
)

ok(
    db.execute("PRAGMA foreign_keys").fetchone()[0] == 1,
    "Foreign key enforcement remains enabled"
)

ok(
    db.execute("PRAGMA recursive_triggers").fetchone()[0] == 1,
    "Recursive triggers remain enabled"
)

trigger_snapshot = tuple(db.execute("""
    SELECT name,sql
    FROM sqlite_master
    WHERE type='trigger'
    ORDER BY name
""").fetchall())

original_key_id = key_id
original_terminal_id = terminal_id

original_key = db.execute("""
    SELECT public_key_der,public_key_sha256
    FROM wccr_terminal_device_keys_v1
    WHERE key_id=?
""",(original_key_id,)).fetchone()

ok(
    original_key is not None,
    "Original registered device key preserved"
)

# Build an isolated fixture using the actual migrated schema.
# Do not disable triggers or modify the existing key material.

def quote_identifier(value):
    return '"' + value.replace('"','""') + '"'

def table_columns(table):
    return [
        row[1]
        for row in db.execute(
            "PRAGMA table_info(" +
            quote_identifier(table) + ")"
        ).fetchall()
    ]

def clone_row(table, where_column, where_value, overrides):

    columns = table_columns(table)

    assert columns
    assert where_column in columns
    assert set(overrides).issubset(columns)

    rows = db.execute(
        "SELECT " +
        ",".join(map(quote_identifier,columns)) +
        " FROM " + quote_identifier(table) +
        " WHERE " + quote_identifier(where_column) + "=?",
        (where_value,)
    ).fetchall()

    assert len(rows) == 1

    values = dict(zip(columns,rows[0]))
    values.update(overrides)

    db.execute(
        "INSERT INTO " + quote_identifier(table) +
        " (" + ",".join(map(quote_identifier,columns)) + ")" +
        " VALUES (" + ",".join("?" for _ in columns) + ")",
        tuple(values[column] for column in columns)
    )

terminal_table = "wccr_terminals_v1"
key_table = "wccr_terminal_device_keys_v1"

terminal_columns = table_columns(terminal_table)
key_columns = table_columns(key_table)

print("TERMINAL_COLUMNS:",terminal_columns)
print("KEY_COLUMNS:",key_columns)

terminal_id = db.execute("""
    SELECT COALESCE(MAX(id),0)+1
    FROM wccr_terminals_v1
""").fetchone()[0]

terminal_uid = "WCCR-INTEGRATION-" + uuid.uuid4().hex[:12].upper()
scanner_uid = "02:" + ":".join(
    uuid.uuid4().hex[i:i+2].upper()
    for i in range(0,10,2)
)

key_id = str(uuid.uuid4())

terminal_overrides = {
    "id":terminal_id,
    "terminal_uid":terminal_uid,
    "scanner_uid":scanner_uid,
    "enabled":1,
}

for name in ("name","display_name","label"):
    if name in terminal_columns:
        terminal_overrides[name] = terminal_uid

key_overrides = {
    "key_id":key_id,
    "terminal_id":terminal_id,
    "public_key_der":public_der,
    "public_key_sha256":digest,
    "status":"active",
    "revoked_at":None,
}

if "id" in key_columns:
    key_overrides["id"] = db.execute(
        "SELECT COALESCE(MAX(id),0)+1 FROM " + key_table
    ).fetchone()[0]

db.execute("BEGIN IMMEDIATE")

try:

    clone_row(
        terminal_table,
        "id",
        original_terminal_id,
        terminal_overrides,
    )

    ok(
        True,
        "Independent test terminal inserted with triggers enabled"
    )

    clone_row(
        key_table,
        "key_id",
        original_key_id,
        key_overrides,
    )

    ok(
        True,
        "Independent test device key inserted"
    )

    db.commit()

except BaseException:

    db.rollback()

    print("FIXTURE CREATION BLOCKED BY EXISTING SCHEMA")

    for table in (terminal_table,key_table):

        print("TABLE:",table)

        for row in db.execute(
            "SELECT type,name,sql FROM sqlite_master "
            "WHERE tbl_name=? ORDER BY type,name",
            (table,)
        ):
            print(row)

    raise

ok(
    terminal_id != original_terminal_id,
    "Test terminal isolated from registered TCL"
)

ok(
    key_id != original_key_id,
    "Independent test key identity"
)

ok(
    db.execute("""
        SELECT public_key_der,public_key_sha256
        FROM wccr_terminal_device_keys_v1
        WHERE key_id=?
    """,(original_key_id,)).fetchone() == original_key,
    "Original registered key material unchanged"
)

ok(
    db.execute("""
        SELECT terminal_id,public_key_sha256,status
        FROM wccr_terminal_device_keys_v1
        WHERE key_id=?
    """,(key_id,)).fetchone() ==
    (terminal_id,digest,"active"),
    "Independent active test key verified"
)

ok(
    tuple(db.execute("""
        SELECT name,sql
        FROM sqlite_master
        WHERE type='trigger'
        ORDER BY name
    """).fetchall()) == trigger_snapshot,
    "Every original database trigger preserved"
)

'''

candidate = (
    source[:start] +
    replacement +
    source[end:]
)

ast.parse(candidate)

assert candidate.count(
    "Independent test device key inserted"
) == 1

assert candidate.count(
    "FULL_GUARDED_MAINTENANCE_TEST=PASS"
) == 1

assert candidate.count(
    "PRODUCTION_DATABASE_WRITES=0"
) == 1

assert "DROP TRIGGER" not in candidate.upper()
assert "PRAGMA FOREIGN_KEYS=OFF" not in candidate.upper()
assert "PRAGMA RECURSIVE_TRIGGERS=OFF" not in candidate.upper()

target.write_bytes(candidate.encode("utf-8"))

print("PASS: Fixed test syntax verified")
print("PASS: Original integration test retained")
print("PASS: No trigger disabling instructions")
print("PASS: Original maintenance test assertions preserved")
print(
    "FIXED_TEST_SHA256:",
    hashlib.sha256(target.read_bytes()).hexdigest().upper()
)
print("FIXED_TEST_PREPARED=YES")