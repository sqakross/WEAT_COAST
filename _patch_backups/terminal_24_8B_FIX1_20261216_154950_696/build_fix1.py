import ast
import hashlib
import sys
from pathlib import Path

previous = Path(sys.argv[1])
runner = Path(sys.argv[2])

source = previous.read_text(encoding="utf-8-sig")

before_hash = hashlib.sha256(
    previous.read_bytes()
).hexdigest()

start_anchor = 'print("\\nCORE 2: DATABASE DISCOVERY")'
end_anchor = 'print("\\nCORE 3: VERIFIED ONLINE BACKUP")'

assert source.count(start_anchor) == 1
assert source.count(end_anchor) == 1

start = source.index(start_anchor)
end = source.index(end_anchor)

assert start < end

replacement = '''
print("\\nCORE 2: EXACT ERP DATABASE")

database = (
    root / "instance" / "inventory.db"
).resolve(strict=True)

check(
    database.is_file(),
    "Expected ERP SQLite database exists",
)

print("DATABASE:", database)
print("DATABASE SIZE:", database.stat().st_size)

with closing(readonly(database)) as conn:

    schema = objects(conn)

    required = {
        "alembic_version",
        "user",
        INTENT,
        "wccr_terminals_v1",
    }

    missing = sorted(required - set(schema))

    print("MISSING REQUIRED TABLES:", missing)

    check(
        not missing,
        "Required production terminal schema exists",
    )

    current = revision(conn)

    print("ACTUAL DATABASE REVISION:", current)

    check(
        current == (PARENT,),
        "Exact expected production revision",
    )

    check(
        SCOPE not in schema
        and CONTINUATION not in schema,
        "Native admin migration not previously applied",
    )

    check(
        integrity(conn),
        "Production database integrity",
    )

    print(
        "EMPLOYEE COUNT:",
        conn.execute(
            'SELECT COUNT(*) FROM "user"'
        ).fetchone()[0],
    )

    print(
        "TERMINAL COUNT:",
        conn.execute(
            "SELECT COUNT(*) FROM wccr_terminals_v1"
        ).fetchone()[0],
    )

    print(
        "EXISTING FOREIGN KEY VIOLATIONS:",
        len(fk_errors(conn)),
    )

confirmation = stage / "confirmed_database.txt"

if not confirmation.exists():

    print("DATABASE PATH CONFIRMATION REQUIRED")
    print("RESULT: DATABASE PREFLIGHT PASS")

    sys.exit(10)

check(
    confirmation.read_text(
        encoding="utf-8-sig"
    ).strip() == str(database),
    "Operator confirmed exact ERP database",
)

'''

fixed = (
    source[:start]
    + replacement
    + source[end:]
)

assert fixed[:start] == source[:start]

assert fixed.endswith(source[end:])

ast.parse(fixed)

compile(
    fixed,
    str(runner),
    "exec",
)

runner.write_text(
    fixed,
    encoding="utf-8",
)

assert hashlib.sha256(
    previous.read_bytes()
).hexdigest() == before_hash

print("PASS: Previous runner unchanged")
print("PASS: Exact database discovery replaced")
print("PASS: Original migration checkpoints preserved")
print("PASS: Original backup implementation preserved")
print("PASS: Original atomic migration preserved")
print("PASS: Original rollback implementation preserved")
print("PASS: Original final verification preserved")
print("PASS: FIX1 Python syntax")
print("RESULT: FIX1 BUILD PASS")