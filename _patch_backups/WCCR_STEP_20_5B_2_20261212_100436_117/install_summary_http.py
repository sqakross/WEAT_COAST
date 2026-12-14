import ast
import hashlib
import os
import shutil
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace

root = Path.cwd()
backup = Path(os.environ["WCCR_PATCH_BACKUP"])

print("=" * 80)
print("WCCR TERMINAL - STEP 20.5B.2")
print("POST-COMMIT ATTENDANCE SUMMARY INTEGRATION")
print("MODE: GUARDED INSTALL + ISOLATED CORE TEST")
print("=" * 80)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

checkpoints = {
    "services/terminal_attendance_http_v1.py":
        "403D66AA4D790CA8EAA693AA5126120C4CB5DC8E082D14CE7498104A77F1BBB1",
    "services/terminal_shift_summary_erp_v1.py":
        "2ABA9167A931E7BA83F8E2122B4BFBC25DC31A3521A1C5AF6E2E72A2922EB621",
    "services/terminal_shift_summary_v1.py":
        "804C3CDD3FA23C7C74ED7ED633F392A4A0A8E37A8FF95AB04777974CB8278F27",
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/mobile_hours_shared_v2.py":
        "B219DB1F4D512383168538503D87433A2F95EC26062FC4520E19195BDA6BF9E9",
    "mobile_api/enrollment_http_v27.py":
        "8991AA9D84A74FAF5C753EEF27F7E31E194374ECEAE58FA52B5ED9158B8FD930",
}

for name, expected in checkpoints.items():
    assert digest(root / name) == expected, name
    print("PASS: Checkpoint", name)

target = root / "services/terminal_attendance_http_v1.py"

protected = {
    path: digest(path)
    for folder in ("services", "mobile_api")
    for path in (root / folder).rglob("*.py")
    if path != target
}

original_bytes = target.read_bytes()
original = original_bytes.decode("utf-8-sig")
source = original.replace("\r\n", "\n")

assert "WCCR_POST_COMMIT_SUMMARY_V1" not in source

old = '''        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )'''

new = '''        result = GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )

        if action == "attendance.clock_out":
            return _wccr_attach_closed_shift_summary(
                conn,
                result,
            )

        return result'''

assert source.count(old) == 1, "Exact authorization anchor mismatch"

candidate = source.replace(old, new)

helper = '''

# WCCR_POST_COMMIT_SUMMARY_V1
# Optional display data. Never change attendance results.

def _wccr_summary_runtime():
    from flask import current_app

    app = current_app._get_current_object()
    extension = app.extensions.get("sqlalchemy")

    if extension is None:
        raise RuntimeError("SQLAlchemy unavailable")

    db = getattr(extension, "db", extension)

    if not hasattr(db, "session"):
        raise RuntimeError("SQLAlchemy session unavailable")

    return db, app


def _wccr_summary_calculate(
    db, app, *, user_id, shift_id, started_at, ended_at
):
    from datetime import datetime, timezone
    from services.terminal_shift_summary_erp_v1 import (
        calculate_terminal_summary,
    )

    return calculate_terminal_summary(
        db,
        app,
        user_id=user_id,
        shift_id=shift_id,
        started_at=started_at,
        ended_at=ended_at,
        now=datetime.now(timezone.utc),
    )


def _wccr_attach_closed_shift_summary(conn, result):

    try:
        if conn.in_transaction:
            return result

        if type(result) is not dict:
            return result

        if result.get("action") != "out":
            return result

        if result.get("event_created") is not True:
            return result

        user_id = result.get("user_id")
        shift_id = result.get("shift_id")

        if type(user_id) is not int or user_id <= 0:
            return result

        if type(shift_id) is not int or shift_id <= 0:
            return result

        row = conn.execute(
            """
            SELECT started_at, ended_at
            FROM employee_time_shifts
            WHERE id = ?
              AND user_id = ?
              AND ended_at IS NOT NULL
            """,
            (shift_id, user_id),
        ).fetchone()

        if row is None or conn.in_transaction:
            return result

        db, app = _wccr_summary_runtime()

        summary = _wccr_summary_calculate(
            db,
            app,
            user_id=user_id,
            shift_id=shift_id,
            started_at=row[0],
            ended_at=row[1],
        )

        if type(summary) is not dict:
            return result

        if summary.get("version") != 1:
            return result

        if summary.get("user_id") != user_id:
            return result

        if summary.get("shift_id") != shift_id:
            return result

        if summary.get("calculation_only") is not True:
            return result

        if summary.get("payroll_approved") is not False:
            return result

        if summary.get("scope") != "workday":
            return result

        import json

        encoded = json.dumps(
            summary,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        if not 0 < len(encoded) <= 2048:
            return result

        enriched = dict(result)
        enriched["shift_summary_v1"] = encoded

        return enriched

    except Exception as exc:
        try:
            from flask import current_app

            current_app.logger.warning(
                "WCCR_TERMINAL_SUMMARY_UNAVAILABLE: %s",
                type(exc).__name__,
            )
        except Exception:
            pass

        return result
'''

candidate += "\n" + helper

tree = ast.parse(candidate)
compile(candidate, str(target), "exec")

print("PASS: Complete candidate Python syntax")

# Verify original authorization call is unchanged.

old_tree = ast.parse(source)

def authorization_calls(tree):
    return [
        ast.dump(node, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "execute"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id ==
            "GuardedTerminalSessionAuthorization"
    ]

assert authorization_calls(old_tree) == authorization_calls(tree)
assert len(authorization_calls(tree)) == 1

print("PASS: Original signed authorization call unchanged")

# Test the actual candidate helper in isolation.
# No production database connection.

names = {
    "_wccr_summary_runtime",
    "_wccr_summary_calculate",
    "_wccr_attach_closed_shift_summary",
}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in names
]

assert len(nodes) == 3

module = ast.Module(body=nodes, type_ignores=[])
namespace = {}

exec(
    compile(module, "<summary-core>", "exec"),
    namespace,
)

attach = namespace["_wccr_attach_closed_shift_summary"]

db = sqlite3.connect(":memory:")

db.execute("""
    CREATE TABLE employee_time_shifts (
        id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        started_at TEXT NOT NULL,
        ended_at TEXT
    )
""")

db.execute("""
    INSERT INTO employee_time_shifts
    VALUES (
        62,
        6,
        '2026-12-11 15:47:00',
        '2026-12-11 23:01:00'
    )
""")

db.commit()

base = {
    "action": "out",
    "user_id": 6,
    "shift_id": 62,
    "event_created": True,
    "requires_review": False,
    "status": "closed",
    "active_pause": None,
}

summary = {
    "version": 1,
    "user_id": 6,
    "shift_id": 62,
    "available": True,
    "scope": "workday",
    "status": "auto_lunch_estimate",
    "clock_in": "7:47 AM",
    "clock_out": "3:01 PM",
    "worked_seconds": 24240,
    "lunch_seconds": 1800,
    "recorded_lunch_seconds": 0,
    "auto_lunch_seconds": 1800,
    "break_seconds": 0,
    "day_shift_seconds": 26040,
    "shift_elapsed_seconds": 26040,
    "calculation_only": True,
    "payroll_approved": False,
}

calls = []

def runtime():
    return object(), object()

def calculate(db_object, app, **kwargs):
    calls.append(kwargs)
    return dict(summary)

namespace["_wccr_summary_runtime"] = runtime
namespace["_wccr_summary_calculate"] = calculate

result = attach(db, base)

assert result is not base
assert "shift_summary_v1" not in base
assert type(result["shift_summary_v1"]) is str
assert json.loads(result["shift_summary_v1"]) == summary
assert len(calls) == 1
assert calls[0]["user_id"] == 6
assert calls[0]["shift_id"] == 62

for key, value in base.items():
    assert result[key] == value

print("PASS: Committed Clock Out enriched")
print("PASS: Original attendance fields preserved")
print("PASS: Optional summary is bounded JSON string")
print("PASS: Original result not mutated")

db.execute("BEGIN")

assert attach(db, base) is base
assert len(calls) == 1
assert db.in_transaction

db.rollback()

print("PASS: Active transaction blocks summary")
print("PASS: Helper never commits attendance transaction")

assert attach(db, dict(base, action="in")).get(
    "shift_summary_v1"
) is None

print("PASS: Clock In unchanged")

assert attach(db, dict(base, user_id=999)).get(
    "shift_summary_v1"
) is None

print("PASS: Employee and shift ownership enforced")

assert attach(db, dict(base, shift_id=999)).get(
    "shift_summary_v1"
) is None

print("PASS: Missing shift safely ignored")

assert attach(db, dict(base, event_created=False)).get(
    "shift_summary_v1"
) is None

print("PASS: Non-created event unchanged")

namespace["_wccr_summary_calculate"] = (
    lambda *args, **kwargs: dict(summary, user_id=999)
)

assert attach(db, base) is base

print("PASS: Mismatched summary identity rejected")

namespace["_wccr_summary_calculate"] = (
    lambda *args, **kwargs: dict(summary, payroll_approved=True)
)

assert attach(db, base) is base

print("PASS: Payroll approval claim rejected")

namespace["_wccr_summary_calculate"] = (
    lambda *args, **kwargs: dict(summary, extra="x" * 3000)
)

assert attach(db, base) is base

print("PASS: Oversized optional payload rejected")

def failure(*args, **kwargs):
    raise RuntimeError("Injected calculator failure")

namespace["_wccr_summary_calculate"] = failure

assert attach(db, base) is base

print("PASS: Calculator failure preserves successful Clock Out")

namespace["_wccr_summary_runtime"] = failure

assert attach(db, base) is base

print("PASS: Missing Flask runtime preserves Clock Out")

assert db.execute(
    "SELECT COUNT(*) FROM employee_time_shifts"
).fetchone()[0] == 1

assert not db.in_transaction

db.close()

print("PASS: Isolated attendance rows unchanged")

# Install only after all isolated tests pass.

original_backup = backup / "terminal_attendance_http_v1.original.py"
staged = backup / "terminal_attendance_http_v1.candidate.py"

shutil.copy2(target, original_backup)

original_hash = checkpoints[
    "services/terminal_attendance_http_v1.py"
]

assert digest(original_backup) == original_hash

if b"\r\n" in original_bytes:
    candidate = candidate.replace("\n", "\r\n")

encoding = (
    "utf-8-sig"
    if original_bytes.startswith(b"\xef\xbb\xbf")
    else "utf-8"
)

staged.write_bytes(candidate.encode(encoding))

candidate_hash = digest(staged)

assert digest(target) == original_hash

temporary = target.with_name(
    "terminal_attendance_http_v1.wccr-install.tmp"
)

assert not temporary.exists()

installed = False

try:
    shutil.copy2(staged, temporary)
    os.replace(temporary, target)
    installed = True

    assert digest(target) == candidate_hash

    compile(
        target.read_bytes(),
        str(target),
        "exec",
    )

    for path, expected in protected.items():
        assert digest(path) == expected, str(path)

    print("PASS: Installed source verified")
    print("PASS: All protected sources unchanged")

except BaseException:
    if installed and digest(target) == candidate_hash:
        shutil.copy2(original_backup, temporary)
        os.replace(temporary, target)

        assert digest(target) == original_hash

        print("PASS: Original source restored")

    raise

finally:
    if temporary.exists():
        temporary.unlink()

print("=" * 80)
print("SUMMARY HTTP INTEGRATION: INSTALLED")
print("ATTENDANCE AUTHORIZATION MODIFIED: NO")
print("ATTENDANCE CALCULATOR MODIFIED: NO")
print("PRODUCTION DATABASE CONNECTION: NO")
print("PRODUCTION DATABASE MODIFIED: NO")
print("ERP RESTARTED: NO")
print("ANDROID MODIFIED: NO")
print("PROTECTED FILES:", len(protected))
print("HTTP SHA256:", candidate_hash)
print("CHECKPOINT:", backup)
print("LIVE HTTP VERIFICATION: PENDING")
print("RESULT: PASS - INSTALL AND ISOLATED CORE TEST")