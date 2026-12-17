import ast
import sys
import subprocess

from pathlib import Path

root = Path(sys.argv[1])
previous_candidate = Path(sys.argv[2])
previous_test = Path(sys.argv[3])
candidate = Path(sys.argv[4])
test = Path(sys.argv[5])


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def replace_once(source, old, new):

    check(
        source.count(old) == 1,
        "Unique source anchor: " + old.strip()[:70],
    )

    return source.replace(old, new, 1)


source = previous_candidate.read_text(
    encoding="utf-8-sig"
)

check(
    "WCCR_EMPLOYEE_MAINTENANCE_AUTHORIZATION_V1"
    in source,
    "Original authorization candidate verified",
)

check(
    "WCCR_EMPLOYEE_TARGET_ELIGIBILITY_V1"
    not in source,
    "FIX not previously applied",
)

anchor = """            if account_active(user_id) is not True:
                return False
"""

addition = """

            # WCCR_EMPLOYEE_TARGET_ELIGIBILITY_V1
            #
            # The revoke permission does not itself enforce
            # employee time-tracking eligibility.
            #
            # Preserve the native employee catalog scope.

            employee = connection.execute(
                '''
                SELECT role,
                       employee_time_tracking_enabled
                FROM "user"
                WHERE id=?
                ''',
                (user_id,),
            ).fetchone()

            if employee is None:
                return False

            role, tracking_enabled = employee

            if type(role) is not str:
                return False

            if not role.strip():
                return False

            if role.strip().lower() == "technician":
                return False

            if tracking_enabled != 1:
                return False
"""

source = replace_once(
    source,
    anchor,
    anchor + addition,
)

ast.parse(source)

candidate.write_text(
    source,
    encoding="utf-8",
)

check(
    True,
    "Candidate Python syntax",
)

regression = previous_test.read_text(
    encoding="utf-8-sig"
)

anchor = '''check(
    not allowed(employee=204),
    "Employee without time tracking denied",
)'''

extra = '''

check(
    not allowed(employee=203, replacement=True),
    "Technician replacement denied",
)

check(
    not allowed(employee=204, replacement=True),
    "Replacement without time tracking denied",
)

check(
    not allowed(employee=999),
    "Unknown employee denied",
)

# Account remains active in the test provider,
# but no longer exists in the actual user table.

active_users.add(999)

check(
    not allowed(employee=999),
    "Missing database employee rejected",
)

active_users.remove(999)

# Eligibility must be checked on every authorization,
# not only when the adapter is constructed.

existing_adapter = adapter()

db.execute(
    """
    UPDATE "user"
    SET employee_time_tracking_enabled=0
    WHERE id=201
    """
)

check(
    not existing_adapter(101,1,"delete_one"),
    "Disabled time tracking invalidates existing adapter",
)

db.execute(
    """
    UPDATE "user"
    SET employee_time_tracking_enabled=1
    WHERE id=201
    """
)

check(
    existing_adapter(101,1,"delete_one"),
    "Restored time tracking permits authorized deletion",
)

db.execute(
    """
    UPDATE "user"
    SET role='technician'
    WHERE id=201
    """
)

check(
    not existing_adapter(101,1,"delete_one"),
    "Role change invalidates existing adapter",
)

db.execute(
    """
    UPDATE "user"
    SET role='user'
    WHERE id=201
    """
)

check(
    existing_adapter(101,1,"delete_one"),
    "Eligible employee scope restored",
)
'''

regression = replace_once(
    regression,
    anchor,
    anchor + extra,
)

ast.parse(regression)

test.write_text(
    regression,
    encoding="utf-8",
)

check(
    True,
    "Previous CORE regression preserved",
)

result = subprocess.run(
    [
        sys.executable,
        "-B",
        "-u",
        str(test),
        str(root),
        str(candidate),
    ],
    cwd=str(root),
    capture_output=True,
    text=True,
)

print(result.stdout)

if result.stderr:

    print("PYTHON STDERR:")
    print(result.stderr)

print("REGRESSION EXIT CODE:", result.returncode)

if result.returncode != 0:
    sys.exit(result.returncode)

for marker in (
    "EMPLOYEE MAINTENANCE AUTHORIZATION CORE TESTS: PASS",
    "Ineligible technician target denied",
    "Employee without time tracking denied",
    "Technician replacement denied",
    "Replacement without time tracking denied",
    "Disabled time tracking invalidates existing adapter",
    "Role change invalidates existing adapter",
    "Delegated actor cannot perform technical deletion",
    "Delegated actor cannot clear scanner",
    "Authorization performs no database writes",
):

    check(
        marker in result.stdout,
        "Regression marker: " + marker,
    )

print("=" * 76)
print("EMPLOYEE TARGET ELIGIBILITY FIX CORE TESTS: PASS")
print("=" * 76)