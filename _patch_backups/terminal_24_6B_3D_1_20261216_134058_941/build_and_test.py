import ast
import sys
import subprocess

from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])
candidate = Path(sys.argv[3])
previous_test = Path(sys.argv[4])
test = Path(sys.argv[5])

sys.path.insert(0, str(root))

from services.terminal_maintenance_payload_v1 import ACTIONS


def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)


def replace_once(source, old, new):

    check(
        source.count(old) == 1,
        "Unique patch anchor: " + old.strip()[:80],
    )

    return source.replace(old, new, 1)


print("ACTUAL MAINTENANCE ACTIONS:", ACTIONS)

check(
    ACTIONS["maintenance.confirm"]
    == "MAINTENANCE_CONFIRM",
    "Actual confirmation action verified",
)

check(
    ACTIONS["maintenance.reconcile"]
    == "MAINTENANCE_RECONCILE",
    "Actual reconciliation action verified",
)

check(
    ACTIONS["maintenance.dispatch"]
    == "MAINTENANCE_DISPATCH",
    "Actual dispatch action verified",
)

source = backup.read_text(
    encoding="utf-8-sig"
)

check(
    "WCCR_REPLACEMENT_SIGNED_ACTION_FIX_V1"
    not in source,
    "Patch not previously installed",
)

source = replace_once(
    source,
    '            "MAINTENANCE_COMPLETE",',
    '            "MAINTENANCE_CONFIRM",',
)

source = replace_once(
    source,
    "    # WCCR_REPLACEMENT_CONTEXT_FIX_V1",
    """    # WCCR_REPLACEMENT_CONTEXT_FIX_V1
    # WCCR_REPLACEMENT_SIGNED_ACTION_FIX_V1""",
)

ast.parse(source)

candidate.write_text(
    source,
    encoding="utf-8",
)

check(
    "MAINTENANCE_COMPLETE" not in source,
    "Invalid legacy action removed",
)

print("PASS: Candidate syntax")

regression = previous_test.read_text(
    encoding="utf-8-sig"
)

regression = replace_once(
    regression,
    '    "action": "MAINTENANCE_COMPLETE",',
    '    "action": "MAINTENANCE_CONFIRM",',
)

regression = replace_once(
    regression,
    '        ("action", "MAINTENANCE_DISPATCH"),',
    '''        ("action", "MAINTENANCE_DISPATCH"),
        ("action", "MAINTENANCE_COMPLETE"),''',
)

anchor = '''    result = resume()

    check(
        result["state"] == "queued",
        "Actual enrollment intent created",
    )'''

extra = '''    # Validate the actual reconciliation action
    # with the existing context validator.

    reconcile_context = dict(
        context,
        action="MAINTENANCE_RECONCILE",
    )

    db.execute(
        "SAVEPOINT test_reconcile_action"
    )

    reconciled = resume(ctx=reconcile_context)

    check(
        reconciled["state"] == "queued",
        "Actual reconciliation action accepted",
    )

    db.execute(
        "ROLLBACK TO test_reconcile_action"
    )

    db.execute(
        "RELEASE test_reconcile_action"
    )

    check(
        no_enrollment(),
        "Reconciliation test rollback verified",
    )

'''

regression = replace_once(
    regression,
    anchor,
    extra + anchor,
)

ast.parse(regression)

test.write_text(
    regression,
    encoding="utf-8",
)

print("PASS: Previous CORE regression preserved")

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
    "CORE REPLACEMENT CONTINUATION TESTS: PASS",
    "MAINTENANCE CONTEXT VALIDATION: ACTUAL",
    "Actual reconciliation action accepted",
    "Invalid verified context rejected: action=MAINTENANCE_COMPLETE",
):

    check(
        marker in result.stdout,
        "Regression marker: " + marker,
    )

print("=" * 76)
print("SIGNED ACTION CONTRACT CORE TESTS: PASS")
print("=" * 76)