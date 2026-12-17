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


def replace_once(source, old, new):

    if source.count(old) != 1:

        raise AssertionError(
            "Expected unique source anchor: " + old
        )

    return source.replace(old, new, 1)


source = backup.read_text(encoding="utf-8-sig")

assert "WCCR_REPLACEMENT_CONTEXT_FIX_V1" not in source

source = replace_once(
    source,
    "    match_context(approval, context)",
    """    # WCCR_REPLACEMENT_CONTEXT_FIX_V1
    signed_action = context.get("action")

    require(
        signed_action in (
            "MAINTENANCE_COMPLETE",
            "MAINTENANCE_RECONCILE",
        )
    )

    accepted_at = match_context(
        approval,
        context,
        signed_action,
    )

    require(valid_id(accepted_at))
    require(accepted_at <= now + 5)
    require(now - accepted_at <= 30)"""
)

ast.parse(source)

candidate.write_text(
    source,
    encoding="utf-8",
)

print("PASS: Exact maintenance context call corrected")
print("PASS: Candidate Python syntax")

regression = previous_test.read_text(
    encoding="utf-8-sig"
)

regression = replace_once(
    regression,
    '''), patch.object(
    module,
    "match_context",
    lambda approval, context: None,
''',
    ""
)

regression = replace_once(
    regression,
    '''    "session_id": str(uuid.uuid4()),
}''',
    '''    "session_id": str(uuid.uuid4()),
    "action": "MAINTENANCE_COMPLETE",
    "accepted_at": now,
}'''
)

regression = replace_once(
    regression,
    '''    "completed_at": now - 1,
}''',
    '''    "completed_at": now - 1,
    "scanner_uid": context["scanner_uid"],
    "key_id": context["key_id"],
}'''
)

regression = replace_once(
    regression,
    '''    except (PermissionError, ValueError):''',
    '''    except (PermissionError, ValueError, RuntimeError):'''
)

anchor = '''    denied(
        lambda: resume(timestamp=now + 301),
        "Stale continuation rejected",
    )'''

extra = '''

    # WCCR REAL MAINTENANCE CONTEXT TESTS

    from services.terminal_maintenance_approval_v1 import (
        match_context as actual_match_context,
    )

    check(
        module.match_context is actual_match_context,
        "Actual maintenance context validator active",
    )

    for field, value in (
        ("scanner_uid", "02:00:00:00:00:99"),
        ("key_id", str(uuid.uuid4())),
        ("terminal_id", 2),
        ("terminal_id", True),
        ("action", "MAINTENANCE_DISPATCH"),
        ("action", "ADMIN_COMPLETE"),
        ("accepted_at", None),
        ("accepted_at", now - 31),
        ("accepted_at", now + 6),
    ):

        changed = dict(context)
        changed[field] = value

        denied(
            lambda: resume(ctx=changed),
            "Invalid verified context rejected: "
            + field + "=" + str(value),
        )

    for field in (
        "scanner_uid",
        "key_id",
        "action",
        "accepted_at",
    ):

        changed = dict(context)
        del changed[field]

        denied(
            lambda: resume(ctx=changed),
            "Missing context field rejected: " + field,
        )

    check(
        no_enrollment(),
        "Invalid context creates no enrollment",
    )
'''

regression = replace_once(
    regression,
    anchor,
    anchor + extra,
)

regression = replace_once(
    regression,
    'print("SIGNED CONTEXT VALIDATION: FIXTURE")',
    'print("MAINTENANCE CONTEXT VALIDATION: ACTUAL")',
)

ast.parse(regression)

test.write_text(
    regression,
    encoding="utf-8",
)

print("PASS: Previous CORE regression preserved")
print("PASS: Context fixture removed")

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

assert (
    "CORE REPLACEMENT CONTINUATION TESTS: PASS"
    in result.stdout
)

assert (
    "MAINTENANCE CONTEXT VALIDATION: ACTUAL"
    in result.stdout
)

assert (
    "Actual maintenance context validator active"
    in result.stdout
)

print("=" * 76)
print("REAL MAINTENANCE CONTEXT REGRESSION: PASS")
print("=" * 76)