import ast
import hashlib
import os
import shutil
import sys

from pathlib import Path

root = Path(sys.argv[1]).resolve()
candidate = Path(sys.argv[2]).resolve()
stage = Path(sys.argv[3]).resolve()

report = root / "WCCR_STEP_24_9A_1.txt"

package = [
    (
        root / "services" / "terminal_admin_http_v1.py",
        candidate / "terminal_admin_http_v1.py",
        "A1D64CA90EE797EB5303A4517006BF4A27"
        "E615763BA4719EA38A385F8D70508F",
        "D60D878035DAC2A8DB4AEB714424831F81"
        "D4E8FEC9F8F171B5B353439988FF85",
    ),
    (
        root / "mobile_api" / "enrollment_http_v27.py",
        candidate / "enrollment_http_v27.py",
        "95D0FEF36C6B5EA0406F1C24DAE0B676"
        "84ABBE2AAC558BCC55ED0AE656C05205",
        "DF7675D9396CAE77C33B914E8031AC434"
        "9091CB5F02957B9051D879A8A6692C1",
    ),
]


def check(condition, label):

    if not condition:
        raise RuntimeError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def replace_atomic(target, data):

    temp = target.with_name(
        target.name + ".wccr_activity_install.tmp"
    )

    if temp.exists():

        raise RuntimeError(
            "Unexpected temporary file: " + str(temp)
        )

    try:

        with temp.open("xb") as stream:

            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temp, target)

    finally:

        if temp.exists():

            temp.unlink()


print("=" * 76)
print("WCCR TERMINAL - STEP 24.9A.2")
print("MODE: GUARDED PRODUCTION SOURCE INSTALLATION")
print("=" * 76)

print("\nCORE 1: VERIFIED SIGNED TEST REPORT")

check(
    report.is_file(),
    "Previous signed test report exists",
)

report_text = report.read_text(
    encoding="utf-8-sig",
    errors="replace",
)

# PowerShell transcript may use UTF-16.

if "\x00" in report_text:

    report_text = report.read_text(
        encoding="utf-16",
        errors="replace",
    )

report_lines = {
    line.strip()
    for line in report_text.splitlines()
}

for marker in (
    "REAL ECDSA ACTIVITY: PASS",
    "SIGNED REPLAY PROTECTION: PASS",
    "EXACT 30 SECOND TIMEOUT: PASS",
    "PERMISSION REVOCATION: PASS",
    "ACTUAL TRANSACTION ROLLBACK: PASS",
    "PRODUCTION SOURCE PROTECTION: PASS",
    "PYTHON EXIT CODE: 0",
    "RESULT: STEP 24.9A.1 PASS",
):

    check(
        marker in report_lines,
        marker,
    )

check(
    "RESULT: STEP 24.9A.1 FAILED"
    not in report_lines,
    "No failed signed verification",
)

print("\nCORE 2: EXACT SOURCE CHECKPOINTS")

targets = {
    target
    for target, _, _, _ in package
}

protected_paths = set(
    (root / "services").glob("terminal_*.py")
)

protected_paths.update(
    (root / "mobile_api").glob("*.py")
)

protected_paths.update(
    (root / "migrations" / "versions").glob("*.py")
)

protected_paths.add(root / "app.py")

protected_paths.add(
    root / "services" / "erp_permission_registry.py"
)

protected = {
    path: sha(path)
    for path in protected_paths
    if path.is_file() and path not in targets
}

originals = {}
candidates = {}

for target, staged, old_hash, new_hash in package:

    check(
        target.is_file(),
        "Production target: " + target.name,
    )

    check(
        staged.is_file(),
        "Verified candidate: " + staged.name,
    )

    check(
        sha(target) == old_hash,
        "Original SHA256: " + target.name,
    )

    check(
        sha(staged) == new_hash,
        "Candidate SHA256: " + staged.name,
    )

    originals[target] = target.read_bytes()
    candidates[target] = staged.read_bytes()

    compile(
        candidates[target],
        str(target),
        "exec",
    )

    check(
        True,
        "Candidate syntax: " + target.name,
    )

print(
    "PROTECTED SOURCE COUNT:",
    len(protected),
)

print("\nCORE 3: ACTUAL BLUEPRINT INTEGRATION")

route_target = package[1][0]

route_tree = ast.parse(
    candidates[route_target]
)

functions = [
    node for node in route_tree.body
    if isinstance(node, ast.FunctionDef)
]

names = {
    node.name
    for node in functions
}

check(
    "_wccr_native_admin_service_v1" in names,
    "Actual native admin service factory exists",
)

check(
    sum(
        node.name == "wccr_native_admin_activity_v1"
        for node in functions
    ) == 1,
    "Unique activity route handler",
)

activity_handler = next(
    node for node in functions
    if node.name == "wccr_native_admin_activity_v1"
)

check(
    any(
        isinstance(node, ast.Constant)
        and node.value ==
            "/api/mobile/v2/terminal/admin/activity"
        for node in ast.walk(activity_handler)
    ),
    "Exact activity endpoint",
)

check(
    any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "dispatch"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "admin.activity"
        for node in ast.walk(activity_handler)
    ),
    "Exact signed activity dispatch",
)

print("\nCORE 4: VERIFIED BACKUPS")

backup_dir = stage / "original"
backup_dir.mkdir()

for target, staged, old_hash, new_hash in package:

    backup = backup_dir / target.name

    shutil.copy2(target, backup)

    check(
        sha(backup) == old_hash,
        "Verified backup: " + backup.name,
    )

    check(
        backup.read_bytes() == originals[target],
        "Original bytes preserved: " + target.name,
    )

    print("BACKUP:", backup)

print("\nCORE 5: GUARDED INSTALLATION")

changed = []

try:

    for target, staged, old_hash, new_hash in package:

        check(
            sha(target) == old_hash,
            "Source unchanged before installation: "
            + target.name,
        )

        check(
            sha(staged) == new_hash,
            "Candidate unchanged before installation: "
            + staged.name,
        )

    for path, expected in protected.items():

        check(
            sha(path) == expected,
            "Protected checkpoint: "
            + str(path.relative_to(root)),
        )

    for target, staged, old_hash, new_hash in package:

        changed.append(target)

        replace_atomic(
            target,
            candidates[target],
        )

        check(
            sha(target) == new_hash,
            "Installed SHA256: " + target.name,
        )

        compile(
            target.read_bytes(),
            str(target),
            "exec",
        )

        check(
            True,
            "Installed syntax: " + target.name,
        )

    print("\nCORE 6: FINAL SOURCE PROTECTION")

    for path, expected in protected.items():

        check(
            sha(path) == expected,
            "Protected source unchanged: "
            + str(path.relative_to(root)),
        )

    for target, staged, old_hash, new_hash in package:

        check(
            sha(target) == new_hash,
            "Final installed checkpoint: " + target.name,
        )

        print("INSTALLED FILE:", target)
        print("SHA256 BEFORE:", old_hash)
        print("SHA256 AFTER:", new_hash)

except BaseException:

    print("\nINSTALLATION FAILED - RESTORING ORIGINALS")

    rollback_errors = []

    for target in reversed(changed):

        try:

            replace_atomic(
                target,
                originals[target],
            )

            check(
                target.read_bytes() == originals[target],
                "Original restored: " + target.name,
            )

        except BaseException as exc:

            rollback_errors.append(
                (str(target), repr(exc))
            )

    if rollback_errors:

        print("ROLLBACK ERRORS:", rollback_errors)
        print("MANUAL RECOVERY REQUIRED:", backup_dir)

        raise RuntimeError(
            "Installation rollback incomplete"
        )

    print("INSTALLATION ROLLBACK: PASS")

    raise

print("=" * 76)
print("SIGNED TEST CHECKPOINT: PASS")
print("EXACT TWO-FILE PACKAGE: PASS")
print("VERIFIED BACKUPS: PASS")
print("PRODUCTION SOURCE INSTALLATION: PASS")
print("PROTECTED SOURCE VERIFICATION: PASS")
print("PRODUCTION DATABASE ACCESSED: NO")
print("ERP RESTART REQUIRED: YES")
print("LIVE ACTIVITY VERIFICATION: PENDING")
print("ANDROID MODIFIED: NO")
print("RESULT: STEP 24.9A.2 PASS")
print("=" * 76)