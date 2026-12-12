import sys
import ast
import hashlib
import os
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])
sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

protected = {
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/terminal_attendance_payload_v1.py":
        "6F4A92D6966FED84811973AC581D4E7F88073D6CF03181802B8450BBC29EF3C1",
    "services/terminal_session_http_v1.py":
        "50C8264BC33100CF905FCDD3D033947E13345F649534ADA8CF5C04B6B1C98CE4",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
}

new_actions = (
    "ATTENDANCE_IDENTIFY",
    "ATTENDANCE_CLOCK_IN",
    "ATTENDANCE_CLOCK_OUT",
)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def verify_protected():
    for relative, digest in protected.items():
        check(
            sha((root / relative).read_bytes()) == digest,
            "Checkpoint: " + relative
        )

def atomic_write(path, payload):
    temp = path.with_name(path.name + ".wccr_attendance.tmp")
    with temp.open("xb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    try:
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()

def literal_strings(node):
    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in ("set", "frozenset", "tuple", "list")
            and len(node.args) == 1
            and not node.keywords
        ):
            node = node.args[0]
        else:
            return None

    if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return None

    if not all(
        isinstance(item, ast.Constant)
        and type(item.value) is str
        for item in node.elts
    ):
        return None

    return node, tuple(item.value for item in node.elts)

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4C.2")
print("SIGNED SESSION ACTION INTEGRATION")
print("MODE: GUARDED SOURCE PATCH")
print("=" * 80)

plans = []
installed = []

try:
    verify_protected()

    from services.terminal_attendance_payload_v1 import ACTIONS

    check(
        set(ACTIONS.values()) == set(new_actions),
        "Attendance protocol action contract"
    )

    # Only inspect the existing session security modules.
    # Never modify enrollment or maintenance handlers.

    candidates = (
        "terminal_session_crypto_v1.py",
        "terminal_session_runtime_guard_v1.py",
        "terminal_session_authorization_v1.py",
        "terminal_session_service_v1.py",
        "terminal_session_storage_v1.py",
    )

    for filename in candidates:

        path = root / "services" / filename

        if not path.exists():
            continue

        original = path.read_bytes()
        text = original.decode("utf-8-sig")
        tree = ast.parse(text)

        print()
        print("INSPECT:", filename)
        print("SHA256 BEFORE:", sha(original))

        matches = []

        for statement in tree.body:

            if isinstance(statement, ast.Assign):
                names = [
                    item.id for item in statement.targets
                    if isinstance(item, ast.Name)
                ]
                value = statement.value

            elif isinstance(statement, ast.AnnAssign):
                names = (
                    [statement.target.id]
                    if isinstance(statement.target, ast.Name)
                    else []
                )
                value = statement.value

            else:
                continue

            if not any("ACTION" in name.upper() for name in names):
                continue

            parsed = literal_strings(value)

            if parsed is None:
                continue

            container, values = parsed

            if not {
                "MAINTENANCE_DISPATCH",
                "MAINTENANCE_CONFIRM",
                "MAINTENANCE_RECONCILE",
            }.issubset(values):
                continue

            matches.append((names, container, values))

        if not matches:
            continue

        check(
            len(matches) == 1,
            "Unique session action registry: " + filename
        )

        names, container, old_actions = matches[0]

        print("REGISTRY:", ",".join(names))
        print("ORIGINAL ACTIONS:", repr(old_actions))

        check(
            not set(old_actions).intersection(new_actions),
            "Attendance actions not previously registered"
        )

        old = ast.get_source_segment(text, container)

        check(
            old is not None and text.count(old) == 1,
            "Unique exact registry source"
        )

        # Preserve original collection type and every old action.

        opening = old[0]
        closing = old[-1]

        check(
            (opening, closing) in (
                ("(", ")"), ("[", "]"), ("{", "}")
            ),
            "Supported registry collection"
        )

        combined = old_actions + new_actions

        replacement = (
            opening
            + ", ".join(repr(item) for item in combined)
            + ("," if opening == "(" else "")
            + closing
        )

        candidate = text.replace(old, replacement, 1)

        check(
            candidate.replace(replacement, old, 1) == text,
            "Only action registry changed"
        )

        candidate_tree = ast.parse(candidate)

        compile(candidate, str(path), "exec")

        check(True, "Candidate Python syntax")

        # Verify the complete candidate AST is identical
        # after removing only the three new constants.

        restored = 0

        for statement in candidate_tree.body:

            if isinstance(statement, ast.Assign):
                value = statement.value
                current_names = [
                    item.id for item in statement.targets
                    if isinstance(item, ast.Name)
                ]

            elif isinstance(statement, ast.AnnAssign):
                value = statement.value
                current_names = (
                    [statement.target.id]
                    if isinstance(statement.target, ast.Name)
                    else []
                )

            else:
                continue

            if current_names != names:
                continue

            parsed = literal_strings(value)

            if parsed is None:
                continue

            collection, values = parsed

            if values != combined:
                continue

            collection.elts = collection.elts[:-3]
            restored += 1

        check(
            restored == 1
            and ast.dump(candidate_tree) == ast.dump(tree),
            "All original executable logic preserved"
        )

        payload = candidate.encode("utf-8")

        if original.startswith(b"\xef\xbb\xbf"):
            payload = b"\xef\xbb\xbf" + payload

        plans.append((path, original, payload))

    check(
        bool(plans),
        "Existing session action registry located"
    )

    # Stage and verify every file before installation.

    for path, original, payload in plans:

        saved = backup / path.name
        saved.write_bytes(original)

        check(
            saved.read_bytes() == original,
            "Backup verified: " + path.name
        )

        staged = backup / ("candidate_" + path.name)
        staged.write_bytes(payload)

        check(
            staged.read_bytes() == payload,
            "Candidate staged: " + path.name
        )

        check(
            path.read_bytes() == original,
            "Source unchanged: " + path.name
        )

    verify_protected()

    for path, original, payload in plans:

        atomic_write(path, payload)
        installed.append((path, original))

        check(
            path.read_bytes() == payload,
            "Installed: " + path.name
        )

        compile(path.read_bytes(), str(path), "exec")

        print("SHA256 AFTER:", sha(path.read_bytes()))

    # Verify imports using the actual security modules.

    import importlib

    for path, original, payload in plans:

        module = importlib.import_module(
            "services." + path.stem
        )

        module = importlib.reload(module)

        found = []

        for name, value in vars(module).items():

            if "ACTION" not in name.upper():
                continue

            if type(value) not in (
                set, frozenset, tuple, list
            ):
                continue

            if all(
                type(item) is str for item in value
            ) and set(new_actions).issubset(value):
                found.append(name)

        check(
            bool(found),
            "Runtime action registry: " + path.name
        )

        print("RUNTIME REGISTRIES:", repr(found))

    verify_protected()

    print()
    print("MODIFIED FILES:", len(installed))
    print("BACKUP:", backup)
    print("ATTENDANCE ACTION REGISTRY: PASS")
    print("ORIGINAL SESSION LOGIC PRESERVED: YES")
    print("ECDSA END-TO-END TEST: NOT RUN")
    print("REPLAY END-TO-END TEST: NOT RUN")
    print("HTTP ROUTES REGISTERED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("RESULT: PASS")

except BaseException as error:

    for path, original in reversed(installed):

        atomic_write(path, original)

        if path.read_bytes() == original:
            print("ROLLBACK:", path.name)
        else:
            print("CRITICAL: Rollback failed:", path.name)

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
