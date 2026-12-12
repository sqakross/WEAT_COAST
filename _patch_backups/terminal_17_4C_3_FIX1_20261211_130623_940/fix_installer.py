import sys
import ast
import hashlib
import subprocess
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4C.3 FIX1")
print("HTTP GATEWAY TEST EXCEPTION FIX")
print("=" * 80)

try:
    target = root / "services/terminal_attendance_http_v1.py"

    check(
        not target.exists(),
        "Failed installation left no production module"
    )

    candidates = sorted(
        (
            path
            for path in (root / "_patch_backups").glob(
                "terminal_17_4C_3_*"
            )
            if path.is_dir()
            and "FIX" not in path.name
            and (path / "install.py").is_file()
        ),
        key=lambda path: path.name,
        reverse=True,
    )

    check(
        bool(candidates),
        "Previous complete installer located"
    )

    original = candidates[0] / "install.py"

    print("ORIGINAL INSTALLER:", original)
    print("ORIGINAL SHA256:", sha(original))

    text = original.read_text(encoding="utf-8-sig")

    tree = ast.parse(text)

    source_nodes = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(item, ast.Name)
            and item.id == "source"
            for item in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]

    check(
        len(source_nodes) == 1,
        "Unique production candidate located"
    )

    original_source = source_nodes[0].value

    check(
        "class AttendanceHttpService:" in original_source
        and "def identify_employee(" in original_source
        and "GuardedTerminalSessionAuthorization" in original_source,
        "Expected attendance HTTP candidate"
    )

    from services import terminal_session_http_v1 as session_http
    from services import terminal_session_crypto_v1 as crypto

    # Discover the actual exception through the existing
    # gateway validation function, not an assumed import.

    try:
        session_http.exact_fields(
            {"unexpected": True},
            set(),
        )

    except Exception as error:
        gateway_error = type(error)

        check(
            gateway_error.__name__ == "GatewayRejected",
            "Actual GatewayRejected exception confirmed"
        )

        check(
            not isinstance(error, crypto.SessionRejected),
            "Gateway and session exceptions are distinct"
        )

    else:
        raise RuntimeError(
            "Gateway unexpectedly accepted extra fields"
        )

    module_name = gateway_error.__module__

    check(
        all(
            part.isidentifier()
            for part in module_name.split(".")
        ),
        "Valid gateway exception module"
    )

    import importlib

    gateway_module = importlib.import_module(module_name)

    check(
        getattr(gateway_module, "GatewayRejected", None)
        is gateway_error,
        "Exact gateway exception import verified"
    )

    print("GATEWAY EXCEPTION MODULE:", module_name)

    old = "        except crypto.SessionRejected:\n"

    check(
        text.count(old) == 1,
        "Unique test exception handler located"
    )

    new = (
        "        except "
        "(crypto.SessionRejected, GatewayRejected):\n"
    )

    candidate = text.replace(old, new, 1)

    anchor = (
        "    from services import "
        "terminal_session_crypto_v1 as crypto\n"
    )

    check(
        candidate.count(anchor) == 1,
        "Unique test import anchor located"
    )

    candidate = candidate.replace(
        anchor,
        anchor
        + "    from "
        + module_name
        + " import GatewayRejected\n",
        1,
    )

    candidate_tree = ast.parse(candidate)

    updated_source_nodes = [
        node.value.value
        for node in candidate_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(item, ast.Name)
            and item.id == "source"
            for item in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]

    check(
        updated_source_nodes == [original_source],
        "Production HTTP candidate completely unchanged"
    )

    # Restore the two test-only modifications and verify
    # the entire original installer is otherwise unchanged.

    restored = candidate.replace(new, old, 1)

    restored = restored.replace(
        "    from "
        + module_name
        + " import GatewayRejected\n",
        "",
        1,
    )

    check(
        restored == text,
        "Only test import and exception handler changed"
    )

    compile(candidate, str(original), "exec")

    check(True, "Corrected installer syntax")

    saved = backup / "original_install.py"
    saved.write_bytes(original.read_bytes())

    check(
        sha(saved) == sha(original),
        "Original installer backup verified"
    )

    fixed = backup / "install.py"

    fixed.write_bytes(candidate.encode("utf-8"))

    check(
        fixed.read_text(encoding="utf-8") == candidate,
        "Corrected complete installer staged"
    )

    print()
    print("=" * 80)
    print("RUNNING COMPLETE CORRECTED INSTALLER")
    print("=" * 80, flush=True)

    result = subprocess.run(
        [
            sys.executable,
            str(fixed),
            str(root),
            str(backup),
        ],
        check=False,
    )

    check(
        result.returncode == 0,
        "Complete corrected installer passed"
    )

    check(
        target.is_file(),
        "Attendance HTTP service installed"
    )

    check(
        target.read_bytes()
        == original_source.encode("utf-8"),
        "Installed production source exactly matches original candidate"
    )

    print("FINAL SHA256:", sha(target))
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("FIX1 RESULT: PASS")

except BaseException as error:
    print("FAIL:", repr(error))
    print("FIX1 RESULT: FAIL")
    sys.exit(1)
