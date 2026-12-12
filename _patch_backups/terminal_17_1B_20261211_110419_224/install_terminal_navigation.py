import ast
import hashlib
import pathlib
import shutil
import sys

from jinja2 import Environment

root = pathlib.Path(sys.argv[1])
backup = pathlib.Path(sys.argv[2])

target = root / "mobile_api" / "enrollment_http_v27.py"

maintenance = (
    root / "services" /
    "terminal_scanner_management_http_v1.py"
)

expected = (
    "32C99A8350EA2A1B4E023A015F00F570D"
    "B0FC0FA9C711BE86B4443F128D6D83E"
)

expected_maintenance = (
    "500D3D4F7902E4E018FD1FD50CF4234AF"
    "2011D7AD5425E8F911CF2840F4F546B"
)

marker = "WCCR_TERMINALS_NAVIGATION_V1"

installed = False
original = None

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def normalized_ast(source):
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name)
                and t.id == "_WCCR_MOBILE_ADMIN_PAGE_V1"
                for t in node.targets
            ):
                if isinstance(node.value, ast.Constant):
                    if isinstance(node.value.value, str):
                        node.value = ast.Constant(
                            value="PROTECTED_HTML"
                        )

    return ast.dump(tree, include_attributes=False)

try:
    print("WCCR TERMINAL - STEP 17.1B")
    print("MODE: TERMINALS UNIFIED NAVIGATION")
    print("DATABASE MODIFIED: NO")
    print("ANDROID MODIFIED: NO")
    print("API LOGIC MODIFIED: NO")
    print("=" * 80)

    original = target.read_bytes()

    require(
        sha(original) == expected,
        "STEP 17.1A employee checkpoint"
    )

    require(
        sha(maintenance.read_bytes()) ==
        expected_maintenance,
        "STEP 17.1A maintenance checkpoint"
    )

    source = original.decode("utf-8-sig")

    require(
        marker not in source,
        "Patch not previously installed"
    )

    tree = ast.parse(source)

    # Locate the existing terminal navigation injection.
    # Preserve its original position and permission scope.

    matches = []

    for node in tree.body:

        if not isinstance(node, ast.Assign):
            continue

        if not any(
            isinstance(t, ast.Name)
            and t.id == "_WCCR_MOBILE_ADMIN_PAGE_V1"
            for t in node.targets
        ):
            continue

        value = node.value

        if not isinstance(value, ast.Call):
            continue

        if not isinstance(value.func, ast.Attribute):
            continue

        if value.func.attr != "replace":
            continue

        if not isinstance(value.func.value, ast.Name):
            continue

        if value.func.value.id != "_WCCR_MOBILE_ADMIN_PAGE_V1":
            continue

        if len(value.args) != 3:
            continue

        if not all(
            isinstance(arg, ast.Constant)
            for arg in value.args
        ):
            continue

        old, replacement, count = [
            arg.value for arg in value.args
        ]

        if (
            old == "<h2>Attendance Terminals</h2>"
            and isinstance(replacement, str)
            and "/api/mobile/admin/v2/terminals/fingerprints"
                in replacement
            and count == 1
        ):
            matches.append((value.args[1], replacement))

    require(
        len(matches) == 1,
        "Unique existing terminal navigation injection"
    )

    node, old_html = matches[0]

    require(
        old_html.count("Fingerprint Management") == 1,
        "Original Fingerprint Management link verified"
    )

    links = [
        (
            "Terminals",
            "/api/mobile/admin/v2/enrollment/devices#terminals",
            True
        ),
        (
            "Employees",
            "/api/mobile/admin/v2/terminals/fingerprints",
            False
        ),
        (
            "Maintenance",
            "/api/mobile/admin/v2/terminals/scanner-management",
            False
        ),
    ]

    items = []

    for label, url, active in links:

        colors = (
            "background:#255c9e;color:white;"
            if active else
            "background:#edf2f7;color:#334155;"
        )

        aria = (
            ' aria-current="page"'
            if active else ""
        )

        items.append(
            '<a href="' + url + '"' + aria +
            ' style="display:block;flex:1;'
            'min-width:100px;text-align:center;'
            'padding:14px 10px;border-radius:8px;'
            'font-size:14px;font-weight:600;'
            'text-decoration:none;' + colors + '">' +
            label + '</a>'
        )

    new_html = (
        '<h2>Attendance Terminals</h2>\n'
        '<!-- ' + marker + ' -->\n'
        '<nav aria-label="Fingerprint terminal management" '
        'style="display:flex;gap:8px;flex-wrap:wrap;'
        'margin:20px 0;padding:8px;background:white;'
        'border:1px solid #e2e8f0;border-radius:12px;">'
        + "".join(items) +
        '</nav>\n'
        '<p class="muted">'
        'Manage terminals, employee fingerprints and '
        'scanner maintenance from these three sections.'
        '</p>\n'
    )

    Environment(autoescape=True).parse(new_html)

    require(
        new_html.count('aria-current="page"') == 1,
        "Exactly one active navigation tab"
    )

    require(
        all(
            ">" + label + "</a>" in new_html
            for label, url, active in links
        ),
        "All three navigation tabs present"
    )

    require(
        "Fingerprint Management" not in new_html,
        "Redundant navigation link removed"
    )

    # AST column offsets are UTF-8 byte offsets.

    source_bytes = source.encode("utf-8")
    lines = source_bytes.splitlines(keepends=True)

    start = (
        sum(len(line) for line in lines[:node.lineno - 1])
        + node.col_offset
    )

    end = (
        sum(len(line) for line in lines[:node.end_lineno - 1])
        + node.end_col_offset
    )

    require(
        ast.literal_eval(
            source_bytes[start:end].decode("utf-8")
        ) == old_html,
        "Exact navigation source boundaries"
    )

    candidate_bytes = (
        source_bytes[:start]
        + repr(new_html).encode("utf-8")
        + source_bytes[end:]
    )

    candidate = candidate_bytes.decode("utf-8")

    compile(candidate, str(target), "exec")

    # Reverse only the intended change and verify that
    # the complete original source is recovered.

    reversed_bytes = (
        candidate_bytes[:start]
        + source_bytes[start:end]
        + candidate_bytes[
            start + len(repr(new_html).encode("utf-8")):
        ]
    )

    require(
        reversed_bytes == source_bytes,
        "All other source bytes unchanged"
    )

    # Verify that the only AST difference is the
    # existing navigation replacement string.

    before_tree = ast.parse(source)
    after_tree = ast.parse(candidate)

    changed = []

    for item in ast.walk(after_tree):
        if (
            isinstance(item, ast.Constant)
            and isinstance(item.value, str)
            and item.value == new_html
        ):
            changed.append(item)

    require(
        len(changed) == 1,
        "Unique modified HTML constant"
    )

    changed[0].value = old_html

    require(
        ast.dump(before_tree, include_attributes=False)
        ==
        ast.dump(after_tree, include_attributes=False),
        "Complete backend AST unchanged"
    )

    # Verify all three destination links.

    employee_nav = (
        "/api/mobile/admin/v2/terminals/fingerprints"
    )

    maintenance_nav = (
        "/api/mobile/admin/v2/terminals/scanner-management"
    )

    require(
        employee_nav in new_html
        and maintenance_nav in new_html,
        "Existing employee and maintenance routes retained"
    )

    require(
        target.read_bytes() == original,
        "Original source unchanged during preparation"
    )

    saved = backup / target.name
    shutil.copy2(target, saved)

    require(
        saved.read_bytes() == original,
        "Backup verified"
    )

    staged = backup / "enrollment_http_v27.candidate.py"
    staged.write_bytes(candidate_bytes)

    compile(staged.read_bytes(), str(staged), "exec")

    require(
        staged.read_bytes() == candidate_bytes,
        "Staged candidate verified"
    )

    require(
        target.read_bytes() == original,
        "Final installation guard"
    )

    installed = True
    target.write_bytes(candidate_bytes)

    require(
        target.read_bytes() == candidate_bytes,
        "Installed source verified"
    )

    compile(target.read_bytes(), str(target), "exec")

    require(
        sha(maintenance.read_bytes()) ==
        expected_maintenance,
        "Maintenance source unchanged"
    )

    print()
    print("SHA256 BEFORE:", sha(original))
    print("SHA256 AFTER:", sha(target.read_bytes()))
    print("BACKUP:", saved)
    print("TERMINALS NAVIGATION: INSTALLED")
    print("EMPLOYEES NAVIGATION: PRESERVED")
    print("MAINTENANCE NAVIGATION: PRESERVED")
    print("EXISTING PERMISSION SCOPE: PRESERVED")
    print("ACTIVATION LOGIC: UNCHANGED")
    print("PHONE MANAGEMENT: UNCHANGED")
    print("BACKEND AST: UNCHANGED")
    print("DATABASE MODIFIED: NO")
    print("ERP RESTART: REQUIRED")
    print("RESULT: PASS")

except Exception as exc:

    print("FAIL:", repr(exc))

    if installed and original is not None:

        target.write_bytes(original)

        if target.read_bytes() == original:
            print("ROLLBACK: VERIFIED")
        else:
            print("ROLLBACK: FAILED")

    print("RESULT: FAIL")
    sys.exit(1)
