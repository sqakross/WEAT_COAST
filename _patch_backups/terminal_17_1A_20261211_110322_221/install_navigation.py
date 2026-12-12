import ast
import hashlib
import pathlib
import shutil
import sys
import re

from jinja2 import Environment

root = pathlib.Path(sys.argv[1])
backup = pathlib.Path(sys.argv[2])

targets = {
    "employees": root / "mobile_api" / "enrollment_http_v27.py",
    "maintenance": root / "services" / "terminal_scanner_management_http_v1.py",
}

marker = "WCCR_UNIFIED_TERMINAL_NAVIGATION_V1"

original = {}
candidates = {}
installed = []

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def replace_one(text, old, new, label):
    require(text.count(old) == 1, label)
    return text.replace(old, new, 1)

def navigation(active, terminal):
    terminal_url = (
        "/api/mobile/admin/v2/enrollment/devices#terminals"
    )

    employee_url = (
        "/api/mobile/admin/v2/terminals/fingerprints"
        "?terminal_id=" + terminal
    )

    maintenance_url = (
        "/api/mobile/admin/v2/terminals/scanner-management"
        "?terminal_id=" + terminal
    )

    items = [
        ("terminals", "Terminals", terminal_url),
        ("employees", "Employees", employee_url),
        ("maintenance", "Maintenance", maintenance_url),
    ]

    links = []

    for key, label, url in items:
        selected = key == active

        css = (
            "background:#255c9e;color:white;"
            if selected else
            "background:#edf2f7;color:#334155;"
        )

        aria = ' aria-current="page"' if selected else ""

        links.append(
            '<a href="' + url + '"' + aria +
            ' style="display:block;flex:1;'
            'min-width:100px;text-align:center;'
            'padding:14px 10px;border-radius:8px;'
            'font-size:14px;font-weight:600;'
            'text-decoration:none;' + css + '">' +
            label + '</a>'
        )

    return (
        '\n<!-- ' + marker + ' -->\n'
        '<nav aria-label="Fingerprint terminal management" '
        'style="display:flex;gap:8px;flex-wrap:wrap;'
        'margin:20px 0;padding:8px;background:white;'
        'border:1px solid #e2e8f0;border-radius:12px;">'
        + "".join(links) +
        '</nav>\n'
    )

def verify_template(page, active):
    env = Environment(autoescape=True)

    env.parse(page)

    require(
        page.count(marker) == 1,
        active + ": unique navigation marker"
    )

    require(
        page.count('aria-current="page"') == 1,
        active + ": one active tab"
    )

    require(
        all(
            '>' + label + '</a>' in page
            for label in (
                "Terminals", "Employees", "Maintenance"
            )
        ),
        active + ": all three tabs available"
    )

    require(
        '<iframe' not in page.lower(),
        active + ": no embedded frames"
    )

def get_template_assignment(source, name):
    tree = ast.parse(source)

    matches = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == name
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]

    require(
        len(matches) == 1,
        "Unique template assignment: " + name
    )

    return matches[0]

def update_assignment(source, node, page):
    lines = source.splitlines(keepends=True)

    start = sum(
        len(line) for line in lines[:node.value.lineno - 1]
    ) + node.value.col_offset

    end = sum(
        len(line) for line in lines[:node.value.end_lineno - 1]
    ) + node.value.end_col_offset

    require(
        ast.literal_eval(source[start:end]) == node.value.value,
        "Exact template source boundaries"
    )

    return source[:start] + repr(page) + source[end:]

def protected_ast(source, template_name):
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name)
                and target.id == template_name
                for target in node.targets
            ):
                if (
                    isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    node.value = ast.Constant(
                        value="PROTECTED_TEMPLATE_PLACEHOLDER"
                    )

    return ast.dump(tree, include_attributes=False)

try:
    print("WCCR TERMINAL - STEP 17.1A")
    print("MODE: UNIFIED NAVIGATION INSTALL")
    print("DATABASE MODIFIED: NO")
    print("ANDROID MODIFIED: NO")
    print("API LOGIC MODIFIED: NO")
    print("=" * 80)

    for key, path in targets.items():
        require(path.is_file(), "Source exists: " + str(path))
        original[key] = path.read_bytes()

    # =====================================================
    # EMPLOYEE MANAGEMENT
    # =====================================================

    source = original["employees"].decode("utf-8-sig")

    require(
        marker not in source,
        "Employee navigation not previously installed"
    )

    name = "_WCCR_FINGERPRINT_PAGE_V1"
    node = get_template_assignment(source, name)
    page = node.value.value

    old_header = '''<header>
<div>
<h1>Fingerprint Management</h1>
<p class="muted">Register employee fingerprints for My Time.</p>
</div>
<a href="/api/mobile/admin/v2/enrollment/devices#terminals">
Back to Devices
</a>
<a href="/api/mobile/admin/v2/terminals/scanner-management">Scanner Management</a>
</header>'''

    new_header = '''<header>
<div>
<h1>Fingerprint Terminals</h1>
<p class="muted">Manage employee fingerprints.</p>
</div>
</header>'''

    page = replace_one(
        page,
        old_header,
        new_header + navigation(
            "employees",
            "{{ terminal_id or '' }}"
        ),
        "Employee header and shared navigation"
    )

    verify_template(page, "Employees")

    candidate = update_assignment(source, node, page)

    require(
        protected_ast(source, name) ==
        protected_ast(candidate, name),
        "Employee backend and authorization unchanged"
    )

    compile(candidate, str(targets["employees"]), "exec")

    candidates["employees"] = candidate.encode("utf-8")

    # =====================================================
    # SCANNER MAINTENANCE
    # =====================================================

    source = original["maintenance"].decode("utf-8-sig")

    require(
        marker not in source,
        "Maintenance navigation not previously installed"
    )

    name = "PAGE"
    node = get_template_assignment(source, name)
    page = node.value.value

    old_header = '''<header>
<div>
<h1>Scanner Management</h1>
<div class="muted">{{ terminal_name }}</div>
</div>
<a href="/api/mobile/admin/v2/enrollment/devices#terminals">
Back to Device Management
</a>
</header>'''

    new_header = '''<header>
<div>
<h1>Fingerprint Terminals</h1>
<div class="muted">{{ terminal_name }}</div>
</div>
</header>'''

    page = replace_one(
        page,
        old_header,
        new_header + navigation(
            "maintenance",
            "{{ state.terminal_id }}"
        ),
        "Maintenance header and shared navigation"
    )

    verify_template(page, "Maintenance")

    candidate = update_assignment(source, node, page)

    require(
        protected_ast(source, name) ==
        protected_ast(candidate, name),
        "Maintenance backend and authorization unchanged"
    )

    compile(candidate, str(targets["maintenance"]), "exec")

    candidates["maintenance"] = candidate.encode("utf-8")

    # =====================================================
    # VERIFY ALL CANDIDATES BEFORE INSTALLATION
    # =====================================================

    for key, path in targets.items():

        require(
            path.read_bytes() == original[key],
            "Original source unchanged: " + key
        )

        saved = backup / path.name
        shutil.copy2(path, saved)

        require(
            saved.read_bytes() == original[key],
            "Backup verified: " + key
        )

        staged = backup / (path.stem + ".candidate.py")
        staged.write_bytes(candidates[key])

        compile(
            staged.read_bytes(),
            str(staged),
            "exec"
        )

        print("SHA256 BEFORE:", key, sha(original[key]))
        print("SHA256 AFTER:", key, sha(candidates[key]))

    # =====================================================
    # INSTALL BOTH VERIFIED TEMPLATES
    # =====================================================

    for key, path in targets.items():

        require(
            path.read_bytes() == original[key],
            "Final installation guard: " + key
        )

        installed.append(key)
        path.write_bytes(candidates[key])

        require(
            path.read_bytes() == candidates[key],
            "Installed candidate verified: " + key
        )

        compile(path.read_bytes(), str(path), "exec")

    print()
    print("EMPLOYEES NAVIGATION: INSTALLED")
    print("MAINTENANCE NAVIGATION: INSTALLED")
    print("TERMINAL SELECTION: PRESERVED BETWEEN TABS")
    print("EXISTING TERMINALS PAGE: PRESERVED")
    print("BACKEND AST: UNCHANGED")
    print("CSRF AND CSP: UNCHANGED")
    print("DATABASE MODIFIED: NO")
    print("ERP RESTART: REQUIRED")
    print("RESULT: PASS")

except Exception as exc:
    print("FAIL:", repr(exc))

    for key in reversed(installed):
        targets[key].write_bytes(original[key])

        if targets[key].read_bytes() == original[key]:
            print("ROLLBACK VERIFIED:", key)
        else:
            print("ROLLBACK FAILED:", key)

    print("RESULT: FAIL")
    sys.exit(1)
