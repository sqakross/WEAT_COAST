import ast
import hashlib
import pathlib
import re
import shutil
import sys

from jinja2 import Environment

root = pathlib.Path(sys.argv[1])
backup = pathlib.Path(sys.argv[2])

paths = {
    "users": root / "templates" / "users.html",
    "fingerprints": root / "mobile_api" / "enrollment_http_v27.py",
}

marker = "WCCR_USER_FINGERPRINT_INTEGRATION_V1"

original = {}
candidates = {}
installed = []

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def replace_one(source, old, new, label):

    if source.count(old) == 1:
        return source.replace(old, new, 1)

    old_lf = old.replace("\r\n", "\n").replace("\r", "\n")
    new_lf = new.replace("\r\n", "\n").replace("\r", "\n")

    pattern = r"\r?\n".join(
        re.escape(line)
        for line in old_lf.split("\n")
    )

    matches = list(re.finditer(pattern, source))

    require(
        len(matches) == 1,
        label + " - newline-aware anchor"
    )

    match = matches[0]

    replacement = (
        new_lf.replace("\n", "\r\n")
        if "\r\n" in match.group(0)
        else new_lf
    )

    return (
        source[:match.start()]
        + replacement
        + source[match.end():]
    )

def replace_node(source, node, replacement):

    data = source.encode("utf-8")
    lines = data.splitlines(keepends=True)

    start = (
        sum(map(len, lines[:node.lineno - 1]))
        + node.col_offset
    )

    end = (
        sum(map(len, lines[:node.end_lineno - 1]))
        + node.end_col_offset
    )

    return (
        data[:start]
        + replacement.encode("utf-8")
        + data[end:]
    ).decode("utf-8")

def scripts(source):
    return re.findall(
        r"<script\b[^>]*>(.*?)</script>",
        source,
        re.S
    )

try:

    print("WCCR TERMINAL - STEP 17.2B")
    print("MODE: USER MANAGEMENT INTEGRATION")
    print("DATABASE MODIFIED: NO")
    print("ANDROID MODIFIED: NO")
    print("=" * 80)

    env = Environment(autoescape=True)

    for key, path in paths.items():

        require(path.is_file(), "Source exists: " + key)

        original[key] = path.read_bytes()

        require(
            marker not in original[key].decode("utf-8-sig"),
            "Patch not previously installed: " + key
        )

    # =====================================================
    # 1. USER MANAGEMENT EMPLOYEE ACTION
    # =====================================================

    users = original["users"].decode("utf-8-sig")

    require(
        "WCCR_MANAGE_USERS_ROLE_UI_V1" in users,
        "Existing User Management actions verified"
    )

    anchor = '<a class="btn btn-outline-dark btn-sm shadow-sm"\r\n                           style="font-weight:500; line-height:1.2; border-radius:.6rem; min-width:82px;"\r\n                           href="{{ url_for(\'inventory.user_access\', user_id=u.id) }}">\r\n                          ⚙️ Access\r\n                        </a>'

    button = '''
                        <!-- WCCR_USER_FINGERPRINT_INTEGRATION_V1 -->

                        {% if current_user.is_authenticated
                              and current_user.is_active
                              and (current_user.role or '')|lower == 'superadmin'
                              and (u.role or '')|trim|lower != 'technician'
                              and u.employee_time_tracking_enabled %}

                        <a class="btn btn-outline-primary btn-sm shadow-sm"
                           style="font-weight:500;
                                  line-height:1.2;
                                  border-radius:.6rem;"
                           href="/api/mobile/admin/v2/terminals/fingerprints?user_id={{ u.id }}"
                           title="Manage employee fingerprints">
                            Fingerprints
                        </a>

                        {% endif %}

'''

    users_new = replace_one(
        users,
        anchor,
        anchor + button,
        "Install employee fingerprint action"
    )

    env.parse(users_new)

    require(
        users_new.replace(button, "", 1) == users,
        "All existing User Management actions preserved"
    )

    require(
        scripts(users_new) == scripts(users),
        "User Management JavaScript unchanged"
    )

    candidates["users"] = users_new.encode("utf-8")

    # =====================================================
    # 2. EXISTING EMPLOYEE FINGERPRINT PAGE
    # =====================================================

    source = original["fingerprints"].decode("utf-8-sig")

    require(
        "WCCR_EMPLOYEE_TWO_FINGERPRINTS_V1" in source,
        "STEP 17.2A employee slot checkpoint"
    )

    require(
        "WCCR_TERMINALS_NAVIGATION_V1" in source,
        "Unified terminal navigation checkpoint"
    )

    require(
        "WCCR_UNIFIED_TERMINAL_NAVIGATION_V1" in source,
        "Unified employee navigation checkpoint"
    )

    tree = ast.parse(source)

    routes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "wccr_fingerprint_management_v1"
    ]

    require(
        len(routes) == 1,
        "Unique employee fingerprint route"
    )

    route = routes[0]

    old_selection = '''        if terminal_id is None:

            if request.method == "POST":
                abort(400)

            terminal_id = terminals[0][0]'''

    new_selection = '''        if terminal_id is None:

            if request.method == "POST":
                abort(400)

            # WCCR_USER_FINGERPRINT_INTEGRATION_V1

            if user_id is not None:

                eligible_terminals = [
                    tid
                    for tid, name in terminals
                    if any(
                        uid == user_id
                        for uid, username in allowed[tid]
                    )
                ]

                if not eligible_terminals:
                    abort(403)

                terminal_id = eligible_terminals[0]

            else:
                terminal_id = terminals[0][0]'''

    route_source = ast.get_source_segment(source, route)

    require(
        route_source.count(old_selection) == 1,
        "Original terminal selection verified"
    )

    source_new = replace_one(
        source,
        old_selection,
        new_selection,
        "Select authorized terminal for requested employee"
    )

    require(
        source_new.replace(
            new_selection, old_selection, 1
        ) == source,
        "Existing route logic preserved"
    )

    # =====================================================
    # 3. RETURN TO USER MANAGEMENT
    # =====================================================

    tree = ast.parse(source_new)

    matches = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and any(
            isinstance(target, ast.Name)
            and target.id == "_WCCR_FINGERPRINT_PAGE_V1"
            for target in node.targets
        )
    ]

    require(
        len(matches) == 1,
        "Unique employee page template"
    )

    node = matches[0]
    page = node.value

    header = '''<h1>Fingerprint Terminals</h1>
<p class="muted">Manage employee fingerprints.</p>'''

    new_header = header + '''

<!-- WCCR_USER_FINGERPRINT_INTEGRATION_V1 -->
<p style="margin:12px 0 0;">
    <a href="/users"
       style="font-size:14px;text-decoration:none;">
        &larr; Back to User Management
    </a>
</p>'''

    page_new = replace_one(
        page,
        header,
        new_header,
        "Install return to User Management"
    )

    env.parse(page_new)

    require(
        scripts(page_new) == scripts(page),
        "Employee JavaScript and CSP hash unchanged"
    )

    source_new = replace_node(
        source_new,
        node,
        repr(page_new)
    )

    compile(
        source_new,
        str(paths["fingerprints"]),
        "exec"
    )

    candidates["fingerprints"] = source_new.encode("utf-8")

    # =====================================================
    # 4. PROTECT ALL OTHER PYTHON LOGIC
    # =====================================================

    reversed_source = source_new.replace(
        new_selection,
        old_selection,
        1
    )

    reversed_tree = ast.parse(reversed_source)

    restored_templates = [
        item.value
        for item in reversed_tree.body
        if isinstance(item, ast.Assign)
        and isinstance(item.value, ast.Constant)
        and any(
            isinstance(target, ast.Name)
            and target.id == "_WCCR_FINGERPRINT_PAGE_V1"
            for target in item.targets
        )
    ]

    require(
        len(restored_templates) == 1,
        "Unique modified template"
    )

    restored_templates[0].value = page

    require(
        ast.dump(
            reversed_tree,
            include_attributes=False
        )
        ==
        ast.dump(
            ast.parse(source),
            include_attributes=False
        ),
        "All unrelated Python logic unchanged"
    )

    # =====================================================
    # 5. ISOLATED AUTHORIZED TERMINAL SELECTION TEST
    # =====================================================

    selection_tree = ast.parse(
        source_new
    )

    blocks = [
        item
        for item in ast.walk(selection_tree)
        if isinstance(item, ast.If)
        and ast.unparse(item.test) == "terminal_id is None"
        and "eligible_terminals" in ast.unparse(item)
    ]

    require(
        len(blocks) == 1,
        "Unique authorized selection block"
    )

    selection_code = compile(
        ast.Module(
            body=[blocks[0]],
            type_ignores=[]
        ),
        "<terminal-selection-test>",
        "exec"
    )

    class Request:
        method = "GET"

    class Rejected(Exception):
        pass

    def abort(code):
        raise Rejected(code)

    def select(user_id, terminal_id=None, method="GET"):

        request = Request()
        request.method = method

        namespace = {
            "request": request,
            "abort": abort,
            "user_id": user_id,
            "terminal_id": terminal_id,
            "terminals": [
                (1, "Terminal A"),
                (2, "Terminal B"),
            ],
            "allowed": {
                1: [(7, "Employee A")],
                2: [(6, "TEST")],
            },
        }

        exec(selection_code, namespace)

        return namespace["terminal_id"]

    require(
        select(6) == 2,
        "Employee opens on authorized terminal"
    )

    require(
        select(7) == 1,
        "Different employee opens on correct terminal"
    )

    require(
        select(None) == 1,
        "Existing Employees navigation preserved"
    )

    require(
        select(6, terminal_id=2) == 2,
        "Explicit terminal selection preserved"
    )

    try:
        select(999)
    except Rejected as exc:
        require(
            exc.args == (403,),
            "Unauthorized employee rejected"
        )
    else:
        raise RuntimeError(
            "Unauthorized employee accepted"
        )

    try:
        select(6, method="POST")
    except Rejected as exc:
        require(
            exc.args == (400,),
            "POST still requires explicit terminal ID"
        )
    else:
        raise RuntimeError(
            "POST accepted without terminal ID"
        )

    # =====================================================
    # 6. BUTTON VISIBILITY TEST
    # =====================================================

    from types import SimpleNamespace

    button_template = env.from_string(button)

    admin = SimpleNamespace(
        is_authenticated=True,
        is_active=True,
        role="superadmin"
    )

    employee = SimpleNamespace(
        id=6,
        role="user",
        employee_time_tracking_enabled=True
    )

    def render_button():
        return button_template.render(
            current_user=admin,
            u=employee
        )

    require(
        "fingerprints?user_id=6" in render_button(),
        "Correct employee ID in direct link"
    )

    employee.role = "technician"

    require(
        "fingerprints?user_id=" not in render_button(),
        "Technician excluded"
    )

    employee.role = "user"
    employee.employee_time_tracking_enabled = False

    require(
        "fingerprints?user_id=" not in render_button(),
        "Disabled time tracking excluded"
    )

    employee.employee_time_tracking_enabled = True
    admin.role = "admin"

    require(
        "fingerprints?user_id=" not in render_button(),
        "Direct action restricted to superadmin"
    )

    admin.role = "superadmin"
    admin.is_active = False

    require(
        "fingerprints?user_id=" not in render_button(),
        "Inactive administrator excluded"
    )

    # =====================================================
    # 7. BACKUP AND INSTALL
    # =====================================================

    for key, path in paths.items():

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

        staged = backup / (
            path.stem + ".candidate" + path.suffix
        )

        staged.write_bytes(candidates[key])

        require(
            staged.read_bytes() == candidates[key],
            "Staged candidate verified: " + key
        )

        print("SHA256 BEFORE:", key, sha(original[key]))
        print("SHA256 AFTER:", key, sha(candidates[key]))

    for key in ("fingerprints", "users"):

        path = paths[key]

        require(
            path.read_bytes() == original[key],
            "Final installation guard: " + key
        )

        installed.append(key)

        path.write_bytes(candidates[key])

        require(
            path.read_bytes() == candidates[key],
            "Installed source verified: " + key
        )

        if path.suffix == ".py":

            compile(
                path.read_bytes(),
                str(path),
                "exec"
            )

        else:

            env.parse(
                path.read_text(encoding="utf-8")
            )

    print()
    print("USER MANAGEMENT LINK: INSTALLED")
    print("DIRECT EMPLOYEE SELECTION: ENABLED")
    print("AUTHORIZED TERMINAL SELECTION: ENABLED")
    print("RETURN TO USER MANAGEMENT: INSTALLED")
    print("REGISTRATION LOGIC: UNCHANGED")
    print("RECOVERY LOGIC: UNCHANGED")
    print("CSRF AND CSP: UNCHANGED")
    print("DATABASE MODIFIED: NO")
    print("ERP RESTART: REQUIRED")
    print("RESULT: PASS")

except Exception as exc:

    print("FAIL:", repr(exc))

    for key in reversed(installed):

        paths[key].write_bytes(original[key])

        if paths[key].read_bytes() == original[key]:
            print("ROLLBACK VERIFIED:", key)
        else:
            print("ROLLBACK FAILED:", key)

    print("RESULT: FAIL")
    sys.exit(1)
