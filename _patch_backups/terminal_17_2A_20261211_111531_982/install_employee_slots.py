import ast
import hashlib
import pathlib
import re
import shutil
import sqlite3
import sys

from jinja2 import Environment

root = pathlib.Path(sys.argv[1])
backup = pathlib.Path(sys.argv[2])

paths = {
    "ui": root / "mobile_api" / "enrollment_http_v27.py",
    "service": root / "services" / "terminal_enrollment_admin_v1.py",
}

marker = "WCCR_EMPLOYEE_TWO_FINGERPRINTS_V1"

original = {}
candidate = {}
installed = []

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def replace_one(source, old, new, label):
    require(source.count(old) == 1, label)
    return source.replace(old, new, 1)

def function_node(source, name):
    matches = [
        n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    ]
    require(len(matches) == 1, "Unique function: " + name)
    return matches[0]

def bounds(source, node):
    lines = source.encode("utf-8").splitlines(keepends=True)

    start = (
        sum(map(len, lines[:node.lineno - 1]))
        + node.col_offset
    )

    end = (
        sum(map(len, lines[:node.end_lineno - 1]))
        + node.end_col_offset
    )

    return start, end

def replace_node(source, node, replacement):
    start, end = bounds(source, node)
    data = source.encode("utf-8")

    return (
        data[:start]
        + replacement.encode("utf-8")
        + data[end:]
    ).decode("utf-8")

def extract_node(source, node):
    start, end = bounds(source, node)
    return source.encode("utf-8")[start:end].decode("utf-8")

def template_node(source):
    matches = [
        n.value for n in ast.parse(source).body
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
        and any(
            isinstance(t, ast.Name)
            and t.id == "_WCCR_FINGERPRINT_PAGE_V1"
            for t in n.targets
        )
    ]

    require(len(matches) == 1, "Unique employee template")
    return matches[0]

try:
    print("WCCR TERMINAL - STEP 17.2A")
    print("MODE: TWO FINGERPRINT SLOTS")
    print("DATABASE MODIFIED: NO")
    print("ANDROID MODIFIED: NO")
    print("=" * 80)

    for key, path in paths.items():
        require(path.is_file(), "Source exists: " + key)
        original[key] = path.read_bytes()

        require(
            marker not in original[key].decode("utf-8-sig"),
            "Patch not previously installed: " + key
        )

    # =====================================================
    # 1. ADMINISTRATIVE REGISTRATION SERVICE
    # =====================================================

    service = original["service"].decode("utf-8-sig")

    node = function_node(
        service, "create_enrollment_intent"
    )

    old_function = extract_node(service, node)

    require(
        'bridge(\n        actor_id,"enroll",terminal_id,user_id'
        in old_function,
        "Original enrollment authorization verified"
    )

    require(
        "if policy != (1,1):" in old_function,
        "Original employee policy verified"
    )

    start_anchor = (
        "    # First fingerprint registration only.\n"
        "    # Replacement remains a separate operation."
    )

    require(
        old_function.count(start_anchor) == 1,
        "Original single-fingerprint restriction located"
    )

    prefix = old_function.split(start_anchor, 1)[0]

    new_tail = '''    # WCCR_EMPLOYEE_TWO_FINGERPRINTS_V1

    slots = employee_fingerprint_slots(
        connection, terminal_id, user_id
    )

    if any(
        item["state"] in (
            "pending", "recovery_required", "unverified"
        )
        for item in slots
    ):
        raise ValueError(
            "Unfinished or unverified fingerprint registration"
        )

    available = [
        item["slot"]
        for item in slots
        if item["state"] == "not_registered"
    ]

    if not available:
        raise ValueError(
            "Both fingerprint slots are already registered"
        )

    slot = available[0]

    busy = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
          AND state IN (
              'queued','reserved','recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,)
    ).fetchone()

    if busy is not None:
        raise ValueError("Terminal busy")

    return EnrollmentIntentService(
        connection,bridge
    ).create(
        actor_id,
        terminal_id,
        user_id,
        slot,
        "Fingerprint registration requested by ERP administrator"
    )'''

    new_function = prefix + new_tail

    helper = '''

def employee_fingerprint_slots(
    connection, terminal_id, user_id
):
    """Read-only employee fingerprint projection."""

    slots = {
        number: {
            "slot": number,
            "state": "not_registered",
            "fingerprint_id": None
        }
        for number in (1, 2)
    }

    rows = connection.execute(
        """
        SELECT finger_slot, fingerprint_id,
               state, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND state IN (
              'active','pending','recovery_required'
          )
        ORDER BY finger_slot
        """,
        (terminal_id, user_id)
    ).fetchall()

    seen = set()

    for slot, fingerprint_id, state, verified_at in rows:

        if slot not in slots or slot in seen:
            raise ValueError("Invalid live fingerprint slots")

        seen.add(slot)

        if state == "active" and verified_at is None:
            state = "unverified"

        slots[slot] = {
            "slot": slot,
            "state": state,
            "fingerprint_id": fingerprint_id
        }

    return [slots[1], slots[2]]
'''

    service_new = replace_node(
        service,
        node,
        new_function + helper
    )

    require(
        extract_node(
            service_new,
            function_node(
                service_new, "create_enrollment_from_erp"
            )
        )
        ==
        extract_node(
            service,
            function_node(
                service, "create_enrollment_from_erp"
            )
        ),
        "Existing ERP enrollment wrapper unchanged"
    )

    compile(
        service_new,
        str(paths["service"]),
        "exec"
    )

    candidate["service"] = service_new.encode("utf-8")

    # =====================================================
    # 2. EMPLOYEE MANAGEMENT GET PROJECTION
    # =====================================================

    ui = original["ui"].decode("utf-8-sig")

    require(
        "WCCR_TERMINALS_NAVIGATION_V1" in ui,
        "STEP 17.1B navigation present"
    )

    require(
        "WCCR_UNIFIED_TERMINAL_NAVIGATION_V1" in ui,
        "STEP 17.1A navigation present"
    )

    route_node = function_node(
        ui, "wccr_fingerprint_management_v1"
    )

    route = extract_node(ui, route_node)

    route_new = replace_one(
        route,
        """        create_enrollment_intent,
    )""",
        """        create_enrollment_intent,
        employee_fingerprint_slots,
    )""",
        "Import read-only slot projection"
    )

    route_new = replace_one(
        route_new,
        '''        can_register = False
        csrf = ""''',
        '''        can_register = False
        csrf = ""
        fingerprint_slots = []
        registered_count = 0
        next_finger_slot = None''',
        "Initialize employee card state"
    )

    route_new = replace_one(
        route_new,
        '''            can_register = (
                status_class == "unregistered"
                and policy == (1,1)
                and busy is None
            )''',
        '''            # WCCR_EMPLOYEE_TWO_FINGERPRINTS_V1

            fingerprint_slots = employee_fingerprint_slots(
                connection, terminal_id, user_id
            )

            registered_count = sum(
                item["state"] == "active"
                for item in fingerprint_slots
            )

            available = [
                item["slot"]
                for item in fingerprint_slots
                if item["state"] == "not_registered"
            ]

            if available:
                next_finger_slot = available[0]

            blocked = any(
                item["state"] in (
                    "pending", "recovery_required", "unverified"
                )
                for item in fingerprint_slots
            )

            can_register = (
                status_class in ("unregistered", "registered")
                and next_finger_slot is not None
                and not blocked
                and policy == (1,1)
                and busy is None
            )

            if status_class in ("unregistered", "registered"):

                status_label = (
                    f"{registered_count} of 2 fingerprints registered"
                )

                if blocked:
                    status_label += " - Verification required"

                elif next_finger_slot is not None:

                    if policy != (1,1):
                        status_label += " - Enrollment not allowed"

                    elif busy is not None:
                        status_label += " - Terminal busy"''',
        "Allow registration of the next available slot"
    )

    route_new = replace_one(
        route_new,
        '''                can_register=can_register,
                recovery_binding=recovery_binding,''',
        '''                can_register=can_register,
                fingerprint_slots=fingerprint_slots,
                registered_count=registered_count,
                next_finger_slot=next_finger_slot,
                recovery_binding=recovery_binding,''',
        "Pass employee slot state to template"
    )

    # Preserve original POST, recovery and security headers.

    post_start = '        if request.method == "POST":'
    post_end = '        selected = employee_map.get(user_id)'

    require(
        route[
            route.index(post_start):route.index(post_end)
        ]
        ==
        route_new[
            route_new.index(post_start):
            route_new.index(post_end)
        ],
        "Original POST and recovery handling unchanged"
    )

    security_anchor = (
        '        response.headers["Cache-Control"]'
    )

    require(
        route[route.index(security_anchor):]
        ==
        route_new[route_new.index(security_anchor):],
        "Original response security headers unchanged"
    )

    ui_new = replace_node(ui, route_node, route_new)

    # =====================================================
    # 3. EMPLOYEE CARD HTML
    # =====================================================

    node = template_node(ui_new)
    old_page = node.value

    card = '''
<div style="margin:20px 0;">
    <div style="display:flex;justify-content:space-between;
                align-items:center;gap:12px;">
        <strong>Employee Fingerprints</strong>
        <span class="muted">
            {{ registered_count }} of 2 registered
        </span>
    </div>

    <div style="height:7px;background:#e2e8f0;
                border-radius:8px;margin:12px 0 18px;
                overflow:hidden;">
        <div style="height:7px;background:#198754;
                    width:{{ registered_count * 50 }}%;">
        </div>
    </div>

    {% for finger in fingerprint_slots %}

    <div style="border:1px solid #dce3ed;
                border-radius:10px;padding:16px;
                margin-bottom:12px;">

        <div style="display:flex;align-items:center;
                    justify-content:space-between;gap:12px;">

            <strong>Fingerprint {{ finger.slot }}</strong>

            {% if finger.state == "active" %}
                <span style="color:#176b39;font-weight:600;">
                    Registered
                </span>
            {% elif finger.state == "pending" %}
                <span style="color:#865800;">
                    Registration in progress
                </span>
            {% elif finger.state == "recovery_required" %}
                <span style="color:#991b1b;">
                    Recovery required
                </span>
            {% elif finger.state == "unverified" %}
                <span style="color:#991b1b;">
                    Verification required
                </span>
            {% else %}
                <span class="muted">Not registered</span>
            {% endif %}

        </div>

        {% if finger.fingerprint_id is not none %}
        <p class="muted" style="margin:8px 0 0;">
            Fingerprint ID: {{ finger.fingerprint_id }}
        </p>
        {% endif %}

    </div>

    {% endfor %}
</div>
'''

    page = replace_one(
        old_page,
        '<h2>{{ selected }}</h2>',
        '<h2>{{ selected }}</h2>\n' + card,
        "Install two-slot employee card"
    )

    page = replace_one(
        page,
        '''id="wccrRegisterButton">
Register Fingerprint
</button>''',
        '''id="wccrRegisterButton">
Register Fingerprint {{ next_finger_slot }}
</button>''',
        "Show next fingerprint number on registration button"
    )

    page = replace_one(
        page,
        "Ask the employee to follow the instructions on the terminal.",
        (
            "Ask the employee to follow the instructions "
            "on the terminal. "
            '{% if next_finger_slot == 2 %}'
            "Use a different finger from Fingerprint 1."
            "{% endif %}"
        ),
        "Second fingerprint instructions"
    )

    scripts_before = re.findall(
        r"<script\b[^>]*>(.*?)</script>",
        old_page,
        re.S
    )

    scripts_after = re.findall(
        r"<script\b[^>]*>(.*?)</script>",
        page,
        re.S
    )

    require(
        scripts_before == scripts_after,
        "Existing JavaScript and CSP hash preserved"
    )

    env = Environment(autoescape=True)
    env.parse(page)

    ui_new = replace_node(
        ui_new, node, repr(page)
    )

    compile(ui_new, str(paths["ui"]), "exec")

    candidate["ui"] = ui_new.encode("utf-8")

    # =====================================================
    # 4. ISOLATED SQLITE PROJECTION TEST
    # =====================================================

    helper_node = function_node(
        service_new, "employee_fingerprint_slots"
    )

    namespace = {}

    exec(
        compile(
            ast.Module(
                body=[helper_node],
                type_ignores=[]
            ),
            "<isolated-projection>",
            "exec"
        ),
        namespace
    )

    project = namespace["employee_fingerprint_slots"]

    db = sqlite3.connect(":memory:")

    db.execute("""
        CREATE TABLE wccr_terminal_fingerprint_v1 (
            terminal_id INTEGER,
            user_id INTEGER,
            finger_slot INTEGER,
            fingerprint_id INTEGER,
            state TEXT,
            verified_at TEXT
        )
    """)

    def add(slot, fingerprint_id, state,
            verified=None, terminal=1, user=6):

        db.execute(
            """
            INSERT INTO wccr_terminal_fingerprint_v1
            VALUES (?,?,?,?,?,?)
            """,
            (
                terminal, user, slot,
                fingerprint_id, state, verified
            )
        )

    def states():
        return [
            item["state"]
            for item in project(db, 1, 6)
        ]

    require(
        states() == ["not_registered", "not_registered"],
        "Empty employee: two available slots"
    )

    add(1, 101, "active", "verified")

    require(
        states() == ["active", "not_registered"],
        "One registered fingerprint: second slot available"
    )

    require(
        project(db, 1, 6)[0]["fingerprint_id"] == 101,
        "Existing fingerprint ID preserved"
    )

    add(2, 102, "active", "verified")

    require(
        states() == ["active", "active"],
        "Two registered fingerprints"
    )

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='recovery_required'
        WHERE finger_slot=2
    """)

    require(
        states() == ["active", "recovery_required"],
        "Recovery state remains distinct"
    )

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='pending'
        WHERE finger_slot=2
    """)

    require(
        states() == ["active", "pending"],
        "Pending state remains distinct"
    )

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='active',verified_at=NULL
        WHERE finger_slot=2
    """)

    require(
        states() == ["active", "unverified"],
        "Unverified binding is not counted as registered"
    )

    db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='revoked'
        WHERE finger_slot=2
    """)

    require(
        states() == ["active", "not_registered"],
        "Revoked binding excluded from live slots"
    )

    add(2, 103, "active", "verified", terminal=2)
    add(2, 104, "active", "verified", user=7)

    require(
        states() == ["active", "not_registered"],
        "Other employees and terminals isolated"
    )

    add(1, 105, "active", "verified")

    try:
        project(db, 1, 6)
    except ValueError:
        print("PASS: Duplicate live slot rejected")
    else:
        raise RuntimeError("Duplicate live slot accepted")

    db.close()

    # =====================================================
    # 5. TEMPLATE RENDER TEST
    # =====================================================

    template = env.from_string(page)

    for count in (0, 1, 2):

        slots = [
            {
                "slot": number,
                "state": (
                    "active"
                    if number <= count
                    else "not_registered"
                ),
                "fingerprint_id": (
                    number + 100
                    if number <= count
                    else None
                )
            }
            for number in (1, 2)
        ]

        html = template.render(
            terminals=[(1, "Test Terminal")],
            employees=[(6, "TEST")],
            terminal_id=1,
            user_id=6,
            selected="TEST",
            fingerprint_slots=slots,
            registered_count=count,
            next_finger_slot=count + 1 if count < 2 else None,
            can_register=count < 2,
            status_class="registered" if count else "unregistered",
            status_label=f"{count} of 2 fingerprints registered",
            recovery_binding=None,
            recovery_pending=False,
            csrf="test",
            wccr_admin_csrf="test",
            message=""
        )

        require(
            f"{count} of 2 registered" in html,
            f"Employee card renders correctly: {count}/2"
        )

        if count < 2:
            require(
                f"Register Fingerprint {count + 1}" in html,
                f"Correct registration button: slot {count + 1}"
            )
        else:
            require(
                'id="wccrRegisterForm"' not in html,
                "Registration hidden when both slots are occupied"
            )

    # =====================================================
    # 6. BACKUP AND INSTALL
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

        staged = backup / (path.stem + ".candidate.py")
        staged.write_bytes(candidate[key])

        compile(staged.read_bytes(), str(staged), "exec")

        print("SHA256 BEFORE:", key, sha(original[key]))
        print("SHA256 AFTER:", key, sha(candidate[key]))

    for key in ("service", "ui"):

        path = paths[key]

        require(
            path.read_bytes() == original[key],
            "Final installation guard: " + key
        )

        installed.append(key)
        path.write_bytes(candidate[key])

        require(
            path.read_bytes() == candidate[key],
            "Installed source verified: " + key
        )

        compile(path.read_bytes(), str(path), "exec")

    print()
    print("TWO-SLOT EMPLOYEE CARD: INSTALLED")
    print("SECOND FINGERPRINT REGISTRATION: ENABLED")
    print("EXISTING FINGERPRINT DATA: UNCHANGED")
    print("ORIGINAL AUTHORIZATION: PRESERVED")
    print("ORIGINAL CSRF AND CSP: PRESERVED")
    print("RECOVERY HANDLER: UNCHANGED")
    print("DATABASE MODIFIED: NO")
    print("PHYSICAL SCANNER TEST: NOT RUN")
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
