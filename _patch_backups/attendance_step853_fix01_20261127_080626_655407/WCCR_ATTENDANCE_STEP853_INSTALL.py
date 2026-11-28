from pathlib import Path
from datetime import datetime
import hashlib
import shutil
import traceback
import ast
import re
from jinja2 import Environment

root = Path.cwd()
report = root / "WCCR_ATTENDANCE_STEP853_INSTALL.txt"
routes = root / "inventory/routes.py"
dashboard = root / "templates/attendance_payroll_dashboard.html"
template = root / "templates/attendance_employee_settings.html"

log = [
    "WCCR ATTENDANCE - STEP 8.5.3",
    "=" * 76,
    "MODE: INSTALL + STATIC VERIFICATION",
]

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    log.append("PASS: " + message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Unexpected anchor count: " + old)
    return source.replace(old, new, 1)

marker = "WCCR_EMPLOYEE_SETTINGS_V1"
installed = []
backup = None

try:
    check(routes.is_file(), "Routes source exists")
    check(dashboard.is_file(), "Dashboard template exists")
    check(not template.exists(), "New template does not exist")

    check(
        sha(routes) ==
        "452C896C75D28DDB3045CD60F4E219D0CBDFE1DD81F494491CD5C5151E2D8EC0",
        "Routes SHA256 matches diagnostic"
    )

    check(
        sha(dashboard) ==
        "26DF919838B1A3031D923C8FE0D64BE607272F46488166DFC31ABD0B808850AD",
        "Dashboard SHA256 matches diagnostic"
    )

    original = routes.read_text(encoding="utf-8")
    original_dashboard = dashboard.read_text(encoding="utf-8")

    check(marker not in original, "Patch not installed")
    ast.parse(original)

    new_routes = '''

# WCCR_EMPLOYEE_SETTINGS_V1
@inventory_bp.route(
    "/attendance-payroll/employee-settings/manage",
    methods=["GET"]
)
@login_required
def attendance_employee_settings_v1():
    from flask import abort, render_template
    from services.attendance_permissions import (
        can_manage_attendance_users,
    )
    from services.employee_time_settings import make_csrf_token

    if not can_manage_attendance_users(current_user):
        abort(403)

    employees = (
        User.query
        .order_by(User.username)
        .all()
    )

    return render_template(
        "attendance_employee_settings.html",
        employees=employees,
        employee_time_csrf=lambda uid: make_csrf_token(
            current_user.id, uid
        ),
    )


@inventory_bp.route(
    "/attendance-payroll/employee-settings/<int:user_id>/auto-lunch",
    methods=["POST"]
)
@login_required
def attendance_auto_lunch_setting_v1(user_id):
    from flask import abort, current_app
    from services.attendance_permissions import (
        can_manage_attendance_users,
    )
    from services.employee_time_settings import verify_csrf_token

    if not can_manage_attendance_users(current_user):
        abort(403)

    if not verify_csrf_token(
        request.form.get("employee_time_csrf", ""),
        current_user.id,
        user_id,
    ):
        abort(400)

    values = request.form.getlist("enabled")

    if values not in (["0"], ["1"]):
        abort(400)

    target = db.session.get(User, user_id)

    if target is None:
        abort(404)

    if (target.role or "").strip().lower() == "technician":
        abort(403)

    old = bool(target.employee_auto_lunch_enabled)
    new = values[0] == "1"

    if old != new:
        try:
            target.employee_auto_lunch_enabled = new
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise

        current_app.logger.info(
            "ATTENDANCE_AUTO_LUNCH actor=%s target=%s old=%s new=%s",
            current_user.id, user_id, old, new
        )

    flash("Auto Lunch setting updated.", "success")

    return redirect(
        url_for("inventory.attendance_employee_settings_v1")
    )

# WCCR_EMPLOYEE_SETTINGS_V1_END

'''

    candidate = replace_once(
        original,
        '# WCCR_EMPLOYEE_TIME_5B3_BEGIN\n@inventory_bp.route(',
        new_routes +
        '# WCCR_EMPLOYEE_TIME_5B3_BEGIN\n@inventory_bp.route('
    )

    # Preserve existing handlers and their security checks.
    # Only change their destination when submitted by the new UI.
    tree = ast.parse(candidate)
    lines = candidate.splitlines(keepends=True)

    handlers = [
        "employee_time_tracking_setting",
        "employee_time_mode_setting",
    ]

    for name in handlers:
        nodes = [
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        check(len(nodes) == 1, "Unique handler: " + name)

    for name in reversed(handlers):
        tree = ast.parse(candidate)
        node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )

        lines = candidate.splitlines(keepends=True)
        start = node.lineno - 1
        end = node.end_lineno
        block = "".join(lines[start:end])

        old = 'return redirect(url_for("inventory.users"))'

        new = (
            'return redirect(url_for('
            '"inventory.attendance_employee_settings_v1" '
            'if request.form.get("return_to") == '
            '"employee-settings" else "inventory.users"))'
        )

        count = block.count(old)
        check(count in (1, 2), name + " redirect anchors")

        block = block.replace(old, new)
        candidate = (
            "".join(lines[:start]) +
            block +
            "".join(lines[end:])
        )

    nav = '''
    {# WCCR_EMPLOYEE_SETTINGS_V1 #}
    {% if access.attendance_manage %}
    <a class="btn btn-sm btn-outline-secondary"
       href="{{ url_for('inventory.attendance_employee_settings_v1') }}">
      Employee Settings
    </a>
    {% endif %}

'''

    dashboard_candidate = replace_once(
        original_dashboard,
        '    <div class="dropdown">',
        nav + '    <div class="dropdown">'
    )

    template_source = r'''
{% extends "base.html" %}
{% block content %}
<div class="container-fluid py-3">
  <h3 class="mb-2">Attendance &amp; Payroll</h3>

  <div class="d-flex flex-wrap gap-2 mb-3">
    <a class="btn btn-sm btn-outline-secondary"
       href="{{ url_for('inventory.attendance_payroll_dashboard') }}">
      Back to Attendance &amp; Payroll
    </a>
    <span class="btn btn-sm btn-primary">Employee Settings</span>
  </div>

  <div class="card shadow-sm">
    <div class="card-body">
      <h5>Employee Settings</h5>
      <p class="small text-muted">
        Manage attendance settings independently of payroll rates.
        Auto Lunch changes do not modify historical shifts.
      </p>

      <input id="employeeSettingsSearch"
             class="form-control form-control-sm mb-3"
             placeholder="Search employee..."
             style="max-width:320px">

      <div class="table-responsive">
        <table class="table table-sm table-hover align-middle">
          <thead class="table-light">
            <tr>
              <th>Employee</th>
              <th>Role</th>
              <th>Time Tracking</th>
              <th>Clock Mode</th>
              <th>Auto Lunch</th>
            </tr>
          </thead>
          <tbody id="employeeSettingsRows">
          {% for u in employees %}
          {% set r = (u.role or '')|lower %}
          {% if r != 'technician' %}
          <tr>
            <td class="fw-semibold">{{ u.username }}</td>
            <td>{{ r|title }}</td>

            <td>
              <form method="post"
                    action="{{ url_for('inventory.employee_time_tracking_setting', user_id=u.id) }}">
                <input type="hidden" name="employee_time_csrf"
                       value="{{ employee_time_csrf(u.id) }}">
                <input type="hidden" name="return_to"
                       value="employee-settings">
                <input type="hidden" name="enabled"
                       value="{{ '0' if u.employee_time_tracking_enabled else '1' }}">
                <button class="btn btn-sm {{ 'btn-success' if u.employee_time_tracking_enabled else 'btn-outline-secondary' }}"
                        style="min-width:65px"
                        onclick="return confirm('Change Time Tracking?');">
                  {{ 'ON' if u.employee_time_tracking_enabled else 'OFF' }}
                </button>
              </form>
            </td>

            <td>
              <form method="post"
                    action="{{ url_for('inventory.employee_time_mode_setting', user_id=u.id) }}">
                <input type="hidden" name="employee_time_csrf"
                       value="{{ employee_time_csrf(u.id) }}">
                <input type="hidden" name="return_to"
                       value="employee-settings">
                <select name="mode"
                        aria-label="Clock Mode"
                        class="form-select form-select-sm"
                        style="max-width:150px"
                        onchange="this.form.requestSubmit()">
                  <option value="automatic"
                    {% if u.employee_time_tracking_mode == 'automatic' %}selected{% endif %}>
                    Automatic
                  </option>
                  <option value="manual"
                    {% if u.employee_time_tracking_mode == 'manual' %}selected{% endif %}>
                    Manual
                  </option>
                </select>
              </form>
            </td>

            <td>
              <form method="post"
                    action="{{ url_for('inventory.attendance_auto_lunch_setting_v1', user_id=u.id) }}">
                <input type="hidden" name="employee_time_csrf"
                       value="{{ employee_time_csrf(u.id) }}">
                <input type="hidden" name="enabled"
                       value="{{ '0' if u.employee_auto_lunch_enabled else '1' }}">
                <button class="btn btn-sm {{ 'btn-success' if u.employee_auto_lunch_enabled else 'btn-outline-secondary' }}"
                        style="min-width:65px"
                        onclick="return confirm('Change Auto Lunch?');">
                  {{ 'ON' if u.employee_auto_lunch_enabled else 'OFF' }}
                </button>
              </form>
            </td>
          </tr>
          {% endif %}
          {% endfor %}
          </tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
(function () {
    const input = document.getElementById('employeeSettingsSearch');
    const rows = document.querySelectorAll('#employeeSettingsRows tr');

    input.addEventListener('input', function () {
        const query = input.value.trim().toLowerCase();
        rows.forEach(function (row) {
            row.hidden = !row.textContent.toLowerCase().includes(query);
        });
    });
})();
</script>
{% endblock %}
'''

    ast.parse(candidate)
    check(True, "Candidate Python syntax")

    env = Environment()
    env.parse(dashboard_candidate)
    env.parse(template_source)
    check(True, "Both Jinja templates syntax")

    # Verify protected code remains identical.
    before_tree = ast.parse(original)
    after_tree = ast.parse(candidate)

    after_functions = {
        n.name: n for n in after_tree.body
        if isinstance(n, ast.FunctionDef)
    }

    for node in before_tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name in handlers:
            continue
        check_node = after_functions.get(node.name)
        if check_node is None:
            raise RuntimeError("Missing function: " + node.name)
        if ast.dump(node) != ast.dump(check_node):
            raise RuntimeError("Unexpected change: " + node.name)

    check(True, "All other existing functions unchanged")

    for name in handlers:
        old_node = next(
            n for n in before_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        new_node = after_functions[name]

        old_text = ast.get_source_segment(original, old_node)
        new_text = ast.get_source_segment(candidate, new_node)

        expected = old_text.replace(
            'return redirect(url_for("inventory.users"))',
            'return redirect(url_for('
            '"inventory.attendance_employee_settings_v1" '
            'if request.form.get("return_to") == '
            '"employee-settings" else "inventory.users"))'
        )

        check(
            expected == new_text,
            name + " only redirect changed"
        )

    protected_paths = [
        root / "services/mobile_hours_shared_v2.py",
        root / "mobile_api/employee_http_v25.py",
        root / "templates/attendance_payroll_live.html",
        root / "templates/attendance_report_print_v2.html",
        root / "services/attendance_report_excel_v2.py",
        root / "templates/users.html",
        root / "templates/edit_user.html",
    ]

    protected = {}

    for path in protected_paths:
        check(path.is_file(), "Protected file: " + path.name)
        protected[path] = sha(path)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = root / "_patch_backups" / (
        "attendance_step853_" + stamp
    )

    for path in (routes, dashboard):
        destination = backup / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        check(sha(path) == sha(destination),
              "Backup verified: " + path.name)

    log.append("BACKUP: " + str(backup))

    for path, content in (
        (routes, candidate),
        (dashboard, dashboard_candidate),
        (template, template_source),
    ):
        installed.append(path)
        path.write_bytes(content.encode("utf-8"))

    ast.parse(routes.read_text(encoding="utf-8"))
    env.parse(dashboard.read_text(encoding="utf-8"))
    env.parse(template.read_text(encoding="utf-8"))

    check(True, "Installed source syntax")

    for path, digest in protected.items():
        check(sha(path) == digest,
              "Unchanged: " + path.name)

    log.extend([
        "DATABASE MODIFIED: NO",
        "HISTORICAL SHIFTS MODIFIED: NO",
        "EXISTING SETTINGS REMOVED: NO",
        "PAYROLL APPROVAL MODIFIED: NO",
        "SERVER RESTART REQUIRED: YES",
        "RUNTIME VERIFICATION: PENDING",
        "RESULT: PASS",
    ])

    report.write_text("\n".join(log), encoding="utf-8")

except Exception:
    log.append(traceback.format_exc())

    for path in reversed(installed):
        try:
            if path == template:
                if path.exists():
                    path.unlink()
            elif backup is not None:
                shutil.copy2(
                    backup / path.relative_to(root),
                    path
                )
            log.append("ROLLBACK: " + path.name)
        except Exception:
            log.append("ROLLBACK ERROR: " + traceback.format_exc())

    log.append("RESULT: FAIL")
    report.write_text("\n".join(log), encoding="utf-8")
    raise SystemExit(1)