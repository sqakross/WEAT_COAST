import sys
import ast
import hashlib
import inspect
import traceback
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "mobile_api/enrollment_http_v27.py"

protected = {
    "services/terminal_attendance_http_v1.py":
        "7BD2399F259BD73B171AD322EA844C94C3281682A9ECB2A2DA8CEBF46E00BBB9",
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/terminal_attendance_payload_v1.py":
        "6F4A92D6966FED84811973AC581D4E7F88073D6CF03181802B8450BBC29EF3C1",
    "services/terminal_session_http_v1.py":
        "50C8264BC33100CF905FCDD3D033947E13345F649534ADA8CF5C04B6B1C98CE4",
    "services/terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
    "services/terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",
    "services/terminal_session_service_v1.py":
        "93D0019307D17C273A2DF67DC3E41C5E65C45B9A681FC574B422F0BBE3FCEA66",
    "services/terminal_session_schema_v1.py":
        "A0805C48F87B7D87D086DE113CA25A4EBD65BDF1C0867EC1CF71783DA7B87D7E",
    "services/terminal_storage_v1.py":
        "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    "mobile_api/mobile_clock_attendance_adapter_v37.py":
        "03703CF9C8237E5C4C6A4FBF6F7ABA34602F6621380F92852B712E0332324083",
}

def digest(data):
    return hashlib.sha256(data).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

    print("PASS:", message, flush=True)

def verify_sources():
    for relative, expected in protected.items():
        check(
            digest((root / relative).read_bytes()) == expected,
            "Checkpoint: " + relative,
        )

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4D")
print("ATTENDANCE HTTP ROUTE REGISTRATION")
print("MODE: GUARDED INSTALL + ISOLATED FLASK TEST")
print("PRODUCTION DATABASE CONNECTION: NO")
print("=" * 80)

original = None
installed = False

try:
    verify_sources()

    check(target.is_file(), "Existing enrollment blueprint located")

    original = target.read_bytes()
    source = original.decode("utf-8-sig")
    tree = ast.parse(source)

    marker = "WCCR_TERMINAL_ATTENDANCE_ROUTES_V1"

    check(marker not in source, "Patch not previously installed")

    check(
        "WCCR_TERMINAL_MAINTENANCE_ROUTES_V1" in source,
        "Existing terminal maintenance routes preserved",
    )

    check(
        "WCCR_TERMINAL_INVENTORY_ROUTE_V1" in source,
        "Existing terminal inventory route preserved",
    )

    blueprint_definitions = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(name, ast.Name)
            and name.id == "mobile_enrollment_v27_bp"
            for name in node.targets
        )
    ]

    check(
        len(blueprint_definitions) == 1,
        "Unique existing enrollment blueprint",
    )

    from flask import Flask, Blueprint, jsonify

    from services import terminal_attendance_http_v1 as http
    from services import terminal_session_http_v1 as session_http
    from services import terminal_attendance_payload_v1 as payload

    service = http.AttendanceHttpService

    actions = (
        "attendance.identify",
        "attendance.clock_in",
        "attendance.clock_out",
    )

    check(
        set(payload.ACTIONS) == set(actions),
        "Exact signed attendance action contract",
    )

    # Read route paths from the installed HTTP module.
    # Never invent paths that differ from the service contract.

    declared_paths = {
        value
        for value in vars(http).values()
        if isinstance(value, str)
        and value.startswith(
            "/api/mobile/v2/terminal/attendance/"
        )
    }

    check(
        len(declared_paths) == 3,
        "Three declared attendance HTTP paths",
    )

    def resolve_path(action):
        suffix = action.split(".")[-1]

        matches = [
            path for path in declared_paths
            if path.rsplit("/", 1)[-1].replace("-", "_")
            == suffix
        ]

        check(
            len(matches) == 1,
            "Unique HTTP path: " + action,
        )

        return matches[0]

    routes = {
        action: resolve_path(action)
        for action in actions
    }

    for action, path in routes.items():
        check(
            path not in source,
            "Route absent from existing blueprint: " + path,
        )

    # Use the installed dispatch method if present.
    # Otherwise use the already verified parser/execute
    # contract through the existing session HTTP gateway.

    if callable(getattr(service, "dispatch_http", None)):

        inspect.signature(
            service.dispatch_http
        ).bind(None, actions[0])

        implementation = """
def _wccr_attendance_http_v1(action):
    from services.terminal_attendance_http_v1 import AttendanceHttpService
    return AttendanceHttpService().dispatch_http(action)
"""

        check(True, "Existing attendance HTTP dispatcher selected")

    else:

        inspect.signature(http.parse_request).bind(
            b"{}", actions[0]
        )

        inspect.signature(service.execute).bind(
            None, None, {}, actions[0]
        )

        inspect.signature(session_http.dispatch).bind(
            lambda raw: None,
            lambda conn, data: None,
        )

        implementation = """
def _wccr_attendance_http_v1(action):
    from services.terminal_attendance_http_v1 import (
        AttendanceHttpService,
        parse_request,
    )
    from services.terminal_session_http_v1 import dispatch

    service = AttendanceHttpService()

    return dispatch(
        lambda raw: parse_request(raw, action),
        lambda conn, data: service.execute(conn, data, action),
    )
"""

        check(True, "Existing session HTTP gateway selected")

    addition = "\n\n# " + marker + "\n" + implementation

    for action, path in routes.items():

        suffix = action.split(".")[-1]

        addition += (
            "\n\n"
            "@mobile_enrollment_v27_bp.route(\n"
            f"    {path!r},\n"
            "    methods=['POST'],\n"
            "    provide_automatic_options=False,\n"
            ")\n"
            f"def wccr_terminal_attendance_{suffix}_v1():\n"
            f"    return _wccr_attendance_http_v1({action!r})\n"
        )

    new_tree = ast.parse(source + addition)

    check(
        len(new_tree.body) == len(tree.body) + 4,
        "Exactly one dispatcher and three routes added",
    )

    check(
        all(
            ast.dump(old) == ast.dump(new)
            for old, new in zip(
                tree.body,
                new_tree.body[:len(tree.body)],
            )
        ),
        "All existing blueprint logic unchanged",
    )

    newline = "\r\n" if b"\r\n" in original else "\n"

    candidate = original + addition.replace(
        "\n", newline
    ).encode("utf-8")

    compile(
        candidate.decode("utf-8-sig"),
        str(target),
        "exec",
    )

    check(True, "Complete candidate Python syntax")

    # Register only the new route block in an isolated Flask
    # application. Do not import the production ERP application.

    app = Flask("wccr_attendance_route_test")
    app.testing = True

    bp = Blueprint(
        "wccr_attendance_test",
        __name__,
    )

    namespace = {
        "mobile_enrollment_v27_bp": bp,
    }

    exec(
        compile(addition, "<attendance_routes>", "exec"),
        namespace,
    )

    app.register_blueprint(bp)

    registered = {
        rule.rule: rule
        for rule in app.url_map.iter_rules()
        if rule.rule in declared_paths
    }

    check(
        set(registered) == declared_paths,
        "All three routes registered in isolated Flask",
    )

    for path, rule in registered.items():
        check(
            rule.methods == {"POST"},
            "POST-only route: " + path,
        )

    calls = []

    def fake_gateway(parser, operation):
        from flask import request

        raw = request.get_data()

        data = parser(raw)

        return jsonify(operation(None, data))

    def fake_parser(raw, action):
        check(
            raw == b'{"test":true}',
            "HTTP body forwarded unchanged",
        )

        return {"test_action": action}

    def fake_execute(self, conn, data, action):

        check(
            data["test_action"] == action,
            "Parser and execution actions match",
        )

        calls.append(action)

        return {"action": action}

    client = app.test_client()

    with patch.object(
        session_http,
        "dispatch",
        fake_gateway,
    ), patch.object(
        http,
        "parse_request",
        fake_parser,
    ), patch.object(
        service,
        "execute",
        fake_execute,
    ):

        for action, path in routes.items():

            response = client.post(
                path,
                data=b'{"test":true}',
                content_type="application/json",
            )

            check(
                response.status_code == 200,
                "POST dispatch: " + path,
            )

            check(
                response.get_json() == {"action": action},
                "Correct attendance operation: " + action,
            )

            for method in ("GET", "PUT", "DELETE", "OPTIONS"):
                response = client.open(
                    path,
                    method=method,
                )

                check(
                    response.status_code == 405,
                    method + " rejected: " + path,
                )

    check(
        calls == list(actions),
        "Exactly three expected service calls",
    )

    check(
        target.read_bytes() == original,
        "Production blueprint unchanged during tests",
    )

    verify_sources()

    original_backup = backup / target.name
    original_backup.write_bytes(original)

    check(
        original_backup.read_bytes() == original,
        "Original blueprint backup verified",
    )

    staged = backup / "enrollment_http_v27.candidate.py"
    staged.write_bytes(candidate)

    check(
        staged.read_bytes() == candidate,
        "Complete candidate staged",
    )

    check(
        target.read_bytes() == original,
        "Production source unchanged before installation",
    )

    installed = True

    target.write_bytes(candidate)

    check(
        target.read_bytes() == candidate,
        "Installed blueprint verified",
    )

    compile(
        target.read_bytes().decode("utf-8-sig"),
        str(target),
        "exec",
    )

    check(True, "Installed blueprint syntax")

    verify_sources()

    print()
    print("BACKUP:", original_backup)
    print("SHA256 BEFORE:", digest(original))
    print("SHA256 AFTER:", digest(candidate))

    for action, path in routes.items():
        print("ROUTE:", action, "POST", path)

    print("ATTENDANCE ROUTE SOURCE: INSTALLED")
    print("ISOLATED FLASK ROUTE TEST: PASS")
    print("EXISTING SESSION AUTHORIZATION: PRESERVED")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("LIVE HTTP ROUTES: NOT ACTIVATED")
    print("RESULT: PASS")

except BaseException as error:

    if installed and original is not None:
        target.write_bytes(original)

        if target.read_bytes() == original:
            print("ROLLBACK: PASS")
        else:
            print("ROLLBACK: FAIL")

    traceback.print_exc()

    print("FAIL:", repr(error))
    print("RESULT: FAIL")

    sys.exit(1)
