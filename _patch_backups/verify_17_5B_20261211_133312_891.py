import sys
import sqlite3
import hashlib
import traceback
import urllib.request
import urllib.error
import ssl
import json

from pathlib import Path

root = Path(sys.argv[1])

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message, flush=True)

print("=" * 80)
print("WCCR TERMINAL - STEP 17.5B")
print("LIVE ATTENDANCE API ACTIVATION")
print("MODE: READ ONLY + NEGATIVE HTTP TEST")
print("=" * 80)

try:
    protected = {
        "mobile_api/enrollment_http_v27.py":
            "8991AA9D84A74FAF5C753EEF27F7E31E194374ECEAE58FA52B5ED9158B8FD930",
        "services/terminal_attendance_http_v1.py":
            "7BD2399F259BD73B171AD322EA844C94C3281682A9ECB2A2DA8CEBF46E00BBB9",
        "services/terminal_storage_v1.py":
            "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
        "services/terminal_maintenance_http_v1.py":
            "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    }

    for relative, expected in protected.items():
        actual = hashlib.sha256(
            (root / relative).read_bytes()
        ).hexdigest().upper()

        check(actual == expected, "Checkpoint: " + relative)

    database = root / "instance/inventory.db"

    db = sqlite3.connect(
        database.as_uri() + "?mode=ro",
        uri=True,
        timeout=15,
    )

    try:
        revisions = {
            row[0] for row in db.execute(
                "SELECT version_num FROM alembic_version"
            )
        }

        check(
            "wccrterminal14" in revisions,
            "Production migration active"
        )

        check(
            "wccrterminal13" not in revisions,
            "Previous migration superseded"
        )

        objects = {
            row[0] for row in db.execute("""
                SELECT name
                FROM sqlite_master
                WHERE tbl_name =
                    'wccr_terminal_employee_delete_v1'
            """)
        }

        required = {
            "wccr_terminal_employee_delete_v1",
            "ix_terminal_employee_delete_binding_v1",
            "ix_terminal_employee_delete_user_v1",
            "terminal_employee_delete_delete_guard_v1",
            "terminal_employee_delete_insert_guard_v1",
            "terminal_employee_delete_update_guard_v1",
        }

        check(
            required.issubset(objects),
            "Employee deletion storage and guards available"
        )

        check(
            db.execute("""
                PRAGMA foreign_key_check(
                    wccr_terminal_employee_delete_v1
                )
            """).fetchall() == [],
            "Employee deletion foreign key integrity"
        )

    finally:
        db.close()

    # Local HTTPS diagnostic only.
    # No credentials or session tokens transmitted.

    context = ssl._create_unverified_context()

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=context),
        NoRedirect(),
    )

    base = "https://127.0.0.1:5000"

    paths = (
        "/api/mobile/v2/terminal/attendance/identify",
        "/api/mobile/v2/terminal/attendance/clock-in",
        "/api/mobile/v2/terminal/attendance/clock-out",
    )

    def request(path, method, body=None):
        req = urllib.request.Request(
            base + path,
            data=body,
            method=method,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

        try:
            with opener.open(req, timeout=15) as response:
                return response.status, response.read(2048)

        except urllib.error.HTTPError as error:
            return error.code, error.read(2048)

    for path in paths:

        print()
        print("ENDPOINT:", path)

        status, body = request(path, "GET")

        print("GET STATUS:", status)

        check(
            status == 405,
            "Live route exists and rejects GET"
        )

        for label, payload in (
            ("Empty request", b"{}"),
            ("Malformed JSON", b"{"),
            (
                "Unsigned fingerprint",
                b'{"payload":{"fingerprint_id":8}}'
            ),
        ):
            status, body = request(
                path,
                "POST",
                payload,
            )

            print(label + " STATUS:", status)

            check(
                status in (400, 401, 403, 422),
                label + " rejected"
            )

            try:
                response = json.loads(body)
            except (ValueError, UnicodeError):
                raise RuntimeError(
                    "Unexpected non-JSON gateway response"
                )

            check(
                isinstance(response, dict),
                "Structured gateway rejection"
            )

            check(
                response.get("event_created") is not True,
                "No successful attendance response"
            )

    print()
    print("LIVE ATTENDANCE ROUTES: PASS")
    print("UNAUTHORIZED REQUEST REJECTION: PASS")
    print("EMPLOYEE DELETE MIGRATION: PASS")
    print("PRODUCTION SOURCE MODIFIED: NO")
    print("DIRECT DATABASE WRITES: NO")
    print("AUTHENTICATED ATTENDANCE REQUESTS: NONE")
    print("TLS CERTIFICATE VALIDATION: NOT TESTED")
    print("PHYSICAL FINGERPRINT ATTENDANCE: NOT TESTED")
    print("RESULT: PASS")

except BaseException as error:
    traceback.print_exc()
    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
