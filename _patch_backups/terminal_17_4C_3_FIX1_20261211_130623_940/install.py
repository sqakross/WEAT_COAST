import sys
import json
import sqlite3
import hashlib
import inspect
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_attendance_http_v1.py"

protected = {
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/terminal_attendance_payload_v1.py":
        "6F4A92D6966FED84811973AC581D4E7F88073D6CF03181802B8450BBC29EF3C1",
    "services/terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",
    "services/terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
    "services/terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",
    "services/terminal_session_service_v1.py":
        "93D0019307D17C273A2DF67DC3E41C5E65C45B9A681FC574B422F0BBE3FCEA66",
    "services/terminal_session_http_v1.py":
        "50C8264BC33100CF905FCDD3D033947E13345F649534ADA8CF5C04B6B1C98CE4",
    "services/terminal_storage_v1.py":
        "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    "mobile_api/mobile_clock_attendance_adapter_v37.py":
        "03703CF9C8237E5C4C6A4FBF6F7ABA34602F6621380F92852B712E0332324083",
}

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def verify_sources():
    for relative, digest in protected.items():
        check(
            sha(root / relative) == digest,
            "Checkpoint: " + relative
        )

source = '''"""Signed fingerprint terminal attendance HTTP service.

Uses the existing guarded terminal session authorization.
No standalone authentication, commit or rollback.
Routes are registered separately by the ERP runtime.
"""

import json
import sqlite3

from services import terminal_session_http_v1 as session_http
from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_attendance_payload_v1 import (
    ACTIONS,
    canonical_bytes,
    decode_signed,
)

from services.terminal_attendance_v1 import (
    execute_attendance,
)

from services.terminal_storage_v1 import (
    resolve_fingerprint,
)

from services.terminal_employee_delete_attendance_v1 import (
    require_employee_attendance_allowed,
)

from services.terminal_maintenance_http_v1 import (
    SESSION_FIELDS,
)

IDENTIFY_PATH = "/api/mobile/v2/terminal/attendance/identify"
CLOCK_IN_PATH = "/api/mobile/v2/terminal/attendance/clock-in"
CLOCK_OUT_PATH = "/api/mobile/v2/terminal/attendance/clock-out"


def parse_request(raw, action):

    crypto.require(action in ACTIONS)

    value = session_http.decode_json(
        raw,
        max_bytes=session_http.MAX_REQUEST_BYTES,
    )

    session_http.exact_fields(
        value,
        SESSION_FIELDS | {"payload"},
    )

    envelope = {
        key: value[key]
        for key in SESSION_FIELDS
    }

    data = session_http.parse_status(
        json.dumps(
            envelope,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )

    try:
        data["payload"] = canonical_bytes(
            action,
            value["payload"],
        )

    except (ValueError, TypeError) as exc:
        raise crypto.SessionRejected(
            "Attendance payload rejected"
        ) from exc

    data["action"] = ACTIONS[action]

    return data


def identify_employee(connection, *, terminal_uid, fingerprint_id):

    crypto.require(connection.in_transaction)

    user_id = resolve_fingerprint(
        connection,
        terminal_uid,
        fingerprint_id,
    )

    crypto.require(
        type(user_id) is int and user_id > 0
    )

    require_employee_attendance_allowed(
        connection,
        user_id=user_id,
    )

    rows = connection.execute("""
        SELECT id
        FROM employee_time_shifts
        WHERE user_id=?
          AND ended_at IS NULL
        ORDER BY id
        LIMIT 2
    """, (user_id,)).fetchall()

    crypto.require(len(rows) <= 1)

    shift_id = rows[0][0] if rows else None

    if shift_id is not None:
        crypto.require(
            type(shift_id) is int and shift_id > 0
        )

    return {
        "user_id": user_id,
        "clocked_in": shift_id is not None,
        "shift_id": shift_id,
        "available_action": (
            "out" if shift_id is not None else "in"
        ),
    }


class AttendanceHttpService:

    def execute(self, conn, data, action):

        crypto.require(action in ACTIONS)
        crypto.require(type(data) is dict)

        request = dict(data)

        expected_action = ACTIONS[action]

        crypto.require(
            request.get("action") == expected_action
        )

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)
            crypto.require(connection.in_transaction)

            crypto.require(
                connection.execute(
                    "PRAGMA foreign_keys"
                ).fetchone()[0] == 1
            )

            crypto.require(
                connection.execute(
                    "PRAGMA recursive_triggers"
                ).fetchone()[0] == 1
            )

            crypto.require(
                context.get("action") == expected_action
            )

            for field in (
                "terminal_uid",
                "scanner_uid",
                "key_id",
                "session_id",
                "request_id",
            ):
                crypto.require(
                    context.get(field) == request[field]
                )

            try:

                payload = decode_signed(
                    action,
                    signed_payload,
                )

                terminal_uid = context["terminal_uid"]
                fingerprint_id = payload["fingerprint_id"]

                identity = identify_employee(
                    connection,
                    terminal_uid=terminal_uid,
                    fingerprint_id=fingerprint_id,
                )

                if action == "attendance.identify":
                    return identity

                direction = (
                    "in"
                    if action == "attendance.clock_in"
                    else "out"
                )

                def authorize(
                    db, *,
                    terminal_uid,
                    fingerprint_id,
                    user_id,
                    action,
                ):
                    return (
                        db is connection
                        and db.in_transaction
                        and terminal_uid == context["terminal_uid"]
                        and fingerprint_id == payload["fingerprint_id"]
                        and user_id == identity["user_id"]
                        and action == direction
                        and context["action"] == expected_action
                    )

                return execute_attendance(
                    connection,
                    terminal_uid=terminal_uid,
                    fingerprint_id=fingerprint_id,
                    action=direction,
                    expected_shift_id=payload.get(
                        "expected_shift_id"
                    ),
                    authorize=authorize,
                )

            except (
                ValueError,
                TypeError,
                KeyError,
                PermissionError,
                sqlite3.IntegrityError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Attendance operation rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )

    def dispatch(self, action):

        crypto.require(action in ACTIONS)

        return session_http.dispatch(
            lambda raw: parse_request(raw, action),
            lambda conn, data: self.execute(
                conn,
                data,
                action,
            ),
        )

    def identify_http(self):
        return self.dispatch("attendance.identify")

    def clock_in_http(self):
        return self.dispatch("attendance.clock_in")

    def clock_out_http(self):
        return self.dispatch("attendance.clock_out")
'''

installed = False
db = None

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4C.3")
print("SIGNED ATTENDANCE HTTP SERVICE")
print("MODE: SOURCE INSTALL + ISOLATED ROUTING TEST")
print("=" * 80)

try:
    check(
        not target.exists(),
        "New HTTP service target absent"
    )

    verify_sources()

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace,
    )

    check(True, "Candidate syntax and actual imports")

    from services.terminal_session_runtime_guard_v1 import (
        GuardedTerminalSessionAuthorization,
    )

    from services.terminal_attendance_v1 import (
        execute_attendance,
    )

    from services.terminal_attendance_payload_v1 import (
        canonical_bytes,
        ACTIONS,
    )

    from services import terminal_session_crypto_v1 as crypto
    from services.terminal_activation_gateway_v1 import GatewayRejected

    check(
        namespace["GuardedTerminalSessionAuthorization"]
        is GuardedTerminalSessionAuthorization,
        "Actual guarded session authorization dependency"
    )

    check(
        namespace["execute_attendance"] is execute_attendance,
        "Actual attendance transaction dependency"
    )

    check(
        len({
            namespace["IDENTIFY_PATH"],
            namespace["CLOCK_IN_PATH"],
            namespace["CLOCK_OUT_PATH"],
        }) == 3,
        "Unique attendance HTTP paths"
    )

    import uuid
    import secrets
    import time

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    from cryptography.hazmat.primitives.asymmetric.utils import (
        decode_dss_signature,
        encode_dss_signature,
    )

    from services.terminal_session_authorization_v1 import (
        action_message,
    )

    envelope = {
        "session_id": str(uuid.uuid4()),
        "terminal_uid": "WCCR-TEST-TERMINAL",
        "scanner_uid": "AA:BB:CC:DD:EE:FF",
        "key_id": str(uuid.uuid4()),
        "session_token": secrets.token_hex(32),
        "request_id": str(uuid.uuid4()),
        "issued_at": int(time.time()),
    }

    private_key = ec.generate_private_key(
        ec.SECP256R1()
    )

    def wire(action, payload):

        message = action_message(
            **envelope,
            action=ACTIONS[action],
            payload=canonical_bytes(action, payload),
        )

        signature = private_key.sign(
            message,
            ec.ECDSA(hashes.SHA256()),
        )

        r, s = decode_dss_signature(signature)

        if s > crypto.P256_ORDER // 2:
            s = crypto.P256_ORDER - s

        signature = encode_dss_signature(r, s)

        value = dict(envelope)
        value["signature_hex"] = signature.hex()
        value["payload"] = payload

        return json.dumps(value).encode("utf-8")

    parse = namespace["parse_request"]

    identify = "attendance.identify"
    clock_in = "attendance.clock_in"
    clock_out = "attendance.clock_out"

    valid = {
        identify: {"fingerprint_id": 8},
        clock_in: {"fingerprint_id": 8},
        clock_out: {
            "fingerprint_id": 8,
            "expected_shift_id": 100,
        },
    }

    requests = {}

    for action, payload in valid.items():

        data = parse(
            wire(action, payload),
            action,
        )

        check(
            data["action"] == ACTIONS[action],
            "Correct signed action: " + action
        )

        check(
            data["payload"] == canonical_bytes(
                action,
                payload,
            ),
            "Canonical HTTP payload: " + action
        )

        inspect.signature(
            GuardedTerminalSessionAuthorization.execute
        ).bind(
            None,
            **data,
            expected_action=ACTIONS[action],
            operation=lambda *args: None,
        )

        requests[action] = data

    def reject(message, callback):

        try:
            callback()

        except (crypto.SessionRejected, GatewayRejected):
            check(True, message)

        else:
            raise RuntimeError(
                "Unexpected acceptance: " + message
            )

    raw = wire(clock_in, valid[clock_in])

    invalid = json.loads(raw)
    invalid["user_id"] = 10

    reject(
        "Unexpected envelope identity rejected",
        lambda: parse(
            json.dumps(invalid).encode(),
            clock_in,
        ),
    )

    invalid = json.loads(raw)
    invalid["payload"]["user_id"] = 10

    reject(
        "Client employee identity rejected",
        lambda: parse(
            json.dumps(invalid).encode(),
            clock_in,
        ),
    )

    reject(
        "Clock In body cannot become Clock Out",
        lambda: parse(raw, clock_out),
    )

    reject(
        "Unknown HTTP operation rejected",
        lambda: parse(raw, "attendance.toggle"),
    )

    db = sqlite3.connect(":memory:")

    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA recursive_triggers=ON")

    db.executescript("""
        CREATE TABLE employee_time_shifts (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            ended_at TEXT
        );

        CREATE TABLE test_events (
            user_id INTEGER,
            action TEXT
        );
    """)

    db.execute("BEGIN IMMEDIATE")

    calls = []

    # Test double for the session boundary only.
    # Real ECDSA and replay transactions are tested separately.

    class TestAuthorization:

        def __init__(self, connection):
            check(
                connection is db,
                "Original session connection"
            )

        def execute(
            self, *,
            expected_action,
            operation,
            **data,
        ):
            check(
                data["action"] == expected_action,
                "Exact expected authorization action"
            )

            context = {
                key: data[key]
                for key in (
                    "terminal_uid",
                    "scanner_uid",
                    "key_id",
                    "session_id",
                    "request_id",
                    "action",
                )
            }

            context["terminal_id"] = 1
            context["accepted_at"] = data["issued_at"]

            return operation(
                db,
                context,
                data["payload"],
            )

    def resolver(connection, terminal_uid, fingerprint_id):

        check(
            connection is db,
            "Resolver uses session transaction"
        )

        if terminal_uid != envelope["terminal_uid"]:
            return None

        return {8:10, 9:20}.get(fingerprint_id)

    def guard(connection, *, user_id):

        check(
            connection is db,
            "Maintenance guard uses session transaction"
        )

        calls.append(("guard", user_id))

    def attendance(
        connection, *,
        terminal_uid,
        fingerprint_id,
        action,
        expected_shift_id,
        authorize,
    ):

        check(
            connection is db,
            "Attendance uses session transaction"
        )

        user_id = resolver(
            connection,
            terminal_uid,
            fingerprint_id,
        )

        check(
            authorize(
                connection,
                terminal_uid=terminal_uid,
                fingerprint_id=fingerprint_id,
                user_id=user_id,
                action=action,
            ) is True,
            "Authorization bound to resolved identity"
        )

        for changed in (
            {"user_id": user_id + 1},
            {"fingerprint_id": fingerprint_id + 1},
            {"terminal_uid": "OTHER-TERMINAL"},
            {"action": "out" if action == "in" else "in"},
        ):

            arguments = {
                "terminal_uid": terminal_uid,
                "fingerprint_id": fingerprint_id,
                "user_id": user_id,
                "action": action,
            }

            arguments.update(changed)

            check(
                authorize(connection, **arguments) is False,
                "Authorization rejects changed "
                + next(iter(changed))
            )

        calls.append(("attendance", action))

        connection.execute(
            "INSERT INTO test_events VALUES (?,?)",
            (user_id, action),
        )

        return {
            "user_id": user_id,
            "action": action,
            "shift_id": expected_shift_id or 100,
        }

    namespace.update({
        "GuardedTerminalSessionAuthorization":
            TestAuthorization,
        "resolve_fingerprint": resolver,
        "require_employee_attendance_allowed": guard,
        "execute_attendance": attendance,
    })

    service = namespace["AttendanceHttpService"]()

    def count():
        return db.execute(
            "SELECT COUNT(*) FROM test_events"
        ).fetchone()[0]

    result = service.execute(
        db,
        requests[identify],
        identify,
    )

    check(
        result == {
            "user_id": 10,
            "clocked_in": False,
            "shift_id": None,
            "available_action": "in",
        },
        "Identify returns Clock In availability"
    )

    check(count() == 0, "Identify creates no attendance event")

    db.execute(
        "INSERT INTO employee_time_shifts VALUES (100,10,NULL)"
    )

    result = service.execute(
        db,
        requests[identify],
        identify,
    )

    check(
        result["clocked_in"] is True
        and result["shift_id"] == 100
        and result["available_action"] == "out",
        "Identify returns existing open shift"
    )

    db.execute(
        "INSERT INTO employee_time_shifts VALUES (101,10,NULL)"
    )

    reject(
        "Ambiguous open shift rejected",
        lambda: service.execute(
            db,
            requests[identify],
            identify,
        ),
    )

    db.execute(
        "DELETE FROM employee_time_shifts WHERE id=101"
    )

    for action, direction in (
        (clock_in, "in"),
        (clock_out, "out"),
    ):

        result = service.execute(
            db,
            requests[action],
            action,
        )

        check(
            result["user_id"] == 10
            and result["action"] == direction,
            "Attendance routing: " + direction
        )

    check(count() == 2, "Exactly two test attendance events")

    reject(
        "Wrong signed action rejected",
        lambda: service.execute(
            db,
            requests[identify],
            clock_in,
        ),
    )

    unknown = parse(
        wire(
            clock_in,
            {"fingerprint_id": 999},
        ),
        clock_in,
    )

    reject(
        "Unknown fingerprint rejected",
        lambda: service.execute(
            db,
            unknown,
            clock_in,
        ),
    )

    def blocked(connection, *, user_id):
        raise ValueError("Maintenance in progress")

    namespace[
        "require_employee_attendance_allowed"
    ] = blocked

    for action in valid:

        reject(
            "Maintenance blocks: " + action,
            lambda action=action: service.execute(
                db,
                requests[action],
                action,
            ),
        )

    check(
        count() == 2,
        "Rejected operations create no attendance events"
    )

    namespace[
        "require_employee_attendance_allowed"
    ] = guard

    class WrongContextAuthorization(TestAuthorization):

        def execute(
            self, *,
            expected_action,
            operation,
            **data,
        ):

            def altered(connection, context, payload):
                context = dict(context)
                context["scanner_uid"] = "AA:BB:CC:DD:EE:01"
                return operation(
                    connection,
                    context,
                    payload,
                )

            return super().execute(
                expected_action=expected_action,
                operation=altered,
                **data,
            )

    namespace[
        "GuardedTerminalSessionAuthorization"
    ] = WrongContextAuthorization

    reject(
        "Mismatched authenticated scanner rejected",
        lambda: service.execute(
            db,
            requests[clock_in],
            clock_in,
        ),
    )

    check(
        count() == 2,
        "Invalid authenticated context creates no event"
    )

    check(
        db.in_transaction,
        "HTTP operation does not commit session transaction"
    )

    db.rollback()

    check(
        count() == 0,
        "Session rollback removes attendance events"
    )

    verify_sources()

    payload = source.encode("utf-8")

    staged = backup / target.name
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged HTTP service verified"
    )

    with target.open("xb") as output:
        installed = True
        output.write(payload)

    check(
        target.read_bytes() == payload,
        "Installed HTTP service verified"
    )

    compile(
        target.read_bytes(),
        str(target),
        "exec",
    )

    check(True, "Installed Python syntax")

    from services.terminal_attendance_http_v1 import (
        AttendanceHttpService,
        GuardedTerminalSessionAuthorization as InstalledGuard,
        execute_attendance as installed_attendance,
    )

    check(
        InstalledGuard is GuardedTerminalSessionAuthorization,
        "Installed service uses actual session guard"
    )

    check(
        installed_attendance is execute_attendance,
        "Installed service uses actual attendance adapter"
    )

    verify_sources()

    print("INSTALLED:", target)
    print("SHA256:", sha(target))
    print("SIGNED HTTP SERVICE: INSTALLED")
    print("HTTP PARSER TEST: PASS")
    print("ISOLATED ROUTING TEST: PASS")
    print("FULL SESSION TRANSACTION TEST: NOT RUN")
    print("REPLAY DATABASE TEST: NOT RUN")
    print("HTTP ROUTES REGISTERED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: New HTTP service removed")

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)

finally:
    if db is not None:
        db.close()
