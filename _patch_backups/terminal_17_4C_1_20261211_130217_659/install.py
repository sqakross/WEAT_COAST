import sys
import json
import hashlib
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_attendance_payload_v1.py"

protected = {
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/terminal_storage_v1.py":
        "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
    "services/terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",
    "services/terminal_maintenance_http_v1.py":
        "04FA65A1AD5057E343938612287F74BA3C2E23A792DBE3D179D0DE3A905C97E2",
    "services/terminal_session_http_v1.py":
        "50C8264BC33100CF905FCDD3D033947E13345F649534ADA8CF5C04B6B1C98CE4",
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

def verify_protected():
    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Checkpoint: " + relative
        )

source = '''"""Canonical fingerprint terminal attendance payload.

Validation only. Does not authenticate a terminal,
verify signatures, authorize attendance or write records.
"""

import json
import hmac

VERSION = 1
MAX_SIGNED_BYTES = 1024

ACTIONS = {
    "attendance.identify": "ATTENDANCE_IDENTIFY",
    "attendance.clock_in": "ATTENDANCE_CLOCK_IN",
    "attendance.clock_out": "ATTENDANCE_CLOCK_OUT",
}

MAX_SHIFT_ID = 9223372036854775807


class AttendancePayloadRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise AttendancePayloadRejected(
            "Attendance payload rejected"
        )


def normalize(action, payload):
    require(type(action) is str)
    require(action in ACTIONS)
    require(type(payload) is dict)

    fields = {"fingerprint_id"}

    if action == "attendance.clock_out":
        fields.add("expected_shift_id")

    require(set(payload) == fields)

    fingerprint_id = payload["fingerprint_id"]

    require(type(fingerprint_id) is int)
    require(1 <= fingerprint_id <= 65534)

    result = {
        "fingerprint_id": fingerprint_id,
    }

    if action == "attendance.clock_out":
        shift_id = payload["expected_shift_id"]

        require(type(shift_id) is int)
        require(1 <= shift_id <= MAX_SHIFT_ID)

        result["expected_shift_id"] = shift_id

    return result


def canonical_bytes(action, payload):
    normalized = normalize(action, payload)

    document = {
        "version": VERSION,
        "action": action,
        "payload": normalized,
    }

    return json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def reject_duplicates(pairs):
    result = {}

    for key, value in pairs:
        require(key not in result)
        result[key] = value

    return result


def reject_constant(value):
    raise AttendancePayloadRejected(
        "Invalid JSON constant"
    )


def decode_signed(action, raw):
    require(type(action) is str)
    require(action in ACTIONS)
    require(type(raw) is bytes)
    require(0 < len(raw) <= MAX_SIGNED_BYTES)

    try:
        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )

    except (
        ValueError,
        UnicodeError,
        RecursionError,
    ) as exc:
        raise AttendancePayloadRejected(
            "Invalid signed attendance document"
        ) from exc

    require(type(document) is dict)

    require(
        set(document) == {
            "version",
            "action",
            "payload",
        }
    )

    require(type(document["version"]) is int)
    require(document["version"] == VERSION)
    require(document["action"] == action)

    payload = normalize(
        action,
        document["payload"],
    )

    require(
        hmac.compare_digest(
            raw,
            canonical_bytes(action, payload),
        )
    )

    return payload
'''

installed = False

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4C.1")
print("SIGNED ATTENDANCE PAYLOAD")
print("MODE: SOURCE INSTALL + PROTOCOL CONTRACT TEST")
print("=" * 80)

try:
    check(
        not target.exists(),
        "New payload module target absent"
    )

    verify_protected()

    namespace = {}

    exec(
        compile(source, str(target), "exec"),
        namespace
    )

    check(True, "Candidate Python syntax")

    normalize = namespace["normalize"]
    canonical = namespace["canonical_bytes"]
    decode = namespace["decode_signed"]
    rejected = namespace["AttendancePayloadRejected"]

    identify = "attendance.identify"
    clock_in = "attendance.clock_in"
    clock_out = "attendance.clock_out"

    def reject(message, callback):
        try:
            callback()
        except rejected:
            check(True, message)
        else:
            raise RuntimeError(
                "Unexpected acceptance: " + message
            )

    valid = (
        (identify, {"fingerprint_id": 8}),
        (clock_in, {"fingerprint_id": 8}),
        (
            clock_out,
            {
                "fingerprint_id": 8,
                "expected_shift_id": 100,
            },
        ),
    )

    for action, payload in valid:

        raw = canonical(action, payload)

        check(
            decode(action, raw) == payload,
            "Canonical round trip: " + action
        )

        check(
            canonical(action, payload) == raw,
            "Deterministic encoding: " + action
        )

        print("WIRE:", raw.decode("ascii"))

    expected_in = (
        b'{"action":"attendance.clock_in",'
        b'"payload":{"fingerprint_id":8},'
        b'"version":1}'
    )

    expected_out = (
        b'{"action":"attendance.clock_out",'
        b'"payload":{"expected_shift_id":100,'
        b'"fingerprint_id":8},"version":1}'
    )

    check(
        canonical(clock_in, {"fingerprint_id": 8})
        == expected_in,
        "Exact Android Clock In wire contract"
    )

    check(
        canonical(
            clock_out,
            {
                "fingerprint_id": 8,
                "expected_shift_id": 100,
            },
        ) == expected_out,
        "Exact Android Clock Out wire contract"
    )

    check(
        canonical(
            clock_out,
            {
                "expected_shift_id": 100,
                "fingerprint_id": 8,
            },
        ) == expected_out,
        "Input field order cannot change signed bytes"
    )

    for fid in (1, 65534):
        check(
            normalize(
                identify,
                {"fingerprint_id": fid}
            )["fingerprint_id"] == fid,
            "Valid fingerprint boundary: " + str(fid)
        )

    for fid in (
        True, False, None, 0, -1,
        65535, 999999, "8", 8.0,
        [], {},
    ):
        reject(
            "Invalid fingerprint rejected: " + repr(fid),
            lambda fid=fid: canonical(
                clock_in,
                {"fingerprint_id": fid}
            )
        )

    for shift_id in (
        True, False, None, 0, -1,
        "100", 100.0, 9223372036854775808,
    ):
        reject(
            "Invalid shift ID rejected: " + repr(shift_id),
            lambda shift_id=shift_id: canonical(
                clock_out,
                {
                    "fingerprint_id": 8,
                    "expected_shift_id": shift_id,
                }
            )
        )

    check(
        normalize(
            clock_out,
            {
                "fingerprint_id": 8,
                "expected_shift_id": 9223372036854775807,
            },
        )["expected_shift_id"] == 9223372036854775807,
        "Maximum SQLite shift ID accepted"
    )

    reject(
        "Missing fingerprint rejected",
        lambda: canonical(clock_in, {})
    )

    reject(
        "Missing expected shift rejected",
        lambda: canonical(
            clock_out,
            {"fingerprint_id": 8}
        )
    )

    reject(
        "Unexpected shift in Clock In rejected",
        lambda: canonical(
            clock_in,
            {
                "fingerprint_id": 8,
                "expected_shift_id": 100,
            }
        )
    )

    # The employee must always be resolved on the server.
    # The terminal cannot supply employee identity,
    # permissions, policy or attendance timestamps.

    for field, value in (
        ("user_id", 10),
        ("employee_id", 10),
        ("auto_lunch_enabled", True),
        ("verified_eligible", True),
        ("verified_authorized", True),
        ("timestamp", 1000),
        ("recorded_at", 1000),
        ("terminal_id", 1),
        ("scanner_uid", "scanner1"),
        ("action", "out"),
    ):
        reject(
            "Client-controlled field rejected: " + field,
            lambda field=field, value=value: canonical(
                clock_in,
                dict(
                    {"fingerprint_id": 8},
                    **{field: value}
                )
            )
        )

    for action in (
        "",
        "in",
        "out",
        "toggle",
        "maintenance.dispatch",
        "ATTENDANCE_CLOCK_IN",
        None,
        True,
        [],
    ):
        reject(
            "Unknown action rejected: " + repr(action),
            lambda action=action: canonical(
                action,
                {"fingerprint_id": 8}
            )
        )

    reject(
        "Identify cannot authorize Clock In",
        lambda: decode(
            clock_in,
            canonical(
                identify,
                {"fingerprint_id": 8}
            )
        )
    )

    reject(
        "Clock In cannot authorize Clock Out",
        lambda: decode(clock_out, expected_in)
    )

    reject(
        "Clock Out cannot authorize Clock In",
        lambda: decode(clock_in, expected_out)
    )

    malformed = (
        ("Empty document", b""),
        ("Non-byte document", "invalid"),
        ("Oversized document", b"x" * 1025),
        ("Invalid JSON", b"{"),
        ("Non-ASCII document", b"\\xff"),
        ("JSON array", b"[]"),
        ("JSON null", b"null"),
        (
            "Unsupported version",
            expected_in.replace(
                b'"version":1',
                b'"version":2'
            ),
        ),
        (
            "Boolean version",
            expected_in.replace(
                b'"version":1',
                b'"version":true'
            ),
        ),
        (
            "Duplicate document field",
            expected_in.replace(
                b'"version":1',
                b'"version":1,"version":1'
            ),
        ),
        (
            "Duplicate fingerprint field",
            expected_in.replace(
                b'"fingerprint_id":8',
                b'"fingerprint_id":8,"fingerprint_id":9'
            ),
        ),
        (
            "NaN fingerprint",
            expected_in.replace(
                b'"fingerprint_id":8',
                b'"fingerprint_id":NaN'
            ),
        ),
        (
            "Infinite fingerprint",
            expected_in.replace(
                b'"fingerprint_id":8',
                b'"fingerprint_id":Infinity'
            ),
        ),
        (
            "Noncanonical whitespace",
            expected_in + b" ",
        ),
        (
            "Noncanonical field order",
            b'{"version":1,"action":"attendance.clock_in",'
            b'"payload":{"fingerprint_id":8}}',
        ),
        (
            "Unexpected document field",
            expected_in.replace(
                b'"version":1',
                b'"version":1,"extra":true'
            ),
        ),
    )

    for message, raw in malformed:
        reject(
            message + " rejected",
            lambda raw=raw: decode(clock_in, raw)
        )

    check(
        len(set(namespace["ACTIONS"].values())) == 3,
        "Distinct signed authorization action identifiers"
    )

    verify_protected()

    payload = source.encode("utf-8")

    staged = backup / target.name
    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged payload module verified"
    )

    with target.open("xb") as output:
        installed = True
        output.write(payload)

    check(
        target.read_bytes() == payload,
        "Installed payload module verified"
    )

    compile(
        target.read_bytes(),
        str(target),
        "exec"
    )

    check(True, "Installed Python syntax")

    verify_protected()

    print("INSTALLED:", target)
    print("SHA256:", sha(target))
    print("CANONICAL PAYLOAD CONTRACT: PASS")
    print("SIGNATURE VERIFICATION INTEGRATED: NO")
    print("REPLAY PROTECTION INTEGRATED: NO")
    print("HTTP ROUTES REGISTERED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and target.exists():
        target.unlink()
        print("ROLLBACK: New payload module removed")

    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
