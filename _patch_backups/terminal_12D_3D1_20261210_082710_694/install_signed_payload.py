import ast
import hashlib
import pathlib
import sys
import types
import json

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()
services = root / "services"

sys.path.insert(0, str(root))

checks = 0

def ok(value, message):
    global checks
    if not value:
        raise AssertionError(message)
    checks += 1
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = {
    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",
    "terminal_maintenance_policy_v1.py":
        "8AA1C68FFCFEB50EFD8C831676B455B0C27830FBE4CE682338E3068D4A5EE163",
    "terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "terminal_enrollment_http_v2.py":
        "1D131F97AD7F1F82F25F29F53F2350C02CD217EF54318401AD6815D84B6FE512",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

target = services / "terminal_maintenance_payload_v1.py"

ok(not target.exists(), "New target absent")

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
}

candidate = '''
"""Canonical signed scanner maintenance payload.

Administrative identity originates exclusively from
the server-side approval record.

No HTTP registration or scanner commands.
"""

import json
import re
import hmac

from services.terminal_maintenance_policy_v1 import (
    inventory,
)

VERSION = 1

ACTIONS = {
    "maintenance.dispatch": "MAINTENANCE_DISPATCH",
    "maintenance.confirm": "MAINTENANCE_CONFIRM",
    "maintenance.reconcile": "MAINTENANCE_RECONCILE",
}

FIELDS = frozenset((
    "approval_id",
    "physical_inventory",
))


class MaintenancePayloadRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise MaintenancePayloadRejected(
            "Invalid maintenance payload"
        )


def normalize(action, payload):

    require(type(action) is str)
    require(action in ACTIONS)
    require(type(payload) is dict)
    require(set(payload) == FIELDS)

    approval_id = payload["approval_id"]

    require(type(approval_id) is str)

    require(
        re.fullmatch(
            r"[0-9a-f]{64}",
            approval_id
        ) is not None
    )

    try:

        ids = inventory(
            payload["physical_inventory"]
        )

    except (ValueError, TypeError) as exc:

        raise MaintenancePayloadRejected(
            "Invalid physical inventory"
        ) from exc

    return {
        "approval_id": approval_id,
        "physical_inventory": list(ids),
    }


def canonical_bytes(action, payload):

    normalized = normalize(action, payload)

    return json.dumps(
        {
            "version": VERSION,
            "action": action,
            "payload": normalized,
        },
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
    raise MaintenancePayloadRejected(
        "Invalid JSON constant"
    )


def decode_signed(action, raw):

    require(type(raw) is bytes)
    require(0 < len(raw) <= 8192)

    try:

        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )

    except (
        UnicodeError,
        ValueError,
        RecursionError
    ) as exc:

        raise MaintenancePayloadRejected(
            "Invalid signed document"
        ) from exc

    require(type(document) is dict)

    require(
        set(document) == {
            "version",
            "action",
            "payload"
        }
    )

    require(type(document["version"]) is int)
    require(document["version"] == VERSION)
    require(document["action"] == action)

    payload = normalize(
        action,
        document["payload"]
    )

    require(
        hmac.compare_digest(
            raw,
            canonical_bytes(action, payload)
        )
    )

    return payload
'''

ast.parse(candidate)

ok(True, "Candidate Python syntax")

module = types.ModuleType(
    "services._maintenance_payload_candidate"
)

module.__package__ = "services"

exec(
    compile(candidate, str(target), "exec"),
    module.__dict__
)

ok(True, "Actual maintenance policy imported")

approval = "a" * 64

payload = {
    "approval_id": approval,
    "physical_inventory": [3,1,2],
}

actions = tuple(module.ACTIONS)

for action in actions:

    raw = module.canonical_bytes(
        action,
        payload
    )

    normalized = module.decode_signed(
        action,
        raw
    )

    ok(
        normalized == {
            "approval_id": approval,
            "physical_inventory": [1,2,3],
        },
        "Canonical round trip: " + action
    )

    ok(
        raw == module.canonical_bytes(
            action,
            {
                "approval_id": approval,
                "physical_inventory": [2,3,1],
            }
        ),
        "Inventory order normalized: " + action
    )

ok(
    len({
        module.canonical_bytes(action,payload)
        for action in actions
    }) == 3,
    "Cryptographic action separation"
)

ok(
    module.normalize(
        "maintenance.confirm",
        {
            "approval_id": approval,
            "physical_inventory": [],
        }
    )["physical_inventory"] == [],
    "Empty scanner confirmation supported"
)

def rejected(operation, message):

    try:

        operation()

    except (ValueError, TypeError):

        ok(True,message)
        return

    raise AssertionError(message)

for value in (
    [1,1],
    [0],
    [-1],
    [65535],
    [True],
    [1.0],
    ["1"],
    list(range(1,258)),
    None,
    "123",
    {"id":1},
):

    rejected(
        lambda value=value: module.normalize(
            "maintenance.dispatch",
            {
                "approval_id": approval,
                "physical_inventory": value,
            }
        ),
        "Invalid inventory rejected: "
        + repr(value)[:80]
    )

for value in (
    "",
    "a"*63,
    "a"*65,
    "A"*64,
    "g"*64,
    True,
    None,
):

    rejected(
        lambda value=value: module.normalize(
            "maintenance.dispatch",
            {
                "approval_id": value,
                "physical_inventory": [1],
            }
        ),
        "Invalid approval identity rejected"
    )

for field in (
    "actor_id",
    "terminal_id",
    "scanner_uid",
    "key_id",
    "action",
    "target_id",
    "authorized",
):

    rejected(
        lambda field=field: module.normalize(
            "maintenance.dispatch",
            {
                **payload,
                field: 1,
            }
        ),
        "Untrusted field rejected: " + field
    )

rejected(
    lambda: module.normalize(
        "maintenance.dispatch",
        {"approval_id": approval}
    ),
    "Missing inventory rejected"
)

rejected(
    lambda: module.normalize(
        "enrollment.get",
        payload
    ),
    "Enrollment action cannot enter maintenance"
)

rejected(
    lambda: module.normalize(
        "maintenance.delete",
        payload
    ),
    "Unknown maintenance action rejected"
)

raw = module.canonical_bytes(
    "maintenance.dispatch",
    payload
)

rejected(
    lambda: module.decode_signed(
        "maintenance.confirm",
        raw
    ),
    "Cross-action signed payload rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw + b" "
    ),
    "Noncanonical trailing whitespace rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw.replace(
            b'"version":1',
            b'"version":true'
        )
    ),
    "Boolean protocol version rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw.replace(
            b'"version":1',
            b'"version":2'
        )
    ),
    "Unsupported protocol version rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw.replace(
            b'"version":1',
            b'"version":1,"version":1'
        )
    ),
    "Duplicate JSON fields rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw.replace(
            b'[1,2,3]',
            b'[3,2,1]'
        )
    ),
    "Noncanonical inventory rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw.replace(
            b'[1,2,3]',
            b'[NaN]'
        )
    ),
    "Nonfinite JSON rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        b"x"*8193
    ),
    "Oversized payload rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        raw + b"{}"
    ),
    "Trailing JSON document rejected"
)

rejected(
    lambda: module.decode_signed(
        "maintenance.dispatch",
        b"\xff"
    ),
    "Invalid ASCII rejected"
)

# Shared Android/ERP canonical test vector.

vector = module.canonical_bytes(
    "maintenance.dispatch",
    {
        "approval_id": approval,
        "physical_inventory": [3,1,2],
    }
)

expected_vector = (
    '{"action":"maintenance.dispatch",'
    '"payload":{"approval_id":"'
    + approval
    + '","physical_inventory":[1,2,3]},'
    '"version":1}'
).encode("ascii")

ok(
    vector == expected_vector,
    "Fixed cross-platform canonical test vector"
)

print("CANONICAL_TEST_VECTOR:", vector.decode("ascii"))

print(
    "CANONICAL_TEST_VECTOR_SHA256:",
    hashlib.sha256(vector).hexdigest().upper()
)

ok(
    all(
        sha(path) == digest
        for path,digest in protected.items()
    ),
    "All existing sources unchanged during tests"
)

staged = work / (
    "terminal_maintenance_payload_v1.py.candidate"
)

staged.write_bytes(candidate.encode("utf-8"))

installed = False

try:

    with target.open("xb") as output:

        installed = True
        output.write(staged.read_bytes())

    ok(
        sha(target) == sha(staged),
        "Installed payload verified"
    )

    ast.parse(
        target.read_text(encoding="utf-8")
    )

    ok(True,"Installed Python syntax")

    ok(
        all(
            sha(path) == digest
            for path,digest in protected.items()
        ),
        "All original service modules preserved"
    )

except BaseException:

    if installed:

        target.unlink(missing_ok=True)

        print("ROLLBACK: New module removed")

    raise

print("INSTALLED:", target)
print("SHA256:", sha(target))
print("PROTECTED_SERVICE_FILES:", len(protected))
print("CORE_TESTS_PASS=" + str(checks))
print("MAINTENANCE_PAYLOAD_INSTALLED=YES")
print("CANONICAL_CONTRACT_VERIFIED=YES")
print("HTTP_ROUTES_REGISTERED=NO")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")