import ast
import hashlib
import importlib.util
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0,str(root))

services = root / "services"

target = services / (
    "terminal_scanner_inventory_payload_v1.py"
)

checks = 0

def ok(value,message):

    global checks

    if not value:
        raise AssertionError(message)

    checks += 1

    print("PASS:",message,flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = {

    services/"terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

    services/"terminal_maintenance_policy_v1.py":
        "8AA1C68FFCFEB50EFD8C831676B455B0C27830FBE4CE682338E3068D4A5EE163",

    services/"terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",

    services/"terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    services/"terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",

    root/"mobile_api"/"enrollment_http_v27.py":
        "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9",
}

for path,digest in expected.items():

    ok(
        sha(path)==digest,
        "Checkpoint: "+path.name
    )

ok(
    not target.exists(),
    "New inventory payload module absent"
)

protected = {
    path:sha(path)
    for directory in (
        services,
        root/"mobile_api",
        root/"inventory",
    )
    for path in directory.rglob("*.py")
}

module_source = r"""
import json

from services.terminal_maintenance_policy_v1 import (
    inventory,
)

VERSION = 1

ACTION = "inventory.snapshot"

SIGNED_ACTION = "INVENTORY_SNAPSHOT"

MAX_PAYLOAD_BYTES = 8192

MAX_CAPTURE_AGE_SECONDS = 30


def require(condition):

    if not condition:

        raise ValueError(
            "Invalid scanner inventory snapshot"
        )


def positive_integer(value):

    require(
        type(value) is int
        and value > 0
        and value <= 9223372036854775807
    )

    return value


def normalize(payload):

    require(type(payload) is dict)

    require(
        set(payload)=={
            "physical_inventory",
            "physical_count",
            "captured_at",
        }
    )

    ids = list(
        inventory(
            payload["physical_inventory"]
        )
    )

    count = payload["physical_count"]

    require(
        type(count) is int
        and 0 <= count <= 256
        and count == len(ids)
    )

    captured_at = positive_integer(
        payload["captured_at"]
    )

    return {
        "physical_inventory":ids,
        "physical_count":count,
        "captured_at":captured_at,
    }


def canonical_bytes(payload):

    document = {
        "version":VERSION,
        "action":ACTION,
        "payload":normalize(payload),
    }

    encoded = json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",",":"),
        sort_keys=True,
    ).encode("ascii")

    require(
        0 < len(encoded) <= MAX_PAYLOAD_BYTES
    )

    return encoded


def unique_object(pairs):

    result = {}

    for key,value in pairs:

        require(key not in result)

        result[key] = value

    return result


def reject_constant(value):

    raise ValueError(
        "Non-finite JSON value"
    )


def decode_signed(raw):

    require(
        type(raw) is bytes
        and 0 < len(raw) <= MAX_PAYLOAD_BYTES
    )

    document = json.loads(
        raw.decode("ascii"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )

    require(type(document) is dict)

    require(
        set(document)=={
            "version",
            "action",
            "payload",
        }
    )

    require(
        type(document["version"]) is int
        and document["version"]==VERSION
    )

    require(
        document["action"]==ACTION
    )

    payload = normalize(
        document["payload"]
    )

    require(
        canonical_bytes(payload)==raw
    )

    return payload


def validate_freshness(
    payload,
    *,
    issued_at,
    accepted_at,
):

    normalized = normalize(payload)

    issued_at = positive_integer(issued_at)

    accepted_at = positive_integer(accepted_at)

    captured_at = normalized["captured_at"]

    require(
        captured_at <= issued_at <= accepted_at
    )

    require(
        accepted_at - captured_at
        <= MAX_CAPTURE_AGE_SECONDS
    )

    return normalized
"""

ast.parse(module_source)

ok(
    True,
    "Inventory module Python syntax verified"
)

staged = work / target.name

staged.write_bytes(
    module_source.encode("utf-8")
)

spec = importlib.util.spec_from_file_location(
    "wccr_inventory_core_isolated",
    staged,
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

ok(
    module.SIGNED_ACTION=="INVENTORY_SNAPSHOT",
    "Dedicated signed inventory action"
)

from services.terminal_session_authorization_v1 import (
    action_identity,
)

ok(
    action_identity(module.SIGNED_ACTION)
        == module.SIGNED_ACTION,
    "Existing authorization accepts inventory action"
)

now = 1800000000

def payload(ids,count=None,captured_at=now):

    return {
        "physical_inventory":ids,
        "physical_count":
            len(ids) if count is None else count,
        "captured_at":captured_at,
    }

def rejected(callback,message):

    try:

        callback()

    except (
        ValueError,
        TypeError,
        PermissionError,
    ):

        ok(True,message)

    else:

        raise AssertionError(
            "Unexpected acceptance: "+message
        )

sample = payload([3,1,2])

normalized = module.normalize(sample)

ok(
    normalized["physical_inventory"]==[1,2,3],
    "Inventory canonical ordering"
)

ok(
    sample["physical_inventory"]==[3,1,2],
    "Original scanner input unchanged"
)

encoded = module.canonical_bytes(sample)

ok(
    module.decode_signed(encoded)==normalized,
    "Canonical payload round trip"
)

ok(
    module.canonical_bytes(payload([1,2,3]))
        == encoded,
    "Equivalent inventories produce identical bytes"
)

ok(
    module.decode_signed(
        module.canonical_bytes(payload([]))
    )["physical_count"]==0,
    "Empty scanner inventory accepted"
)

ok(
    module.normalize(
        payload(list(range(1,257)))
    )["physical_count"]==256,
    "Maximum supported inventory accepted"
)

ok(
    module.normalize(
        payload([1,65534])
    )["physical_inventory"]==[1,65534],
    "Fingerprint ID boundaries accepted"
)

for ids,message in (

    ([1,1],"Duplicate fingerprint rejected"),
    ([0],"Zero fingerprint ID rejected"),
    ([-1],"Negative fingerprint ID rejected"),
    ([65535],"Reserved fingerprint ID rejected"),
    ([65536],"Out-of-range fingerprint rejected"),
    ([True],"Boolean fingerprint rejected"),
    (["1"],"String fingerprint rejected"),
    ([1.5],"Fractional fingerprint rejected"),
    (list(range(1,258)),"Oversized inventory rejected"),

):

    rejected(
        lambda ids=ids:
            module.normalize(payload(ids)),
        message,
    )

for count,message in (

    (2,"Count mismatch rejected"),
    (-1,"Negative count rejected"),
    (257,"Oversized count rejected"),
    (True,"Boolean count rejected"),
    ("3","String count rejected"),

):

    rejected(
        lambda count=count:
            module.normalize(
                payload([1,2,3],count=count)
            ),
        message,
    )

rejected(
    lambda:module.normalize({
        **sample,
        "unexpected":True,
    }),
    "Unexpected payload field rejected"
)

rejected(
    lambda:module.normalize({
        "physical_inventory":[1,2,3],
        "captured_at":now,
    }),
    "Missing physical count rejected"
)

rejected(
    lambda:module.normalize(
        payload([1],captured_at=True)
    ),
    "Boolean capture timestamp rejected"
)

rejected(
    lambda:module.normalize(
        payload([1],captured_at=0)
    ),
    "Zero capture timestamp rejected"
)

rejected(
    lambda:module.decode_signed(
        encoded+b" "
    ),
    "Noncanonical JSON rejected"
)

rejected(
    lambda:module.decode_signed(
        encoded.replace(
            b'"version":1',
            b'"version":2'
        )
    ),
    "Unsupported version rejected"
)

rejected(
    lambda:module.decode_signed(
        encoded.replace(
            b'"version":1',
            b'"version":true'
        )
    ),
    "Boolean version rejected"
)

rejected(
    lambda:module.decode_signed(
        encoded.replace(
            b'"version":1',
            b'"version":1,"version":1'
        )
    ),
    "Duplicate JSON field rejected"
)

rejected(
    lambda:module.decode_signed(
        encoded.replace(
            b'inventory.snapshot',
            b'maintenance.dispatch'
        )
    ),
    "Cross-action payload rejected"
)

rejected(
    lambda:module.decode_signed(
        b"x"*8193
    ),
    "Oversized signed payload rejected"
)

rejected(
    lambda:module.decode_signed(
        encoded.decode("ascii")
    ),
    "Non-byte signed payload rejected"
)

ok(
    module.validate_freshness(
        sample,
        issued_at=now,
        accepted_at=now,
    )==normalized,
    "Fresh scanner snapshot accepted"
)

ok(
    module.validate_freshness(
        payload([1],captured_at=now-30),
        issued_at=now,
        accepted_at=now,
    )["physical_count"]==1,
    "Maximum snapshot age accepted"
)

rejected(
    lambda:module.validate_freshness(
        payload([1],captured_at=now-31),
        issued_at=now,
        accepted_at=now,
    ),
    "Stale scanner snapshot rejected"
)

rejected(
    lambda:module.validate_freshness(
        payload([1],captured_at=now+1),
        issued_at=now,
        accepted_at=now,
    ),
    "Capture after signing rejected"
)

rejected(
    lambda:module.validate_freshness(
        sample,
        issued_at=now+1,
        accepted_at=now,
    ),
    "Future signed timestamp rejected"
)

# Verify the canonical inventory can be included
# in the existing ECDSA action message.

from services.terminal_session_authorization_v1 import (
    action_message,
)

import uuid

message = action_message(
    session_id=str(uuid.uuid4()),
    terminal_uid="WCCR-INVENTORY-TEST",
    scanner_uid="AA:BB:CC:DD:EE:FF",
    key_id=str(uuid.uuid4()),
    session_token="a"*64,
    request_id=str(uuid.uuid4()),
    issued_at=now,
    action=module.SIGNED_ACTION,
    payload=encoded,
)

ok(
    isinstance(message,bytes)
    and b"INVENTORY_SNAPSHOT" in message,
    "Existing signed action message compatible"
)

ok(
    hashlib.sha256(encoded).hexdigest().encode("ascii")
        in message,
    "Canonical inventory digest bound to action message"
)

print(
    "CANONICAL_SAMPLE:",
    encoded.decode("ascii")
)

print(
    "CANONICAL_SAMPLE_SHA256:",
    hashlib.sha256(encoded).hexdigest().upper()
)

ok(
    all(
        sha(path)==digest
        for path,digest in protected.items()
    ),
    "All existing production files unchanged"
)

ok(
    not target.exists(),
    "Installation target remains absent"
)

temporary = target.with_name(
    target.name+".wccr_inventory_tmp"
)

ok(
    not temporary.exists(),
    "Atomic installation path available"
)

installed = False

try:

    temporary.write_bytes(
        staged.read_bytes()
    )

    ok(
        sha(temporary)==sha(staged),
        "Staged inventory module verified"
    )

    os.replace(
        temporary,
        target
    )

    installed = True

    ok(
        sha(target)==sha(staged),
        "Installed inventory module verified"
    )

    ast.parse(
        target.read_text(encoding="utf-8")
    )

    ok(
        True,
        "Installed Python syntax verified"
    )

    ok(
        all(
            sha(path)==digest
            for path,digest in protected.items()
        ),
        "All protected production files preserved"
    )

except BaseException:

    if installed:

        target.unlink()

        if target.exists():

            raise RuntimeError(
                "Rollback failed"
            )

        print("ROLLBACK_VERIFIED=YES")

    raise

finally:

    if temporary.exists():

        temporary.unlink()

print()
print("="*76)
print("FINAL INSTALLATION RESULT")
print("="*76)

print("TARGET:",target)
print("SHA256:",sha(target))
print("PROTECTED_FILES:",len(protected))
print("CORE_TESTS_PASS="+str(checks))
print("SCANNER_INVENTORY_PAYLOAD_INSTALLED=YES")
print("CANONICAL_INVENTORY_TEST=PASS")
print("INVENTORY_FRESHNESS_TEST=PASS")
print("SIGNED_ACTION_COMPATIBILITY_TEST=PASS")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("INVENTORY_HTTP_ROUTE_REGISTERED=NO")
print("INVENTORY_STORAGE_INSTALLED=NO")
print("LIVE_DELETE_ENABLED=NO")