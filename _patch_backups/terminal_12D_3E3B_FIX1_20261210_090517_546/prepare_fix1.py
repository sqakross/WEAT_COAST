import ast
import hashlib
import inspect
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()
runner = pathlib.Path(sys.argv[3]).resolve()

sys.path.insert(0, str(root))

def ok(value, message):

    if not value:
        raise AssertionError(message)

    print("PASS:", message, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

ok(
    previous.is_file(),
    "Previous verifier exists"
)

previous_hash = sha(previous)

services = root / "services"

expected = {
    "terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",

    "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name, digest in expected.items():

    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

from services import terminal_session_crypto_v1 as crypto

signature = inspect.signature(
    crypto.verify_signature
)

print("ACTUAL_CRYPTO_CONTRACT:", signature)

ok(
    tuple(signature.parameters) == (
        "public_key_der",
        "expected_key_sha256",
        "message",
        "signature_der",
    ),
    "Exact production verifier contract confirmed"
)

ok(
    all(
        parameter.kind ==
        inspect.Parameter.KEYWORD_ONLY
        for parameter in signature.parameters.values()
    ),
    "Keyword-only argument contract confirmed"
)

source = previous.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

functions = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "production_verify"
]

ok(
    len(functions) == 1,
    "Unique verifier function located"
)

node = functions[0]

lines = source.splitlines(
    keepends=True
)

start = node.lineno - 1
end = node.end_lineno

original_block = "".join(
    lines[start:end]
)

ok(
    "crypto.verify_signature(" in original_block,
    "Original production verifier call located"
)

replacement = '''def production_verify(document):

    data = parse(document)

    message = signed_message(document)

    result = crypto.verify_signature(
        public_key_der=public_der,
        expected_key_sha256=public_digest,
        message=message,
        signature_der=data["signature_der"],
    )

    if result is False:
        raise ValueError(
            "Production signature rejected"
        )
'''

fixed = (
    "".join(lines[:start])
    + replacement
    + "".join(lines[end:])
)

ast.parse(fixed)

compile(
    fixed,
    str(runner),
    "exec"
)

ok(
    True,
    "Complete fixed verifier syntax verified"
)

ok(
    fixed.replace(
        replacement,
        original_block,
        1
    ) == source,
    "All other original tests preserved exactly"
)

# Independently verify the exact crypto contract
# before running the complete original test suite.

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from services import terminal_session_authorization_v1 as auth

from services import terminal_scanner_inventory_payload_v1 as payload

import uuid
import time

key = ec.generate_private_key(
    ec.SECP256R1()
)

public_der = key.public_key().public_bytes(
    serialization.Encoding.DER,
    serialization.PublicFormat.SubjectPublicKeyInfo,
)

digest = hashlib.sha256(
    public_der
).hexdigest()

now = int(time.time())

message = auth.action_message(
    session_id=str(uuid.uuid4()),
    terminal_uid="WCCR-TERMINAL-01",
    scanner_uid="CC:35:5A:00:4B:FB",
    key_id=str(uuid.uuid4()),
    session_token="a" * 64,
    request_id=str(uuid.uuid4()),
    issued_at=now,
    action=payload.SIGNED_ACTION,
    payload=payload.canonical_bytes({
        "physical_inventory": [1, 2, 3],
        "physical_count": 3,
        "captured_at": now,
    }),
)

signature_der = key.sign(
    message,
    ec.ECDSA(hashes.SHA256()),
)

result = crypto.verify_signature(
    public_key_der=public_der,
    expected_key_sha256=digest,
    message=message,
    signature_der=signature_der,
)

ok(
    result is not False,
    "Exact production crypto call accepts real signature"
)

def rejected(arguments, label):

    try:

        result = crypto.verify_signature(
            **arguments
        )

    except (
        ValueError,
        TypeError,
        PermissionError,
        crypto.SessionRejected,
    ):

        ok(True, label)
        return

    ok(
        result is False,
        label
    )

valid_arguments = {
    "public_key_der": public_der,
    "expected_key_sha256": digest,
    "message": message,
    "signature_der": signature_der,
}

rejected(
    dict(
        valid_arguments,
        expected_key_sha256="0" * 64,
    ),
    "Wrong public key digest rejected"
)

rejected(
    dict(
        valid_arguments,
        message=message + b"X",
    ),
    "Modified signed message rejected"
)

other_key = ec.generate_private_key(
    ec.SECP256R1()
)

rejected(
    dict(
        valid_arguments,
        signature_der=other_key.sign(
            message,
            ec.ECDSA(hashes.SHA256()),
        ),
    ),
    "Independent wrong signing key rejected"
)

ok(
    sha(previous) == previous_hash,
    "Original verifier unchanged"
)

runner.write_bytes(
    fixed.encode("utf-8")
)

ok(
    runner.is_file(),
    "Fixed verifier prepared"
)

print("FIXED_VERIFIER_SHA256:", sha(runner))
print("EXACT_CRYPTO_CONTRACT_FIX=PASS")
print("REAL_CRYPTO_PREFLIGHT=PASS")
print("ORIGINAL_CORE_TESTS_PRESERVED=YES")
print("FIX1_PREPARED=YES")