import hashlib
import hmac
import re
import secrets
import uuid

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import (
    decode_dss_signature,
    encode_dss_signature,
)

CHALLENGE_TTL = 60
SESSION_TTL = 900

DOMAIN = b"WCCR-TERMINAL-SESSION-V1"

P256_ORDER = int(
    "FFFFFFFF00000000FFFFFFFFFFFFFFFF"
    "BCE6FAADA7179E84F3B9CAC2FC632551",
    16
)

class SessionRejected(ValueError):
    pass

def require(condition):
    if not condition:
        raise SessionRejected("Terminal session unavailable")

def terminal_identity(value):
    require(
        type(value) is str
        and re.fullmatch(
            r"[A-Z0-9][A-Z0-9_-]{0,63}",
            value
        ) is not None
    )
    return value

def scanner_identity(value):
    require(
        type(value) is str
        and re.fullmatch(
            r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}",
            value
        ) is not None
    )
    return value

def canonical_uuid(value):
    require(type(value) is str and len(value) == 36)

    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError):
        raise SessionRejected(
            "Terminal session unavailable"
        ) from None

    require(
        parsed.version == 4
        and str(parsed) == value
    )
    return value

def key_fingerprint(value):
    require(
        type(value) is str
        and re.fullmatch(r"[0-9a-f]{64}", value)
        is not None
    )
    return value

def positive_time(value):
    require(
        type(value) is int
        and 0 < value <= 9223372036854775807
    )
    return value

def new_challenge_id():
    return str(uuid.uuid4())

def new_nonce():
    return secrets.token_bytes(32)

def new_session_token():
    return secrets.token_hex(32)

def token_digest(token):
    require(
        type(token) is str
        and re.fullmatch(r"[0-9a-f]{64}", token)
        is not None
    )

    return hashlib.sha256(
        bytes.fromhex(token)
    ).hexdigest()

def token_matches(token, expected_digest):
    try:
        expected = key_fingerprint(expected_digest)

        return hmac.compare_digest(
            token_digest(token),
            expected
        )
    except SessionRejected:
        return False

def challenge_message(
    *,
    challenge_id,
    terminal_uid,
    scanner_uid,
    key_id,
    key_sha256,
    nonce,
    issued_at,
    expires_at
):
    canonical_uuid(challenge_id)
    terminal_identity(terminal_uid)
    scanner_identity(scanner_uid)
    canonical_uuid(key_id)
    key_fingerprint(key_sha256)

    require(
        type(nonce) is bytes
        and len(nonce) == 32
    )

    positive_time(issued_at)
    positive_time(expires_at)

    require(
        expires_at - issued_at == CHALLENGE_TTL
    )

    return b"\n".join((
        DOMAIN,
        challenge_id.encode("ascii"),
        terminal_uid.encode("ascii"),
        scanner_uid.encode("ascii"),
        key_id.encode("ascii"),
        key_sha256.encode("ascii"),
        nonce.hex().encode("ascii"),
        str(issued_at).encode("ascii"),
        str(expires_at).encode("ascii"),
    ))

def challenge_is_current(
    *,
    issued_at,
    expires_at,
    now
):
    positive_time(issued_at)
    positive_time(expires_at)
    positive_time(now)

    return (
        expires_at - issued_at == CHALLENGE_TTL
        and issued_at <= now < expires_at
    )

def verify_signature(
    *,
    public_key_der,
    expected_key_sha256,
    message,
    signature_der
):
    require(
        type(public_key_der) is bytes
        and 1 <= len(public_key_der) <= 512
    )

    key_fingerprint(expected_key_sha256)

    require(
        hmac.compare_digest(
            hashlib.sha256(
                public_key_der
            ).hexdigest(),
            expected_key_sha256
        )
    )

    require(
        type(message) is bytes
        and 1 <= len(message) <= 1024
        and message.startswith(DOMAIN + b"\n")
    )

    require(
        type(signature_der) is bytes
        and 1 <= len(signature_der) <= 80
    )

    try:
        key = serialization.load_der_public_key(
            public_key_der
        )

        require(
            isinstance(key, ec.EllipticCurvePublicKey)
            and isinstance(key.curve, ec.SECP256R1)
        )

        canonical = key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo
        )

        require(canonical == public_key_der)

        r, s = decode_dss_signature(signature_der)

        require(
            0 < r < P256_ORDER
            and 0 < s < P256_ORDER
        )

        require(
            encode_dss_signature(r, s)
            == signature_der
        )

        key.verify(
            signature_der,
            message,
            ec.ECDSA(hashes.SHA256())
        )

    except (
        ValueError,
        TypeError,
        InvalidSignature
    ):
        raise SessionRejected(
            "Terminal session unavailable"
        ) from None

    return True
