"""WCCR Android ECDSA P-256 verification.

Pure cryptographic primitives. No Flask, database or device enrollment.
The caller must supply authenticated, canonical event bytes.
"""

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import (
    decode_dss_signature,
    encode_dss_signature,
)


ALGORITHM = "ECDSA_P256_SHA256"
CURVE = ec.SECP256R1
MAX_SIGNATURE_BYTES = 80
MAX_PUBLIC_KEY_BYTES = 128


class DeviceCryptoError(ValueError):
    pass


def load_p256_public_key(public_key_der):
    if type(public_key_der) is not bytes:
        raise DeviceCryptoError("Public key must be bytes")

    if not 1 <= len(public_key_der) <= MAX_PUBLIC_KEY_BYTES:
        raise DeviceCryptoError("Invalid public key size")

    try:
        key = serialization.load_der_public_key(public_key_der)

        if not isinstance(key, ec.EllipticCurvePublicKey):
            raise DeviceCryptoError("Not an EC public key")

        if not isinstance(key.curve, CURVE):
            raise DeviceCryptoError("Unsupported EC curve")

        canonical = key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

        if canonical != public_key_der:
            raise DeviceCryptoError("Noncanonical public key")

        return key

    except (ValueError, TypeError, DeviceCryptoError) as exc:
        raise DeviceCryptoError("Invalid P-256 public key") from exc


def verify_p256_signature(public_key_der, message, signature_der):
    """Return True for a valid signature, False for invalid signatures.

    Malformed keys, signatures and messages raise DeviceCryptoError.
    """
    key = load_p256_public_key(public_key_der)

    if type(message) is not bytes or not message:
        raise DeviceCryptoError("Invalid message")

    if type(signature_der) is not bytes:
        raise DeviceCryptoError("Signature must be bytes")

    if not 1 <= len(signature_der) <= MAX_SIGNATURE_BYTES:
        raise DeviceCryptoError("Invalid signature size")

    try:
        r, s = decode_dss_signature(signature_der)

        if r <= 0 or s <= 0:
            raise DeviceCryptoError("Invalid signature integers")

        if encode_dss_signature(r, s) != signature_der:
            raise DeviceCryptoError("Noncanonical signature")

    except ValueError as exc:
        raise DeviceCryptoError("Malformed DER signature") from exc

    try:
        key.verify(
            signature_der,
            message,
            ec.ECDSA(hashes.SHA256()),
        )
        return True
    except InvalidSignature:
        return False


def verify_versioned_signature(
    algorithm, public_key_der, message, signature_der
):
    if algorithm != ALGORITHM:
        raise DeviceCryptoError("Unsupported signature algorithm")

    return verify_p256_signature(
        public_key_der, message, signature_der
    )
