"""WCCR V37 Android Key Attestation - staged verifier.

This module checks certificate input and public-key binding.
It deliberately fails closed until a complete, independently
tested Android hardware attestation trust policy is installed.

NOT an authorization boundary ready for production.
"""

import base64
import binascii

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

ANDROID_ATTESTATION_OID = "1.3.6.1.4.1.11129.2.1.17"
MAX_CERTIFICATES = 8
MAX_CERT_BYTES = 16384


class AttestationVerificationError(ValueError):
    pass


def decode_chain(certificates_b64):
    if not isinstance(certificates_b64, list):
        raise AttestationVerificationError("Certificate chain required")

    if not 2 <= len(certificates_b64) <= MAX_CERTIFICATES:
        raise AttestationVerificationError("Invalid chain length")

    certificates = []

    for item in certificates_b64:
        if not isinstance(item, str):
            raise AttestationVerificationError("Invalid certificate")

        if len(item) > 4 * MAX_CERT_BYTES:
            raise AttestationVerificationError("Certificate too large")

        try:
            raw = base64.b64decode(item, validate=True)
            if not raw or len(raw) > MAX_CERT_BYTES:
                raise ValueError("Invalid certificate size")

            certificate = x509.load_der_x509_certificate(raw)
            certificates.append(certificate)
        except (ValueError, TypeError, binascii.Error) as exc:
            raise AttestationVerificationError(
                "Invalid DER certificate"
            ) from exc

    return certificates


def check_leaf_binding(certificates, public_key_b64):
    if not certificates:
        raise AttestationVerificationError("Missing leaf certificate")

    if not isinstance(public_key_b64, str):
        raise AttestationVerificationError("Invalid public key")

    try:
        expected_der = base64.b64decode(
            public_key_b64, validate=True
        )
        expected = serialization.load_der_public_key(expected_der)
        actual = certificates[0].public_key()
    except (ValueError, TypeError, binascii.Error) as exc:
        raise AttestationVerificationError(
            "Invalid public key encoding"
        ) from exc

    if not isinstance(actual, ec.EllipticCurvePublicKey):
        raise AttestationVerificationError("EC key required")

    if not isinstance(actual.curve, ec.SECP256R1):
        raise AttestationVerificationError("P-256 required")

    if not isinstance(expected, ec.EllipticCurvePublicKey):
        raise AttestationVerificationError("Expected EC key required")

    if not isinstance(expected.curve, ec.SECP256R1):
        raise AttestationVerificationError("Expected P-256 required")

    actual_der = actual.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    expected_canonical = expected.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    if actual_der != expected_canonical:
        raise AttestationVerificationError(
            "Attested public key mismatch"
        )

    return True


def verify_android_attestation(
    *, certificates_b64, public_key_b64,
    expected_challenge,
):
    """Fail closed: full trust validation is not yet implemented."""

    if not isinstance(expected_challenge, bytes):
        raise AttestationVerificationError(
            "Expected challenge must be bytes"
        )

    if len(expected_challenge) != 32:
        raise AttestationVerificationError(
            "Expected 256-bit challenge"
        )

    certificates = decode_chain(certificates_b64)
    check_leaf_binding(certificates, public_key_b64)

    # REQUIRED BEFORE ACTIVATION:
    # 1. Validate the entire certificate chain and trusted Google roots.
    # 2. Validate validity periods, CA constraints and signatures.
    # 3. Check Google's Android attestation certificate revocation data.
    # 4. Decode the Android Key Attestation ASN.1 extension.
    # 5. Match attestationChallenge exactly.
    # 6. Validate hardware-backed security level and verified boot.
    # 7. Validate purpose SIGN, EC P-256, SHA-256 and key origin.
    # 8. Validate hardware-enforced userAuthType and authTimeout=0.
    # 9. Bind the result to an authenticated active device/session.
    # 10. Consume challenge and activate key atomically.
    #
    # Never accept client-provided booleans for these checks.

    raise AttestationVerificationError(
        "Android attestation trust verification not yet enabled"
    )


def self_test():
    from datetime import datetime, timedelta, timezone
    from cryptography.hazmat.primitives import hashes
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "Untrusted Test")
    ])
    now = datetime.now(timezone.utc)

    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )

    cert_b64 = base64.b64encode(
        cert.public_bytes(serialization.Encoding.DER)
    ).decode("ascii")

    public_b64 = base64.b64encode(
        key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode("ascii")

    chain = decode_chain([cert_b64, cert_b64])
    assert len(chain) == 2
    print("PASS: DER certificate parsing")

    assert check_leaf_binding(chain, public_b64)
    print("PASS: Leaf public key binding")

    other = ec.generate_private_key(ec.SECP256R1())
    other_b64 = base64.b64encode(
        other.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode("ascii")

    try:
        check_leaf_binding(chain, other_b64)
    except AttestationVerificationError:
        print("PASS: Different public key rejected")
    else:
        raise AssertionError("Mismatched key accepted")

    try:
        decode_chain(["invalid", "invalid"])
    except AttestationVerificationError:
        print("PASS: Invalid certificates rejected")
    else:
        raise AssertionError("Invalid certificates accepted")

    try:
        verify_android_attestation(
            certificates_b64=[cert_b64, cert_b64],
            public_key_b64=public_b64,
            expected_challenge=b"x" * 32,
        )
    except AttestationVerificationError:
        print("PASS: Untrusted chain rejected")
    else:
        raise AssertionError("Untrusted chain accepted")

    try:
        verify_android_attestation(
            certificates_b64=[cert_b64, cert_b64],
            public_key_b64=public_b64,
            expected_challenge=b"short",
        )
    except AttestationVerificationError:
        print("PASS: Invalid challenge rejected")
    else:
        raise AssertionError("Invalid challenge accepted")

    print("PASS: Production activation remains blocked")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()