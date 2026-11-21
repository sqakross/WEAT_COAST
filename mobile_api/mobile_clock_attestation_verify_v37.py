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



# WCCR_ATTESTATION_V41_1
from datetime import datetime, timezone
from cryptography.hazmat.primitives.asymmetric import (
    rsa, padding, ed25519, ed448, dsa
)
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import ExtensionOID


def _read_der_tlv(data, offset):
    if offset >= len(data):
        raise AttestationVerificationError("Truncated ASN.1")

    tag = data[offset]
    offset += 1

    if offset >= len(data):
        raise AttestationVerificationError("Truncated ASN.1 length")

    length = data[offset]
    offset += 1

    if length & 128:
        count = length & 127
        if count == 0 or count > 4 or offset + count > len(data):
            raise AttestationVerificationError("Invalid ASN.1 length")
        if data[offset] == 0:
            raise AttestationVerificationError("Noncanonical ASN.1 length")
        length = int.from_bytes(data[offset:offset + count], "big")
        if length < 128:
            raise AttestationVerificationError("Noncanonical ASN.1 length")
        offset += count

    end = offset + length
    if end > len(data):
        raise AttestationVerificationError("Truncated ASN.1 value")

    return tag, data[offset:end], end


def extract_attestation_challenge(certificate):
    try:
        extension = certificate.extensions.get_extension_for_oid(
            x509.ObjectIdentifier(ANDROID_ATTESTATION_OID)
        )
    except x509.ExtensionNotFound as exc:
        raise AttestationVerificationError(
            "Android attestation extension missing"
        ) from exc

    raw = extension.value.value
    if not isinstance(raw, bytes) or len(raw) > 16384:
        raise AttestationVerificationError("Invalid attestation extension")

    tag, sequence, end = _read_der_tlv(raw, 0)
    if tag != 0x30 or end != len(raw):
        raise AttestationVerificationError("Invalid KeyDescription")

    offset = 0
    expected_tags = (0x02, 0x0A, 0x02, 0x0A, 0x04)

    for expected in expected_tags:
        tag, value, offset = _read_der_tlv(sequence, offset)
        if tag != expected:
            raise AttestationVerificationError(
                "Invalid KeyDescription field"
            )
        if expected == 0x04:
            if len(value) != 32:
                raise AttestationVerificationError(
                    "Invalid attestation challenge length"
                )
            return value

    raise AttestationVerificationError("Challenge missing")


def _verify_certificate_signature(child, issuer):
    key = issuer.public_key()

    try:
        if isinstance(key, rsa.RSAPublicKey):
            parameters = child.signature_algorithm_parameters
            if not isinstance(parameters, (padding.PKCS1v15, padding.PSS)):
                raise AttestationVerificationError(
                    "Unsupported RSA certificate signature"
                )
            key.verify(
                child.signature,
                child.tbs_certificate_bytes,
                parameters,
                child.signature_hash_algorithm,
            )
        elif isinstance(key, ec.EllipticCurvePublicKey):
            key.verify(
                child.signature,
                child.tbs_certificate_bytes,
                ec.ECDSA(child.signature_hash_algorithm),
            )
        elif isinstance(key, dsa.DSAPublicKey):
            key.verify(
                child.signature,
                child.tbs_certificate_bytes,
                child.signature_hash_algorithm,
            )
        elif isinstance(key, (ed25519.Ed25519PublicKey,
                              ed448.Ed448PublicKey)):
            key.verify(child.signature, child.tbs_certificate_bytes)
        else:
            raise AttestationVerificationError(
                "Unsupported issuer key"
            )
    except AttestationVerificationError:
        raise
    except Exception as exc:
        raise AttestationVerificationError(
            "Invalid certificate signature"
        ) from exc


def validate_certificate_chain(certificates):
    if not isinstance(certificates, list) or len(certificates) < 2:
        raise AttestationVerificationError("Certificate chain required")

    now = datetime.now(timezone.utc)

    for cert in certificates:
        if not cert.not_valid_before_utc <= now <= cert.not_valid_after_utc:
            raise AttestationVerificationError(
                "Certificate expired or not yet valid"
            )

    for index in range(len(certificates) - 1):
        child = certificates[index]
        issuer = certificates[index + 1]

        if child.issuer != issuer.subject:
            raise AttestationVerificationError(
                "Certificate issuer mismatch"
            )

        try:
            constraints = issuer.extensions.get_extension_for_class(
                x509.BasicConstraints
            ).value
        except x509.ExtensionNotFound as exc:
            raise AttestationVerificationError(
                "Issuer CA constraints missing"
            ) from exc

        if not constraints.ca:
            raise AttestationVerificationError(
                "Issuer is not a CA"
            )

        try:
            usage = issuer.extensions.get_extension_for_class(
                x509.KeyUsage
            ).value
        except x509.ExtensionNotFound:
            usage = None

        if usage is not None and not usage.key_cert_sign:
            raise AttestationVerificationError(
                "Issuer cannot sign certificates"
            )

        if constraints.path_length is not None:
            subordinate_ca_count = 0
            for intermediate in certificates[1:index + 1]:
                try:
                    bc = intermediate.extensions.get_extension_for_class(
                        x509.BasicConstraints
                    ).value
                    if bc.ca and intermediate.subject != intermediate.issuer:
                        subordinate_ca_count += 1
                except x509.ExtensionNotFound:
                    pass
            if subordinate_ca_count > constraints.path_length:
                raise AttestationVerificationError(
                    "Certificate path length exceeded"
                )

        _verify_certificate_signature(child, issuer)

    root = certificates[-1]
    if root.subject != root.issuer:
        raise AttestationVerificationError(
            "Chain does not end at a self-issued root"
        )
    _verify_certificate_signature(root, root)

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

    # V41.1: verify structural certificate trust prerequisites.
    # A valid chain is NOT proof of a trusted Google root.
    validate_certificate_chain(certificates)

    actual_challenge = extract_attestation_challenge(certificates[0])
    if actual_challenge != expected_challenge:
        raise AttestationVerificationError(
            "Android attestation challenge mismatch"
        )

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