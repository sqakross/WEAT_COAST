"""WCCR V4.33 staged Android Key Attestation chain verifier.

This is a partial verifier, NOT an authorization decision.
Android authorization lists, app identity, revocation status,
and full attestation policy must be checked before enrollment.
No routes, database writes, or network requests.
"""

import hashlib
from datetime import datetime, timezone

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import (
    ec, rsa, padding, ed25519, ed448
)
from cryptography.x509.oid import ObjectIdentifier

MARKER = "WCCR_V433_STEP4B3"
ANDROID_OID = ObjectIdentifier("1.3.6.1.4.1.11129.2.1.17")
MAX_CERTS = 8
MAX_CERT_SIZE = 16384

class AttestationError(ValueError):
    pass

def _tlv(data, offset):
    if offset >= len(data):
        raise AttestationError("Truncated DER tag")
    start = offset
    tag = data[offset]
    offset += 1
    if tag & 31 == 31:
        raise AttestationError("High-tag-number DER unsupported")
    if offset >= len(data):
        raise AttestationError("Truncated DER length")
    first = data[offset]
    offset += 1
    if first < 128:
        length = first
    else:
        count = first & 127
        if count == 0 or count > 4 or offset + count > len(data):
            raise AttestationError("Invalid DER length")
        if data[offset] == 0:
            raise AttestationError("Nonminimal DER length")
        length = int.from_bytes(data[offset:offset+count], "big")
        if length < 128:
            raise AttestationError("Nonminimal DER length")
        offset += count
    end = offset + length
    if end > len(data):
        raise AttestationError("Truncated DER value")
    return tag, data[offset:end], end, start

def _children(data):
    pos = 0
    result = []
    while pos < len(data):
        tag, value, end, _ = _tlv(data, pos)
        result.append((tag, value))
        pos = end
    return result

def _integer(tag, value):
    if tag not in (2, 10) or not value:
        raise AttestationError("Invalid attestation integer")
    if len(value) > 5:
        raise AttestationError("Oversized attestation integer")
    return int.from_bytes(value, "big", signed=True)

def _key_description(cert):
    try:
        ext = cert.extensions.get_extension_for_oid(ANDROID_OID)
    except x509.ExtensionNotFound:
        raise AttestationError("Android attestation extension missing")
    raw = ext.value.value
    tag, value, end, _ = _tlv(raw, 0)
    if tag != 0x30 or end != len(raw):
        raise AttestationError("Invalid KeyDescription")
    items = _children(value)
    if len(items) != 8:
        raise AttestationError("Invalid KeyDescription field count")
    if items[4][0] != 4 or items[5][0] != 4:
        raise AttestationError("Invalid challenge fields")
    if items[6][0] != 0x30 or items[7][0] != 0x30:
        raise AttestationError("Invalid authorization lists")
    return {
        "attestation_version": _integer(*items[0]),
        "attestation_security_level": _integer(*items[1]),
        "keymaster_version": _integer(*items[2]),
        "keymaster_security_level": _integer(*items[3]),
        "challenge": items[4][1],
        "software_enforced_der": items[6][1],
        "hardware_enforced_der": items[7][1],
    }

def _verify_signature(cert, issuer):
    public = issuer.public_key()
    try:
        if isinstance(public, rsa.RSAPublicKey):
            if not isinstance(cert.signature_hash_algorithm, hashes.HashAlgorithm):
                raise AttestationError("Unsupported RSA signature")
            public.verify(
                cert.signature, cert.tbs_certificate_bytes,
                padding.PKCS1v15(), cert.signature_hash_algorithm
            )
        elif isinstance(public, ec.EllipticCurvePublicKey):
            public.verify(
                cert.signature, cert.tbs_certificate_bytes,
                ec.ECDSA(cert.signature_hash_algorithm)
            )
        elif isinstance(public, (ed25519.Ed25519PublicKey,
                                 ed448.Ed448PublicKey)):
            public.verify(cert.signature, cert.tbs_certificate_bytes)
        else:
            raise AttestationError("Unsupported issuer key")
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise AttestationError("Certificate signature invalid") from exc

def verify_chain_stage(
    certificates_der, expected_challenge,
    expected_public_key_der, trusted_root_sha256,
    now=None
):
    """Validate chain and basic Android attestation properties.

    Result is diagnostic only. NEVER use this result alone to
    activate a Quick Login grant or issue a login token.
    """
    if not isinstance(certificates_der, (list, tuple)):
        raise AttestationError("Certificate chain required")
    if not 2 <= len(certificates_der) <= MAX_CERTS:
        raise AttestationError("Invalid certificate chain length")
    if not isinstance(expected_challenge, bytes) or not 16 <= len(expected_challenge) <= 128:
        raise AttestationError("Invalid expected challenge")
    if not isinstance(expected_public_key_der, bytes):
        raise AttestationError("Expected public key required")
    if not isinstance(trusted_root_sha256, (set, frozenset)) or not trusted_root_sha256:
        raise AttestationError("Trusted root pins required")

    certs = []
    for der in certificates_der:
        if not isinstance(der, bytes) or not 1 <= len(der) <= MAX_CERT_SIZE:
            raise AttestationError("Invalid certificate encoding")
        try:
            certs.append(x509.load_der_x509_certificate(der))
        except ValueError as exc:
            raise AttestationError("Malformed certificate") from exc

    root_der = certificates_der[-1]
    root_hash = hashlib.sha256(root_der).hexdigest().lower()
    pins = {str(pin).lower() for pin in trusted_root_sha256}
    if root_hash not in pins:
        raise AttestationError("Untrusted attestation root")

    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise AttestationError("Timezone-aware datetime required")

    for cert in certs:
        if not cert.not_valid_before_utc <= now <= cert.not_valid_after_utc:
            raise AttestationError("Certificate expired or not yet valid")

    for index in range(len(certs) - 1):
        child = certs[index]
        issuer = certs[index + 1]
        if child.issuer != issuer.subject:
            raise AttestationError("Issuer name mismatch")
        try:
            constraints = issuer.extensions.get_extension_for_class(
                x509.BasicConstraints
            ).value
        except x509.ExtensionNotFound as exc:
            raise AttestationError("Issuer CA constraints missing") from exc
        if not constraints.ca:
            raise AttestationError("Issuer is not a CA")
        _verify_signature(child, issuer)

    root = certs[-1]
    if root.issuer != root.subject:
        raise AttestationError("Root is not self-issued")
    _verify_signature(root, root)

    leaf = certs[0]
    actual_key = leaf.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo
    )
    if actual_key != expected_public_key_der:
        raise AttestationError("Attested public key mismatch")
    if not isinstance(leaf.public_key(), ec.EllipticCurvePublicKey):
        raise AttestationError("Leaf key is not EC")
    if not isinstance(leaf.public_key().curve, ec.SECP256R1):
        raise AttestationError("Leaf key is not P-256")

    description = _key_description(leaf)
    if description["challenge"] != expected_challenge:
        raise AttestationError("Attestation challenge mismatch")
    if description["attestation_security_level"] not in (1, 2):
        raise AttestationError("Software attestation rejected")
    if description["keymaster_security_level"] not in (1, 2):
        raise AttestationError("Software key management rejected")

    return {
        "chain_valid": True,
        "challenge_valid": True,
        "public_key_valid": True,
        "hardware_security_level": description["keymaster_security_level"],
        "full_policy_verified": False,
        "enrollment_authorized": False,
    }