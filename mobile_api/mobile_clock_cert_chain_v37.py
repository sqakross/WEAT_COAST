"""WCCR V37 certificate chain verification.

Staged cryptographic chain checker.
NOT a complete Android Key Attestation trust verifier.

Caller must provide independently trusted SHA256 root certificate
fingerprints. No embedded roots, automatic trust or network fetch.

Does not check Google revocation status, Android ASN.1 policy,
attestation challenge, employee/device binding, or key activation.
"""

import hashlib
from datetime import datetime, timezone

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import (
    ec, rsa, padding
)
from cryptography.x509.oid import ExtensionOID


class ClockCertificateChainError(ValueError):
    pass


def _extension(cert, oid):
    try:
        return cert.extensions.get_extension_for_oid(oid).value
    except x509.ExtensionNotFound:
        return None


def _verify_signature(cert, issuer):
    key = issuer.public_key()

    try:
        if isinstance(key, rsa.RSAPublicKey):
            if cert.signature_algorithm_oid.dotted_string == (
                "1.2.840.113549.1.1.10"
            ):
                raise ClockCertificateChainError(
                    "RSA-PSS certificate unsupported"
                )

            key.verify(
                cert.signature,
                cert.tbs_certificate_bytes,
                padding.PKCS1v15(),
                cert.signature_hash_algorithm,
            )

        elif isinstance(key, ec.EllipticCurvePublicKey):
            key.verify(
                cert.signature,
                cert.tbs_certificate_bytes,
                ec.ECDSA(cert.signature_hash_algorithm),
            )

        else:
            raise ClockCertificateChainError(
                "Unsupported certificate issuer key"
            )

    except ClockCertificateChainError:
        raise
    except Exception as exc:
        raise ClockCertificateChainError(
            "Certificate signature invalid"
        ) from exc


# WCCR_V43712_STEP710_GOOGLE_SPKI
def _trusted_root_matches_v43712(
    root_hash, root_spki_hash, trusted_root_sha256
):
    # Preserve exact certificate fingerprint trust.
    if root_hash in trusted_root_sha256:
        return True

    # SPKI fallback is restricted to independently pinned Google roots.
    # A supplied certificate cannot introduce a new trusted public key.
    google_pins = {
        "cedb1cb6dc896ae5ec797348bce9286753c2b38ee71ce0fbe34a9a1248800dfc": "feb2ea7551ee316ed4bb443c8293b884dbfdea40b603ee3e4f4a897e4580fbae",
        "6d9db4ce6c5c0b293166d08986e05774a8776ceb525d9e4329520de12ba4bcc0": "3ee44512a1af2beb39c889490c60ea3f82e43f5d5a5532f5ab9419f676cd07ec",
    }

    return any(
        cert_pin in trusted_root_sha256
        and root_spki_hash == spki_pin
        for cert_pin, spki_pin in google_pins.items()
    )


def verify_chain(certificates, trusted_root_sha256, now=None):
    """Validate ordered leaf-to-root chain.

    The trusted root fingerprint must come from an independently
    authenticated source. Successful return is NOT Android
    attestation authorization.
    """

    if not isinstance(certificates, (list, tuple)):
        raise ClockCertificateChainError("Invalid chain")

    if not 2 <= len(certificates) <= 8:
        raise ClockCertificateChainError("Invalid chain length")

    if not all(isinstance(c, x509.Certificate) for c in certificates):
        raise ClockCertificateChainError("Invalid certificate type")

    if not isinstance(trusted_root_sha256, (set, frozenset)):
        raise ClockCertificateChainError("Trusted roots required")

    if not trusted_root_sha256 or any(
        not isinstance(item, str)
        or len(item) != 64
        or any(c not in "0123456789abcdef" for c in item)
        for item in trusted_root_sha256
    ):
        raise ClockCertificateChainError(
            "Invalid trusted root fingerprints"
        )

    if now is None:
        now = datetime.now(timezone.utc)

    if now.tzinfo is None:
        raise ClockCertificateChainError(
            "Timezone-aware datetime required"
        )

    now = now.astimezone(timezone.utc)

    for cert in certificates:
        start = getattr(cert, "not_valid_before_utc", None)
        end = getattr(cert, "not_valid_after_utc", None)

        if start is None:
            start = cert.not_valid_before.replace(
                tzinfo=timezone.utc
            )
        if end is None:
            end = cert.not_valid_after.replace(
                tzinfo=timezone.utc
            )

        if not start <= now <= end:
            raise ClockCertificateChainError(
                "Certificate outside validity period"
            )

        if cert.signature_hash_algorithm is None:
            raise ClockCertificateChainError(
                "Unsupported signature algorithm"
            )

        if cert.signature_hash_algorithm.name.lower() in (
            "md5", "sha1"
        ):
            raise ClockCertificateChainError(
                "Weak certificate signature hash"
            )

    leaf = certificates[0]
    leaf_bc = _extension(
        leaf, ExtensionOID.BASIC_CONSTRAINTS
    )

    if leaf_bc is not None and leaf_bc.ca:
        raise ClockCertificateChainError(
            "Leaf cannot be CA"
        )

    leaf_ku = _extension(leaf, ExtensionOID.KEY_USAGE)
    if leaf_ku is not None and not leaf_ku.digital_signature:
        raise ClockCertificateChainError(
            "Leaf signing usage missing"
        )

    seen = set()

    for cert in certificates:
        raw = cert.public_bytes(
            encoding=__import__(
                "cryptography.hazmat.primitives.serialization",
                fromlist=["Encoding"]
            ).Encoding.DER
        )
        fingerprint = hashlib.sha256(raw).hexdigest()

        if fingerprint in seen:
            raise ClockCertificateChainError(
                "Duplicate certificate"
            )

        seen.add(fingerprint)

    for index in range(len(certificates) - 1):
        child = certificates[index]
        issuer = certificates[index + 1]

        if child.issuer != issuer.subject:
            raise ClockCertificateChainError(
                "Issuer/subject mismatch"
            )

        constraints = _extension(
            issuer, ExtensionOID.BASIC_CONSTRAINTS
        )

        if constraints is None or not constraints.ca:
            raise ClockCertificateChainError(
                "Issuer is not a CA"
            )

        usage = _extension(issuer, ExtensionOID.KEY_USAGE)
        if usage is not None and not usage.key_cert_sign:
            raise ClockCertificateChainError(
                "CA certificate signing not permitted"
            )

        if constraints.path_length is not None:
            subordinate_ca_count = sum(
                1 for cert in certificates[1:index + 1]
                if (
                    (bc := _extension(
                        cert, ExtensionOID.BASIC_CONSTRAINTS
                    )) is not None and bc.ca
                )
            )
            if subordinate_ca_count > constraints.path_length:
                raise ClockCertificateChainError(
                    "CA path length exceeded"
                )

        _verify_signature(child, issuer)

    root = certificates[-1]

    if root.subject != root.issuer:
        raise ClockCertificateChainError(
            "Root must be self-issued"
        )

    root_bc = _extension(
        root, ExtensionOID.BASIC_CONSTRAINTS
    )
    if root_bc is None or not root_bc.ca:
        raise ClockCertificateChainError(
            "Root is not a CA"
        )

    _verify_signature(root, root)

    from cryptography.hazmat.primitives import serialization

    root_der = root.public_bytes(
        serialization.Encoding.DER
    )
    root_hash = hashlib.sha256(root_der).hexdigest()

    root_spki_hash_v43712 = hashlib.sha256(
        root.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()

    if not _trusted_root_matches_v43712(
        root_hash,
        root_spki_hash_v43712,
        trusted_root_sha256,
    ):
        # WCCR_V43712_STEP78_ROOT_DIAGNOSTIC
        try:
            from pathlib import Path as _Path

            _spki = root.public_key().public_bytes(
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )

            _report = (
                _Path(__file__).resolve().parent.parent
                / "WCCR_ATTESTATION_ROOT_V43712.txt"
            )

            _lines = [
                "=" * 76,
                "UTC: " + datetime.now(timezone.utc).isoformat(),
                "RESULT: ROOT_REJECTED",
                "ROOT_CERT_SHA256: " + root_hash,
                "ROOT_SPKI_SHA256: " + hashlib.sha256(_spki).hexdigest(),
                "ROOT_KEY_TYPE: " + type(root.public_key()).__name__,
                "ROOT_SIGNATURE_OID: " + root.signature_algorithm_oid.dotted_string,
                "CERTIFICATE_COUNT: " + str(len(certificates)),
                "TRUSTED_ROOTS: " + ",".join(sorted(trusted_root_sha256)),
            ]

            for _index, _cert in enumerate(certificates):
                _der = _cert.public_bytes(serialization.Encoding.DER)
                _lines.append(
                    "CERT_" + str(_index)
                    + "_SHA256: " + hashlib.sha256(_der).hexdigest()
                )
                _lines.append(
                    "CERT_" + str(_index)
                    + "_SIGNATURE_OID: "
                    + _cert.signature_algorithm_oid.dotted_string
                )

            with _report.open("a", encoding="utf-8") as _file:
                _file.write(chr(10).join(_lines) + chr(10))

        except Exception:
            pass

        raise ClockCertificateChainError(
            "Untrusted certificate root"
        )

    return {
        "chain_signatures_valid": True,
        "root_fingerprint_matched": True,
        "certificate_count": len(certificates),
        "android_attestation_authorized": False,
    }


def self_test():
    from datetime import timedelta
    from cryptography.hazmat.primitives import serialization
    from cryptography.x509.oid import NameOID

    now = datetime.now(timezone.utc)

    root_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    leaf_key = ec.generate_private_key(ec.SECP256R1())

    root_name = x509.Name([
        x509.NameAttribute(
            NameOID.COMMON_NAME,
            "WCCR Isolated Test Root"
        )
    ])
    leaf_name = x509.Name([
        x509.NameAttribute(
            NameOID.COMMON_NAME,
            "WCCR Isolated Test Leaf"
        )
    ])

    root = (
        x509.CertificateBuilder()
        .subject_name(root_name)
        .issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=0),
            critical=True,
        )
        .sign(root_key, hashes.SHA256())
    )

    leaf = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(root_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(hours=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.BasicConstraints(ca=False, path_length=None),
            critical=True,
        )
        .sign(root_key, hashes.SHA256())
    )

    root_hash = hashlib.sha256(
        root.public_bytes(serialization.Encoding.DER)
    ).hexdigest()

    result = verify_chain(
        [leaf, root],
        {root_hash},
        now=now,
    )
    assert result["chain_signatures_valid"]
    assert result["root_fingerprint_matched"]
    assert not result["android_attestation_authorized"]
    print("PASS: Valid synthetic chain")

    def reject(label, chain, roots, when=now):
        try:
            verify_chain(chain, roots, now=when)
        except ClockCertificateChainError:
            print("PASS: Rejected " + label)
        else:
            raise AssertionError(
                "Unsafe chain accepted: " + label
            )

    reject("unknown root", [leaf, root], {"0" * 64})
    reject("reversed chain", [root, leaf], {root_hash})
    reject("duplicate certificate", [leaf, leaf], {root_hash})
    reject("expired certificate", [leaf, root], {root_hash},
           now + timedelta(days=2))

    other_key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048
    )

    forged = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(root_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(hours=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.BasicConstraints(ca=False, path_length=None),
            critical=True,
        )
        .sign(other_key, hashes.SHA256())
    )

    reject("forged leaf signature",
           [forged, root], {root_hash})

    print("PASS: Certificate chain isolated tests")
    print("GOOGLE TRUST ROOTS CONFIGURED: NO")
    print("GOOGLE REVOCATION CHECK: NOT IMPLEMENTED")
    print("ANDROID ATTESTATION AUTHORIZATION: BLOCKED")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()