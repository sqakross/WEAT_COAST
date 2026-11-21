"""WCCR V37 unified Android hardware attestation preflight.

Combines existing isolated checks. Production authorization remains
disabled until complete X.509 policy and live-device verification.
Never activates a key, changes enrollment, or performs Clock In/Out.
"""

from datetime import datetime, timezone

from cryptography import x509
from cryptography.x509.oid import ObjectIdentifier

from mobile_api.mobile_clock_attestation_verify_v37 import (
    decode_chain,
    check_leaf_binding,
)
from mobile_api.mobile_clock_attestation_asn1_v37 import (
    validate_key_description,
)
from mobile_api.mobile_clock_cert_chain_v37 import verify_chain
from mobile_api.mobile_clock_google_trust_v37 import (
    load_trust_snapshot,
    check_revocation,
)

ATTESTATION_OID = ObjectIdentifier(
    "1.3.6.1.4.1.11129.2.1.17"
)

PRODUCTION_AUTHORIZATION_ENABLED = False


class UnifiedAttestationError(ValueError):
    pass


def _get_attestation_extension(cert):
    try:
        extension = cert.extensions.get_extension_for_oid(
            ATTESTATION_OID
        )
    except x509.ExtensionNotFound as exc:
        raise UnifiedAttestationError(
            "Android Key Attestation extension missing"
        ) from exc

    value = extension.value

    if not isinstance(
        value, x509.UnrecognizedExtension
    ):
        raise UnifiedAttestationError(
            "Unexpected attestation extension representation"
        )

    raw = value.value

    if not isinstance(raw, bytes) or not 0 < len(raw) <= 32768:
        raise UnifiedAttestationError(
            "Invalid attestation extension size"
        )

    return raw


def inspect_android_attestation(
    *,
    certificates_b64,
    public_key_b64,
    expected_challenge,
    now=None,
):
    """Inspect evidence; never authorize key registration.

    Every failure rejects the whole operation.
    """

    if not isinstance(expected_challenge, bytes):
        raise UnifiedAttestationError(
            "Expected challenge must be bytes"
        )

    if len(expected_challenge) != 32:
        raise UnifiedAttestationError(
            "Expected 32-byte server challenge"
        )

    if now is None:
        now = datetime.now(timezone.utc)

    if not isinstance(now, datetime) or now.tzinfo is None:
        raise UnifiedAttestationError(
            "Timezone-aware verification time required"
        )

    try:
        certificates = decode_chain(certificates_b64)

        # Exact P-256 SPKI binding.
        check_leaf_binding(
            certificates,
            public_key_b64,
        )

        # Only pinned Google root fingerprints are permitted.
        snapshot = load_trust_snapshot(now=now)

        chain_result = verify_chain(
            certificates,
            snapshot["root_fingerprints"],
            now=now,
        )

        if chain_result.get("chain_signatures_valid") is not True:
            raise UnifiedAttestationError(
                "Certificate chain not verified"
            )

        if chain_result.get("root_fingerprint_matched") is not True:
            raise UnifiedAttestationError(
                "Google root not verified"
            )

        # Every certificate is checked, including intermediates.
        revocation_result = check_revocation(
            certificates,
            snapshot,
        )

        if revocation_result.get(
            "revocation_check_passed"
        ) is not True:
            raise UnifiedAttestationError(
                "Revocation check incomplete"
            )

        # The Android attestation extension must be in the leaf.
        # More complex provisioning layouts remain unsupported
        # until their trust rules are separately validated.
        extension_der = _get_attestation_extension(
            certificates[0]
        )

        android_result = validate_key_description(
            extension_der,
            expected_challenge,
        )

        if not isinstance(android_result, dict):
            raise UnifiedAttestationError(
                "Invalid Android attestation result"
            )

        # WCCR_V40_6_1_HARDWARE_POLICY
        required_hardware_policy = (
            "hardware_biometric",
            "per_operation_auth",
            "verified_boot",
            "device_locked",
        )

        for property_name in required_hardware_policy:
            if android_result.get(property_name) is not True:
                raise UnifiedAttestationError(
                    "Android hardware policy failed: "
                    + property_name
                )

        for security_field in (
            "security_level",
            "keymaster_security_level",
        ):
            if android_result.get(security_field) not in (1, 2):
                raise UnifiedAttestationError(
                    "Hardware security level not verified"
                )

        return {
            "certificate_chain_valid": True,
            "google_root_matched": True,
            "revocation_check_passed": True,
            "android_policy_parsed": True,
            "public_key_bound": True,
            "certificate_count": len(certificates),
            "production_authorized": False,
            "key_registration_allowed": False,
            "clock_operation_allowed": False,
        }

    except UnifiedAttestationError:
        raise
    except Exception as exc:
        raise UnifiedAttestationError(
            "Android attestation verification failed"
        ) from exc


def authorize_android_attestation(
    *, certificates_b64, public_key_b64, expected_challenge,
    now=None,
):
    """Authorize only after independent certificate verification."""
    if not PRODUCTION_AUTHORIZATION_ENABLED:
        raise UnifiedAttestationError(
            "Production attestation authorization is not enabled"
        )

    evidence = inspect_android_attestation(
        certificates_b64=certificates_b64,
        public_key_b64=public_key_b64,
        expected_challenge=expected_challenge,
        now=now,
    )

    required = (
        "certificate_chain_valid",
        "google_root_matched",
        "revocation_check_passed",
        "android_policy_parsed",
        "public_key_bound",
    )
    if not all(evidence.get(field) is True for field in required):
        raise UnifiedAttestationError(
            "Incomplete hardware attestation"
        )

    return {
        **evidence,
        "production_authorized": True,
        "key_registration_allowed": True,
        "clock_operation_allowed": False,
    }



def self_test():
    assert PRODUCTION_AUTHORIZATION_ENABLED is False
    print("PASS: Production authorization disabled")

    try:
        authorize_android_attestation(
            certificates_b64=[],
            public_key_b64="",
            expected_challenge=b"x" * 32,
        )

    except UnifiedAttestationError:
        print("PASS: Production authorization denied")
    else:
        raise AssertionError(
            "Unsafe production authorization"
        )

    try:
        inspect_android_attestation(
            certificates_b64=[],
            public_key_b64="",
            expected_challenge=b"x",
        )
    except UnifiedAttestationError:
        print("PASS: Invalid challenge rejected")
    else:
        raise AssertionError("Invalid challenge accepted")

    try:
        inspect_android_attestation(
            certificates_b64=[],
            public_key_b64="",
            expected_challenge=b"x" * 32,
        )
    except UnifiedAttestationError:
        print("PASS: Missing chain rejected")
    else:
        raise AssertionError("Missing chain accepted")

    assert ATTESTATION_OID.dotted_string == (
        "1.3.6.1.4.1.11129.2.1.17"
    )
    print("PASS: Android attestation OID")

    assert callable(decode_chain)
    assert callable(check_leaf_binding)
    assert callable(verify_chain)
    assert callable(check_revocation)
    assert callable(validate_key_description)
    print("PASS: Existing security components connected")

    assert not PRODUCTION_AUTHORIZATION_ENABLED
    print("PASS: Fail-closed authorization")
    print("DATABASE MODIFIED: NO")
    print("CLOCK ROUTES MODIFIED: NO")
    print("ANDROID KEYSTORE MODIFIED: NO")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()