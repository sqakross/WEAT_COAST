
"""WCCR terminal activation trust bridge V1.

Staged component. No database access and no HTTP routes.

prepare_device_trust() performs network verification.
Its returned callback performs only local, one-shot verification.

The caller must execute preparation outside a write transaction,
then revalidate the activation row, challenge expiry, actor
authorization and proof of possession inside the activation engine.

Never serialize or expose the returned callback to a client.
"""

import hashlib
import hmac
import threading
import time

from services.terminal_device_trust_v1 import (
    TerminalTrustPolicy,
    production_policy,
    normalize_evidence,
    verify_terminal_evidence,
)

TRUST_TTL_SECONDS = 15
MAX_VERIFICATION_SECONDS = 30


class TrustBridgeRejected(ValueError):
    pass


def ensure(condition, message):
    if not condition:
        raise TrustBridgeRejected(message)


def policy_identity(policy):

    ensure(
        type(policy) is TerminalTrustPolicy,
        "Invalid server trust policy"
    )

    ensure(
        policy.enabled is True,
        "Production device trust disabled"
    )

    return (
        policy.package,
        policy.signer_sha256,
        policy.minimum_version,
    )


def evidence_binding(
    *,
    terminal_id,
    public_key_der,
    nonce,
    evidence
):
    ensure(
        type(terminal_id) is int
        and 1 <= terminal_id <= 9223372036854775807,
        "Invalid terminal identity"
    )

    ensure(
        type(public_key_der) is bytes
        and 1 <= len(public_key_der) <= 512,
        "Invalid public key"
    )

    ensure(
        type(nonce) is bytes
        and len(nonce) == 32,
        "Invalid server challenge"
    )

    chain = normalize_evidence(evidence)

    parts = (
        terminal_id.to_bytes(8, "big"),
        public_key_der,
        nonce,
        len(chain).to_bytes(4, "big"),
        *chain,
    )

    state = hashlib.sha256()
    state.update(b"WCCR_TERMINAL_TRUST_BINDING_V1\x00")

    for part in parts:
        state.update(len(part).to_bytes(4, "big"))
        state.update(part)

    return state.digest(), chain


def prepare_device_trust(
    *,
    policy,
    terminal_id,
    public_key_der,
    nonce,
    evidence
):
    """Perform full attestation before opening a write transaction."""

    identity = policy_identity(policy)

    binding, chain = evidence_binding(
        terminal_id=terminal_id,
        public_key_der=public_key_der,
        nonce=nonce,
        evidence=evidence
    )

    # Freeze the exact policy used by this verification.
    snapshot = TerminalTrustPolicy(
        enabled=True,
        package=identity[0],
        signer_sha256=identity[1],
        minimum_version=identity[2]
    )

    started = time.monotonic()

    result = verify_terminal_evidence(
        policy=snapshot,
        terminal_id=terminal_id,
        public_key_der=public_key_der,
        nonce=nonce,
        evidence={"chain_der": chain}
    )

    finished = time.monotonic()

    ensure(
        0 <= finished - started <= MAX_VERIFICATION_SECONDS,
        "Device trust verification exceeded time limit"
    )

    ensure(
        type(result) is dict,
        "Invalid verified metadata"
    )

    ensure(
        policy_identity(policy) == identity,
        "Trust policy changed during verification"
    )

    ensure(
        result.get("package") == identity[0]
        and result.get("signer_sha256") ==
            identity[1].hex().upper(),
        "Verified application identity mismatch"
    )

    version = result.get("package_version")

    ensure(
        type(version) is int
        and version >= identity[2],
        "Verified application version rejected"
    )

    ensure(
        result.get("attestation_level") in ("tee", "strongbox")
        and result.get("keymint_level") in ("tee", "strongbox")
        and result.get("device_locked") is True
        and result.get("verified_boot") is True,
        "Verified hardware security required"
    )

    deadline = finished + TRUST_TTL_SECONDS
    lock = threading.Lock()
    consumed = False

    def verify_device_trust(
        *,
        terminal_id,
        public_key_der,
        nonce,
        evidence
    ):
        nonlocal consumed

        with lock:

            if consumed:
                return False

            # Every invocation consumes this local capability,
            # including malformed or mismatched invocations.
            consumed = True

            try:
                current = time.monotonic()

                if not finished <= current < deadline:
                    return False

                if policy_identity(policy) != identity:
                    return False

                actual, _ = evidence_binding(
                    terminal_id=terminal_id,
                    public_key_der=public_key_der,
                    nonce=nonce,
                    evidence=evidence
                )

                return hmac.compare_digest(
                    actual,
                    binding
                )

            except Exception:
                return False

    return verify_device_trust


def prepare_production_device_trust(
    *,
    terminal_id,
    public_key_der,
    nonce,
    evidence
):
    # Production policy currently returns disabled.
    return prepare_device_trust(
        policy=production_policy(),
        terminal_id=terminal_id,
        public_key_der=public_key_der,
        nonce=nonce,
        evidence=evidence
    )
