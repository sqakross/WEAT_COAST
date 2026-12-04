
"""WCCR secure terminal activation coordinator V1.

Staged server component. No HTTP routes.

Production trust is disabled until explicitly configured.

The coordinator performs a short transactional preflight,
releases the write lock, verifies device attestation,
then delegates atomic completion to the existing engine.

The connection and authorization callback must be supplied
by trusted server code, never by the Android client.
"""

import hmac

from services.terminal_activation_v1 import (
    TerminalActivationService,
    ActivationRejected,
    canonical_uuid,
    valid_code,
    activation_message,
    MAX_ATTEMPTS,
)

from services.terminal_device_trust_v1 import (
    TerminalTrustPolicy,
    production_policy,
    normalize_evidence,
)

from services.terminal_activation_trust_bridge_v1 import (
    prepare_device_trust,
)

from mobile_api.device_crypto_v2 import (
    verify_p256_signature,
)


def deny_device_trust(**kwargs):
    return False


class TerminalActivationCoordinator:

    def __init__(
        self,
        conn,
        *,
        server_secret,
        authorize,
        clock=None
    ):

        self.engine = TerminalActivationService(
            conn,
            server_secret=server_secret,
            authorize=authorize,
            verify_device_trust=deny_device_trust,
            clock=clock
        )

        self.conn = conn
        self.secret = server_secret
        self.authorize = authorize
        self.clock = clock

    def complete(
        self,
        *,
        activation_id,
        code,
        terminal_uid,
        scanner_uid,
        public_key_der,
        signature_der,
        trust_evidence
    ):

        return self._complete_with_policy(
            policy=production_policy(),
            activation_id=activation_id,
            code=code,
            terminal_uid=terminal_uid,
            scanner_uid=scanner_uid,
            public_key_der=public_key_der,
            signature_der=signature_der,
            trust_evidence=trust_evidence
        )

    def _complete_with_policy(
        self,
        *,
        policy,
        activation_id,
        code,
        terminal_uid,
        scanner_uid,
        public_key_der,
        signature_der,
        trust_evidence
    ):

        if (
            type(policy) is not TerminalTrustPolicy
            or policy.enabled is not True
        ):
            raise ActivationRejected(
                "Production device trust disabled"
            )

        if self.conn.in_transaction:
            raise RuntimeError(
                "Activation requires transaction-free connection"
            )

        canonical_uuid(activation_id)

        if not valid_code(code):
            raise ActivationRejected(
                "Invalid activation code"
            )

        if (
            type(public_key_der) is not bytes
            or not 1 <= len(public_key_der) <= 512
            or type(signature_der) is not bytes
            or not 1 <= len(signature_der) <= 256
        ):
            raise ActivationRejected(
                "Invalid device proof format"
            )

        chain = normalize_evidence(trust_evidence)

        frozen_evidence = {
            "chain_der": chain
        }

        rejection = None

        # Phase 1: short transactional preflight.
        # Incorrect codes must increment attempts atomically.

        with self.engine.transaction():

            row = self.conn.execute(
                """
                SELECT terminal_id,
                       actor_user_id,
                       code_hash,
                       nonce,
                       expires_at,
                       attempts,
                       state
                FROM wccr_terminal_activation_v1
                WHERE activation_id=?
                """,
                (activation_id,)
            ).fetchone()

            if row is None:
                raise ActivationRejected(
                    "Activation unavailable"
                )

            (
                terminal_id,
                actor_id,
                expected_hash,
                nonce,
                expires_at,
                attempts,
                state
            ) = row

            if state != "pending":
                raise ActivationRejected(
                    "Activation unavailable"
                )

            now = self.engine.now()

            if now >= expires_at:

                self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET state='expired'
                    WHERE activation_id=?
                      AND state='pending'
                    """,
                    (activation_id,)
                )

                rejection = "Activation expired"

            elif attempts >= MAX_ATTEMPTS:

                self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET state='locked'
                    WHERE activation_id=?
                      AND state='pending'
                    """,
                    (activation_id,)
                )

                rejection = "Activation unavailable"

            elif not hmac.compare_digest(
                expected_hash,
                self.engine.code_hash(
                    activation_id,
                    code
                )
            ):

                attempts += 1

                next_state = (
                    "locked"
                    if attempts >= MAX_ATTEMPTS
                    else "pending"
                )

                self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET attempts=?,state=?
                    WHERE activation_id=?
                      AND state='pending'
                    """,
                    (
                        attempts,
                        next_state,
                        activation_id
                    )
                )

                rejection = "Activation rejected"

            else:

                self.engine.permission(
                    actor_id,
                    terminal_id
                )

                (
                    expected_uid,
                    expected_scanner,
                    enabled
                ) = self.engine.terminal(
                    terminal_id
                )

                if (
                    enabled
                    or terminal_uid != expected_uid
                    or scanner_uid != expected_scanner
                ):
                    raise ActivationRejected(
                        "Terminal identity mismatch"
                    )

                existing = self.conn.execute(
                    """
                    SELECT 1
                    FROM wccr_terminal_device_keys_v1
                    WHERE terminal_id=?
                      AND status='active'
                    """,
                    (terminal_id,)
                ).fetchone()

                if existing:
                    raise ActivationRejected(
                        "Existing device must be managed first"
                    )

                try:

                    message = activation_message(
                        activation_id,
                        terminal_uid,
                        scanner_uid,
                        nonce,
                        public_key_der
                    )

                    verified = verify_p256_signature(
                        public_key_der,
                        message,
                        signature_der
                    )

                except Exception as exc:

                    raise ActivationRejected(
                        "Invalid device proof"
                    ) from exc

                if verified is not True:
                    raise ActivationRejected(
                        "Invalid device signature"
                    )

        # Raise only after committing failed-attempt counters
        # or expiration state.

        if rejection is not None:
            raise ActivationRejected(rejection)

        # Phase 2: network attestation without SQLite write lock.

        if self.conn.in_transaction:
            raise RuntimeError(
                "Unexpected transaction before attestation"
            )

        callback = prepare_device_trust(
            policy=policy,
            terminal_id=terminal_id,
            public_key_der=public_key_der,
            nonce=nonce,
            evidence=frozen_evidence
        )

        if self.conn.in_transaction:
            raise RuntimeError(
                "Unexpected transaction after attestation"
            )

        # Phase 3: existing engine rechecks all critical state
        # and atomically consumes the activation challenge.

        engine = TerminalActivationService(
            self.conn,
            server_secret=self.secret,
            authorize=self.authorize,
            verify_device_trust=callback,
            clock=self.clock
        )

        return engine.complete(
            activation_id=activation_id,
            code=code,
            terminal_uid=terminal_uid,
            scanner_uid=scanner_uid,
            public_key_der=public_key_der,
            signature_der=signature_der,
            trust_evidence=frozen_evidence
        )
