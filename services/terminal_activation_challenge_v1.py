
"""WCCR secure terminal activation challenge lookup V1.

No HTTP routes. No network requests.

Challenge retrieval uses the existing activation code,
server-owned nonce and shared persistent attempt counter.

A returned challenge is not an activated terminal and
does not authorize attendance operations.

Production entry point remains fail-closed until an
approved terminal APK trust policy is configured.
"""

import hmac

from services.terminal_activation_v1 import (
    TerminalActivationService,
    ActivationRejected,
    MAX_ATTEMPTS,
    canonical_uuid
)

from services.terminal_activation_gateway_v1 import (
    parse_challenge_request,
    terminal_identity,
    scanner_identity,
    GatewayRejected
)

from services.terminal_activation_persistent_guard_v1 import (
    PersistentActivationGuard
)

from services.terminal_device_trust_v1 import (
    TerminalTrustPolicy,
    production_policy
)

REJECTION_MESSAGE = "Activation unavailable"


class ChallengeRejected(ValueError):
    pass


def reject():

    raise ChallengeRejected(
        REJECTION_MESSAGE
    )


def deny_device_trust(**kwargs):

    return False


class TerminalChallengeService:

    def __init__(
        self,
        conn,
        *,
        server_secret,
        authorize,
        guard,
        clock=None
    ):

        if type(guard) is not PersistentActivationGuard:

            raise TypeError(
                "Persistent activation guard required"
            )

        self.conn = conn
        self.guard = guard

        self.engine = TerminalActivationService(
            conn,
            server_secret=server_secret,
            authorize=authorize,
            verify_device_trust=deny_device_trust,
            clock=clock
        )

    def lookup(self, *, peer_ip, raw):

        return self._lookup_with_policy(
            peer_ip=peer_ip,
            raw=raw,
            policy=production_policy()
        )

    def _lookup_with_policy(
        self,
        *,
        peer_ip,
        raw,
        policy
    ):

        # Private entry point for isolated integration tests.
        # Never accept a policy from HTTP request data.

        if (
            type(policy) is not TerminalTrustPolicy
            or policy.enabled is not True
        ):

            reject()

        if self.conn.in_transaction:

            raise RuntimeError(
                "Challenge requires transaction-free connection"
            )

        # Count the peer before parsing the request.
        # Malformed requests cannot bypass peer admission.

        self.guard.admit_peer(
            peer_ip=peer_ip
        )

        try:

            request = parse_challenge_request(raw)

        except GatewayRejected:

            reject()

        uid = request["terminal_uid"]
        code = request["code"]

        self.guard.admit_terminal(
            terminal_uid=uid
        )

        result = None

        with self.engine.transaction():

            row = self.conn.execute(
                """
                SELECT
                    a.activation_id,
                    a.terminal_id,
                    a.actor_user_id,
                    a.code_hash,
                    a.nonce,
                    a.expires_at,
                    a.attempts,
                    t.terminal_uid,
                    t.scanner_uid,
                    t.enabled
                FROM wccr_terminal_activation_v1 AS a
                JOIN wccr_terminals_v1 AS t
                    ON t.id=a.terminal_id
                WHERE t.terminal_uid=?
                  AND a.state='pending'
                LIMIT 2
                """,
                (uid,)
            ).fetchall()

            if len(row) != 1:

                # Perform an HMAC comparison even when
                # no matching pending activation exists.

                dummy = self.engine.code_hash(
                    "00000000-0000-4000-8000-000000000000",
                    code
                )

                hmac.compare_digest(
                    dummy,
                    bytes(32)
                )

            else:

                (
                    activation_id,
                    terminal_id,
                    actor_id,
                    saved_hash,
                    nonce,
                    expires_at,
                    attempts,
                    terminal_uid,
                    scanner_uid,
                    enabled
                ) = row[0]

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

                elif (
                    type(attempts) is not int
                    or not 0 <= attempts < MAX_ATTEMPTS
                    or type(saved_hash) is not bytes
                    or len(saved_hash) != 32
                    or type(nonce) is not bytes
                    or len(nonce) != 32
                    or enabled != 0
                ):

                    pass

                else:

                    authorized = False

                    try:

                        self.engine.permission(
                            actor_id,
                            terminal_id
                        )

                        authorized = True

                    except (
                        PermissionError,
                        ActivationRejected
                    ):

                        pass

                    active_key = self.conn.execute(
                        """
                        SELECT 1
                        FROM wccr_terminal_device_keys_v1
                        WHERE terminal_id=?
                          AND status='active'
                        """,
                        (terminal_id,)
                    ).fetchone()

                    if authorized and active_key is None:

                        candidate_hash = (
                            self.engine.code_hash(
                                activation_id,
                                code
                            )
                        )

                        if not hmac.compare_digest(
                            saved_hash,
                            candidate_hash
                        ):

                            next_attempt = attempts + 1

                            next_state = (
                                "locked"
                                if next_attempt >= MAX_ATTEMPTS
                                else "pending"
                            )

                            updated = self.conn.execute(
                                """
                                UPDATE
                                    wccr_terminal_activation_v1
                                SET attempts=?,state=?
                                WHERE activation_id=?
                                  AND state='pending'
                                  AND attempts=?
                                """,
                                (
                                    next_attempt,
                                    next_state,
                                    activation_id,
                                    attempts
                                )
                            )

                            if updated.rowcount != 1:

                                raise RuntimeError(
                                    "Activation attempt conflict"
                                )

                        else:

                            try:

                                canonical_uuid(
                                    activation_id
                                )

                                terminal_identity(
                                    terminal_uid
                                )

                                scanner_identity(
                                    scanner_uid
                                )

                            except (
                                ActivationRejected,
                                GatewayRejected
                            ):

                                pass

                            else:

                                result = {
                                    "activation_id":
                                        activation_id,
                                    "terminal_uid":
                                        terminal_uid,
                                    "scanner_uid":
                                        scanner_uid,
                                    "nonce_hex":
                                        nonce.hex(),
                                    "expires_at":
                                        expires_at
                                }

        # Rejection occurs after transaction commit,
        # so failed attempts and expiration persist.

        if result is None:

            reject()

        return result
