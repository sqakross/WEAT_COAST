"""Atomic enrollment intent reservation.

Internal service only. Context must originate from
GuardedTerminalSessionAuthorization.
"""

import secrets
from contextlib import contextmanager

from services.terminal_enrollment_intent_v1 import (
    EnrollmentIntentService,
    require_transaction,
)

from services.terminal_enrollment_binding_v1 import (
    EnrollmentRuntimeBinding,
)


class UnifiedEnrollmentService:

    MIN_SESSION_REMAINING = 420

    def __init__(
        self,
        connection,
        authorize,
        validate_evidence,
        *,
        clock=None
    ):
        self.db = connection

        self.intents = EnrollmentIntentService(
            connection,
            authorize
        )

        self.binding = EnrollmentRuntimeBinding(
            connection,
            authorize,
            validate_evidence,
            clock=clock
        )

    @contextmanager
    def atomic(self):
        require_transaction(self.db)

        name = "unified_" + secrets.token_hex(12)

        self.db.execute("SAVEPOINT " + name)

        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK TO " + name)
            self.db.execute("RELEASE " + name)
            raise
        else:
            self.db.execute("RELEASE " + name)

    def reserve_next(self, context, physical_inventory):

        require_transaction(self.db)

        with self.atomic():

            now, expires = self.binding._session(
                context
            )

            terminal_id = context["terminal_id"]

            intent = self.intents.queued_for_terminal(
                terminal_id
            )

            if intent is None:
                return None

            if expires - now < self.MIN_SESSION_REMAINING:
                raise ValueError(
                    "Session renewal required before enrollment"
                )

            result = self.binding.reserve(
                intent["actor_id"],
                intent["user_id"],
                intent["finger_slot"],
                intent["reason"],
                context,
                physical_inventory
            )

            row = self.db.execute(
                """
                SELECT b.binding_id,
                       b.fingerprint_id,
                       b.nonce,
                       b.expires_at
                FROM wccr_terminal_enrollment_binding_v1 b
                JOIN wccr_terminal_fingerprint_v1 f
                    ON f.id=b.binding_id
                WHERE b.terminal_id=?
                  AND b.user_id=?
                  AND b.actor_id=?
                  AND b.finger_slot=?
                  AND b.session_id=?
                  AND b.key_id=?
                  AND b.scanner_uid=?
                  AND f.state='pending'
                """,
                (
                    terminal_id,
                    intent["user_id"],
                    intent["actor_id"],
                    intent["finger_slot"],
                    context["session_id"],
                    context["key_id"],
                    context["scanner_uid"]
                )
            ).fetchall()

            if len(row) != 1:
                raise RuntimeError(
                    "Unique runtime binding required"
                )

            binding_id, fingerprint_id, nonce, deadline = row[0]

            cursor = self.db.execute(
                """
                UPDATE wccr_terminal_enrollment_intent_v1
                SET state='reserved',
                    binding_id=?,
                    updated_at=strftime(
                        '%Y-%m-%dT%H:%M:%fZ','now'
                    )
                WHERE id=?
                  AND terminal_id=?
                  AND state='queued'
                  AND binding_id IS NULL
                """,
                (
                    binding_id,
                    intent["intent_id"],
                    terminal_id
                )
            )

            if cursor.rowcount != 1:
                raise RuntimeError(
                    "Enrollment intent changed"
                )

            return {
                "intent_id": intent["intent_id"],
                "binding_id": binding_id,
                "terminal_id": terminal_id,
                "user_id": intent["user_id"],
                "finger_slot": intent["finger_slot"],
                "fingerprint_id": fingerprint_id,
                "nonce": nonce,
                "expires_at": deadline,
                "state": "reserved"
            }