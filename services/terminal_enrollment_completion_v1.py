"""Atomic enrollment completion and recovery.

Internal service only.
Requires authenticated guarded terminal context.
"""

import hmac

from services.terminal_enrollment_unified_v1 import (
    UnifiedEnrollmentService,
)

from services.terminal_enrollment_payload_v1 import (
    RECOVERY_REASONS,
)

from services.terminal_enrollment_intent_v1 import (
    require_transaction,
    utc_now,
)


class UnifiedEnrollmentCompletion(
    UnifiedEnrollmentService
):

    def _reserved_intent(
        self, context, binding_id, nonce
    ):
        require_transaction(self.db)

        if type(binding_id) is not int or binding_id <= 0:
            raise ValueError("Invalid binding identity")

        if (
            type(nonce) is not str
            or len(nonce) != 64
            or not nonce.isascii()
        ):
            raise ValueError("Invalid enrollment nonce")

        self.binding._session(context)

        row = self.db.execute(
            """
            SELECT
                i.id,
                i.actor_id,
                i.user_id,
                i.finger_slot,
                b.key_id,
                b.session_id,
                b.scanner_uid,
                b.nonce,
                b.fingerprint_id
            FROM wccr_terminal_enrollment_intent_v1 i
            JOIN wccr_terminal_enrollment_binding_v1 b
                ON b.binding_id=i.binding_id
            JOIN wccr_terminal_fingerprint_v1 f
                ON f.id=b.binding_id
            WHERE i.binding_id=?
              AND i.terminal_id=?
              AND i.state='reserved'
              AND b.terminal_id=i.terminal_id
              AND b.actor_id=i.actor_id
              AND b.user_id=i.user_id
              AND b.finger_slot=i.finger_slot
              AND f.terminal_id=i.terminal_id
              AND f.user_id=i.user_id
              AND f.created_by=i.actor_id
              AND f.finger_slot=i.finger_slot
              AND f.fingerprint_id=b.fingerprint_id
              AND f.state='pending'
            """,
            (
                binding_id,
                context["terminal_id"]
            )
        ).fetchone()

        if row is None:
            raise PermissionError(
                "Enrollment reservation unavailable"
            )

        if (
            row[4] != context["key_id"]
            or row[6] != context["scanner_uid"]
            or not hmac.compare_digest(row[7], nonce)
        ):
            raise PermissionError(
                "Enrollment identity mismatch"
            )

        return {
            "intent_id": row[0],
            "actor_id": row[1],
            "user_id": row[2],
            "finger_slot": row[3],
            "session_id": row[5],
            "fingerprint_id": row[8]
        }

    def _transition(
        self, intent_id, binding_id, state
    ):
        cursor = self.db.execute(
            """
            UPDATE wccr_terminal_enrollment_intent_v1
            SET state=?, updated_at=?
            WHERE id=?
              AND binding_id=?
              AND state='reserved'
            """,
            (
                state,
                utc_now(),
                intent_id,
                binding_id
            )
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Enrollment intent transition failed"
            )

    def confirm(
        self,
        context,
        binding_id,
        nonce,
        fingerprint_id,
        evidence
    ):
        with self.atomic():

            intent = self._reserved_intent(
                context, binding_id, nonce
            )

            if intent["session_id"] != context["session_id"]:
                raise PermissionError(
                    "Confirmation session mismatch"
                )

            if (
                type(fingerprint_id) is not int
                or fingerprint_id != intent["fingerprint_id"]
            ):
                raise ValueError(
                    "Fingerprint identity mismatch"
                )

            result = self.binding.confirm(
                context,
                binding_id,
                nonce,
                fingerprint_id,
                evidence
            )

            if (
                result.get("state") != "active"
                or result.get("binding_id") != binding_id
                or result.get("user_id") != intent["user_id"]
                or result.get("fingerprint_id") != fingerprint_id
            ):
                raise RuntimeError(
                    "Invalid confirmation result"
                )

            self._transition(
                intent["intent_id"],
                binding_id,
                "completed"
            )

            return {
                **result,
                "intent_id": intent["intent_id"],
                "intent_state": "completed"
            }

    def require_recovery(
        self,
        context,
        binding_id,
        nonce,
        reason
    ):
        if (
            type(reason) is not str
            or reason not in RECOVERY_REASONS
        ):
            raise ValueError("Invalid recovery reason")

        with self.atomic():

            intent = self._reserved_intent(
                context, binding_id, nonce
            )

            # Recovery may use a renewed authenticated
            # session, but never another key or scanner.
            # The original administrator remains the actor.

            result = self.binding.ops.require_recovery(
                intent["actor_id"],
                context["terminal_id"],
                binding_id,
                reason
            )

            if (
                result.get("state") != "recovery_required"
                or result.get("binding_id") != binding_id
            ):
                raise RuntimeError(
                    "Invalid recovery result"
                )

            self._transition(
                intent["intent_id"],
                binding_id,
                "recovery_required"
            )

            return {
                **result,
                "intent_id": intent["intent_id"],
                "intent_state": "recovery_required"
            }