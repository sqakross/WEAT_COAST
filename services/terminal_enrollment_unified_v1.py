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

                from services.terminal_enrollment_allocator_v1 import (
                    validate_inventory,
                )

                occupied = validate_inventory(
                    physical_inventory
                )

                rows = self.db.execute(
                    '''
                    SELECT i.id,
                           i.binding_id,
                           i.user_id,
                           i.actor_id,
                           i.finger_slot,
                           b.fingerprint_id,
                           b.nonce,
                           b.expires_at,
                           b.session_id,
                           b.key_id,
                           b.scanner_uid
                    FROM wccr_terminal_enrollment_intent_v1 i
                    JOIN wccr_terminal_enrollment_binding_v1 b
                      ON b.binding_id=i.binding_id
                    JOIN wccr_terminal_fingerprint_v1 f
                      ON f.id=i.binding_id
                    WHERE i.terminal_id=?
                      AND i.state='reserved'
                      AND b.terminal_id=i.terminal_id
                      AND b.user_id=i.user_id
                      AND b.actor_id=i.actor_id
                      AND b.finger_slot=i.finger_slot
                      AND f.terminal_id=i.terminal_id
                      AND f.user_id=i.user_id
                      AND f.created_by=i.actor_id
                      AND f.finger_slot=i.finger_slot
                      AND f.fingerprint_id=b.fingerprint_id
                      AND f.state='pending'
                    ''',
                    (terminal_id,)
                ).fetchall()

                if not rows:

                    blocked = self.db.execute(
                        '''
                        SELECT 1
                        FROM wccr_terminal_enrollment_intent_v1
                        WHERE terminal_id=?
                          AND state IN (
                              'reserved',
                              'recovery_required'
                          )
                        ''',
                        (terminal_id,)
                    ).fetchone()

                    if blocked is not None:

                        # WCCR_EXISTING_RECOVERY_IDENTITY_V1

                        recovery_rows = self.db.execute(
                            '''
                            SELECT i.id,
                                   i.binding_id,
                                   i.user_id,
                                   i.finger_slot,
                                   b.fingerprint_id,
                                   b.key_id,
                                   b.scanner_uid
                            FROM wccr_terminal_enrollment_intent_v1 i
                            JOIN wccr_terminal_enrollment_binding_v1 b
                              ON b.binding_id=i.binding_id
                            JOIN wccr_terminal_fingerprint_v1 f
                              ON f.id=i.binding_id
                            WHERE i.terminal_id=?
                              AND i.state='recovery_required'
                              AND f.state='recovery_required'
                              AND b.terminal_id=i.terminal_id
                              AND b.user_id=i.user_id
                              AND b.actor_id=i.actor_id
                              AND b.finger_slot=i.finger_slot
                              AND f.terminal_id=i.terminal_id
                              AND f.user_id=i.user_id
                              AND f.created_by=i.actor_id
                              AND f.finger_slot=i.finger_slot
                              AND f.fingerprint_id=b.fingerprint_id
                            ''',
                            (terminal_id,)
                        ).fetchall()

                        if len(recovery_rows) != 1:
                            raise PermissionError(
                                "Enrollment requires recovery"
                            )

                        (
                            recovery_intent,
                            recovery_binding,
                            recovery_user,
                            recovery_slot,
                            recovery_fingerprint,
                            recovery_key,
                            recovery_scanner
                        ) = recovery_rows[0]

                        if (
                            recovery_key != context["key_id"]
                            or recovery_scanner != context["scanner_uid"]
                        ):
                            raise PermissionError(
                                "Recovery identity mismatch"
                            )

                        if (
                            type(recovery_intent) is not int
                            or recovery_intent <= 0
                            or type(recovery_binding) is not int
                            or recovery_binding <= 0
                            or type(recovery_user) is not int
                            or recovery_user <= 0
                            or type(recovery_slot) is not int
                            or recovery_slot not in (1, 2)
                            or type(recovery_fingerprint) is not int
                            or not 1 <= recovery_fingerprint <= 65534
                        ):
                            raise PermissionError(
                                "Invalid recovery identity"
                            )

                        return {
                            "intent_id": recovery_intent,
                            "binding_id": recovery_binding,
                            "terminal_id": terminal_id,
                            "user_id": recovery_user,
                            "finger_slot": recovery_slot,
                            "fingerprint_id": recovery_fingerprint,
                            "state": "recovery_required"
                        }

                    return None

                if len(rows) != 1:
                    raise RuntimeError(
                        "Unique reservation required"
                    )

                (
                    intent_id,
                    binding_id,
                    user_id,
                    actor_id,
                    finger_slot,
                    fingerprint_id,
                    nonce,
                    deadline,
                    session_id,
                    key_id,
                    scanner_uid
                ) = rows[0]

                if (
                    key_id != context["key_id"]
                    or scanner_uid != context["scanner_uid"]
                ):
                    raise PermissionError(
                        "Reservation identity mismatch"
                    )

                if (
                    session_id != context["session_id"]
                    or deadline <= now
                    or fingerprint_id in occupied
                ):

                    recovery = getattr(
                        self,
                        "require_recovery",
                        None
                    )

                    if not callable(recovery):
                        raise PermissionError(
                            "Enrollment requires recovery"
                        )

                    reason = (
                        "scanner_id_occupied"
                        if fingerprint_id in occupied
                        else "enrollment_interrupted"
                    )

                    result = recovery(
                        context,
                        binding_id,
                        nonce,
                        reason
                    )

                    if result.get("state") != "recovery_required":
                        raise RuntimeError(
                            "Recovery transition failed"
                        )

                    return {
                        "intent_id": intent_id,
                        "binding_id": binding_id,
                        "terminal_id": terminal_id,
                        "user_id": user_id,
                        "finger_slot": finger_slot,
                        "fingerprint_id": fingerprint_id,
                        "state": "recovery_required"
                    }

                # Revalidate the original reservation and
                # existing ERP permissions before returning it.

                verified_job = self.binding.get(
                    context,
                    binding_id,
                    nonce
                )

                return {
                    "intent_id": intent_id,
                    "binding_id": binding_id,
                    "terminal_id": terminal_id,
                    "user_id": user_id,
                    "finger_slot": finger_slot,
                    "fingerprint_id": fingerprint_id,
                    "nonce": nonce,
                    "expires_at": deadline,
                    # WCCR_ENROLLMENT_EMPLOYEE_NAME_V1
                    "employee_name": (
                        verified_job.get("employee_name", "")
                    ),
                    "state": "reserved"
                }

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
                # WCCR_ENROLLMENT_EMPLOYEE_NAME_V1
                "employee_name": (
                    result.get("employee_name", "")
                ),
                "state": "reserved"
            }