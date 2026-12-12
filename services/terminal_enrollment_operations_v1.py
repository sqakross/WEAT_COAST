"""WCCR enrollment operations.

Internal service for trusted administrative and authenticated
terminal request handlers.

This module does not authenticate HTTP requests.
Terminal identity must originate from verified session context.
Physical scanner evidence must be validated by the caller's
production evidence verifier.
"""

import time

from services.terminal_enrollment_jobs_v1 import (
    EnrollmentJobService,
)

from services.terminal_enrollment_transaction_v1 import (
    EnrollmentTransactionAdapter,
)


ENROLLMENT_TTL = 300


class EnrollmentRejected(ValueError):
    pass


class EnrollmentOperations:

    def __init__(
        self,
        connection,
        authorize,
        validate_evidence,
        *,
        clock=None
    ):

        if not callable(validate_evidence):
            raise TypeError("Evidence verifier required")

        self.db = connection
        self.authorize = authorize
        self.validate_evidence = validate_evidence
        self.clock = time.time if clock is None else clock

        self.jobs = EnrollmentJobService(
            connection, authorize
        )

        self.transactions = EnrollmentTransactionAdapter(
            connection,
            authorize,
            validate_evidence
        )

    def _record(self, terminal_id, binding_id):

        self.jobs.require_transaction()

        self.jobs.require_id(terminal_id)
        self.jobs.require_id(binding_id)

        row = self.db.execute(
            """
            SELECT
                id,
                terminal_id,
                user_id,
                fingerprint_id,
                finger_slot,
                state,
                created_by,
                CAST(strftime('%s', created_at) AS INTEGER)
            FROM wccr_terminal_fingerprint_v1
            WHERE id=? AND terminal_id=?
            """,
            (binding_id, terminal_id)
        ).fetchone()

        if row is None:
            raise EnrollmentRejected(
                "Enrollment unavailable"
            )

        return {
            "binding_id": row[0],
            "terminal_id": row[1],
            "user_id": row[2],
            "fingerprint_id": row[3],
            "finger_slot": row[4],
            "state": row[5],
            "actor": row[6],
            "created_at": row[7]
        }

    def _expiry(self, record):

        created = record["created_at"]
        now = int(self.clock())

        if (
            type(created) is not int
            or created <= 0
            or now < created
            or now >= created + ENROLLMENT_TTL
        ):
            raise EnrollmentRejected(
                "Enrollment expired or unavailable"
            )

        return created + ENROLLMENT_TTL

    def create(
        self,
        actor,
        terminal_id,
        user_id,
        slot,
        reason
    ):

        with self.transactions.transaction():

            job = self.jobs.create(
                actor,
                terminal_id,
                user_id,
                slot,
                reason
            )

            record = self._record(
                terminal_id,
                job["binding_id"]
            )

            job["expires_at"] = self._expiry(record)

            return job

    def get(self, terminal_id):

        job = self.jobs.pending_for_terminal(
            terminal_id
        )

        if job is None:
            return None

        record = self._record(
            terminal_id,
            job["binding_id"]
        )

        try:
            job["expires_at"] = self._expiry(record)

        except EnrollmentRejected:
            return None

        return job

    def confirm(
        self,
        terminal_id,
        binding_id,
        fingerprint_id,
        evidence
    ):

        self.jobs.require_id(fingerprint_id)

        with self.transactions.transaction():

            record = self._record(
                terminal_id, binding_id
            )

            self._expiry(record)

            if record["state"] != "pending":
                raise EnrollmentRejected(
                    "Enrollment is not pending"
                )

            if record["fingerprint_id"] != fingerprint_id:
                raise EnrollmentRejected(
                    "Fingerprint ID mismatch"
                )

            job = self.get(terminal_id)

            if (
                job is None
                or job["binding_id"] != binding_id
            ):
                raise EnrollmentRejected(
                    "Enrollment unavailable"
                )

            result = self.transactions.confirm(
                record["actor"],
                binding_id,
                evidence,
                "Verified terminal enrollment"
            )

            if result["state"] != "active":
                raise RuntimeError(
                    "Enrollment confirmation failed"
                )

            return {
                "binding_id": binding_id,
                "fingerprint_id": fingerprint_id,
                "user_id": record["user_id"],
                "state": "active"
            }

    def require_recovery(
        self,
        actor,
        terminal_id,
        binding_id,
        reason
    ):

        self.jobs.require_id(actor)

        with self.transactions.transaction():

            record = self._record(
                terminal_id, binding_id
            )

            if record["state"] != "pending":
                raise EnrollmentRejected(
                    "Enrollment is not pending"
                )

            result = self.transactions.require_recovery(
                actor,
                binding_id,
                reason
            )

            if result["state"] != "recovery_required":
                raise RuntimeError(
                    "Recovery transition failed"
                )

            return {
                "binding_id": binding_id,
                "state": "recovery_required"
            }
