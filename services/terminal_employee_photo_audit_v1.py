
'''Persistent private employee photo operation journal.'''

import sqlite3
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing


class PhotoAuditRejected(ValueError):
    pass


class EmployeePhotoAudit:

    def __init__(self, instance_path):

        directory = (
            Path(instance_path).resolve()
            / "private_employee_photos_v1"
        )

        if not directory.is_dir() or directory.is_symlink():
            raise PhotoAuditRejected(
                "Private photo storage unavailable"
            )

        self.path = directory / "photo_audit_v1.sqlite3"

        if self.path.is_symlink():
            raise PhotoAuditRejected(
                "Invalid audit database path"
            )

    @staticmethod
    def _validate_id(value):

        if (
            type(value) is not int
            or value <= 0
            or value > 9223372036854775807
        ):
            raise PhotoAuditRejected("Invalid account ID")

    @staticmethod
    def _validate_hash(value):

        if value is not None and (
            not isinstance(value, str)
            or re.fullmatch(r"[0-9a-f]{64}", value) is None
        ):
            raise PhotoAuditRejected("Invalid photo hash")

    @staticmethod
    def _utc():

        return datetime.now(timezone.utc).isoformat(
            timespec="microseconds"
        )

    def _connect(self):

        if self.path.is_symlink():
            raise PhotoAuditRejected("Invalid audit path")

        connection = sqlite3.connect(
            str(self.path),
            timeout=5.0
        )

        try:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA synchronous=FULL")

            connection.execute(
                '''
                CREATE TABLE IF NOT EXISTS photo_audit_event (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL,
                    actor_id INTEGER NOT NULL,
                    employee_id INTEGER NOT NULL,
                    action TEXT NOT NULL CHECK (
                        action IN ('UPLOAD','REPLACE','DELETE')
                    ),
                    phase TEXT NOT NULL CHECK (
                        phase IN ('BEGIN','COMMIT','FAILED')
                    ),
                    old_sha256 TEXT,
                    new_sha256 TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(operation_id, phase)
                )
                '''
            )

            connection.execute(
                '''
                CREATE TRIGGER IF NOT EXISTS photo_audit_no_update
                BEFORE UPDATE ON photo_audit_event
                BEGIN
                    SELECT RAISE(ABORT, 'Audit is append-only');
                END
                '''
            )

            connection.execute(
                '''
                CREATE TRIGGER IF NOT EXISTS photo_audit_no_delete
                BEFORE DELETE ON photo_audit_event
                BEGIN
                    SELECT RAISE(ABORT, 'Audit is append-only');
                END
                '''
            )

            connection.commit()

            return connection

        except Exception:
            connection.close()
            raise

    def begin(
        self,
        actor_id,
        employee_id,
        action,
        old_sha256=None,
        new_sha256=None
    ):

        self._validate_id(actor_id)
        self._validate_id(employee_id)

        self._validate_hash(old_sha256)
        self._validate_hash(new_sha256)

        if action == "UPLOAD":
            valid = (
                old_sha256 is None
                and new_sha256 is not None
            )

        elif action == "REPLACE":
            valid = (
                old_sha256 is not None
                and new_sha256 is not None
            )

        elif action == "DELETE":
            valid = (
                old_sha256 is not None
                and new_sha256 is None
            )

        else:
            valid = False

        if not valid:
            raise PhotoAuditRejected(
                "Invalid audit operation"
            )

        operation_id = uuid.uuid4().hex

        with closing(self._connect()) as connection:
            with connection:

                connection.execute(
                    '''
                    INSERT INTO photo_audit_event (
                        operation_id,
                        actor_id,
                        employee_id,
                        action,
                        phase,
                        old_sha256,
                        new_sha256,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, 'BEGIN', ?, ?, ?)
                    ''',
                    (
                        operation_id,
                        actor_id,
                        employee_id,
                        action,
                        old_sha256,
                        new_sha256,
                        self._utc()
                    )
                )

        return operation_id

    def finish(self, operation_id, success):

        if (
            not isinstance(operation_id, str)
            or re.fullmatch(
                r"[0-9a-f]{32}", operation_id
            ) is None
            or type(success) is not bool
        ):
            raise PhotoAuditRejected(
                "Invalid audit completion"
            )

        phase = "COMMIT" if success else "FAILED"

        with closing(self._connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                rows = connection.execute(
                    '''
                    SELECT actor_id,
                           employee_id,
                           action,
                           phase,
                           old_sha256,
                           new_sha256
                    FROM photo_audit_event
                    WHERE operation_id=?
                    ORDER BY id
                    ''',
                    (operation_id,)
                ).fetchall()

                if len(rows) != 1 or rows[0][3] != "BEGIN":
                    raise PhotoAuditRejected(
                        "Unknown or completed operation"
                    )

                actor, employee, action, _, old, new = rows[0]

                connection.execute(
                    '''
                    INSERT INTO photo_audit_event (
                        operation_id,
                        actor_id,
                        employee_id,
                        action,
                        phase,
                        old_sha256,
                        new_sha256,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        operation_id,
                        actor,
                        employee,
                        action,
                        phase,
                        old,
                        new,
                        self._utc()
                    )
                )

    def pending(self):

        if not self.path.exists():
            return []

        with closing(self._connect()) as connection:

            return connection.execute(
                '''
                SELECT operation_id,
                       actor_id,
                       employee_id,
                       action,
                       old_sha256,
                       new_sha256,
                       created_at
                FROM photo_audit_event AS event
                WHERE phase='BEGIN'
                  AND NOT EXISTS (
                    SELECT 1
                    FROM photo_audit_event AS completion
                    WHERE completion.operation_id =
                          event.operation_id
                      AND completion.phase IN (
                          'COMMIT','FAILED'
                      )
                  )
                ORDER BY id
                '''
            ).fetchall()
