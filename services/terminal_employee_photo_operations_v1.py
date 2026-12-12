
'''Audited employee photo mutations for Windows ERP.'''

import os
import hashlib
import tempfile
import sqlite3
import msvcrt
from contextlib import contextmanager

from services.terminal_employee_photo_v1 import (
    EmployeePhotoStore,
    PhotoRejected,
    normalize_photo,
)

from services.terminal_employee_photo_audit_v1 import (
    EmployeePhotoAudit,
    PhotoAuditRejected,
)


class PhotoOperationRejected(PhotoRejected):
    pass


def photo_hash(data):
    if data is None:
        return None
    return hashlib.sha256(data).hexdigest()


class EmployeePhotoOperations:

    def __init__(self, instance_path):

        self.store = EmployeePhotoStore(instance_path)
        self.audit = EmployeePhotoAudit(instance_path)

    @contextmanager
    def _exclusive(self):

        path = self.store.directory / "photo_operations.lock"

        if path.is_symlink():
            raise PhotoOperationRejected(
                "Invalid photo operation lock"
            )

        with path.open("a+b") as stream:

            stream.seek(0, os.SEEK_END)

            if stream.tell() == 0:
                stream.write(b"\x00")
                stream.flush()

            stream.seek(0)

            try:
                msvcrt.locking(
                    stream.fileno(),
                    msvcrt.LK_NBLCK,
                    1
                )
            except OSError as exc:
                raise PhotoOperationRejected(
                    "Another photo operation is active"
                ) from exc

            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(
                    stream.fileno(),
                    msvcrt.LK_UNLCK,
                    1
                )


    # WCCR_PHOTO_AUDIT_RECOVERY_V1

    def _recover_pending_locked(self):

        pending = self.audit.pending()

        if not pending:
            return []

        if len(pending) != 1:
            raise PhotoOperationRejected(
                "Multiple unresolved photo operations. "
                "Administrator review required."
            )

        row = pending[0]

        operation = row[0]
        employee_id = row[2]
        action = row[3]
        old_hash = row[4]
        new_hash = row[5]

        self.audit._validate_hash(old_hash)
        self.audit._validate_hash(new_hash)

        if action == "UPLOAD":
            valid = (
                old_hash is None
                and new_hash is not None
            )

        elif action == "REPLACE":
            valid = (
                old_hash is not None
                and new_hash is not None
            )

        elif action == "DELETE":
            valid = (
                old_hash is not None
                and new_hash is None
            )

        else:
            valid = False

        if not valid:
            raise PhotoOperationRejected(
                "Invalid pending photo audit state"
            )

        current_hash = photo_hash(
            self.store.read(employee_id)
        )

        # Identical old/new hashes cannot prove whether
        # the interrupted replacement actually executed.

        if old_hash == new_hash:
            raise PhotoOperationRejected(
                "Ambiguous photo recovery. "
                "Administrator review required."
            )

        if current_hash == new_hash:

            self.audit.finish(operation, True)

            result = "COMMIT"

        elif current_hash == old_hash:

            self.audit.finish(operation, False)

            result = "FAILED"

        else:
            raise PhotoOperationRejected(
                "Photo recovery hash mismatch. "
                "Administrator review required."
            )

        if self.audit.pending():
            raise PhotoOperationRejected(
                "Photo recovery remains incomplete"
            )

        return [{
            "operation_id": operation,
            "employee_id": employee_id,
            "action": action,
            "result": result,
        }]

    def recover_pending(self):

        with self._exclusive():

            return self._recover_pending_locked()

    def _require_clean_journal(self):

        self._recover_pending_locked()

        if self.audit.pending():
            raise PhotoOperationRejected(
                "Photo audit recovery required"
            )

    def _write_normalized(self, employee_id, data):

        path = self.store._path(employee_id)

        fd, temporary = tempfile.mkstemp(
            prefix=".photo-operation-",
            suffix=".tmp",
            dir=str(self.store.directory)
        )

        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())

            os.replace(temporary, path)

        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _finish_failed(self, operation, employee_id, old):

        # A failed operation is marked FAILED only if
        # the original file state is still present.
        # Otherwise BEGIN remains pending for recovery.

        if self.store.read(employee_id) == old:
            self.audit.finish(operation, False)

    def save(self, actor_id, employee_id, raw):

        self.audit._validate_id(actor_id)
        self.store._path(employee_id)

        normalized = normalize_photo(raw)

        with self._exclusive():

            self._require_clean_journal()

            old = self.store.read(employee_id)

            action = (
                "UPLOAD" if old is None else "REPLACE"
            )

            operation = self.audit.begin(
                actor_id,
                employee_id,
                action,
                photo_hash(old),
                photo_hash(normalized)
            )

            try:
                self._write_normalized(
                    employee_id,
                    normalized
                )

                if self.store.read(employee_id) != normalized:
                    raise OSError(
                        "Stored photo verification failed"
                    )

            except Exception:
                self._finish_failed(
                    operation,
                    employee_id,
                    old
                )
                raise

            # A completion failure deliberately leaves
            # BEGIN pending. Do not report success.

            self.audit.finish(operation, True)

            return normalized

    def delete(self, actor_id, employee_id):

        self.audit._validate_id(actor_id)
        self.store._path(employee_id)

        with self._exclusive():

            self._require_clean_journal()

            old = self.store.read(employee_id)

            if old is None:
                return False

            operation = self.audit.begin(
                actor_id,
                employee_id,
                "DELETE",
                photo_hash(old),
                None
            )

            try:
                removed = self.store.delete(employee_id)

                if not removed:
                    raise OSError(
                        "Expected photo was not removed"
                    )

                if self.store.read(employee_id) is not None:
                    raise OSError(
                        "Photo deletion verification failed"
                    )

            except Exception:
                self._finish_failed(
                    operation,
                    employee_id,
                    old
                )
                raise

            self.audit.finish(operation, True)

            return True
