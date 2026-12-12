"""Enrollment adapter for an existing secure transaction.

The caller owns the outer transaction and must supply trusted
server-side authorization and scanner evidence validation.

No independent connection, commit, or outer rollback.
"""

from contextlib import contextmanager
import sqlite3
import uuid

from services.terminal_transaction_v1 import (
    TerminalTransactionService,
)


class EnrollmentTransactionAdapter(TerminalTransactionService):

    @contextmanager
    def transaction(self):

        if not isinstance(self.db, sqlite3.Connection):
            raise TypeError("SQLite connection required")

        if not self.db.in_transaction:
            raise RuntimeError(
                "Active trusted transaction required"
            )

        if self.db.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1:
            raise RuntimeError("Foreign keys required")

        name = "wccr_enroll_" + uuid.uuid4().hex

        self.db.execute("SAVEPOINT " + name)

        try:
            yield

            if not self.db.in_transaction:
                raise RuntimeError(
                    "Outer transaction lost"
                )

        except BaseException:
            if self.db.in_transaction:
                self.db.execute(
                    "ROLLBACK TO SAVEPOINT " + name
                )
                self.db.execute(
                    "RELEASE SAVEPOINT " + name
                )
            raise

        else:
            self.db.execute(
                "RELEASE SAVEPOINT " + name
            )
