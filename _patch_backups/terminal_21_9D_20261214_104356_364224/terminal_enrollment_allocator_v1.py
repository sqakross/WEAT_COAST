"""WCCR safe enrollment ID selection.

Selection only. Does not authorize enrollment or mutate
the physical scanner.

The inventory must originate from a verified terminal
request and be checked again before physical enrollment.
"""

import sqlite3

from services.terminal_slot_allocator_v2 import reserve_slot_id

from services.terminal_enrollment_transaction_v1 import (
    EnrollmentTransactionAdapter,
)


class ScannerInventoryRejected(ValueError):
    pass


def validate_id(value):

    if (
        type(value) is not int
        or not 1 <= value <= 65534
    ):
        raise ScannerInventoryRejected(
            "Invalid fingerprint ID"
        )

    return value


def validate_inventory(inventory):

    if type(inventory) not in (list, tuple):
        raise ScannerInventoryRejected(
            "Complete scanner inventory required"
        )

    if len(inventory) > 65534:
        raise ScannerInventoryRejected(
            "Scanner inventory too large"
        )

    occupied = set()

    for value in inventory:

        value = validate_id(value)

        if value in occupied:
            raise ScannerInventoryRejected(
                "Duplicate scanner fingerprint ID"
            )

        occupied.add(value)

    return frozenset(occupied)


def select_free_id(
    connection,
    terminal_id,
    physical_inventory,
    *,
    reserved_ids=()
):

    if not isinstance(
        connection, sqlite3.Connection
    ):
        raise TypeError(
            "SQLite connection required"
        )

    if not connection.in_transaction:
        raise RuntimeError(
            "Active transaction required"
        )

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError(
            "Foreign keys required"
        )

    if (
        type(terminal_id) is not int
        or terminal_id <= 0
    ):
        raise ScannerInventoryRejected(
            "Invalid terminal identity"
        )

    terminal = connection.execute(
        """
        SELECT enabled
        FROM wccr_terminals_v1
        WHERE id=?
        """,
        (terminal_id,)
    ).fetchone()

    if terminal is None or terminal[0] != 1:
        raise ScannerInventoryRejected(
            "Terminal unavailable"
        )

    occupied = set(
        validate_inventory(physical_inventory)
    )

    occupied.update(
        validate_inventory(reserved_ids)
    )

    # WCCR_REUSABLE_SCANNER_ID_V1
    # Revoked bindings remain immutable history.
    # Physical inventory and unresolved bindings
    # continue to block occupied scanner IDs.

    for row in connection.execute(
        """
        SELECT fingerprint_id
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state != 'revoked'
        """,
        (terminal_id,)
    ):

        occupied.add(validate_id(row[0]))

    for fingerprint_id in range(1, 65535):

        if fingerprint_id not in occupied:
            return fingerprint_id

    raise ScannerInventoryRejected(
        "Fingerprint ID space exhausted"
    )


class SafeEnrollmentTransactionAdapter(
    EnrollmentTransactionAdapter
):

    def __init__(
        self,
        connection,
        authorize,
        validate_evidence,
        *,
        terminal_id,
        physical_inventory,
        reserved_ids=()
    ):

        super().__init__(
            connection,
            authorize,
            validate_evidence
        )

        if (
            type(terminal_id) is not int
            or terminal_id <= 0
        ):
            raise ScannerInventoryRejected(
                "Invalid terminal identity"
            )

        self.inventory_terminal_id = terminal_id

        self.physical_inventory = tuple(
            sorted(
                validate_inventory(
                    physical_inventory
                )
            )
        )

        self.reserved_ids = tuple(
            sorted(
                validate_inventory(reserved_ids)
            )
        )

    def allocate_id(self, terminal_id):

        if (
            type(terminal_id) is not int
            or terminal_id != self.inventory_terminal_id
        ):
            raise ScannerInventoryRejected(
                "Scanner inventory terminal mismatch"
            )

        # WCCR_STABLE_SLOT_INTEGRATION_V2
        context = getattr(self, "_wccr_slot_context", None)

        if context is None:
            raise ScannerInventoryRejected(
                "Enrollment slot context required"
            )

        user_id, finger_slot = context

        return reserve_slot_id(
            self.db,
            terminal_id,
            user_id,
            finger_slot,
            self.physical_inventory,
            self.reserved_ids
        )

    def reserve(
        self, actor, terminal_id,
        user_id, slot, reason
    ):
        if getattr(self, "_wccr_slot_context", None) is not None:
            raise RuntimeError("Nested reservation rejected")

        self._wccr_slot_context = (user_id, slot)

        try:
            return super().reserve(
                actor, terminal_id,
                user_id, slot, reason
            )
        finally:
            self._wccr_slot_context = None
