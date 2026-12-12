"""WCCR maintenance storage protection.

Schema statements for a future controlled migration.
Importing this module never opens or modifies a database.
"""

from services.terminal_maintenance_approval_v1 import (
    SCHEMA,
    INDEX,
)

TRIGGERS = (

    """
    CREATE TRIGGER wccr_maint_enrollment_insert_guard_v1
    BEFORE INSERT ON wccr_terminal_enrollment_intent_v1
    WHEN NEW.state IN ('queued','reserved')
      AND EXISTS (
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1 m
        WHERE m.terminal_id=NEW.terminal_id
          AND m.state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
      )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Scanner maintenance in progress'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_enrollment_update_guard_v1
    BEFORE UPDATE ON wccr_terminal_enrollment_intent_v1
    WHEN NEW.state IN ('queued','reserved')
      AND EXISTS (
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1 m
        WHERE m.terminal_id=NEW.terminal_id
          AND m.state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
      )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Scanner maintenance in progress'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_approval_insert_guard_v1
    BEFORE INSERT ON wccr_terminal_maintenance_approval_v1
    WHEN NEW.state!='approved'
      OR NEW.dispatched_at IS NOT NULL
      OR NEW.completed_at IS NOT NULL
      OR EXISTS (
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1 e
        WHERE e.terminal_id=NEW.terminal_id
          AND e.state IN ('queued','reserved')
      )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Invalid maintenance approval'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_dispatch_guard_v1
    BEFORE UPDATE ON wccr_terminal_maintenance_approval_v1
    WHEN NEW.state='dispatched'
      AND EXISTS (
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1 e
        WHERE e.terminal_id=NEW.terminal_id
          AND e.state IN ('queued','reserved')
      )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Enrollment in progress'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_identity_immutable_v1
    BEFORE UPDATE ON wccr_terminal_maintenance_approval_v1
    WHEN NEW.approval_id IS NOT OLD.approval_id
      OR NEW.terminal_id IS NOT OLD.terminal_id
      OR NEW.scanner_uid IS NOT OLD.scanner_uid
      OR NEW.key_id IS NOT OLD.key_id
      OR NEW.actor_id IS NOT OLD.actor_id
      OR NEW.action IS NOT OLD.action
      OR NEW.target_id IS NOT OLD.target_id
      OR NEW.before_json IS NOT OLD.before_json
      OR NEW.after_json IS NOT OLD.after_json
      OR NEW.reason IS NOT OLD.reason
      OR NEW.created_at IS NOT OLD.created_at
      OR NEW.expires_at IS NOT OLD.expires_at
    BEGIN
        SELECT RAISE(
            ABORT,
            'Immutable maintenance approval'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_state_guard_v1
    BEFORE UPDATE ON wccr_terminal_maintenance_approval_v1
    WHEN NOT (
        (
            OLD.state='approved'
            AND NEW.state='dispatched'
            AND NEW.dispatched_at IS NOT NULL
            AND NEW.dispatched_at>=OLD.created_at
            AND NEW.dispatched_at<OLD.expires_at
            AND NEW.completed_at IS NULL
        )
        OR
        (
            OLD.state='approved'
            AND NEW.state='expired'
            AND NEW.dispatched_at IS NULL
            AND NEW.completed_at IS NULL
        )
        OR
        (
            OLD.state='dispatched'
            AND NEW.state='completed'
            AND NEW.dispatched_at IS OLD.dispatched_at
            AND NEW.completed_at IS NOT NULL
            AND NEW.completed_at>=OLD.dispatched_at
        )
        OR
        (
            OLD.state='dispatched'
            AND NEW.state='recovery_required'
            AND NEW.dispatched_at IS OLD.dispatched_at
            AND NEW.completed_at IS NULL
        )
    )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Invalid maintenance state transition'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_delete_guard_v1
    BEFORE DELETE ON wccr_terminal_maintenance_approval_v1
    BEGIN
        SELECT RAISE(
            ABORT,
            'Maintenance audit deletion prohibited'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_fingerprint_insert_guard_v1
    BEFORE INSERT ON wccr_terminal_fingerprint_v1
    WHEN NEW.state IN ('active','pending')
      AND EXISTS (
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1 m
        WHERE m.terminal_id=NEW.terminal_id
          AND m.state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
      )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Scanner maintenance in progress'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_maint_fingerprint_update_guard_v1
    BEFORE UPDATE ON wccr_terminal_fingerprint_v1
    WHEN NEW.state IN ('active','pending')
      AND EXISTS (
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1 m
        WHERE m.terminal_id=NEW.terminal_id
          AND m.state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
      )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Scanner maintenance in progress'
        );
    END
    """,

)

STATEMENTS = (SCHEMA, INDEX) + TRIGGERS


def install(connection):
    """Caller owns migration transaction."""

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    for statement in STATEMENTS:
        connection.execute(statement)