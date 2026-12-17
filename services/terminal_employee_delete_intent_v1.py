
"""Bounded employee fingerprint deletion intent.

No physical scanner commands.
No direct fingerprint state changes.
Caller owns the authenticated write transaction.
"""

import sqlite3
import time
import uuid

from services.terminal_inventory_request_v1 import (
    request_inventory,
    pending,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

from services.terminal_employee_delete_persistence_v1 import (
    store_employee_delete,
)

TABLE = "wccr_terminal_employee_delete_intent_v1"

TTL_SECONDS = 120

SCHEMA = """
CREATE TABLE wccr_terminal_employee_delete_intent_v1 (
    intent_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    actor_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    binding_id INTEGER NOT NULL,
    binding_verified_at TEXT NOT NULL,
    finger_slot INTEGER NOT NULL,
    target_id INTEGER NOT NULL,
    inventory_request_id TEXT NOT NULL UNIQUE,
    reason TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    state TEXT NOT NULL,
    approval_id TEXT UNIQUE,
    finished_at INTEGER,
    error_code TEXT,

    CHECK(finger_slot IN (1,2)),
    CHECK(target_id BETWEEN 1 AND 65534),
    CHECK(expires_at = created_at + 120),
    CHECK(state IN (
        'waiting_inventory',
        'approved',
        'rejected',
        'expired'
    )),

    CHECK(
        (state='waiting_inventory'
            AND approval_id IS NULL
            AND finished_at IS NULL)
        OR
        (state='approved'
            AND approval_id IS NOT NULL
            AND finished_at IS NOT NULL)
        OR
        (state IN ('rejected','expired')
            AND approval_id IS NULL
            AND finished_at IS NOT NULL)
    ),

    FOREIGN KEY(binding_id)
        REFERENCES wccr_terminal_fingerprint_v1(id),

    FOREIGN KEY(inventory_request_id)
        REFERENCES wccr_terminal_inventory_request_v1(request_id)
)
"""

INDEX = """
CREATE UNIQUE INDEX uq_wccr_delete_intent_waiting_v1
ON wccr_terminal_employee_delete_intent_v1(terminal_id)
WHERE state='waiting_inventory'
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def transaction(db):
    require(
        isinstance(db, sqlite3.Connection)
        and db.in_transaction,
        "Active SQLite transaction required"
    )

    for pragma in ("foreign_keys", "recursive_triggers"):
        require(
            db.execute(
                "PRAGMA " + pragma
            ).fetchone()[0] == 1,
            pragma + " required"
        )


def install_schema(db):
    transaction(db)
    db.execute(SCHEMA)
    db.execute(INDEX)


def positive(value):
    require(
        type(value) is int and value > 0,
        "Invalid identity"
    )


def expire_waiting(db, terminal_id, now):
    transaction(db)

    db.execute(
        f"""
        UPDATE {TABLE}
        SET state='expired',
            finished_at=?,
            error_code='INVENTORY_TIMEOUT'
        WHERE terminal_id=?
          AND state='waiting_inventory'
          AND expires_at<=?
        """,
        (now, terminal_id, now)
    )


def get_intent(db, intent_id):
    cursor = db.execute(
        f"SELECT * FROM {TABLE} WHERE intent_id=?",
        (intent_id,)
    )

    row = cursor.fetchone()

    if row is None:
        return None

    return dict(zip(
        [column[0] for column in cursor.description],
        row
    ))


def require_authorized(db, actor_id, terminal_id):
    authorize = authorization(db, actor_id)

    if authorize(
        actor_id, terminal_id, "delete_one"
    ) is not True:
        raise PermissionError(
            "Employee deletion denied"
        )


def active_binding(
    db, terminal_id, user_id, finger_slot, target_id
):
    rows = db.execute("""
        SELECT id,verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
    """, (
        terminal_id,user_id,finger_slot,target_id
    )).fetchall()

    require(
        len(rows) == 1 and rows[0][1] is not None,
        "Verified active binding required"
    )

    return tuple(rows[0])


def require_idle(db, terminal_id):
    require(
        db.execute("""
            SELECT 1
            FROM wccr_terminal_maintenance_approval_v1
            WHERE terminal_id=?
              AND state IN (
                  'approved',
                  'dispatched',
                  'recovery_required'
              )
            LIMIT 1
        """, (terminal_id,)).fetchone() is None,
        "Maintenance operation already active"
    )

    require(
        db.execute("""
            SELECT 1
            FROM wccr_terminal_enrollment_intent_v1
            WHERE terminal_id=?
              AND state IN (
                  'queued',
                  'reserved',
                  'recovery_required'
              )
            LIMIT 1
        """, (terminal_id,)).fetchone() is None,
        "Enrollment operation already active"
    )


def _queue_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    reason,
    native_operation=None,
    account_active=None
):
    transaction(db)

    for value in (
        actor_id, terminal_id, user_id,
        target_id, binding_id
    ):
        positive(value)

    require(
        type(finger_slot) is int
        and finger_slot in (1,2),
        "Invalid fingerprint slot"
    )

    require(
        target_id <= 65534,
        "Invalid fingerprint ID"
    )

    require(
        type(reason) is str
        and 3 <= len(reason.strip()) <= 256,
        "Administrative reason required"
    )

    # WCCR_NATIVE_DELETE_QUEUE_V1

    if native_operation is None:

        require_authorized(db, actor_id, terminal_id)

    else:

        from services.terminal_employee_maintenance_authorization_v1 import (
            authorization as employee_authorization,
        )

        require(
            type(native_operation) is str
            and native_operation in ("delete", "reregister"),
            "Invalid native employee operation"
        )

        require(
            callable(account_active),
            "Account activity provider required"
        )

        authorize = employee_authorization(
            db,
            authenticated_actor_id=actor_id,
            terminal_id=terminal_id,
            user_id=user_id,
            account_active=account_active,
            replacement=native_operation == "reregister",
        )

        if authorize(
            actor_id, terminal_id, "delete_one"
        ) is not True:

            raise PermissionError(
                "Native employee deletion denied"
            )

    now = int(time.time())

    db.execute("SAVEPOINT wccr_delete_queue_v1")

    try:
        expire_waiting(db, terminal_id, now)

        require_idle(db, terminal_id)

        binding = active_binding(
            db,terminal_id,user_id,
            finger_slot,target_id
        )

        require(
            binding[0] == binding_id,
            "Employee binding changed"
        )

        require(
            db.execute(
                f"""
                SELECT 1 FROM {TABLE}
                WHERE terminal_id=?
                  AND state='waiting_inventory'
                """,
                (terminal_id,)
            ).fetchone() is None,
            "Delete request already pending"
        )

        require(
            pending(
                db,
                terminal_id=terminal_id,
                now=now
            ) is None,
            "Another inventory request is pending"
        )

        request = request_inventory(
            db,
            terminal_id=terminal_id,
            actor_id=actor_id,
            now=now
        )

        require(
            request["actor_id"] == actor_id
            and request["created_at"] == now,
            "Inventory request identity mismatch"
        )

        intent_id = str(uuid.uuid4())

        db.execute(
            f"""
            INSERT INTO {TABLE} (
                intent_id,
                terminal_id,
                actor_id,
                user_id,
                binding_id,
                binding_verified_at,
                finger_slot,
                target_id,
                inventory_request_id,
                reason,
                created_at,
                expires_at,
                state
            )
            VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,
                'waiting_inventory'
            )
            """,
            (
                intent_id,
                terminal_id,
                actor_id,
                user_id,
                binding_id,
                binding[1],
                finger_slot,
                target_id,
                request["request_id"],
                reason.strip(),
                now,
                now + TTL_SECONDS
            )
        )

        result = get_intent(db, intent_id)

        if native_operation is not None:

            from services.terminal_employee_delete_scope_v1 import (
                bind_intent,
            )

            require(
                result is not None
                and result["state"] == "waiting_inventory"
                and result["created_at"]
                    <= int(time.time()) < result["expires_at"],
                "Native delete intent expired"
            )

            scope = bind_intent(
                db,
                intent_id=intent_id,
                authenticated_actor_id=actor_id,
                terminal_id=terminal_id,
                user_id=user_id,
                finger_slot=finger_slot,
                binding_id=binding_id,
                target_id=target_id,
                operation=native_operation,
                account_active=account_active,
            )

            require(
                scope["intent_id"] == intent_id
                and scope["operation"] == native_operation,
                "Native employee scope mismatch"
            )

    except BaseException:
        db.execute(
            "ROLLBACK TO wccr_delete_queue_v1"
        )
        db.execute(
            "RELEASE wccr_delete_queue_v1"
        )
        raise

    db.execute("RELEASE wccr_delete_queue_v1")

    return result



def queue_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    reason
):
    """Original ERP employee deletion entry point."""

    return _queue_delete(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
        user_id=user_id,
        finger_slot=finger_slot,
        target_id=target_id,
        binding_id=binding_id,
        reason=reason,
    )


def queue_native_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    binding_id,
    operation,
    account_active
):
    """Trusted native admin entry point.

    Caller must derive actor_id from authenticated admin session.
    Never expose this function directly to an untrusted request.
    """

    require(
        type(operation) is str
        and operation in ("delete", "reregister"),
        "Invalid native employee operation"
    )

    reason = (
        "Fingerprint replacement requested from terminal administration"
        if operation == "reregister"
        else "Employee fingerprint deletion requested from terminal administration"
    )

    return _queue_delete(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
        user_id=user_id,
        finger_slot=finger_slot,
        target_id=target_id,
        binding_id=binding_id,
        reason=reason,
        native_operation=operation,
        account_active=account_active,
    )


def promote_verified_inventory(
    db, *,
    terminal_id,
    snapshot_request_id
):
    transaction(db)

    now = int(time.time())

    expire_waiting(db, terminal_id, now)

    row = db.execute(
        f"""
        SELECT intent_id FROM {TABLE}
        WHERE terminal_id=?
          AND state='waiting_inventory'
        """,
        (terminal_id,)
    ).fetchone()

    if row is None:
        return None

    intent = get_intent(db, row[0])

    completed = db.execute("""
        SELECT completed_at,snapshot_request_id,
               actor_id,terminal_id,created_at
        FROM wccr_terminal_inventory_request_v1
        WHERE request_id=?
    """, (
        intent["inventory_request_id"],
    )).fetchone()

    if (
        completed is None
        or completed[0] is None
        or completed[1] != snapshot_request_id
    ):
        return None

    db.execute("SAVEPOINT wccr_delete_promote_v1")

    try:
        require(
            completed[2] == intent["actor_id"]
            and completed[3] == terminal_id
            and completed[4] == intent["created_at"]
            and intent["created_at"]
                <= completed[0] < intent["expires_at"],
            "Inventory completion identity mismatch"
        )

        snapshot = db.execute("""
            SELECT captured_at,accepted_at
            FROM wccr_terminal_scanner_inventory_v1
            WHERE terminal_id=?
              AND request_id=?
        """, (
            terminal_id,snapshot_request_id
        )).fetchone()

        require(
            snapshot is not None
            and intent["created_at"] < snapshot[0]
            <= snapshot[1] <= now
            and now - snapshot[0] <= 30,
            "Fresh post-confirmation inventory required"
        )

        # WCCR_NATIVE_INVENTORY_PROMOTION_V1

        native_intent_id = None

        scope_table_exists = db.execute(
            '''
            SELECT 1 FROM sqlite_master
            WHERE type='table'
              AND name='wccr_terminal_employee_delete_scope_v1'
            '''
        ).fetchone() is not None

        if scope_table_exists:

            from services.terminal_employee_delete_scope_v1 import (
                load_scope,
                authorize_intent,
            )

            native_scope = load_scope(
                db, intent["intent_id"]
            )

            if native_scope is not None:

                native_intent_id = intent["intent_id"]

                require(
                    intent["created_at"]
                        <= int(time.time())
                        < intent["expires_at"],
                    "Native delete intent expired"
                )

                def account_active(uid):
                    return db.execute(
                        'SELECT 1 FROM "user" WHERE id=?',
                        (uid,)
                    ).fetchone() is not None

                authorize = authorize_intent(
                    db,
                    intent_id=native_intent_id,
                    account_active=account_active,
                )

                require(
                    authorize(
                        intent["actor_id"],
                        terminal_id,
                        "delete_one"
                    ) is True,
                    "Native employee deletion denied"
                )

        if native_intent_id is None:

            require_authorized(
                db,intent["actor_id"],terminal_id
            )

        require_idle(db,terminal_id)

        binding = active_binding(
            db,
            terminal_id,
            intent["user_id"],
            intent["finger_slot"],
            intent["target_id"]
        )

        require(
            binding == (
                intent["binding_id"],
                intent["binding_verified_at"]
            ),
            "Original fingerprint binding changed"
        )

        approval = store_employee_delete(
            db,
            actor_id=intent["actor_id"],
            terminal_id=terminal_id,
            user_id=intent["user_id"],
            finger_slot=intent["finger_slot"],
            target_id=intent["target_id"],
            snapshot_request_id=snapshot_request_id,
            reason=intent["reason"],
            native_intent_id=native_intent_id,
        )

        require(
            approval["state"] == "approved"
            and approval["binding_id"]
                == intent["binding_id"]
            and approval["terminal_id"] == terminal_id
            and approval["target_id"]
                == intent["target_id"]
            and approval["user_id"]
                == intent["user_id"]
            and approval["finger_slot"]
                == intent["finger_slot"],
            "Approval identity mismatch"
        )

        updated = db.execute(
            f"""
            UPDATE {TABLE}
            SET state='approved',
                approval_id=?,
                finished_at=?
            WHERE intent_id=?
              AND state='waiting_inventory'
            """,
            (
                approval["approval_id"],
                now,
                intent["intent_id"]
            )
        )

        require(
            updated.rowcount == 1,
            "Delete intent consumption failed"
        )

    except BaseException:
        db.execute(
            "ROLLBACK TO wccr_delete_promote_v1"
        )
        db.execute(
            "RELEASE wccr_delete_promote_v1"
        )
        raise

    db.execute("RELEASE wccr_delete_promote_v1")

    return approval
