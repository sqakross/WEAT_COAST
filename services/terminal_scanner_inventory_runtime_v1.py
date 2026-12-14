
import hashlib
import json
import sqlite3

from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_scanner_inventory_payload_v1 import (
    SIGNED_ACTION,
    canonical_bytes,
    decode_signed,
    validate_freshness,
)

TABLE = "wccr_terminal_scanner_inventory_v1"

MAX_SNAPSHOT_AGE = 30

SCHEMA = '''
CREATE TABLE wccr_terminal_scanner_inventory_v1 (
    terminal_id INTEGER PRIMARY KEY,
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    request_id TEXT NOT NULL UNIQUE,
    captured_at INTEGER NOT NULL,
    issued_at INTEGER NOT NULL,
    accepted_at INTEGER NOT NULL,
    physical_count INTEGER NOT NULL,
    inventory_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,

    CHECK (terminal_id > 0),
    CHECK (captured_at > 0),
    CHECK (captured_at <= issued_at),
    CHECK (issued_at <= accepted_at),
    CHECK (accepted_at - captured_at <= 30),
    CHECK (physical_count BETWEEN 0 AND 256),
    CHECK (length(payload_sha256) = 64),

    FOREIGN KEY (terminal_id)
        REFERENCES wccr_terminals_v1(id),

    FOREIGN KEY (key_id)
        REFERENCES wccr_terminal_device_keys_v1(key_id)
)
'''

UPDATE_GUARD = '''
CREATE TRIGGER wccr_scanner_inventory_update_guard_v1
BEFORE UPDATE ON wccr_terminal_scanner_inventory_v1
BEGIN
    SELECT CASE WHEN
        NEW.terminal_id != OLD.terminal_id
        OR NEW.accepted_at < OLD.accepted_at
        OR NEW.captured_at < OLD.captured_at
        OR NEW.request_id = OLD.request_id
    THEN RAISE(ABORT, 'Invalid inventory replacement')
    END;
END
'''

STATEMENTS = (
    SCHEMA,
    UPDATE_GUARD,
)


def require(condition):
    if not condition:
        raise ValueError("Scanner inventory rejected")


def transaction(connection):

    require(isinstance(connection, sqlite3.Connection))
    require(connection.in_transaction)

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1
    )


def install(connection):

    transaction(connection)

    for statement in STATEMENTS:
        connection.execute(statement)


def active_identity(
    connection,
    terminal_id,
    terminal_uid,
    scanner_uid,
    key_id,
):

    rows = connection.execute(
        """
        SELECT t.id
        FROM wccr_terminals_v1 AS t
        JOIN wccr_terminal_device_keys_v1 AS k
          ON k.terminal_id = t.id
        WHERE t.id = ?
          AND t.terminal_uid = ?
          AND t.scanner_uid = ?
          AND t.enabled = 1
          AND k.key_id = ?
          AND k.status = 'active'
          AND k.revoked_at IS NULL
        """,
        (
            terminal_id,
            terminal_uid,
            scanner_uid,
            key_id,
        ),
    ).fetchall()

    require(len(rows) == 1)



# WCCR_AUTOMATIC_DELETE_PROMOTION_V1
def promote_pending_employee_delete(
    connection, *,
    terminal_id,
    snapshot_request_id,
    now,
):
    from services.terminal_employee_delete_intent_v1 import (
        promote_verified_inventory,
        TABLE as DELETE_INTENT_TABLE,
    )

    from services.terminal_maintenance_policy_v1 import (
        MaintenanceRejected,
    )

    storage = connection.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type='table'
          AND name=?
        """,
        (DELETE_INTENT_TABLE,)
    ).fetchone()

    if storage is None:
        return None

    if connection.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise RuntimeError(
            "Recursive triggers required for delete promotion"
        )

    connection.execute(
        "SAVEPOINT wccr_inventory_delete_hook_v1"
    )

    try:
        result = promote_verified_inventory(
            connection,
            terminal_id=terminal_id,
            snapshot_request_id=snapshot_request_id,
        )

    except (
        MaintenanceRejected,
        PermissionError,
        ValueError,
    ):
        connection.execute(
            "ROLLBACK TO wccr_inventory_delete_hook_v1"
        )

        connection.execute(
            "RELEASE wccr_inventory_delete_hook_v1"
        )

        connection.execute(
            f"""
            UPDATE {DELETE_INTENT_TABLE}
            SET state='rejected',
                finished_at=?,
                error_code='DELETE_POLICY_REJECTED'
            WHERE terminal_id=?
              AND state='waiting_inventory'
              AND inventory_request_id IN (
                  SELECT request_id
                  FROM wccr_terminal_inventory_request_v1
                  WHERE terminal_id=?
                    AND completed_at IS NOT NULL
                    AND snapshot_request_id=?
              )
            """,
            (
                now,
                terminal_id,
                terminal_id,
                snapshot_request_id,
            )
        )

        return None

    except BaseException:
        connection.execute(
            "ROLLBACK TO wccr_inventory_delete_hook_v1"
        )

        connection.execute(
            "RELEASE wccr_inventory_delete_hook_v1"
        )

        raise

    connection.execute(
        "RELEASE wccr_inventory_delete_hook_v1"
    )

    return result


def store_verified(
    connection,
    *,
    context,
    signed_payload,
    issued_at,
):

    transaction(connection)

    require(type(context) is dict)
    require(context.get("action") == SIGNED_ACTION)

    terminal_id = context["terminal_id"]
    terminal_uid = context["terminal_uid"]
    scanner_uid = context["scanner_uid"]
    key_id = context["key_id"]
    session_id = context["session_id"]
    request_id = context["request_id"]
    accepted_at = context["accepted_at"]

    require(type(terminal_id) is int and terminal_id > 0)

    for value in (
        terminal_uid,
        scanner_uid,
        key_id,
        session_id,
        request_id,
    ):
        require(
            type(value) is str
            and 0 < len(value) <= 256
        )

    payload = validate_freshness(
        decode_signed(signed_payload),
        issued_at=issued_at,
        accepted_at=accepted_at,
    )

    active_identity(
        connection,
        terminal_id,
        terminal_uid,
        scanner_uid,
        key_id,
    )

    captured_at = payload["captured_at"]

    previous = connection.execute(
        """
        SELECT captured_at, accepted_at, request_id
        FROM wccr_terminal_scanner_inventory_v1
        WHERE terminal_id = ?
        """,
        (terminal_id,),
    ).fetchone()

    if previous is not None:

        require(captured_at >= previous[0])
        require(accepted_at >= previous[1])
        require(request_id != previous[2])

    inventory_json = json.dumps(
        payload["physical_inventory"],
        separators=(",", ":"),
        ensure_ascii=True,
    )

    digest = hashlib.sha256(
        signed_payload
    ).hexdigest()

    connection.execute(
        """
        INSERT INTO wccr_terminal_scanner_inventory_v1 (
            terminal_id,
            terminal_uid,
            scanner_uid,
            key_id,
            session_id,
            request_id,
            captured_at,
            issued_at,
            accepted_at,
            physical_count,
            inventory_json,
            payload_sha256
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(terminal_id) DO UPDATE SET
            terminal_uid = excluded.terminal_uid,
            scanner_uid = excluded.scanner_uid,
            key_id = excluded.key_id,
            session_id = excluded.session_id,
            request_id = excluded.request_id,
            captured_at = excluded.captured_at,
            issued_at = excluded.issued_at,
            accepted_at = excluded.accepted_at,
            physical_count = excluded.physical_count,
            inventory_json = excluded.inventory_json,
            payload_sha256 = excluded.payload_sha256
        """,
        (
            terminal_id,
            terminal_uid,
            scanner_uid,
            key_id,
            session_id,
            request_id,
            captured_at,
            issued_at,
            accepted_at,
            payload["physical_count"],
            inventory_json,
            digest,
        ),
    )

    # WCCR_INVENTORY_REQUEST_COMPLETION_V1
    # Complete only after verified inventory persistence.
    # The caller owns the same database transaction.
    request_storage = connection.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type = 'table'
          AND name = 'wccr_terminal_inventory_request_v1'
        """
    ).fetchone()

    if request_storage is not None:
        from services.terminal_inventory_request_v1 import (
            complete_inventory,
        )

        inventory_completed = complete_inventory(
            connection,
            terminal_id=terminal_id,
            snapshot_request_id=request_id,
            captured_at=captured_at,
            now=accepted_at,
        )

        if inventory_completed:
            promote_pending_employee_delete(
                connection,
                terminal_id=terminal_id,
                snapshot_request_id=request_id,
                now=accepted_at,
            )

    return {
        "state": "accepted",
        "terminal_id": terminal_id,
        "request_id": request_id,
        "physical_count": payload["physical_count"],
        "captured_at": captured_at,
        "accepted_at": accepted_at,
    }


def read_snapshot(
    connection,
    *,
    terminal_id,
    now,
):

    transaction(connection)

    require(type(terminal_id) is int and terminal_id > 0)
    require(type(now) is int and now > 0)

    cursor = connection.execute(
        """
        SELECT *
        FROM wccr_terminal_scanner_inventory_v1
        WHERE terminal_id = ?
        """,
        (terminal_id,),
    )

    row = cursor.fetchone()

    if row is None:
        return None

    result = dict(
        zip(
            [column[0] for column in cursor.description],
            row,
        )
    )

    active_identity(
        connection,
        terminal_id,
        result["terminal_uid"],
        result["scanner_uid"],
        result["key_id"],
    )

    require(
        result["captured_at"]
        <= result["issued_at"]
        <= result["accepted_at"]
        <= now
    )

    ids = json.loads(result["inventory_json"])

    reconstructed = canonical_bytes({
        "physical_inventory": ids,
        "physical_count": result["physical_count"],
        "captured_at": result["captured_at"],
    })

    require(
        hashlib.sha256(reconstructed).hexdigest()
        == result["payload_sha256"]
    )

    result["physical_inventory"] = ids

    result["fresh"] = (
        now - result["captured_at"]
        <= MAX_SNAPSHOT_AGE
    )

    return result


def require_fresh_snapshot(
    connection,
    *,
    terminal_id,
    now,
):

    snapshot = read_snapshot(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    require(snapshot is not None)
    require(snapshot["fresh"] is True)

    return snapshot


class ScannerInventoryRuntime:

    def execute(self, conn, data):

        crypto.require(type(data) is dict)

        request = dict(data)

        crypto.require(
            request.get("action") == SIGNED_ACTION
        )

        issued_at = request["issued_at"]

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)

            try:

                return store_verified(
                    connection,
                    context=context,
                    signed_payload=signed_payload,
                    issued_at=issued_at,
                )

            except (
                ValueError,
                TypeError,
                KeyError,
                sqlite3.IntegrityError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Scanner inventory rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=SIGNED_ACTION,
            operation=operation,
        )
