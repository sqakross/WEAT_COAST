"""Internal one-time recovery approval service.

Not a public endpoint.
Authorization callback must originate from ERP.
All timestamps must originate from the server.
Consumption and resolution must share one transaction.
"""

TABLE = "wccr_terminal_recovery_approval_v1"
TTL = 300


def _require(condition, message):
    if not condition:
        raise PermissionError(message)


def _positive(value):
    return type(value) is int and value > 0


def _transaction(conn):
    _require(
        conn.in_transaction,
        "Active transaction required"
    )

    _require(
        conn.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1,
        "Foreign keys required"
    )


def _recovery(conn, terminal_id, binding_id):
    row = conn.execute("""
        SELECT i.user_id
        FROM wccr_terminal_enrollment_intent_v1 i
        JOIN wccr_terminal_fingerprint_v1 f
          ON f.id=i.binding_id
        JOIN wccr_terminal_enrollment_binding_v1 b
          ON b.binding_id=i.binding_id
        WHERE i.terminal_id=?
          AND i.binding_id=?
          AND i.state='recovery_required'
          AND f.state='recovery_required'
          AND f.terminal_id=i.terminal_id
          AND f.user_id=i.user_id
          AND b.terminal_id=i.terminal_id
          AND b.user_id=i.user_id
          AND b.fingerprint_id=f.fingerprint_id
          AND b.finger_slot=i.finger_slot
          AND f.finger_slot=i.finger_slot
    """, (terminal_id,binding_id)).fetchone()

    _require(
        row is not None,
        "Recovery unavailable"
    )

    return row[0]


def create(
    conn, *,
    terminal_id,
    binding_id,
    actor_id,
    now,
    authorize
):
    _transaction(conn)

    _require(
        all(_positive(v) for v in (
            terminal_id,binding_id,actor_id,now
        )),
        "Invalid approval identity"
    )

    user_id = _recovery(
        conn,terminal_id,binding_id
    )

    _require(
        authorize(
            actor_id,terminal_id,user_id,"recover"
        ) is True,
        "Recovery approval denied"
    )

    existing = conn.execute("""
        SELECT id
        FROM wccr_terminal_recovery_approval_v1
        WHERE terminal_id=?
          AND binding_id=?
          AND consumed_at IS NULL
          AND expires_at>?
    """, (terminal_id,binding_id,now)).fetchall()

    _require(
        not existing,
        "Recovery approval already pending"
    )

    cursor = conn.execute("""
        INSERT INTO wccr_terminal_recovery_approval_v1
        (
            terminal_id,binding_id,actor_id,
            created_at,expires_at
        )
        VALUES (?,?,?,?,?)
    """, (
        terminal_id,binding_id,actor_id,
        now,now+TTL
    ))

    return cursor.lastrowid


def resolve_approved(
    conn, *,
    context,
    binding_id,
    physical_inventory,
    authorize,
    verify_evidence
):
    from services.terminal_enrollment_resolution_v1 import (
        resolve
    )

    _transaction(conn)

    terminal_id = context.get("terminal_id")
    now = context.get("accepted_at")

    _require(
        all(_positive(v) for v in (
            terminal_id,binding_id,now
        )),
        "Invalid signed context"
    )

    _recovery(conn,terminal_id,binding_id)

    conn.execute(
        "SAVEPOINT wccr_approved_resolution_v1"
    )

    try:
        rows = conn.execute("""
            SELECT id,actor_id
            FROM wccr_terminal_recovery_approval_v1
            WHERE terminal_id=?
              AND binding_id=?
              AND consumed_at IS NULL
              AND created_at<=?
              AND expires_at>?
        """, (
            terminal_id,binding_id,now,now
        )).fetchall()

        _require(
            len(rows)==1,
            "Unique active recovery approval required"
        )

        approval_id,actor_id = rows[0]

        result = resolve(
            conn,
            context=context,
            actor_id=actor_id,
            binding_id=binding_id,
            physical_inventory=physical_inventory,
            authorize=authorize,
            verify_evidence=verify_evidence
        )

        cursor = conn.execute("""
            UPDATE wccr_terminal_recovery_approval_v1
            SET consumed_at=?
            WHERE id=?
              AND consumed_at IS NULL
              AND expires_at>?
        """, (now,approval_id,now))

        _require(
            cursor.rowcount==1,
            "Recovery approval already consumed"
        )

        conn.execute(
            "RELEASE wccr_approved_resolution_v1"
        )

        return result

    except BaseException:
        conn.execute(
            "ROLLBACK TO wccr_approved_resolution_v1"
        )
        conn.execute(
            "RELEASE wccr_approved_resolution_v1"
        )
        raise
