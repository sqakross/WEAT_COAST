import sqlite3

def reserve_slot_id(
    connection,
    terminal_id,
    user_id,
    finger_slot,
    physical_inventory,
    reserved_ids=(),
):
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if type(terminal_id) is not int or terminal_id <= 0:
        raise ValueError("Invalid terminal")

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    if type(finger_slot) is not int or finger_slot not in (1,2):
        raise ValueError("Invalid slot")

    terminal = connection.execute(
        "SELECT enabled FROM wccr_terminals_v1 WHERE id=?",
        (terminal_id,)
    ).fetchone()

    if terminal is None or terminal[0] != 1:
        raise ValueError("Terminal unavailable")

    def validate(values):
        if type(values) not in (tuple,list):
            raise ValueError("Complete inventory required")

        result = set()

        for value in values:
            if type(value) is not int or not 1 <= value <= 65534:
                raise ValueError("Invalid fingerprint ID")

            if value in result:
                raise ValueError("Duplicate fingerprint ID")

            result.add(value)

        return result

    occupied = validate(physical_inventory)
    occupied.update(validate(reserved_ids))

    occupied.update(
        row[0] for row in connection.execute("""
            SELECT fingerprint_id
            FROM wccr_terminal_fingerprint_v1
            WHERE terminal_id=?
              AND state!='revoked'
        """, (terminal_id,))
    )

    existing = connection.execute("""
        SELECT fingerprint_id
        FROM wccr_terminal_slot_id_v2
        WHERE terminal_id=?
          AND user_id=?
          AND finger_slot=?
    """, (
        terminal_id,user_id,finger_slot
    )).fetchone()

    if existing is not None:
        fid = existing[0]

        if fid in occupied:
            raise ValueError(
                "Assigned fingerprint ID is still occupied"
            )

        return fid

    occupied.update(
        row[0] for row in connection.execute("""
            SELECT fingerprint_id
            FROM wccr_terminal_slot_id_v2
            WHERE terminal_id=?
        """, (terminal_id,))
    )

    for fid in range(1,65535):
        if fid in occupied:
            continue

        connection.execute("""
            INSERT INTO wccr_terminal_slot_id_v2(
                terminal_id,user_id,
                finger_slot,fingerprint_id
            ) VALUES (?,?,?,?)
        """, (
            terminal_id,user_id,finger_slot,fid
        ))

        return fid

    raise ValueError("Fingerprint ID space exhausted")
