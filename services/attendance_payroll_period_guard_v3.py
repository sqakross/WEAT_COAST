
from datetime import date, datetime, timezone

TABLE = "employee_time_payroll_period_guard_v3"


def normalize_day(value):
    if type(value) is date:
        return value.isoformat()

    if type(value) is not str:
        raise ValueError("Invalid payroll date")

    parsed = date.fromisoformat(value)

    if parsed.isoformat() != value:
        raise ValueError("Invalid payroll date")

    return value


def require_transaction(conn):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")


def create_schema(conn):
    require_transaction(conn)

    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS
        employee_time_payroll_period_guard_v3 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_date TEXT NOT NULL,
            last_date TEXT NOT NULL,
            state TEXT NOT NULL
                CHECK(state IN ('open','locked')),
            actor_id INTEGER NOT NULL
                CHECK(actor_id > 0),
            reason TEXT NOT NULL
                CHECK(length(trim(reason)) > 0),
            created_at TEXT NOT NULL,
            CHECK(first_date <= last_date)
        )
        '''
    )

    conn.execute(
        '''
        CREATE INDEX IF NOT EXISTS
        ix_payroll_period_guard_v3_dates
        ON employee_time_payroll_period_guard_v3
        (first_date, last_date, id)
        '''
    )

    for action in ("UPDATE", "DELETE"):
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS "
            "wccr_payroll_guard_v3_no_" + action.lower() +
            " BEFORE " + action +
            " ON " + TABLE +
            " BEGIN SELECT RAISE(ABORT, "
            "'Payroll period history is immutable'); END"
        )


def day_is_editable(conn, user_id, work_date, *, today):
    if not conn.in_transaction:
        return False

    if type(user_id) is not int or user_id <= 0:
        return False

    if type(today) is not date:
        return False

    try:
        day = normalize_day(work_date)

        if day >= today.isoformat():
            return False

        row = conn.execute(
            '''
            SELECT state
            FROM employee_time_payroll_period_guard_v3
            WHERE first_date <= ?
              AND last_date >= ?
            ORDER BY id DESC
            LIMIT 1
            ''',
            (day, day)
        ).fetchone()

        return row is not None and row[0] == "open"

    except (sqlite_error(), TypeError, ValueError):
        return False


def sqlite_error():
    import sqlite3
    return sqlite3.Error


def record_period_state(
    conn, *,
    first,
    last,
    state,
    actor_id,
    reason,
    today,
    verified_authorized
):
    require_transaction(conn)

    if verified_authorized is not True:
        raise PermissionError("Payroll permission required")

    if type(actor_id) is not int or actor_id <= 0:
        raise ValueError("Invalid actor")

    if type(today) is not date:
        raise ValueError("Invalid current date")

    first = normalize_day(first)
    last = normalize_day(last)

    if first > last or last >= today.isoformat():
        raise ValueError("Invalid historical period")

    if state not in ("open", "locked"):
        raise ValueError("Invalid period state")

    if not isinstance(reason, str):
        raise ValueError("Invalid reason")

    reason = reason.strip()

    if not reason or len(reason) > 1000:
        raise ValueError("Invalid reason")

    cursor = conn.execute(
        '''
        INSERT INTO employee_time_payroll_period_guard_v3
        (
            first_date,
            last_date,
            state,
            actor_id,
            reason,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ''',
        (
            first,
            last,
            state,
            actor_id,
            reason,
            datetime.now(timezone.utc).isoformat()
        )
    )

    return cursor.lastrowid


# WCCR_TIME_CONTROL_DEFAULT_OPEN_V1

_day_is_editable_original_v3 = day_is_editable


def day_is_editable(conn, user_id, work_date, *, today):
    # Preserve original validation and explicit states.
    if _day_is_editable_original_v3(
        conn, user_id, work_date, today=today
    ):
        return True

    if not conn.in_transaction:
        return False

    if type(user_id) is not int or user_id <= 0:
        return False

    from datetime import date

    if type(today) is not date:
        return False

    if isinstance(work_date, str):
        try:
            parsed = date.fromisoformat(work_date)
        except ValueError:
            return False

        if parsed.isoformat() != work_date:
            return False

    elif type(work_date) is date:
        parsed = work_date

    else:
        return False

    if parsed >= today:
        return False

    day = parsed.isoformat()

    record = conn.execute(
        """
        SELECT state
        FROM employee_time_payroll_period_guard_v3
        WHERE first_date <= ?
          AND last_date >= ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (day, day),
    ).fetchone()

    # No explicit administrative state means OPEN.
    # Existing explicit locks remain protected.
    return record is None

# END WCCR_TIME_CONTROL_DEFAULT_OPEN_V1
