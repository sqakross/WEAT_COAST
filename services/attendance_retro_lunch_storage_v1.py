"""Versioned daily Auto Lunch allocation storage."""

import json

from datetime import date, datetime, timezone

POLICY_VERSION = "WCCR_CA_AUTO_LUNCH_V2"

TABLE = "employee_time_retro_lunch_v1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS employee_time_retro_lunch_v1 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL CHECK(user_id > 0),
    work_date TEXT NOT NULL,
    shift_ids_json TEXT NOT NULL,
    recorded_worked_seconds INTEGER NOT NULL
        CHECK(recorded_worked_seconds > 0),
    lunch_seconds INTEGER NOT NULL
        CHECK(lunch_seconds IN (1800, 3600)),
    estimated_worked_seconds INTEGER NOT NULL
        CHECK(estimated_worked_seconds >= 0),
    policy_version TEXT NOT NULL,
    created_by_user_id INTEGER NOT NULL
        CHECK(created_by_user_id > 0),
    created_at_utc TEXT NOT NULL,
    source TEXT NOT NULL
        CHECK(source = 'administrative_recalculate'),
    CHECK(
        recorded_worked_seconds =
        estimated_worked_seconds + lunch_seconds
    ),
    UNIQUE(user_id, work_date)
)
"""


def create_schema(conn):
    conn.execute(SCHEMA)


def positive_id(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid identifier")
    return value


def normalize_date(value):
    if type(value) is date:
        return value.isoformat()

    if type(value) is not str:
        raise ValueError("Invalid work date")

    parsed = date.fromisoformat(value)

    if parsed.isoformat() != value:
        raise ValueError("Invalid date format")

    return value


def normalize_shift_ids(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError("Invalid shift identifiers")

    ids = [positive_id(value) for value in values]

    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate shift identifiers")

    return sorted(ids)


def normalize_allocation(
    *,
    user_id,
    work_date,
    shift_ids,
    recorded_worked_seconds,
    lunch_seconds,
    actor_id,
    today,
):
    user_id = positive_id(user_id)
    actor_id = positive_id(actor_id)

    work_date = normalize_date(work_date)
    today = normalize_date(today)

    if work_date >= today:
        raise ValueError("Historical closed day required")

    shift_ids = normalize_shift_ids(shift_ids)

    if (
        type(recorded_worked_seconds) is not int
        or recorded_worked_seconds <= 0
    ):
        raise ValueError("Invalid recorded work")

    if (
        type(lunch_seconds) is not int
        or lunch_seconds not in (1800, 3600)
    ):
        raise ValueError("Invalid lunch allocation")

    if lunch_seconds > recorded_worked_seconds:
        raise ValueError("Lunch exceeds recorded work")

    return {
        "user_id": user_id,
        "work_date": work_date,
        "shift_ids_json": json.dumps(
            shift_ids,
            separators=(",", ":")
        ),
        "recorded_worked_seconds":
            recorded_worked_seconds,
        "lunch_seconds": lunch_seconds,
        "estimated_worked_seconds":
            recorded_worked_seconds - lunch_seconds,
        "policy_version": POLICY_VERSION,
        "created_by_user_id": actor_id,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "administrative_recalculate",
    }


def get_allocation(conn, user_id, work_date):
    cursor = conn.execute(
        """
        SELECT *
        FROM employee_time_retro_lunch_v1
        WHERE user_id=? AND work_date=?
        """,
        (
            positive_id(user_id),
            normalize_date(work_date),
        )
    )

    row = cursor.fetchone()

    if row is None:
        return None

    return dict(zip(
        [column[0] for column in cursor.description],
        row
    ))


def insert_allocation(conn, **kwargs):
    """Caller owns authorization and transaction.

    No commit is performed here.
    """

    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")

    data = normalize_allocation(**kwargs)

    existing = get_allocation(
        conn,
        data["user_id"],
        data["work_date"]
    )

    if existing is not None:
        identity = (
            "user_id",
            "work_date",
            "shift_ids_json",
            "recorded_worked_seconds",
            "lunch_seconds",
            "estimated_worked_seconds",
            "policy_version",
        )

        if all(
            existing[key] == data[key]
            for key in identity
        ):
            return {
                "status": "unchanged",
                "id": existing["id"],
            }

        raise RuntimeError(
            "Existing allocation requires explicit correction"
        )

    cursor = conn.execute(
        """
        INSERT INTO employee_time_retro_lunch_v1 (
            user_id,
            work_date,
            shift_ids_json,
            recorded_worked_seconds,
            lunch_seconds,
            estimated_worked_seconds,
            policy_version,
            created_by_user_id,
            created_at_utc,
            source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        tuple(
            data[key] for key in (
                "user_id",
                "work_date",
                "shift_ids_json",
                "recorded_worked_seconds",
                "lunch_seconds",
                "estimated_worked_seconds",
                "policy_version",
                "created_by_user_id",
                "created_at_utc",
                "source",
            )
        )
    )

    return {
        "status": "created",
        "id": cursor.lastrowid,
    }
