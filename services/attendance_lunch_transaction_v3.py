
from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
import json
import uuid

from services.auto_lunch_policy_storage_v3 import (
    load_current,
    save_version,
)
from services.attendance_retro_lunch_apply_v1 import (
    load_rows,
    load_protected_ids,
    reject_unresolved_waivers,
    validate_employee_setting,
)
from services.attendance_retro_lunch_shared_v1 import (
    load_revision_context,
    load_pending_corrections,
    attendance_fingerprint,
    PENDING_KEY,
)
from services.attendance_report_daily_v2 import (
    calculate_daily_report,
)
from services.attendance_lunch_projection_v3 import (
    build_lunch_projection,
)
from services.attendance_payroll_period_guard_v3 import (
    day_is_editable,
)
from services.attendance_lunch_recalculation_v3 import (
    preview_batch,
    apply_batch,
    undo_batch,
    current_allocation,
)

def require_transaction(db, conn):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")

    actual = (
        db.session.connection()
        .connection.driver_connection
    )

    if actual is not conn:
        raise RuntimeError("Connection mismatch")


# WCCR_LUNCH_TRANSACTION_ACCESS_V3
def authorize(conn, actor_id):
    from services.attendance_lunch_transaction_access_v3 import (
        RECALCULATE,
        require_permission,
    )

    require_permission(
        conn, actor_id, RECALCULATE
    )


def digest_payload(payload):
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()


def collect_days(
    db, conn, *,
    parsed, today, paid_break_minutes
):
    require_transaction(db, conn)

    if parsed["apply_mode"] != "period":
        raise ValueError("Historical mode required")

    first = parsed["first"]
    last = parsed["last"]

    if (
        first > last
        or last >= today
        or (last - first).days > 92
    ):
        raise ValueError("Invalid historical period")

    selected = set(parsed["employee_ids"])

    if not selected:
        raise ValueError("No employees selected")

    for uid in selected:
        validate_employee_setting(conn, uid)

    rows = load_rows(
        db,
        conn,
        first=first,
        last=last,
        now=datetime.now(timezone.utc),
        paid_break_minutes=paid_break_minutes,
    )

    rows = [
        row for row in rows
        if row["user_id"] in selected
    ]

    load_revision_context(conn, rows)
    load_pending_corrections(conn, rows)

    protected = {
        uid: load_protected_ids(conn, uid)
        for uid in selected
    }

    days = []
    skipped = []

    for row in rows:
        uid = row["user_id"]
        day = row["date"]

        def skip(reason):
            skipped.append({
                "user_id": uid,
                "work_date": day,
                "reason": reason,
            })

        if not day_is_editable(
            conn, uid, day, today=today
        ):
            skip("locked_period")
            continue

        daily = calculate_daily_report(
            row, today=today
        )

        ids = daily["accepted_shift_ids"]

        if not ids:
            skip("no_active_shifts")
            continue

        if set(ids) & protected[uid]:
            skip("protected_correction")
            continue

        # WCCR_LEGACY_RECALCULATION_COMPATIBILITY_V1
        _legacy_status = daily.get("retro_lunch_status")

        if _legacy_status is not None:
            _legacy_recorded = daily.get("recorded_worked_seconds")
            _legacy_recorded_lunch = daily.get("recorded_lunch_seconds")
            _legacy_estimate = daily.get("auto_lunch_seconds")
            _legacy_worked = daily.get("worked_seconds")
            _legacy_lunch = daily.get("lunch_seconds")

            _legacy_safe = (
                _legacy_status in ("applied", "already_included")
                and daily.get("available") is True
                and daily.get("partial") is False
                and daily.get("open") is False
                and row.get(PENDING_KEY) is False
                and all(
                    type(value) is int and value >= 0
                    for value in (
                        _legacy_recorded,
                        _legacy_recorded_lunch,
                        _legacy_estimate,
                        _legacy_worked,
                        _legacy_lunch,
                    )
                )
                and _legacy_recorded == (
                    _legacy_worked + _legacy_estimate
                )
                and _legacy_lunch == (
                    _legacy_recorded_lunch + _legacy_estimate
                )
            )

            if not _legacy_safe:
                skip("legacy_allocation_requires_review")
                continue

        # WCCR_REPEATED_LUNCH_CHAIN_V3
        current = current_allocation(conn, uid, day)

        try:
            reject_unresolved_waivers(conn, uid, day)

            projection = build_lunch_projection(
                row,
                daily,
                policy=parsed["policy"],
                enabled=True,
                today=today,
                waivers_resolved=True,
                no_pending_correction=(
                    row.get(PENDING_KEY) is False
                ),
            )

            fingerprint = attendance_fingerprint(row)

        except (ValueError, RuntimeError, KeyError, TypeError):
            skip("attendance_review_required")
            continue

        if projection["payroll_approved"] is not False:
            raise RuntimeError("Unsafe approval state")

        if projection["actual_meal_verified"] is not False:
            skip("verified_meal_requires_review")
            continue

        previous_estimate = daily["auto_lunch_seconds"]
        previous_id = None

        if current is not None:
            if current["attendance_fingerprint"] != fingerprint:
                skip("attendance_changed")
                continue

            previous_estimate = current["proposed_lunch_seconds"]
            previous_id = current["id"]

            if (
                type(previous_estimate) is not int
                or not 0 <= previous_estimate
                    <= daily["recorded_worked_seconds"]
                or current["estimated_worked_seconds"]
                    != daily["recorded_worked_seconds"]
                    - previous_estimate
            ):
                skip("inconsistent_previous_allocation")
                continue

        days.append({
            "previous_allocation_id": previous_id,
            "user_id": uid,
            "work_date": day,
            "attendance_fingerprint": fingerprint,
            "accepted_shift_ids": list(ids),
            "recorded_worked_seconds":
                daily["recorded_worked_seconds"],
            "recorded_lunch_seconds":
                daily["recorded_lunch_seconds"],
            "previous_estimate_seconds":
                previous_estimate,
            "historical": True,
            "employee_eligible": True,
            "payroll_editable": True,
            "attendance_verified": True,
            "waivers_resolved": True,
            "no_pending_correction": True,
            "no_overlap": True,
            "no_open_shift": True,
            "no_idle_review": True,
        })

    days.sort(
        key=lambda item: (
            item["user_id"], item["work_date"]
        )
    )

    skipped.sort(
        key=lambda item: (
            item["user_id"], item["work_date"]
        )
    )

    require_transaction(db, conn)

    return days, skipped


def prepare(
    db, conn, *,
    parsed, actor_id, today, paid_break_minutes
):
    require_transaction(db, conn)
    authorize(conn, actor_id)

    current = load_current(conn)

    if current["id"] != parsed["expected_version_id"]:
        raise RuntimeError("Stale policy version")

    from services.attendance_lunch_transaction_access_v3 import (
        require_apply,
    )

    policy_changed = (
        parsed["policy"] != current["policy"]
    )

    require_apply(
        conn,
        actor_id,
        policy_changed=policy_changed,
    )

    days, skipped = collect_days(
        db,
        conn,
        parsed=parsed,
        today=today,
        paid_break_minutes=paid_break_minutes,
    )

    payload = {
        "actor_id": actor_id,
        "policy_version_id": current["id"],
        "policy": asdict(parsed["policy"]),
        "reason": parsed["reason"],
        "first": parsed["first"].isoformat(),
        "last": parsed["last"].isoformat(),
        "employee_ids": sorted(parsed["employee_ids"]),
        "employee_scope": parsed["employee_scope"],
        "paid_break_minutes": paid_break_minutes,
        "days": days,
        "skipped": skipped,
    }

    return {
        "days": days,
        "skipped": skipped,
        "digest": digest_payload(payload),
        "calculation_only": True,
        "payroll_approved": False,
    }


def apply_historical(
    db, conn, *,
    parsed, actor_id, today,
    paid_break_minutes, expected_digest
):
    require_transaction(db, conn)

    prepared = prepare(
        db,
        conn,
        parsed=parsed,
        actor_id=actor_id,
        today=today,
        paid_break_minutes=paid_break_minutes,
    )

    if prepared["digest"] != expected_digest:
        raise RuntimeError("Attendance preview changed")

    if prepared["skipped"]:
        raise RuntimeError(
            "Resolve skipped or locked attendance first"
        )

    if not prepared["days"]:
        raise RuntimeError("No eligible attendance")

    conn.execute("SAVEPOINT wccr_lunch_transaction_v3")

    try:
        current = load_current(conn)

        if current["id"] != parsed["expected_version_id"]:
            raise RuntimeError("Stale policy version")

        from services.attendance_lunch_transaction_access_v3 import (
            require_apply,
        )

        policy_changed = (
            parsed["policy"] != current["policy"]
        )

        require_apply(
            conn,
            actor_id,
            policy_changed=policy_changed,
        )

        if policy_changed:
            saved = save_version(
                conn,
                policy=parsed["policy"],
                actor_id=actor_id,
                expected_version_id=parsed["expected_version_id"],
                reason=parsed["reason"],
                verified_authorized=True,
            )
        else:
            saved = current

        preview = preview_batch(
            conn,
            prepared["days"],
            policy_version_id=saved["id"],
        )

        import re
        import inspect

        if not isinstance(preview, dict):
            raise RuntimeError(
                "Unexpected preview_batch result type: "
                + type(preview).__name__
            )

        digest_keys = [
            key for key, value in preview.items()
            if isinstance(key, str)
            and isinstance(value, str)
            and re.fullmatch(r"[0-9a-f]{64}", value)
        ]

        if len(digest_keys) != 1:
            raise RuntimeError(
                "Ambiguous preview digest contract: "
                + repr(list(preview.keys()))
            )

        digest_key = digest_keys[0]

        apply_source = inspect.getsource(apply_batch)

        if not any(
            pattern in apply_source
            for pattern in (
                '["' + digest_key + '"]',
                "['" + digest_key + "']",
                '.get("' + digest_key + '"',
                ".get('" + digest_key + "'",
            )
        ):
            raise RuntimeError(
                "Digest key not verified in apply_batch: "
                + digest_key
                + "\n"
                + apply_source
            )

        batch_id = uuid.uuid4().hex

        result = apply_batch(
            conn,
            days=prepared["days"],
            policy_version_id=saved["id"],
            expected_digest=preview[digest_key],
            batch_id=batch_id,
            actor_id=actor_id,
            reason=parsed["reason"],
            verified_authorized=True,
        )

        require_transaction(db, conn)

        conn.execute(
            "RELEASE SAVEPOINT wccr_lunch_transaction_v3"
        )

        return {
            "batch_id": batch_id,
            "policy_version_id": saved["id"],
            "result": result,
            "calculation_only": True,
            "payroll_approved": False,
        }

    except Exception:
        conn.execute(
            "ROLLBACK TO SAVEPOINT wccr_lunch_transaction_v3"
        )
        conn.execute(
            "RELEASE SAVEPOINT wccr_lunch_transaction_v3"
        )
        raise


def undo_historical(
    db, conn, *,
    batch_id, actor_id, reason, today
):
    require_transaction(db, conn)
    authorize(conn, actor_id)

    return undo_batch(
        conn,
        batch_id=batch_id,
        actor_id=actor_id,
        reason=reason,
        verified_authorized=True,
        day_is_editable=lambda uid, day:
            day_is_editable(
                conn, uid, day, today=today
            ),
    )
