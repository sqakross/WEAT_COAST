"""Unified maintenance operation routing.

Employee-specific operations are identified exclusively
by their immutable database sidecar.

No client-controlled operation type is accepted.
Existing signed HTTP admission remains mandatory.
"""

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_maintenance_approval_v1 import (
    transaction,
    load,
    dispatch as technical_dispatch,
    complete as technical_complete,
)

from services.terminal_maintenance_recovery_v1 import (
    reconcile as technical_reconcile,
)

from services.terminal_employee_delete_dispatch_v1 import (
    dispatch_employee_delete,
)

from services.terminal_employee_delete_confirmation_v1 import (
    complete_employee_delete,
)

from services.terminal_employee_delete_recovery_v1 import (
    reconcile_employee_delete,
)

from services.terminal_maintenance_policy_v1 import (
    require,
)


def is_employee_operation(db, *, approval_id):
    transaction(db)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    approval = load(db, approval_id)

    row = db.execute(
        f"""
        SELECT terminal_id,fingerprint_id,created_at
        FROM {EMPLOYEE_TABLE}
        WHERE approval_id=?
        """,
        (approval_id,)
    ).fetchone()

    if row is None:
        return False

    require(
        approval["action"] == "delete_one"
        and tuple(row) == (
            approval["terminal_id"],
            approval["target_id"],
            approval["created_at"],
        ),
        "Employee maintenance routing identity mismatch"
    )

    return True


def dispatch(
    db, *,
    approval_id,
    context,
    physical_inventory,
    authorize,
):
    handler = (
        dispatch_employee_delete
        if is_employee_operation(
            db, approval_id=approval_id
        )
        else technical_dispatch
    )

    return handler(
        db,
        approval_id=approval_id,
        context=context,
        physical_inventory=physical_inventory,
        authorize=authorize,
    )



def continue_verified_replacement(
    db, *, approval_id, context, result
):
    # WCCR_NATIVE_SIGNED_COMPLETION_V1

    import logging

    transaction(db)

    approval = load(db, approval_id)

    if approval["state"] != "completed":
        return result

    db.execute(
        "SAVEPOINT wccr_optional_replacement_v1"
    )

    try:

        from services.terminal_admin_replacement_continuation_v1 import (
            continue_replacement,
        )

        def account_active(uid):
            return db.execute(
                'SELECT 1 FROM "user" WHERE id=?',
                (uid,),
            ).fetchone() is not None

        continue_replacement(
            db,
            context=context,
            approval_id=approval_id,
            account_active=account_active,
        )

        db.execute(
            "RELEASE SAVEPOINT wccr_optional_replacement_v1"
        )

    except Exception:

        db.execute(
            "ROLLBACK TO SAVEPOINT wccr_optional_replacement_v1"
        )

        db.execute(
            "RELEASE SAVEPOINT wccr_optional_replacement_v1"
        )

        logging.getLogger(__name__).exception(
            "Native replacement continuation failed; "
            "verified deletion preserved"
        )

    # Preserve the existing signed response contract.
    return result


def complete(
    db, *,
    approval_id,
    context,
    physical_inventory,
):
    handler = (
        complete_employee_delete
        if is_employee_operation(
            db, approval_id=approval_id
        )
        else technical_complete
    )

    result = handler(
        db,
        approval_id=approval_id,
        context=context,
        physical_inventory=physical_inventory,
    )

    if handler is complete_employee_delete:
        return continue_verified_replacement(
            db,
            approval_id=approval_id,
            context=context,
            result=result,
        )

    return result


def reconcile(
    db, *,
    approval_id,
    context,
    physical_inventory,
):
    handler = (
        reconcile_employee_delete
        if is_employee_operation(
            db, approval_id=approval_id
        )
        else technical_reconcile
    )

    result = handler(
        db,
        approval_id=approval_id,
        context=context,
        physical_inventory=physical_inventory,
    )

    if handler is reconcile_employee_delete:
        return continue_verified_replacement(
            db,
            approval_id=approval_id,
            context=context,
            result=result,
        )

    return result
