import sqlite3

from services.terminal_maintenance_policy_v1 import (
    MaintenanceRejected,
)

from services.terminal_maintenance_approval_v1 import (
    approve,
    dispatch,
    complete,
    load,
)

from services.terminal_maintenance_schema_v1 import (
    install as install_base,
)

from services.terminal_maintenance_recovery_v1 import (
    install,
    housekeeping,
    reconcile,
    RECOVERY_TABLE,
)

db = sqlite3.connect(":memory:")
db.execute("PRAGMA foreign_keys=ON")

db.execute("""
CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER,
    state TEXT
)
""")

db.execute("""
CREATE TABLE wccr_terminal_fingerprint_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER,
    fingerprint_id INTEGER,
    state TEXT
)
""")

db.commit()
db.execute("BEGIN IMMEDIATE")

install_base(db)
install(db)

checks = 0


def ok(condition,name):
    global checks
    assert condition,name
    checks += 1
    print("PASS:",name)


def reject(fn,name):
    try:
        fn()
    except (
        MaintenanceRejected,
        sqlite3.IntegrityError,
    ):
        ok(True,name)
        return

    raise AssertionError(
        "Expected rejection: "+name
    )


def auth(*args):
    return True


def approval(terminal=1,now=1000):
    return approve(
        db,
        actor_id=1,
        terminal_id=terminal,
        scanner_uid="SCANNER",
        key_id="KEY",
        action="delete_all",
        target_id=None,
        physical_inventory=[1,2,3],
        reason="Controlled maintenance",
        now=now,
        authorize=auth,
    )


def context(
    action,
    terminal=1,
    now=1010,
    **changes
):
    result = {
        "action":action,
        "terminal_id":terminal,
        "scanner_uid":"SCANNER",
        "key_id":"KEY",
        "accepted_at":now,
        "issued_at":now,
    }

    result.update(changes)
    return result


def send(aid,terminal=1,now=1010):
    return dispatch(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_DISPATCH",
            terminal,
            now,
        ),
        physical_inventory=[1,2,3],
        authorize=auth,
    )


def recover(
    aid,
    ids=(),
    terminal=1,
    now=1200,
    **changes
):
    return reconcile(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_RECONCILE",
            terminal,
            now,
            **changes
        ),
        physical_inventory=ids,
    )


def enroll(terminal):
    return db.execute("""
        INSERT INTO
            wccr_terminal_enrollment_intent_v1
            (terminal_id,state)
        VALUES (?,'queued')
    """,(terminal,)).lastrowid


def clean_enrollment(terminal):
    db.execute("""
        DELETE FROM
            wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
    """,(terminal,))


def sweep(terminal,now):
    return housekeeping(
        db,
        terminal_id=terminal,
        now=now,
    )


aid = approval()

ok(
    sweep(1,1299)["expired"] == 0,
    "Valid approval preserved"
)

reject(
    lambda: enroll(1),
    "Valid approval blocks enrollment"
)

ok(
    sweep(1,1300)["expired"] == 1,
    "Unused approval expires at deadline"
)

ok(
    load(db,aid)["state"] == "expired",
    "Expired state persisted"
)

ok(
    enroll(1)>0,
    "Enrollment resumes after expiration"
)

clean_enrollment(1)

reject(
    lambda: send(aid),
    "Expired approval cannot dispatch"
)

aid = approval(now=2000)

reject(
    lambda: recover(aid,now=2010),
    "Undispatched approval cannot reconcile"
)

send(aid,now=2010)

ok(
    sweep(1,2129)["recovery_required"] == 0,
    "Recent dispatch preserved"
)

ok(
    sweep(1,2130)["recovery_required"] == 1,
    "Lost confirmation enters recovery"
)

ok(
    load(db,aid)["state"] == "recovery_required",
    "Recovery state persisted"
)

reject(
    lambda: enroll(1),
    "Recovery blocks enrollment"
)

reject(
    lambda: send(aid,now=2140),
    "Recovery cannot repeat deletion"
)

reject(
    lambda: recover(
        aid,
        terminal=2,
        now=2140
    ),
    "Cross-terminal evidence rejected"
)

reject(
    lambda: recover(
        aid,
        now=2140,
        scanner_uid="OTHER"
    ),
    "Wrong scanner rejected"
)

reject(
    lambda: recover(
        aid,
        now=2140,
        key_id="OTHER"
    ),
    "Wrong key rejected"
)

reject(
    lambda: recover(
        aid,
        now=2140,
        issued_at=2009
    ),
    "Pre-dispatch evidence rejected"
)

reject(
    lambda: recover(
        aid,
        now=2140,
        issued_at=2079
    ),
    "Stale signed evidence rejected"
)

reject(
    lambda: recover(
        aid,
        now=2140,
        issued_at=2141
    ),
    "Future evidence rejected"
)

ok(
    recover(
        aid,
        ids=[1,2,3],
        now=2140
    )["state"] == "recovery_required",
    "Unchanged scanner retains recovery"
)

ok(
    recover(
        aid,
        ids=[3],
        now=2150
    )["state"] == "recovery_required",
    "Partial cleanup retains recovery"
)

reject(
    lambda: db.execute("""
        UPDATE wccr_terminal_maintenance_approval_v1
        SET state='completed',completed_at=2160
        WHERE approval_id=?
    """,(aid,)),
    "Recovery completion requires receipt"
)

ok(
    recover(
        aid,
        now=2160
    )["state"] == "completed",
    "Verified empty inventory resolves recovery"
)

ok(
    load(db,aid)["completed_at"] == 2160,
    "Recovery completion time retained"
)

ok(
    db.execute(
        f"""
        SELECT COUNT(*)
        FROM {RECOVERY_TABLE}
        WHERE approval_id=?
        """,
        (aid,)
    ).fetchone()[0] == 1,
    "Exactly one recovery receipt persisted"
)

ok(
    recover(
        aid,
        now=2170
    )["state"] == "completed",
    "Lost recovery response safely replayed"
)

reject(
    lambda: recover(
        aid,
        ids=[3],
        now=2180
    ),
    "Changed inventory cannot replay receipt"
)

reject(
    lambda: db.execute(
        f"""
        UPDATE {RECOVERY_TABLE}
        SET verified_at=9999
        WHERE approval_id=?
        """,
        (aid,)
    ),
    "Recovery receipt immutable"
)

reject(
    lambda: db.execute(
        f"""
        DELETE FROM {RECOVERY_TABLE}
        WHERE approval_id=?
        """,
        (aid,)
    ),
    "Recovery receipt deletion forbidden"
)

ok(
    enroll(1)>0,
    "Enrollment resumes after verified recovery"
)

clean_enrollment(1)

aid2 = approval(now=3000)
aid3 = approval(terminal=2,now=3000)

ok(
    sweep(1,3300)["expired"] == 1,
    "Expiration scoped to requested terminal"
)

ok(
    load(db,aid3)["state"] == "approved",
    "Other terminal approval unaffected"
)

send(aid3,terminal=2,now=3010)

ok(
    recover(
        aid3,
        terminal=2,
        now=3020
    )["state"] == "completed",
    "Lost confirmation recoverable without timeout"
)

aid4 = approval(now=4000)

send(aid4,now=4010)

normal = complete(
    db,
    approval_id=aid4,
    context=context(
        "MAINTENANCE_CONFIRM",
        now=4020
    ),
    physical_inventory=[],
)

ok(
    normal["state"] == "completed",
    "Existing normal confirmation preserved"
)

ok(
    recover(
        aid4,
        now=4030
    )["state"] == "completed",
    "Normal completion receipt recoverable"
)

ok(
    sweep(1,5000)["recovery_required"] == 0,
    "Completed operations never reopened"
)

db.rollback()

ok(
    db.execute("""
        SELECT COUNT(*)
        FROM sqlite_master
        WHERE name=
        'wccr_terminal_maintenance_recovery_receipt_v1'
    """).fetchone()[0] == 0,
    "Complete migration rollback verified"
)

print("CORE_TESTS_PASS="+str(checks))

assert checks == 36

db.close()