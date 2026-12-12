import sqlite3

from services.terminal_maintenance_schema_v1 import (
    install,
    TRIGGERS,
)

from services.terminal_maintenance_approval_v1 import (
    approve,
    dispatch,
    complete,
    load,
)

from services.terminal_maintenance_policy_v1 import (
    MaintenanceRejected,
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

install(db)

checks = 0


def ok(condition, name):
    global checks
    assert condition, name
    checks += 1
    print("PASS:", name)


def reject(fn, name):
    try:
        fn()
    except (
        sqlite3.IntegrityError,
        MaintenanceRejected,
    ):
        ok(True, name)
        return

    raise AssertionError(
        "Expected rejection: " + name
    )


def auth(*args):
    return True


def approval(terminal=1, now=1000):
    return approve(
        db,
        actor_id=1,
        terminal_id=terminal,
        scanner_uid="SCANNER",
        key_id="KEY",
        action="delete_all",
        target_id=None,
        physical_inventory=[1,2,3],
        reason="Controlled scanner cleanup",
        now=now,
        authorize=auth,
    )


def context(action, terminal=1, now=1010):
    return {
        "action": action,
        "terminal_id": terminal,
        "scanner_uid": "SCANNER",
        "key_id": "KEY",
        "accepted_at": now,
    }


def send(aid, terminal=1, now=1010):
    return dispatch(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_DISPATCH",
            terminal,
            now
        ),
        physical_inventory=[1,2,3],
        authorize=auth,
    )


def finish(aid, ids=(), terminal=1, now=1020):
    return complete(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_CONFIRM",
            terminal,
            now
        ),
        physical_inventory=ids,
    )


def enroll(terminal, state):
    return db.execute("""
        INSERT INTO wccr_terminal_enrollment_intent_v1
        (terminal_id,state)
        VALUES (?,?)
    """, (terminal,state)).lastrowid


def fingerprint(terminal, fid, state):
    return db.execute("""
        INSERT INTO wccr_terminal_fingerprint_v1
        (terminal_id,fingerprint_id,state)
        VALUES (?,?,?)
    """, (terminal,fid,state)).lastrowid


def update(aid, expression):
    db.execute(
        "UPDATE wccr_terminal_maintenance_approval_v1 "
        "SET " + expression + " WHERE approval_id=?",
        (aid,)
    )


ok(len(TRIGGERS) == 9,
   "Nine database protection triggers installed")

ok(
    db.execute("""
        SELECT COUNT(*) FROM sqlite_master
        WHERE type='trigger'
    """).fetchone()[0] == 9,
    "All trigger objects verified"
)

queued = enroll(1,"queued")

reject(
    lambda: approval(),
    "Queued enrollment blocks approval"
)

db.execute("""
UPDATE wccr_terminal_enrollment_intent_v1
SET state='reserved' WHERE id=?
""", (queued,))

reject(
    lambda: approval(),
    "Reserved enrollment blocks approval"
)

db.execute("""
UPDATE wccr_terminal_enrollment_intent_v1
SET state='recovery_required' WHERE id=?
""", (queued,))

fid = fingerprint(1,3,"recovery_required")

aid = approval()

ok(
    load(db,aid)["state"] == "approved",
    "Recovery cleanup approval allowed"
)

reject(
    lambda: enroll(1,"queued"),
    "Approval blocks new enrollment"
)

reject(
    lambda: enroll(1,"reserved"),
    "Approval blocks direct reservation"
)

reject(
    lambda: db.execute("""
        UPDATE wccr_terminal_enrollment_intent_v1
        SET state='queued' WHERE id=?
    """, (queued,)),
    "Approval blocks enrollment reactivation"
)

reject(
    lambda: fingerprint(1,4,"active"),
    "Approval blocks active fingerprint insertion"
)

reject(
    lambda: fingerprint(1,4,"pending"),
    "Approval blocks pending fingerprint insertion"
)

reject(
    lambda: db.execute("""
        UPDATE wccr_terminal_fingerprint_v1
        SET state='active' WHERE id=?
    """, (fid,)),
    "Approval blocks fingerprint activation"
)

ok(
    enroll(2,"queued") > 0,
    "Other terminal enrollment unaffected"
)

ok(
    fingerprint(2,1,"active") > 0,
    "Other terminal fingerprint unaffected"
)

reject(
    lambda: update(aid,"actor_id=99"),
    "Administrator identity immutable"
)

reject(
    lambda: update(aid,"scanner_uid='OTHER'"),
    "Scanner identity immutable"
)

reject(
    lambda: update(aid,"key_id='OTHER'"),
    "Device key immutable"
)

reject(
    lambda: update(aid,"before_json='[]'"),
    "Approved inventory immutable"
)

reject(
    lambda: update(aid,"after_json='[3]'"),
    "Expected inventory immutable"
)

reject(
    lambda: update(aid,"expires_at=99999"),
    "Approval expiration immutable"
)

reject(
    lambda: update(aid,"state='completed'"),
    "Direct completion rejected"
)

reject(
    lambda: update(
        aid,
        "state='dispatched',dispatched_at=1300"
    ),
    "Expired dispatch rejected by database"
)

ok(
    send(aid)["expected_after"] == (),
    "Real approval dispatch compatible"
)

reject(
    lambda: enroll(1,"queued"),
    "Dispatched operation blocks enrollment"
)

reject(
    lambda: update(aid,"state='approved'"),
    "Consumed approval cannot be restored"
)

reject(
    lambda: update(aid,"state='expired'"),
    "Dispatched operation cannot silently expire"
)

reject(
    lambda: db.execute("""
        DELETE FROM wccr_terminal_maintenance_approval_v1
        WHERE approval_id=?
    """, (aid,)),
    "Maintenance audit deletion rejected"
)

ok(
    finish(aid)["state"] == "completed",
    "Verified completion compatible"
)

reject(
    lambda: update(aid,"completed_at=2000"),
    "Completed receipt immutable"
)

new_id = enroll(1,"queued")

ok(
    new_id > 0,
    "Enrollment resumes after completion"
)

db.execute("""
UPDATE wccr_terminal_enrollment_intent_v1
SET state='recovery_required'
WHERE id=?
""", (new_id,))

aid2 = approval(now=2000)

send(aid2,now=2010)

ok(
    finish(
        aid2,
        ids=(3,),
        now=2020
    )["state"] == "recovery_required",
    "Incomplete deletion retains recovery state"
)

reject(
    lambda: enroll(1,"queued"),
    "Unresolved maintenance blocks enrollment"
)

reject(
    lambda: fingerprint(1,4,"active"),
    "Unresolved maintenance blocks activation"
)

reject(
    lambda: approval(now=3000),
    "Unresolved maintenance blocks new approval"
)

reject(
    lambda: update(aid2,"state='completed'"),
    "Unverified recovery completion rejected"
)

aid3 = approval(terminal=3,now=1000)

aid4 = approval(terminal=3,now=1300)

ok(
    load(db,aid3)["state"] == "expired",
    "Unused approval expires safely"
)

ok(
    load(db,aid4)["state"] == "approved",
    "Expired unused approval can be replaced"
)

db.rollback()

ok(
    db.execute("""
        SELECT COUNT(*) FROM sqlite_master
        WHERE name='wccr_terminal_maintenance_approval_v1'
    """).fetchone()[0] == 0,
    "Schema and data rollback verified"
)

print("CORE_TESTS_PASS=" + str(checks))

assert checks == 37

db.close()