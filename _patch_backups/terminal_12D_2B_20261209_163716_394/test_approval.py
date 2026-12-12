import sqlite3

from services.terminal_maintenance_policy_v1 import (
    MaintenanceRejected,
)

from services.terminal_maintenance_approval_v1 import (
    SCHEMA,
    INDEX,
    approve,
    dispatch,
    complete,
    load,
)

db = sqlite3.connect(":memory:")
db.execute("PRAGMA foreign_keys=ON")

db.execute("""
CREATE TABLE wccr_terminal_fingerprint_v1 (
    terminal_id INTEGER,
    fingerprint_id INTEGER,
    state TEXT
)
""")

db.execute("""
CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    terminal_id INTEGER,
    state TEXT
)
""")

db.execute(SCHEMA)
db.execute(INDEX)
db.commit()
db.execute("BEGIN IMMEDIATE")

db.execute("""
INSERT INTO wccr_terminal_fingerprint_v1
VALUES (1,3,'recovery_required')
""")

checks = 0


def ok(condition, name):
    global checks
    assert condition, name
    checks += 1
    print("PASS:", name)


def reject(fn, name):
    try:
        fn()
    except MaintenanceRejected:
        ok(True, name)
        return
    raise AssertionError(
        "Expected rejection: " + name
    )


def allowed(actor, terminal, action):
    return (
        actor == 1
        and terminal == 1
        and action in ("delete_one","delete_all")
    )


def approval(**changes):
    args = dict(
        actor_id=1,
        terminal_id=1,
        scanner_uid="SCANNER-1",
        key_id="KEY-1",
        action="delete_all",
        target_id=None,
        physical_inventory=[1,2,3],
        reason="Remove old test fingerprints",
        now=1000,
        authorize=allowed,
    )
    args.update(changes)
    return approve(db, **args)


def context(action, **changes):
    result = dict(
        terminal_id=1,
        scanner_uid="SCANNER-1",
        key_id="KEY-1",
        action=action,
        accepted_at=1010,
    )
    result.update(changes)
    return result


def send(aid, ids=(1,2,3), auth=allowed,
         **changes):
    return dispatch(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_DISPATCH", **changes
        ),
        physical_inventory=ids,
        authorize=auth
    )


def confirm(aid, ids=(), **changes):
    return complete(
        db,
        approval_id=aid,
        context=context(
            "MAINTENANCE_CONFIRM", **changes
        ),
        physical_inventory=ids
    )


reject(
    lambda: approval(actor_id=2),
    "Unauthorized administrator rejected"
)

reject(
    lambda: approval(reason=""),
    "Missing reason rejected"
)

reject(
    lambda: approval(scanner_uid=""),
    "Missing scanner identity rejected"
)

aid = approval()

ok(
    len(aid) == 64,
    "Random approval identity created"
)

ok(
    load(db, aid)["state"] == "approved",
    "Approval persisted"
)

reject(
    lambda: approval(),
    "Concurrent approval blocked"
)

reject(
    lambda: send(aid, terminal_id=2),
    "Wrong terminal rejected"
)

reject(
    lambda: send(aid, scanner_uid="OTHER"),
    "Wrong scanner rejected"
)

reject(
    lambda: send(aid, key_id="OTHER"),
    "Wrong device key rejected"
)

reject(
    lambda: send(aid, accepted_at=1300),
    "Expired approval rejected"
)

reject(
    lambda: send(aid, accepted_at=999),
    "Pre-approval request rejected"
)

reject(
    lambda: send(aid, ids=(1,2,4)),
    "Changed inventory rejected"
)

reject(
    lambda: send(
        aid, auth=lambda *args: False
    ),
    "Revoked permission rejected"
)

db.execute("""
INSERT INTO wccr_terminal_enrollment_intent_v1
VALUES (1,'queued')
""")

reject(
    lambda: send(aid),
    "New enrollment blocks dispatch"
)

db.execute("""
DELETE FROM wccr_terminal_enrollment_intent_v1
""")

db.execute("""
INSERT INTO wccr_terminal_fingerprint_v1
VALUES (1,1,'active')
""")

reject(
    lambda: send(aid),
    "New active binding blocks dispatch"
)

db.execute("""
DELETE FROM wccr_terminal_fingerprint_v1
WHERE state='active'
""")

reject(
    lambda: confirm(aid),
    "Premature confirmation rejected"
)

job = send(aid)

ok(
    job["expected_after"] == (),
    "Authorized cleanup plan returned"
)

ok(
    load(db, aid)["state"] == "dispatched",
    "Approval consumed atomically"
)

reject(
    lambda: send(aid),
    "Replay rejected"
)

reject(
    lambda: approval(now=2000),
    "Unresolved dispatch blocks new operation"
)

reject(
    lambda: confirm(aid, key_id="OTHER"),
    "Wrong confirmation key rejected"
)

ok(
    confirm(aid)["state"] == "completed",
    "Verified empty scanner completes operation"
)

reject(
    lambda: confirm(aid),
    "Repeated confirmation rejected"
)

aid2 = approval(
    action="delete_one",
    target_id=3
)

ok(
    send(aid2)["expected_after"] == (1,2),
    "Single deletion authorization"
)

ok(
    confirm(aid2, ids=(1,))["state"]
    == "recovery_required",
    "Unexpected inventory requires recovery"
)

reject(
    lambda: approval(now=2000),
    "Recovery blocks new maintenance"
)

ok(
    load(db, aid2)["reason"]
    == "Remove old test fingerprints",
    "Administrative reason retained"
)

db.rollback()

ok(
    db.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_maintenance_approval_v1
    """).fetchone()[0] == 0,
    "Transaction rollback verified"
)

print("CORE_TESTS_PASS=" + str(checks))
assert checks == 28

db.close()