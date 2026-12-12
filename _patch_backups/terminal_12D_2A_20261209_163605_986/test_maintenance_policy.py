import sqlite3

from terminal_maintenance_policy_v1 import (
    MaintenanceRejected,
    inventory,
    plan_delete,
    verify_before,
    verify_after,
)

db = sqlite3.connect(":memory:")
db.execute("PRAGMA foreign_keys=ON")

db.execute("""
CREATE TABLE wccr_terminal_fingerprint_v1 (
    terminal_id INTEGER NOT NULL,
    fingerprint_id INTEGER,
    state TEXT NOT NULL
)
""")

db.commit()
db.execute("BEGIN IMMEDIATE")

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
    raise AssertionError("Expected rejection: " + name)


def rows(*items):
    db.execute(
        "DELETE FROM wccr_terminal_fingerprint_v1"
    )
    db.executemany(
        """
        INSERT INTO wccr_terminal_fingerprint_v1
        VALUES (?,?,?)
        """,
        items
    )


def plan(action="delete_all", target=None,
         physical=(1,2,3), terminal=1):

    return plan_delete(
        db,
        terminal_id=terminal,
        physical_inventory=physical,
        action=action,
        target_id=target,
    )


rows(
    (1,1,"revoked"),
    (1,2,"revoked"),
    (1,3,"recovery_required"),
)

p = plan()

ok(p["remove"] == (1,2,3),
   "Current TEST cleanup permitted by safety policy")

ok(p["expected_after"] == (),
   "Full cleanup expects empty scanner")

ok(p["recovery_ids"] == (3,),
   "Recovery fingerprint identified")

ok(verify_before(p,[3,2,1]),
   "Canonical inventory comparison")

ok(verify_after(p,[]),
   "Empty scanner verified")

reject(lambda: verify_after(p,[3]),
       "Incomplete cleanup rejected")

reject(lambda: verify_before(p,[1,2,4]),
       "Changed inventory rejected")

p = plan("delete_one",3)

ok(p["expected_after"] == (1,2),
   "Exact single deletion planned")

ok(verify_after(p,[1,2]),
   "Single deletion verified")

reject(lambda: verify_after(p,[1]),
       "Unexpected extra deletion rejected")

reject(lambda: plan("delete_one",4),
       "Unknown fingerprint rejected")

reject(lambda: plan("delete_one",0),
       "Invalid fingerprint rejected")

reject(lambda: plan(physical=(1,1,3)),
       "Duplicate inventory rejected")

reject(lambda: plan(physical=(1,2,65535)),
       "Reserved fingerprint ID rejected")

reject(lambda: plan(physical=()),
       "Empty scanner operation rejected")

reject(lambda: plan("unknown"),
       "Unknown action rejected")

reject(lambda: plan(target=3),
       "Unexpected full cleanup target rejected")

rows(
    (1,1,"active"),
    (1,3,"recovery_required"),
)

reject(lambda: plan(),
       "Full cleanup blocked by active binding")

reject(lambda: plan("delete_one",1),
       "Active fingerprint protected")

ok(plan("delete_one",3)["expected_after"] == (1,2),
   "Recovery cleanup preserves active fingerprint")

reject(lambda: plan("delete_one",3,physical=(2,3)),
       "Missing active binding blocks maintenance")

rows((1,2,"pending"))

reject(lambda: plan(),
       "Pending enrollment blocks cleanup")

rows((1,None,"pending"))

reject(lambda: plan(),
       "Unassigned enrollment blocks cleanup")

rows((1,1,"unexpected"))

reject(lambda: plan(),
       "Unknown database state rejected")

rows(
    (1,3,"recovery_required"),
    (2,1,"active"),
)

ok(plan()["remove"] == (1,2,3),
   "Other terminal isolated")

reject(lambda: plan(terminal=True),
       "Invalid terminal identity rejected")

db.rollback()

reject(lambda: plan(),
       "Transaction required")

print("CORE_TESTS_PASS=" + str(checks))

assert checks == 27
db.close()