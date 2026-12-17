"""Durable authorization scope for native employee deletion.

Scope is bound to an existing employee delete intent.
The caller owns the authenticated SQLite transaction.

No physical scanner commands.
No attendance changes.
No implicit commits.
"""

from services.terminal_employee_delete_intent_v1 import (
    TABLE as INTENT_TABLE,
    transaction,
    get_intent,
    active_binding,
)

from services.terminal_employee_maintenance_authorization_v1 import (
    authorization,
)


# WCCR_EMPLOYEE_DELETE_SCOPE_V1

TABLE = "wccr_terminal_employee_delete_scope_v1"

IDENTITY_FIELDS = (
    "intent_id",
    "actor_id",
    "terminal_id",
    "user_id",
    "finger_slot",
    "binding_id",
    "binding_verified_at",
    "target_id",
    "inventory_request_id",
    "created_at",
)

SCHEMA = f"""
CREATE TABLE {TABLE} (
    intent_id TEXT PRIMARY KEY NOT NULL,
    actor_id INTEGER NOT NULL CHECK(actor_id > 0),
    terminal_id INTEGER NOT NULL CHECK(terminal_id > 0),
    user_id INTEGER NOT NULL CHECK(user_id > 0),
    finger_slot INTEGER NOT NULL CHECK(finger_slot IN (1,2)),
    binding_id INTEGER NOT NULL CHECK(binding_id > 0),
    binding_verified_at TEXT NOT NULL,
    target_id INTEGER NOT NULL CHECK(target_id BETWEEN 1 AND 65534),
    inventory_request_id TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL CHECK(created_at > 0),
    operation TEXT NOT NULL CHECK(operation IN ('delete','reregister')),

    FOREIGN KEY(intent_id)
        REFERENCES {INTENT_TABLE}(intent_id)
)
"""

UPDATE_TRIGGER = f"""
CREATE TRIGGER wccr_delete_scope_no_update_v1
BEFORE UPDATE ON {TABLE}
BEGIN
    SELECT RAISE(ABORT, 'Employee delete scope is immutable');
END
"""

DELETE_TRIGGER = f"""
CREATE TRIGGER wccr_delete_scope_no_delete_v1
BEFORE DELETE ON {TABLE}
BEGIN
    SELECT RAISE(ABORT, 'Employee delete scope cannot be removed');
END
"""


def require(condition, message):

    if condition is not True:
        raise PermissionError(message)


def install_schema(db):

    transaction(db)

    db.execute("SAVEPOINT wccr_delete_scope_schema_v1")

    try:

        db.execute(SCHEMA)
        db.execute(UPDATE_TRIGGER)
        db.execute(DELETE_TRIGGER)

    except BaseException:

        db.execute(
            "ROLLBACK TO wccr_delete_scope_schema_v1"
        )
        db.execute(
            "RELEASE wccr_delete_scope_schema_v1"
        )

        raise

    db.execute(
        "RELEASE wccr_delete_scope_schema_v1"
    )


def load_scope(db, intent_id):

    transaction(db)

    require(
        type(intent_id) is str
        and bool(intent_id),
        "Invalid delete intent identity",
    )

    cursor = db.execute(
        f"SELECT * FROM {TABLE} WHERE intent_id=?",
        (intent_id,),
    )

    row = cursor.fetchone()

    if row is None:
        return None

    return dict(zip(
        [column[0] for column in cursor.description],
        row,
    ))


def require_matching_intent(db, scope):

    transaction(db)

    require(
        type(scope) is dict,
        "Employee delete scope required",
    )

    intent = get_intent(db, scope["intent_id"])

    require(
        intent is not None,
        "Original delete intent missing",
    )

    for field in IDENTITY_FIELDS:

        require(
            type(intent[field]) is type(scope[field])
            and intent[field] == scope[field],
            "Employee delete identity changed: " + field,
        )

    require(
        scope["operation"] in ("delete", "reregister"),
        "Invalid employee operation",
    )

    return intent


def scoped_authorization(db, scope, *, account_active):

    transaction(db)

    intent = require_matching_intent(db, scope)

    require(
        intent["state"] in ("waiting_inventory", "approved"),
        "Delete intent is not actionable",
    )

    authorize = authorization(
        db,
        authenticated_actor_id=scope["actor_id"],
        terminal_id=scope["terminal_id"],
        user_id=scope["user_id"],
        account_active=account_active,
        replacement=scope["operation"] == "reregister",
    )

    require(
        authorize(
            scope["actor_id"],
            scope["terminal_id"],
            "delete_one",
        ) is True,
        "Employee maintenance permission denied",
    )

    return authorize


def bind_intent(
    db,
    *,
    intent_id,
    authenticated_actor_id,
    terminal_id,
    user_id,
    finger_slot,
    binding_id,
    target_id,
    operation,
    account_active,
):

    transaction(db)

    require(
        type(operation) is str
        and operation in ("delete", "reregister"),
        "Invalid employee operation",
    )

    for value in (
        authenticated_actor_id,
        terminal_id,
        user_id,
        binding_id,
        target_id,
    ):

        require(
            type(value) is int and value > 0,
            "Invalid employee operation identity",
        )

    require(
        type(finger_slot) is int
        and finger_slot in (1,2),
        "Invalid fingerprint slot",
    )

    require(
        target_id <= 65534,
        "Invalid fingerprint identity",
    )

    intent = get_intent(db, intent_id)

    require(
        intent is not None
        and intent["state"] == "waiting_inventory"
        and intent["approval_id"] is None,
        "New waiting delete intent required",
    )

    expected = {
        "actor_id": authenticated_actor_id,
        "terminal_id": terminal_id,
        "user_id": user_id,
        "finger_slot": finger_slot,
        "binding_id": binding_id,
        "target_id": target_id,
    }

    for field, value in expected.items():

        require(
            type(intent[field]) is type(value)
            and intent[field] == value,
            "Delete intent identity mismatch: " + field,
        )

    binding = active_binding(
        db,
        terminal_id,
        user_id,
        finger_slot,
        target_id,
    )

    require(
        binding == (
            binding_id,
            intent["binding_verified_at"],
        ),
        "Verified fingerprint binding changed",
    )

    scope = {
        field: intent[field]
        for field in IDENTITY_FIELDS
    }

    scope["operation"] = operation

    scoped_authorization(
        db,
        scope,
        account_active=account_active,
    )

    require(
        load_scope(db, intent_id) is None,
        "Delete intent scope already exists",
    )

    fields = IDENTITY_FIELDS + ("operation",)

    db.execute("SAVEPOINT wccr_delete_scope_bind_v1")

    try:

        db.execute(
            f"""
            INSERT INTO {TABLE}
            ({",".join(fields)})
            VALUES ({",".join("?" for _ in fields)})
            """,
            tuple(scope[field] for field in fields),
        )

        persisted = load_scope(db, intent_id)

        require(
            persisted == scope,
            "Persisted employee scope mismatch",
        )

    except BaseException:

        db.execute(
            "ROLLBACK TO wccr_delete_scope_bind_v1"
        )

        db.execute(
            "RELEASE wccr_delete_scope_bind_v1"
        )

        raise

    db.execute(
        "RELEASE wccr_delete_scope_bind_v1"
    )

    return persisted


def authorize_intent(db, *, intent_id, account_active):

    transaction(db)

    scope = load_scope(db, intent_id)

    require(
        scope is not None,
        "Native employee delete scope missing",
    )

    scoped_authorization(
        db,
        scope,
        account_active=account_active,
    )

    def authorize(actor_id, terminal_id, action):

        try:

            current = load_scope(db, intent_id)

            require(
                current == scope,
                "Employee delete scope changed",
            )

            current_authorize = scoped_authorization(
                db,
                current,
                account_active=account_active,
            )

            return current_authorize(
                actor_id,
                terminal_id,
                action,
            ) is True

        except Exception:

            return False

    return authorize