import ast
import sys
import textwrap
from pathlib import Path

stage = Path(sys.argv[1])
original = stage / "original"
candidate = stage / "candidate"

CONTINUATION = "terminal_admin_replacement_continuation_v1.py"
ROUTER = "terminal_employee_delete_router_v1.py"


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)


def read(name):
    return (original / name).read_text(
        encoding="utf-8-sig"
    )


def function(source, name):
    matches = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    check(len(matches) == 1, "Unique function: " + name)

    return matches[0]


def replace_function(source, name, replacement):
    node = function(source, name)

    lines = source.splitlines(keepends=True)

    return (
        "".join(lines[:node.lineno - 1])
        + replacement.strip()
        + "\n"
        + "".join(lines[node.end_lineno:])
    )


def write(name, source):
    compile(source, name, "exec")

    (candidate / name).write_text(
        source, encoding="utf-8"
    )

    check(True, "Candidate compilation: " + name)


# ============================================================
# 1. DURABLE NATIVE REPLACEMENT SCOPE
# ============================================================

source = read(CONTINUATION)

source = replace_function(
    source,
    "replacement_intent",
    '''
def replacement_intent(connection, approval_id):

    from services.terminal_employee_delete_scope_v1 import (
        TABLE as SCOPE_TABLE,
        load_scope,
        require_matching_intent,
    )

    exists = connection.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (SCOPE_TABLE,),
    ).fetchone()

    if exists is None:
        return None

    rows = connection.execute(
        f"""
        SELECT intent_id
        FROM {DELETE_TABLE}
        WHERE approval_id=?
        """,
        (approval_id,),
    ).fetchall()

    require(len(rows) <= 1)

    if not rows:
        return None

    scope = load_scope(
        connection,
        rows[0][0],
    )

    if scope is None:
        return None

    intent = require_matching_intent(
        connection,
        scope,
    )

    require(
        intent["state"] == "approved"
        and intent["approval_id"] == approval_id
    )

    if scope["operation"] != "reregister":
        return None

    return intent
''',
)

# Replace only the technical authorization statement.
# Existing employee policy, bridge permissions, exact
# binding checks and enrollment guards remain unchanged.

node = function(source, "continue_replacement")

calls = [
    item
    for item in ast.walk(node)
    if isinstance(item, ast.Expr)
    and isinstance(item.value, ast.Call)
    and isinstance(item.value.func, ast.Name)
    and item.value.func.id == "require_delete_authorized"
]

check(
    len(calls) == 1,
    "Unique technical authorization statement",
)

statement = calls[0]

replacement = '''
    # WCCR_NATIVE_REPLACEMENT_COMPLETION_V1

    from services.terminal_employee_maintenance_authorization_v1 import (
        authorization as employee_authorization,
    )

    authorize = employee_authorization(
        connection,
        authenticated_actor_id=actor_id,
        terminal_id=terminal_id,
        user_id=user_id,
        account_active=account_active,
        replacement=True,
    )

    require(
        authorize(
            actor_id,
            terminal_id,
            "delete_one",
        ) is True
    )
'''

lines = source.splitlines(keepends=True)

source = (
    "".join(lines[:statement.lineno - 1])
    + replacement
    + "".join(lines[statement.end_lineno:])
)

write(CONTINUATION, source)


# ============================================================
# 2. OPTIONAL REPLACEMENT AFTER VERIFIED COMPLETION
# ============================================================

source = read(ROUTER)

helper = '''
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


'''

anchor = "def complete("

check(
    source.count(anchor) == 1,
    "Unique completion insertion point",
)

source = source.replace(
    anchor,
    helper + anchor,
    1,
)


def integrate(source, name, employee_handler):

    node = function(source, name)

    body = ast.get_source_segment(source, node)

    old = "    return handler("

    check(
        body.count(old) == 1,
        "Unique handler return: " + name,
    )

    body = body.replace(
        old,
        "    result = handler(",
        1,
    )

    body += (
        "\n\n"
        f"    if handler is {employee_handler}:\n"
        "        return continue_verified_replacement(\n"
        "            db,\n"
        "            approval_id=approval_id,\n"
        "            context=context,\n"
        "            result=result,\n"
        "        )\n"
        "\n"
        "    return result\n"
    )

    return replace_function(source, name, body)


source = integrate(
    source,
    "complete",
    "complete_employee_delete",
)

source = integrate(
    source,
    "reconcile",
    "reconcile_employee_delete",
)

write(ROUTER, source)


# ============================================================
# 3. STRUCTURAL REGRESSION
# ============================================================

def functions(source):
    return {
        node.name: ast.dump(node)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


for filename, allowed in (
    (
        CONTINUATION,
        {
            "replacement_intent",
            "continue_replacement",
        },
    ),
    (
        ROUTER,
        {"complete", "reconcile"},
    ),
):

    before = functions(read(filename))

    after = functions(
        (candidate / filename).read_text(
            encoding="utf-8"
        )
    )

    for name, body in before.items():

        if name not in allowed:

            check(
                after.get(name) == body,
                "Unchanged function: " + name,
            )


print("=" * 76)
print("CANDIDATE BUILD: PASS")
print("NATIVE SCOPE SELECTION: IMPLEMENTED IN CANDIDATE")
print("DELEGATED CONTINUATION: IMPLEMENTED IN CANDIDATE")
print("SIGNED RESPONSE CONTRACT: PRESERVED IN CANDIDATE")
print("RUNTIME COMPLETION TESTS: PENDING")
print("PRODUCTION INSTALLATION: NOT PERFORMED")
print("=" * 76)