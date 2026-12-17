import ast
import sys

from pathlib import Path

previous = Path(sys.argv[1])
target = Path(sys.argv[2])

source = previous.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

boundary = [
    node for node in tree.body
    if isinstance(node, ast.With)
    and any(
        "ExitStack" in ast.unparse(item.context_expr)
        for item in node.items
    )
]

assert len(boundary) == 1, (
    "Exact signed test boundary required"
)

block = boundary[0]

start = [
    node for node in block.body
    if isinstance(node, ast.Expr)
    and isinstance(node.value, ast.Call)
    and any(
        isinstance(arg, ast.Constant)
        and isinstance(arg.value, str)
        and "CORE 1: SIGNED ADMIN AUTHENTICATION"
        in arg.value
        for arg in node.value.args
    )
]

assert len(start) == 1, (
    "Exact signed authentication boundary required"
)

lines = source.splitlines(keepends=True)

prefix = "".join(
    lines[:start[0].lineno - 1]
)

tests = r'''

    print("=" * 76)
    print("WCCR TERMINAL - STEP 24.9A.1")
    print("MODE: REAL ECDSA + ACTUAL TRANSACTION GUARD")
    print("=" * 76)

    check(
        candidate_hash ==
        "D60D878035DAC2A8DB4AEB714424831F81"
        "D4E8FEC9F8F171B5B353439988FF85",
        "Exact activity candidate",
    )

    check(
        admin.ACTIONS["admin.activity"]
        == "ADMIN_ACTIVITY",
        "Distinct activity action",
    )

    # Use deterministic time for administrative
    # inactivity only. The signed authorization
    # retains its original verified time fixture.

    idle_clock = [1000.0]

    sessions._clock = lambda: idle_clock[0]

    print("\nCORE 1: REAL SIGNED ADMIN ACTIVITY")

    challenge = send(
        main,
        "admin.begin",
        {},
    )["challenge"]

    token = send(
        main,
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )["session_token"]

    check(
        len(sessions._sessions) == 1,
        "Exactly one authenticated session",
    )

    uid = next(iter(sessions._sessions))

    def deadline():

        return sessions._sessions[uid][
            "idle_expires"
        ]

    def activity():

        return send(
            main,
            "admin.activity",
            {"session_token": token},
        )

    def catalog():

        return send(
            main,
            "admin.catalog",
            {"session_token": token},
        )

    check(
        deadline() == 1030.0,
        "Initial signed session timeout: 30 seconds",
    )

    idle_clock[0] = 1020.0

    catalog()

    check(
        deadline() == 1030.0,
        "Signed catalog does not extend timeout",
    )

    before = request_count()

    result = activity()

    check(
        result == {
            "active": True,
            "idle_timeout": 30,
        },
        "Actual signed activity accepted",
    )

    check(
        deadline() == 1050.0,
        "Signed activity refreshes timeout",
    )

    check(
        request_count() == before + 1,
        "Signed activity request persisted",
    )

    print("\nCORE 2: REPLAY AND PAYLOAD PROTECTION")

    idle_clock[0] = 1025.0

    data = prepare(
        "admin.activity",
        {"session_token": token},
    )

    execute(
        main,
        "admin.activity",
        data,
    )

    check(
        deadline() == 1055.0,
        "Second genuine activity accepted",
    )

    before = request_count()

    idle_clock[0] = 1030.0

    rejected(
        lambda: execute(
            main,
            "admin.activity",
            data,
        ),
        "Exact signed activity replay rejected",
    )

    check(
        request_count() == before,
        "Replay did not create request record",
    )

    check(
        deadline() == 1055.0,
        "Replay did not refresh timeout",
    )

    modified = prepare(
        "admin.activity",
        {"session_token": token},
    )

    modified["payload"] = admin.canonical_bytes(
        "admin.activity",
        {"session_token": "b" * 64},
    )

    rejected(
        lambda: service.execute(
            main,
            modified,
            "admin.activity",
        ),
        "Modified signed activity payload rejected",
    )

    check(
        deadline() == 1055.0,
        "Modified payload did not refresh timeout",
    )

    rejected(
        lambda: send(
            main,
            "admin.activity",
            {"session_token": "c" * 64},
        ),
        "Valid signature with foreign admin token rejected",
    )

    check(
        deadline() == 1055.0,
        "Foreign token preserved genuine session",
    )

    check(
        not main.in_transaction,
        "Rejected requests leave no transaction",
    )

    print("\nCORE 3: EXACT INACTIVITY EXPIRATION")

    idle_clock[0] = 1054.0

    catalog()

    check(
        deadline() == 1055.0,
        "Background catalog cannot prevent expiration",
    )

    idle_clock[0] = 1055.0

    rejected(
        activity,
        "Signed activity at exact expiration rejected",
    )

    rejected(
        catalog,
        "Expired signed catalog rejected",
    )

    check(
        uid not in sessions._sessions,
        "Expired session removed",
    )

    print("\nCORE 4: REAUTHENTICATION AND PERMISSION")

    challenge = send(
        main,
        "admin.begin",
        {},
    )["challenge"]

    token = send(
        main,
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )["session_token"]

    check(
        deadline() == 1085.0,
        "Reauthentication creates fresh timeout",
    )

    activity()

    allowed.remove(101)

    rejected(
        activity,
        "Revoked administrator cannot refresh session",
    )

    allowed.add(101)

    check(
        uid not in sessions._sessions,
        "Revoked administrator session invalidated",
    )

    print("\nCORE 5: ACTUAL COMMIT FAILURE")

    challenge = send(
        main,
        "admin.begin",
        {},
    )["challenge"]

    token = send(
        main,
        "admin.complete",
        {
            "challenge": challenge,
            "fingerprint_id": 10,
        },
    )["session_token"]

    main.execute("""
        CREATE TABLE activity_parent(
            id INTEGER PRIMARY KEY
        )
    """)

    main.execute("""
        CREATE TABLE activity_child(
            id INTEGER PRIMARY KEY,
            parent_id INTEGER NOT NULL,
            FOREIGN KEY(parent_id)
                REFERENCES activity_parent(id)
                DEFERRABLE INITIALLY DEFERRED
        )
    """)

    main.commit()

    actual_authorize = sessions.authorize

    def authorize_with_commit_failure(
        connection,
        **kwargs,
    ):

        result = actual_authorize(
            connection,
            **kwargs,
        )

        if kwargs.get("activity") is True:

            connection.execute("""
                INSERT INTO activity_child
                    (id, parent_id)
                VALUES (1, 999)
            """)

            check(
                connection.in_transaction,
                "Deferred failure injected inside actual transaction",
            )

        return result

    before = request_count()

    idle_clock[0] += 5.0

    with patch.object(
        sessions,
        "authorize",
        side_effect=authorize_with_commit_failure,
    ):

        rejected(
            activity,
            "Actual deferred commit failure rejected",
        )

    check(
        uid not in sessions._sessions,
        "Failed commit invalidates refreshed session",
    )

    check(
        request_count() == before,
        "Failed activity request rolled back",
    )

    check(
        main.execute(
            "SELECT COUNT(*) FROM activity_child"
        ).fetchone()[0] == 0,
        "Deferred failure row rolled back",
    )

    check(
        not main.in_transaction,
        "Actual guard completed rollback",
    )

    print("\nCORE 6: FINAL INTEGRITY")

    check(
        main.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "Isolated SQLite integrity",
    )

    check(
        not main.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        "Isolated foreign key integrity",
    )

main.close()
original_db.close()

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate) == candidate_hash,
    "Activity candidate unchanged",
)

check(
    sha(fixture) == fixture_hash,
    "ECDSA fixture unchanged",
)

print("=" * 76)
print("REAL ECDSA ACTIVITY: PASS")
print("SIGNED REPLAY PROTECTION: PASS")
print("EXACT 30 SECOND TIMEOUT: PASS")
print("PERMISSION REVOCATION: PASS")
print("ACTUAL TRANSACTION ROLLBACK: PASS")
print("PRODUCTION SOURCE PROTECTION: PASS")
print("RESULT: STEP 24.9A.1 PASS")
print("=" * 76)
'''

# Verify actual clock attribute rather than assuming
# the name used by the bound-session implementation.

binding_path = (
    Path(sys.argv[3])
    / "services"
    / "terminal_admin_session_binding_v1.py"
)

binding_tree = ast.parse(
    binding_path.read_text(encoding="utf-8-sig")
)

classes = [
    node for node in binding_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "BoundAdminSessions"
]

assert len(classes) == 1

constructors = [
    node for node in classes[0].body
    if isinstance(node, ast.FunctionDef)
    and node.name == "__init__"
]

assert len(constructors) == 1

clock_attributes = []

for node in ast.walk(constructors[0]):

    if not isinstance(node, ast.Assign):
        continue

    if not (
        isinstance(node.value, ast.Name)
        and node.value.id == "clock"
    ):
        continue

    for item in node.targets:

        if (
            isinstance(item, ast.Attribute)
            and isinstance(item.value, ast.Name)
            and item.value.id == "self"
        ):

            clock_attributes.append(item.attr)

assert len(clock_attributes) == 1, (
    "Exact administrative clock attribute required"
)

tests = tests.replace(
    "sessions._clock =",
    "sessions." + clock_attributes[0] + " =",
    1,
)

candidate_source = prefix + tests

compile(
    candidate_source,
    str(target),
    "exec",
)

target.write_bytes(
    candidate_source.encode("utf-8")
)

print("PASS: Actual bound-session clock located")
print("PASS: Previously verified ECDSA setup reused")
print("PASS: Previous CORE test bodies excluded")
print("PASS: New activity test syntax")
print("RUNNER:", target)