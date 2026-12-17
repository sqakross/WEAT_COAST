import ast
import sys
import uuid
import sqlite3
import importlib.util

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

ast.parse(
    candidate.read_text(encoding="utf-8-sig")
)

print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_binding_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def check(condition, label):

    if not condition:

        raise AssertionError(label)

    print("PASS:", label)


def denied(callback, label):

    try:

        callback()

    except module.AdminIdentityRejected:

        print("PASS:", label)
        return

    raise AssertionError(label)


context = {
    "terminal_id": 1,
    "terminal_uid": "TEST-TERMINAL",
    "scanner_uid": "02:00:00:00:00:01",
    "key_id": str(uuid.uuid4()),
    "session_id": str(uuid.uuid4()),
}

different_contexts = {
    "Terminal ID": {
        **context,
        "terminal_id": 2,
    },
    "Terminal UID": {
        **context,
        "terminal_uid": "OTHER-TERMINAL",
    },
    "Scanner": {
        **context,
        "scanner_uid": "02:00:00:00:00:02",
    },
    "Signing key": {
        **context,
        "key_id": str(uuid.uuid4()),
    },
    "Signed session": {
        **context,
        "session_id": str(uuid.uuid4()),
    },
}

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("BEGIN")

clock = [1000.0]

allowed = {101, 102}

owners = {
    10: 101,
    11: 101,
    20: 102,
    30: 103,
}


def active(uid):

    return uid in allowed


def identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    assert connection is db
    assert connection.in_transaction

    uid = owners.get(fingerprint_id)

    if uid is None or not account_active(uid):

        raise module.AdminIdentityRejected(
            "Access denied"
        )

    return {
        "user_id": uid,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }


sessions = module.BoundAdminSessions(
    clock=lambda: clock[0]
)


def begin(ctx=context):

    return sessions.begin(
        context=ctx
    )["challenge"]


def complete(challenge, finger=10, ctx=context):

    return sessions.complete(
        db,
        context=ctx,
        challenge=challenge,
        fingerprint_id=finger,
        account_active=active,
    )


def login(finger=10, ctx=context):

    return complete(
        begin(ctx),
        finger,
        ctx,
    )["session_token"]


def authorize(token, ctx=context, activity=False):

    return sessions.authorize(
        db,
        context=ctx,
        session_token=token,
        account_active=active,
        activity=activity,
    )


def close(token, ctx=context):

    return sessions.close(
        context=ctx,
        session_token=token,
    )


with patch.object(
    module,
    "resolve_admin_identity",
    side_effect=identity,
):

    challenge = begin()

    for label, other in different_contexts.items():

        denied(
            lambda: complete(
                challenge,
                ctx=other,
            ),
            "Challenge rejects changed " + label,
        )

    result = complete(challenge)

    token = result["session_token"]

    check(
        result["user_id"] == 101,
        "Bound administrator authentication",
    )

    check(
        result["idle_timeout"] == 30,
        "30 second inactivity timeout",
    )

    check(
        authorize(token)["terminal_id"] == 1,
        "Verified terminal ID returned",
    )

    denied(
        lambda: complete(challenge),
        "Consumed challenge rejected",
    )

    for label, other in different_contexts.items():

        denied(
            lambda: authorize(token, other),
            "Admin token rejects changed " + label,
        )

        if other["terminal_uid"] != context["terminal_uid"]:

            check(
                close(token, other) is False,
                "Foreign terminal cannot close original session",
            )

        else:

            denied(
                lambda: close(token, other),
                "Close rejects changed " + label,
            )

        check(
            authorize(token)["user_id"] == 101,
            "Original authorization preserved after foreign close",
        )

    check(
        authorize(token)["user_id"] == 101,
        "Original session remains valid",
    )

    denied(
        lambda: authorize("a" * 64),
        "Forged admin token rejected",
    )

    clock[0] += 29

    check(
        authorize(token)["user_id"] == 101,
        "Background authorization before expiry",
    )

    clock[0] += 1

    denied(
        lambda: authorize(token),
        "Background polling does not refresh timeout",
    )

    token = login()

    clock[0] += 29

    authorize(
        token,
        activity=True,
    )

    clock[0] += 29

    check(
        authorize(token)["user_id"] == 101,
        "Genuine activity extends session",
    )

    clock[0] += 1

    denied(
        lambda: authorize(token),
        "Extended session expires after inactivity",
    )

    token = login(11)

    check(
        authorize(token)["user_id"] == 101,
        "Second finger resolves same employee",
    )

    token = login(20)

    check(
        authorize(token)["user_id"] == 102,
        "Delegated employee allowed",
    )

    denied(
        lambda: login(30),
        "Unauthorized employee rejected",
    )

    token = login()

    allowed.remove(101)

    denied(
        lambda: authorize(token),
        "Permission revocation invalidates session",
    )

    allowed.add(101)

    denied(
        lambda: authorize(token),
        "Revoked session cannot be restored",
    )

    token = login()

    owners[10] = 102

    denied(
        lambda: authorize(token),
        "Fingerprint owner change invalidates session",
    )

    owners[10] = 101

    token = login()

    del owners[10]

    denied(
        lambda: authorize(token),
        "Deleted fingerprint invalidates session",
    )

    owners[10] = 101

    token = login()

    check(
        close(token) is True,
        "Bound session closed",
    )

    check(
        close(token) is False,
        "Repeated close is harmless",
    )

    denied(
        lambda: authorize(token),
        "Closed session rejected",
    )

    challenge = begin()

    clock[0] += 30

    denied(
        lambda: complete(challenge),
        "Expired challenge rejected",
    )

    token = login()

    for _ in range(44):

        clock[0] += 20

        authorize(
            token,
            activity=True,
        )

    clock[0] += 20

    denied(
        lambda: authorize(token),
        "Absolute timeout remains enforced",
    )

    token = login()

    new_context = different_contexts["Signed session"]

    new_token = login(ctx=new_context)

    denied(
        lambda: authorize(token),
        "New signed session invalidates old admin token",
    )

    check(
        authorize(
            new_token,
            new_context,
        )["user_id"] == 101,
        "New signed session authorized independently",
    )

    other = different_contexts["Terminal UID"]

    other_token = login(ctx=other)

    check(
        authorize(other_token, other)["user_id"] == 101,
        "Independent terminal authorized",
    )

    check(
        authorize(
            new_token,
            new_context,
        )["user_id"] == 101,
        "Independent terminal does not invalidate session",
    )

    denied(
        lambda: close(new_token, other),
        "Foreign token cannot close active independent terminal",
    )

    denied(
        lambda: close(other_token, new_context),
        "Independent terminal token cannot close original terminal",
    )

    check(
        authorize(other_token, other)["user_id"] == 101,
        "Independent terminal session preserved",
    )

    check(
        authorize(new_token, new_context)["user_id"] == 101,
        "Original terminal session preserved",
    )

    restarted = module.BoundAdminSessions(
        clock=lambda: clock[0]
    )

    denied(
        lambda: restarted.authorize(
            db,
            context=new_context,
            session_token=new_token,
            account_active=active,
        ),
        "Restart fails closed",
    )

    invalid = dict(context)
    del invalid["session_id"]

    denied(
        lambda: begin(invalid),
        "Missing signed session rejected",
    )

    denied(
        lambda: begin({
            **context,
            "scanner_uid": "INVALID",
        }),
        "Malformed scanner identity rejected",
    )

    denied(
        lambda: begin({
            **context,
            "terminal_id": True,
        }),
        "Boolean terminal identity rejected",
    )

db.rollback()
db.close()

print("=" * 76)
print("DATABASE: ISOLATED MEMORY ONLY")
print("IDENTITY RESOLVER: MOCKED")
print("SESSION BINDING: ACTUAL")
print("CORE ADMIN BINDING TESTS: PASS")
print("=" * 76)