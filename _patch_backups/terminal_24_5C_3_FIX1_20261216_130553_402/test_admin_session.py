import ast
import sys
import sqlite3
import importlib.util

from pathlib import Path
from unittest.mock import patch


root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

ast.parse(
    candidate.read_text(
        encoding="utf-8-sig"
    )
)

print("PASS: Candidate Python syntax")

spec = importlib.util.spec_from_file_location(
    "wccr_admin_session_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

assert module.CHALLENGE_TTL == 30
assert module.IDLE_TTL == 30
assert module.ABSOLUTE_TTL == 900

print("PASS: Challenge timeout exactly 30 seconds")
print("PASS: Idle timeout exactly 30 seconds")
print("PASS: Absolute timeout exactly 900 seconds")

now = [1000.0]

service = module.TerminalAdminSessions(
    clock=lambda: now[0]
)

db = sqlite3.connect(":memory:")

allowed = {101, 102}

bindings = {
    10: 101,
    11: 101,
    20: 102,
    30: 103,
}


def identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    assert connection is db

    uid = bindings.get(fingerprint_id)

    if (
        uid not in allowed
        or not account_active(uid)
    ):

        raise module.AdminIdentityRejected(
            "Denied"
        )

    return {
        "user_id": uid,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }


def begin(terminal="T1"):

    return service.begin(
        terminal_uid=terminal
    )["challenge"]


def complete(
    challenge,
    finger=10,
    terminal="T1",
):

    return service.complete(
        db,
        terminal_uid=terminal,
        challenge=challenge,
        fingerprint_id=finger,
        account_active=lambda uid: uid in allowed,
    )


def authorize(token, terminal="T1"):

    return service.authorize(
        db,
        terminal_uid=terminal,
        session_token=token,
        account_active=lambda uid: uid in allowed,
    )


def login(finger=10, terminal="T1"):

    return complete(
        begin(terminal),
        finger,
        terminal,
    )["session_token"]


def denied(callback, label):

    try:

        callback()

    except module.AdminIdentityRejected:

        print("PASS:", label)

        return

    raise AssertionError(label)


with patch.object(
    module,
    "resolve_admin_identity",
    side_effect=identity,
):

    # TEST: terminal binding.

    challenge = begin()

    denied(
        lambda: complete(
            challenge,
            terminal="T2"
        ),
        "Challenge bound to terminal",
    )

    result = complete(challenge)

    token = result["session_token"]

    assert result["user_id"] == 101
    assert result["idle_timeout"] == 30
    assert result["absolute_timeout"] == 900

    print("PASS: Authorized employee session created")

    # TEST: challenge replay.

    denied(
        lambda: complete(challenge),
        "Challenge replay rejected",
    )

    assert authorize(token)["user_id"] == 101

    print("PASS: Valid session authorized")

    denied(
        lambda: authorize(token, "T2"),
        "Cross-terminal session rejected",
    )

    denied(
        lambda: authorize("0" * 64),
        "Forged session rejected",
    )

    denied(
        lambda: authorize("invalid"),
        "Malformed session rejected",
    )

    # TEST: new authentication invalidates old session.

    challenge = begin()

    denied(
        lambda: authorize(token),
        "New login invalidates old session",
    )

    denied(
        lambda: complete(challenge, 30),
        "Unauthorized employee rejected",
    )

    denied(
        lambda: complete(challenge, 10),
        "Failed login challenge consumed",
    )

    # TEST: challenge expiry boundary.

    challenge = begin()

    now[0] += 30

    denied(
        lambda: complete(challenge),
        "Challenge expires at exactly 30 seconds",
    )

    # TEST: both registered fingers.

    token = login(11)

    assert authorize(token)["user_id"] == 101

    print("PASS: Second finger uses same account")

    # TEST: delegated employee.

    token = login(20)

    assert authorize(token)["user_id"] == 102

    print("PASS: Delegated employee session")

    # TEST: 29 seconds remains valid.

    now[0] += 29

    assert authorize(token)["user_id"] == 102

    print("PASS: Session valid after 29 seconds")
    print("PASS: Authorized activity refreshes idle timeout")

    # TEST: exactly 30 seconds without activity.

    now[0] += 30

    denied(
        lambda: authorize(token),
        "Session expires after exactly 30 seconds idle",
    )

    denied(
        lambda: authorize(token),
        "Expired session cannot be restored",
    )

    # TEST: absolute lifetime with regular activity.
    #
    # 44 x 20 seconds = 880 seconds.
    # Every interval is below the 30-second idle timeout.
    # Final 20 seconds reaches the absolute 900-second limit.

    token = login()

    for _ in range(44):

        now[0] += 20

        assert authorize(token)["user_id"] == 101

    print("PASS: Active session remains valid at 880 seconds")

    now[0] += 20

    denied(
        lambda: authorize(token),
        "Absolute 900-second lifetime enforced",
    )

    # TEST: immediate permission revocation.

    token = login(20)

    allowed.remove(102)

    denied(
        lambda: authorize(token),
        "Permission revocation terminates session",
    )

    allowed.add(102)

    denied(
        lambda: authorize(token),
        "Revoked session cannot be restored",
    )

    # TEST: fingerprint reassignment.

    token = login()

    bindings[10] = 102

    denied(
        lambda: authorize(token),
        "Changed fingerprint owner rejected",
    )

    bindings[10] = 101

    # TEST: fingerprint removal.

    token = login()

    del bindings[10]

    denied(
        lambda: authorize(token),
        "Removed fingerprint terminates session",
    )

    bindings[10] = 101

    # TEST: manual logout.

    token = login()

    assert service.close(
        terminal_uid="T1",
        session_token=token,
    ) is True

    denied(
        lambda: authorize(token),
        "Closed session cannot be reused",
    )

    # TEST: terminal isolation.

    token1 = login(10, "T1")
    token2 = login(20, "T2")

    assert authorize(
        token1,
        "T1",
    )["user_id"] == 101

    assert authorize(
        token2,
        "T2",
    )["user_id"] == 102

    assert service.close(
        terminal_uid="T1",
        session_token=token1,
    ) is True

    assert authorize(
        token2,
        "T2",
    )["user_id"] == 102

    print("PASS: Independent terminal sessions")

    # TEST: server restart.

    token = login()

    restarted = module.TerminalAdminSessions(
        clock=lambda: now[0]
    )

    denied(
        lambda: restarted.authorize(
            db,
            terminal_uid="T1",
            session_token=token,
            account_active=lambda uid: True,
        ),
        "Restart invalidates previous session",
    )

db.close()

print("DATABASE: ISOLATED MEMORY ONLY")
print("IDENTITY RESOLVER: MOCKED")
print("CORE SESSION TESTS: PASS")