import sys
import time
import json
import uuid
import sqlite3
import hashlib
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

protected = {
    "services/terminal_attendance_http_v1.py":
        "7BD2399F259BD73B171AD322EA844C94C3281682A9ECB2A2DA8CEBF46E00BBB9",
    "services/terminal_attendance_v1.py":
        "759A540B7CFB8E0C85C0C4B5147A26ABFDE560B2F71EDC7C40FC265121DC0BAD",
    "services/terminal_attendance_payload_v1.py":
        "6F4A92D6966FED84811973AC581D4E7F88073D6CF03181802B8450BBC29EF3C1",
    "services/terminal_session_schema_v1.py":
        "A0805C48F87B7D87D086DE113CA25A4EBD65BDF1C0867EC1CF71783DA7B87D7E",
    "services/terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",
    "services/terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
    "services/terminal_session_service_v1.py":
        "93D0019307D17C273A2DF67DC3E41C5E65C45B9A681FC574B422F0BBE3FCEA66",
    "services/terminal_session_policy_v1.py":
        "5225FFE08BC51AD9CBB0CA6E3EDF10D56ED50BA5F11B86616839E66683086598",
    "services/terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",
    "services/terminal_storage_v1.py":
        "F9FDF6E06F8648CADD47933855BDC3F664942E405915F645A433BEB1D95804E5",
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "mobile_api/mobile_clock_attendance_adapter_v37.py":
        "03703CF9C8237E5C4C6A4FBF6F7ABA34602F6621380F92852B712E0332324083",
}

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message, flush=True)

def verify_sources():
    for relative, expected in protected.items():
        actual = hashlib.sha256(
            (root / relative).read_bytes()
        ).hexdigest().upper()

        check(actual == expected, "Checkpoint: " + relative)

print("=" * 80)
print("WCCR TERMINAL - STEP 17.4C.4 FIX2")
print("REAL GUARDED SESSION AND ATTENDANCE TRANSACTION")
print("MODE: ISOLATED SQLITE")
print("PRODUCTION DATABASE CONNECTION: NO")
print("=" * 80)

db = None

try:
    verify_sources()

    from services import terminal_session_crypto_v1 as crypto
    from services import terminal_session_schema_v1 as schema
    from services import terminal_session_service_v1 as session_service
    from services import terminal_session_policy_v1 as policy
    from services import terminal_attendance_http_v1 as http
    from services import terminal_attendance_payload_v1 as payload_module

    from services.terminal_session_authorization_v1 import (
        TerminalSessionAuthorization,
        action_message,
    )

    from services.terminal_session_runtime_guard_v1 import (
        GuardedTerminalSessionService,
        GuardedTerminalSessionAuthorization,
    )

    from services.terminal_session_service_v1 import (
        TerminalSessionService,
        request_message,
    )

    from services.terminal_maintenance_approval_v1 import (
        SCHEMA,
        INDEX,
    )

    from services.terminal_employee_delete_storage_v1 import (
        install_schema,
    )

    from services.terminal_attendance_v1 import (
        TerminalAttendanceError,
    )

    from mobile_api.mobile_clock_attendance_adapter_v37 import (
        AttendanceAdapterError,
    )

    from cryptography.hazmat.primitives import (
        hashes,
        serialization,
    )

    from cryptography.hazmat.primitives.asymmetric import ec

    from cryptography.hazmat.primitives.asymmetric.utils import (
        decode_dss_signature,
        encode_dss_signature,
    )

    check(
        http.GuardedTerminalSessionAuthorization
        is GuardedTerminalSessionAuthorization,
        "Actual guarded HTTP authorization dependency"
    )

    check(
        GuardedTerminalSessionAuthorization.execute
        is TerminalSessionAuthorization.execute,
        "Actual signed request execution retained"
    )

    db = sqlite3.connect(":memory:")

    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA recursive_triggers=ON")

    db.executescript("""
        CREATE TABLE user (
            id INTEGER PRIMARY KEY,
            employee_time_tracking_enabled INTEGER NOT NULL,
            employee_auto_lunch_enabled INTEGER NOT NULL
        );

        CREATE TABLE wccr_terminals_v1 (
            id INTEGER PRIMARY KEY,
            terminal_uid TEXT UNIQUE NOT NULL,
            scanner_uid TEXT NOT NULL,
            enabled INTEGER NOT NULL
        );

        CREATE TABLE wccr_terminal_device_keys_v1 (
            key_id TEXT PRIMARY KEY,
            terminal_id INTEGER NOT NULL
                REFERENCES wccr_terminals_v1(id),
            public_key_der BLOB NOT NULL,
            public_key_sha256 TEXT NOT NULL,
            status TEXT NOT NULL,
            revoked_at INTEGER
        );

        CREATE TABLE wccr_terminal_employee_policy_v1 (
            user_id INTEGER PRIMARY KEY,
            enabled INTEGER NOT NULL
        );

        CREATE TABLE wccr_terminal_fingerprint_v1 (
            id INTEGER PRIMARY KEY,
            terminal_id INTEGER,
            user_id INTEGER,
            finger_slot INTEGER,
            fingerprint_id INTEGER,
            state TEXT,
            verified_at TEXT
        );

        CREATE TABLE employee_time_shifts (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES user(id),
            started_at TEXT NOT NULL,
            ended_at TEXT,
            status TEXT NOT NULL,
            requires_review INTEGER NOT NULL,
            auto_lunch_enabled INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE UNIQUE INDEX one_open_shift
        ON employee_time_shifts(user_id)
        WHERE ended_at IS NULL;

        CREATE TABLE employee_time_events (
            id INTEGER PRIMARY KEY,
            shift_id INTEGER NOT NULL
                REFERENCES employee_time_shifts(id),
            user_id INTEGER NOT NULL REFERENCES user(id),
            event_type TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            note TEXT
        );

        CREATE TABLE wccr_terminal_session_policy_v1 (
            id INTEGER PRIMARY KEY CHECK(id=1),
            enabled INTEGER NOT NULL CHECK(enabled IN (0,1)),
            generation INTEGER NOT NULL CHECK(generation>=0)
        );

        INSERT INTO wccr_terminal_session_policy_v1
        VALUES (1,1,0);

        INSERT INTO user VALUES
            (1,1,0),
            (10,1,1),
            (20,1,0);

        INSERT INTO wccr_terminal_employee_policy_v1
        VALUES (10,1),(20,1);

        INSERT INTO wccr_terminal_fingerprint_v1 VALUES
            (100,1,10,1,8,'active','verified1'),
            (101,1,10,2,9,'active','verified2'),
            (102,1,20,1,10,'active','verified3');
    """)

    db.execute("BEGIN IMMEDIATE")
    db.execute(SCHEMA)
    db.execute(INDEX)
    install_schema(db)
    db.commit()

    check(True, "Actual employee maintenance schema initialized")

    schema.install_isolated_schema(db)

    check(
        len(schema.DDL) == 23,
        "Complete session DDL installed"
    )

    check(
        db.execute("""
            SELECT last_seen
            FROM wccr_terminal_session_clock_v1
            WHERE id=1
        """).fetchone() == (0,),
        "Actual persistent session clock initialized"
    )

    triggers = db.execute("""
        SELECT name FROM sqlite_master
        WHERE type='trigger'
          AND name LIKE 'wccr_session_%'
        ORDER BY name
    """).fetchall()

    check(
        len(triggers) == 14,
        "All actual session SQL triggers installed"
    )

    private_key = ec.generate_private_key(ec.SECP256R1())

    public_der = private_key.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    key_sha256 = hashlib.sha256(public_der).hexdigest()
    key_id = str(uuid.uuid4())

    terminal_uid = "WCCR-TEST-TERMINAL"
    scanner_uid = "AA:BB:CC:DD:EE:FF"

    crypto.terminal_identity(terminal_uid)
    crypto.scanner_identity(scanner_uid)
    crypto.canonical_uuid(key_id)

    db.execute("""
        INSERT INTO wccr_terminals_v1
        VALUES (1,?,?,1)
    """, (terminal_uid, scanner_uid))

    db.execute("""
        INSERT INTO wccr_terminal_device_keys_v1
        VALUES (?,1,?,?,'active',NULL)
    """, (key_id, public_der, key_sha256))

    db.commit()

    def sign(message):
        signature = private_key.sign(
            message,
            ec.ECDSA(hashes.SHA256()),
        )

        r, s = decode_dss_signature(signature)

        if s > crypto.P256_ORDER // 2:
            s = crypto.P256_ORDER - s

        return encode_dss_signature(r, s)

    now = int(time.time())

    # Only external trust configuration is substituted.
    # The guarded transaction, key lookup, persistent clock,
    # challenge lifecycle, ECDSA and replay SQL remain real.

    def isolated_trust_policy(self):
        crypto.require(self.conn is db)

    def snapshot():
        return tuple(
            tuple(db.execute(
                "SELECT * FROM " + table + " ORDER BY rowid"
            ).fetchall())
            for table in (
                "employee_time_shifts",
                "employee_time_events",
                schema.REQUESTS,
                schema.SESSIONS,
                schema.CHALLENGES,
                schema.CLOCK,
            )
        )

    with patch.object(
        policy,
        "trust_enabled",
        return_value=True,
    ), patch.object(
        TerminalSessionService,
        "_policy",
        isolated_trust_policy,
    ):

        session = GuardedTerminalSessionService(
            db, clock=lambda: now
        )

        check(
            session._active_key(
                terminal_uid,
                scanner_uid,
                key_sha256,
            ) == (
                1,
                key_id,
                public_der,
                key_sha256,
            ),
            "Real database device-key lookup"
        )

        challenge_request = {
            "terminal_uid": terminal_uid,
            "scanner_uid": scanner_uid,
            "key_sha256": key_sha256,
            "request_id": str(uuid.uuid4()),
            "issued_at": now,
        }

        challenge = session.challenge(
            **challenge_request,
            signature_der=sign(
                request_message(**challenge_request)
            ),
        )

        check(
            challenge["challenge_id"]
            == challenge_request["request_id"],
            "Real signed challenge created"
        )

        challenge_fields = {
            key: challenge[key]
            for key in (
                "challenge_id",
                "terminal_uid",
                "scanner_uid",
                "key_id",
                "key_sha256",
                "issued_at",
                "expires_at",
            )
        }

        challenge_fields["nonce"] = bytes.fromhex(
            challenge["nonce_hex"]
        )

        completion_signature = sign(
            crypto.challenge_message(**challenge_fields)
        )

        active = session.complete(
            terminal_uid=terminal_uid,
            challenge_id=challenge["challenge_id"],
            signature_der=completion_signature,
        )

        check(
            active["status"] == "active",
            "Real challenge completion creates session"
        )

        check(
            db.execute("""
                SELECT challenge_id,issued_at,expires_at
                FROM wccr_terminal_sessions_v1
                WHERE session_id=?
            """, (active["session_id"],)).fetchone()
            == (
                challenge["challenge_id"],
                now,
                now + crypto.SESSION_TTL,
            ),
            "Session linked to consumed challenge"
        )

        check(
            db.execute("""
                SELECT consumed_at
                FROM wccr_terminal_session_challenges_v1
                WHERE challenge_id=?
            """, (challenge["challenge_id"],)).fetchone()
            == (now,),
            "Real challenge consumption persisted"
        )

        before = snapshot()

        try:
            session.complete(
                terminal_uid=terminal_uid,
                challenge_id=challenge["challenge_id"],
                signature_der=completion_signature,
            )
        except crypto.SessionRejected:
            check(True, "Consumed challenge replay rejected")
        else:
            raise RuntimeError("Challenge replay accepted")

        check(
            snapshot() == before,
            "Challenge replay leaves database unchanged"
        )

        envelope = {
            "session_id": active["session_id"],
            "terminal_uid": terminal_uid,
            "scanner_uid": scanner_uid,
            "key_id": key_id,
            "session_token": active["session_token"],
        }

        def signed_request(action, payload, **overrides):
            fields = dict(envelope)

            fields.update({
                "request_id": str(uuid.uuid4()),
                "issued_at": int(time.time()),
            })

            fields.update(overrides)

            message = action_message(
                **fields,
                action=payload_module.ACTIONS[action],
                payload=payload_module.canonical_bytes(
                    action, payload
                ),
            )

            fields["signature_hex"] = sign(message).hex()
            fields["payload"] = payload

            return http.parse_request(
                json.dumps(fields).encode("utf-8"),
                action,
            )

        service = http.AttendanceHttpService()

        identify = "attendance.identify"
        clock_in = "attendance.clock_in"
        clock_out = "attendance.clock_out"

        def execute(action, request):
            result = service.execute(db, request, action)

            check(
                not db.in_transaction,
                "Real guarded transaction committed"
            )

            return result

        def reject(label, action, request, expected):
            before = snapshot()

            try:
                service.execute(db, request, action)

            except expected as exc:
                check(
                    True,
                    label + " [" + type(exc).__name__ + "]"
                )

            else:
                raise RuntimeError(
                    "Unexpected acceptance: " + label
                )

            check(
                snapshot() == before,
                "Rejected operation leaves database unchanged"
            )

            check(
                not db.in_transaction,
                "Rejected transaction rolled back"
            )

        request = signed_request(
            identify,
            {"fingerprint_id": 8},
        )

        result = execute(identify, request)

        print("IDENTIFY RESPONSE:", result)

        check(
            result["user_id"] == 10,
            "Real signed fingerprint identification"
        )

        check(
            not snapshot()[0] and not snapshot()[1],
            "Identify creates no attendance records"
        )

        check(
            len(snapshot()[2]) == 1,
            "Identify request persisted in replay ledger"
        )

        reject(
            "Identical signed Identify replay rejected",
            identify,
            request,
            crypto.SessionRejected,
        )

        request = signed_request(
            clock_in,
            {"fingerprint_id": 8},
        )

        result = execute(clock_in, request)

        shift_id = result["shift_id"]

        check(
            result["user_id"] == 10
            and result["event_created"] is True,
            "Signed Clock In creates real shift"
        )

        check(
            len(snapshot()[0]) == 1
            and len(snapshot()[1]) == 1
            and len(snapshot()[2]) == 2,
            "Shift, LOGIN and replay ledger committed atomically"
        )

        reject(
            "Identical signed Clock In replay rejected",
            clock_in,
            request,
            crypto.SessionRejected,
        )

        modified = dict(signed_request(
            clock_in,
            {"fingerprint_id": 8},
        ))

        modified["payload"] = (
            payload_module.canonical_bytes(
                clock_in,
                {"fingerprint_id": 10},
            )
        )

        reject(
            "Signed fingerprint substitution rejected",
            clock_in,
            modified,
            crypto.SessionRejected,
        )

        reject(
            "Stale signed request rejected",
            identify,
            signed_request(
                identify,
                {"fingerprint_id": 8},
                issued_at=int(time.time()) - 120,
            ),
            crypto.SessionRejected,
        )

        reject(
            "Unknown fingerprint rejected",
            identify,
            signed_request(
                identify,
                {"fingerprint_id": 999},
            ),
            (
                crypto.SessionRejected,
                TerminalAttendanceError,
            ),
        )

        reject(
            "Wrong shift rejected",
            clock_out,
            signed_request(
                clock_out,
                {
                    "fingerprint_id": 9,
                    "expected_shift_id": shift_id + 100,
                },
            ),
            (
                crypto.SessionRejected,
                TerminalAttendanceError,
                AttendanceAdapterError,
            ),
        )

        result = execute(
            identify,
            signed_request(
                identify,
                {"fingerprint_id": 9},
            ),
        )

        print("SECOND FINGER RESPONSE:", result)

        check(
            result["user_id"] == 10
            and result["shift_id"] == shift_id,
            "Second finger identifies same employee shift"
        )

        request = signed_request(
            clock_out,
            {
                "fingerprint_id": 9,
                "expected_shift_id": shift_id,
            },
        )

        result = execute(clock_out, request)

        check(
            result["user_id"] == 10
            and result["action"] == "out",
            "Real signed Clock Out"
        )

        check(
            db.execute("""
                SELECT event_type
                FROM employee_time_events
                ORDER BY id
            """).fetchall() == [
                ("LOGIN",),
                ("END_SHIFT",),
            ],
            "Exactly one LOGIN and one END_SHIFT"
        )

        reject(
            "Identical signed Clock Out replay rejected",
            clock_out,
            request,
            crypto.SessionRejected,
        )

        check(
            len(snapshot()[2]) == 4,
            "Only successful signed requests persisted"
        )

        db.execute("""
            CREATE TRIGGER reject_test_login
            BEFORE INSERT ON employee_time_events
            WHEN NEW.event_type='LOGIN'
            BEGIN
                SELECT RAISE(ABORT,'Injected LOGIN failure');
            END
        """)

        db.commit()

        failed_request = signed_request(
            clock_in,
            {"fingerprint_id": 10},
        )

        reject(
            "Injected LOGIN failure rolls back replay and shift",
            clock_in,
            failed_request,
            crypto.SessionRejected,
        )

        db.execute("DROP TRIGGER reject_test_login")
        db.commit()

        result = execute(clock_in, failed_request)

        check(
            result["user_id"] == 20
            and result["event_created"] is True,
            "Rolled-back request can be retried safely"
        )

        reject(
            "Successful retry cannot be replayed",
            clock_in,
            failed_request,
            crypto.SessionRejected,
        )

        db.execute("""
            UPDATE wccr_terminal_session_policy_v1
            SET enabled=0,generation=generation+1
            WHERE id=1
        """)

        db.commit()

        reject(
            "Disabled persistent session policy blocks attendance",
            identify,
            signed_request(
                identify,
                {"fingerprint_id": 8},
            ),
            crypto.SessionRejected,
        )

        db.execute("""
            UPDATE wccr_terminal_session_policy_v1
            SET enabled=1,generation=generation+1
            WHERE id=1
        """)

        db.commit()

        db.execute("""
            UPDATE wccr_terminal_device_keys_v1
            SET status='revoked',revoked_at=?
            WHERE key_id=?
        """, (int(time.time()), key_id))

        db.commit()

        reject(
            "Revoked device key blocks signed attendance",
            identify,
            signed_request(
                identify,
                {"fingerprint_id": 8},
            ),
            crypto.SessionRejected,
        )

    check(
        db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == [],
        "Foreign key integrity"
    )

    check(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchone() == ("ok",),
        "SQLite integrity"
    )

    verify_sources()

    print("REAL CHALLENGE LIFECYCLE: PASS")
    print("REAL ECDSA SIGNATURE VERIFICATION: PASS")
    print("REAL DATABASE DEVICE KEY LOOKUP: PASS")
    print("REAL SESSION SQL TRIGGERS: PASS")
    print("REAL REPLAY PROTECTION: PASS")
    print("REAL GUARDED TRANSACTION: PASS")
    print("REAL ATTENDANCE WRITE AND ROLLBACK: PASS")
    print("PERSISTENT SESSION POLICY: PASS")
    print("REVOKED DEVICE KEY PROTECTION: PASS")
    print("EXTERNAL TRUST CONFIGURATION: ISOLATED FIXTURE")
    print("BASE DATABASE TABLES: ISOLATED FIXTURE")
    print("HTTP ROUTES REGISTERED: NO")
    print("PRODUCTION SOURCE MODIFIED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("RESULT: PASS")

except BaseException as error:
    import traceback
    traceback.print_exc()
    print("FAIL:", repr(error))
    print("RESULT: FAIL")
    sys.exit(1)

finally:
    if db is not None:
        db.close()
