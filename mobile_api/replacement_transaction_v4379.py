
from mobile_api.replacement_policy_v4379 import (
    initialize,
    set_policy,
    registration_allowed,
    consume_permission,
)

def invalidate_previous_access(conn, user_id, timestamp):
    if not conn.in_transaction:
        raise RuntimeError("Transaction required")

    conn.execute(
        """
        UPDATE mobile_sessions_v369
        SET revoked=1
        WHERE user_id=? AND revoked=0
        """,
        (user_id,)
    )

    conn.execute(
        """
        UPDATE mobile_activation_challenges_v22
        SET status='consumed', consumed_at=?
        WHERE status='pending'
          AND request_id IN (
              SELECT request_id
              FROM mobile_pending_enrollment_v21
              WHERE user_id=?
          )
        """,
        (timestamp, user_id)
    )

    conn.execute(
        """
        UPDATE mobile_pending_enrollment_v21
        SET status='rejected'
        WHERE user_id=?
          AND status IN ('pending','approved')
          AND NOT EXISTS (
              SELECT 1
              FROM mobile_activation_completed_v22 AS c
              WHERE c.request_id =
                  mobile_pending_enrollment_v21.request_id
          )
        """,
        (user_id,)
    )

    conn.execute(
        """
        UPDATE mobile_enrollment_challenges
        SET status='consumed', consumed_at=?
        WHERE user_id=? AND status='pending'
        """,
        (timestamp, user_id)
    )


    conn.execute(
        "UPDATE mobile_enrollment_tokens_v28 "
        "SET revoked=1 WHERE user_id=?",
        (user_id,)
    )

    conn.execute(
        "UPDATE mobile_quick_grants_v433 "
        "SET enabled=0 WHERE user_id=?",
        (user_id,)
    )

    from datetime import datetime
    epoch = int(datetime.fromisoformat(timestamp).timestamp())

    for table in (
        "mobile_quick_challenges_v433",
        "mobile_quick_enroll_challenges_v433",
        "mobile_session_challenges_v369",
        "mobile_clock_attestation_challenges_v37",
    ):
        conn.execute(
            "UPDATE " + table +
            " SET consumed_at=? "
            "WHERE user_id=? AND consumed_at IS NULL",
            (epoch, user_id)
        )


def apply_revocation_policy(
    conn, user_id, actor_id, action, timestamp
):
    if not conn.in_transaction:
        raise RuntimeError("Transaction required")

    initialize(conn)

    set_policy(
        conn, user_id, actor_id, action, timestamp
    )

    invalidate_previous_access(
        conn, user_id, timestamp
    )
