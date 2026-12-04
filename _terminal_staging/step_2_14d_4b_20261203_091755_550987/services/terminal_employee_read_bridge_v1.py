
from types import SimpleNamespace

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES
)


class TerminalEmployeeReadBridge(TerminalErpBridge):

    def __init__(
        self,
        connection,
        *,
        authenticated_actor_id,
        employee_ids,
        account_active,
        permission_registered,
        runtime_enabled=False
    ):

        super().__init__(
            connection,
            authenticated_actor_id=authenticated_actor_id,
            account_active=account_active,
            permission_registered=permission_registered,
            runtime_enabled=runtime_enabled
        )

        self._closed = False
        self._users = {}
        self._effects = {}

        super().require_transaction()

        ids = {authenticated_actor_id}

        for uid in employee_ids:
            if type(uid) is not int or uid <= 0:
                raise ValueError("Invalid employee ID")
            ids.add(uid)

        ids = sorted(ids)

        for offset in range(0, len(ids), 500):

            batch = ids[offset:offset + 500]

            placeholders = ",".join("?" for _ in batch)

            rows = connection.execute(
                '''
                SELECT id, role,
                       employee_time_tracking_enabled
                FROM "user"
                WHERE id IN (''' + placeholders + ''')
                ''',
                batch
            ).fetchall()

            for uid, role, tracking in rows:

                self._users[uid] = SimpleNamespace(
                    id=int(uid),
                    role=str(role or ""),
                    employee_time_tracking_enabled=(
                        tracking == 1
                    ),
                    is_active=(
                        account_active(uid) is True
                    ),
                    is_authenticated=(
                        uid == authenticated_actor_id
                    )
                )

        rows = connection.execute(
            '''
            SELECT permission_code, effect
            FROM erp_access_override
            WHERE user_id=?
            ''',
            (authenticated_actor_id,)
        ).fetchall()

        for code, effect in rows:

            if code not in PERMISSION_CODES:
                continue

            if code in self._effects:
                self._effects[code] = "DENY"
            elif effect in ("ALLOW", "DENY"):
                self._effects[code] = effect
            else:
                self._effects[code] = "DENY"

    def require_transaction(self):

        if self._closed:
            raise RuntimeError("Authorization snapshot closed")

        if not self.connection.in_transaction:
            raise RuntimeError("Active transaction required")

    def load_user(self, user_id):

        self.require_transaction()

        if type(user_id) is not int or user_id <= 0:
            return None

        return self._users.get(user_id)

    def explicit_effect(self, actor, code):

        self.require_transaction()

        if actor.id != self.actor_id:
            return "DENY"

        if not self.registered(code):
            return "DENY"

        return self._effects.get(code)

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id
    ):

        if self._closed:
            return False

        if action != "terminal_employee_view":
            return False

        if terminal_id is not None:
            return False

        return super().__call__(
            actor_id,
            action,
            terminal_id,
            user_id
        )

    def close(self):

        self._closed = True
        self.runtime_enabled = False
        self._users.clear()
        self._effects.clear()


def read_employee_status(
    connection,
    *,
    authenticated_actor_id,
    employee_ids,
    account_active,
    permission_registered
):

    from services.terminal_employee_status_v1 import (
        employee_status_bulk
    )

    if connection.in_transaction:
        raise RuntimeError(
            "Read service requires transaction ownership"
        )

    ids = tuple(employee_ids)

    old_query_only = connection.execute(
        "PRAGMA query_only"
    ).fetchone()[0]

    bridge = None

    try:

        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")

        bridge = TerminalEmployeeReadBridge(
            connection,
            authenticated_actor_id=authenticated_actor_id,
            employee_ids=ids,
            account_active=account_active,
            permission_registered=permission_registered,
            runtime_enabled=True
        )

        return employee_status_bulk(
            connection,
            bridge,
            ids
        )

    finally:

        if bridge is not None:
            bridge.close()

        if connection.in_transaction:
            connection.rollback()

        connection.execute(
            "PRAGMA query_only=" +
            ("ON" if old_query_only else "OFF")
        )
