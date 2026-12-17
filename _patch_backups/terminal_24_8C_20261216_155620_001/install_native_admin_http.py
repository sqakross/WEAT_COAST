import ast
import hashlib
import importlib.util
import inspect
import os
import shutil
import sqlite3
import sys

from pathlib import Path
from contextlib import closing
from unittest.mock import patch

root = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]).resolve()
candidate = Path(sys.argv[3]).resolve()

sys.path.insert(0, str(root))

HTTP_HASH = (
    "A1D64CA90EE797EB5303A4517006BF4A27"
    "E615763BA4719EA38A385F8D70508F"
)

ORIGINAL_HTTP_HASH = (
    "EE2D3D1120CADA2D84DA12C826FA754F"
    "245F42E59D11D36ACC9930E7C3F7158E"
)

MIGRATION_HASH = (
    "418AC4DF7B4BCD387DBB7191BE3C602BE"
    "1F17098976D77FAAC47C69099F3A2C4"
)

REVISION = "wccrterminal_nativeadmin01"

http_target = (
    root / "services" / "terminal_admin_http_v1.py"
)

route_target = (
    root / "mobile_api" / "enrollment_http_v27.py"
)

migration = (
    root / "migrations" / "versions"
    / "wccrterminal_nativeadmin01.py"
)

database = root / "instance" / "inventory.db"


def check(condition, label):

    if not condition:
        raise RuntimeError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def atomic_write(path, content):

    temp = path.with_name(
        path.name + ".wccr_install_tmp"
    )

    try:

        with temp.open("xb") as stream:

            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temp, path)

    finally:

        if temp.exists():
            temp.unlink()


print("\nCORE 1: PRODUCTION CHECKPOINTS")

check(
    sha(candidate) == HTTP_HASH,
    "Exact verified HTTP candidate",
)

check(
    sha(http_target) == ORIGINAL_HTTP_HASH,
    "Original installed HTTP checkpoint",
)

check(
    sha(migration) == MIGRATION_HASH,
    "Installed migration checkpoint",
)

check(
    route_target.is_file(),
    "Existing enrollment blueprint source",
)

protected = {
    p: sha(p)
    for p in (root / "services").glob("terminal_*.py")
    if p != http_target
}

protected[root / "app.py"] = sha(root / "app.py")
protected[migration] = sha(migration)

with closing(sqlite3.connect(
    database.as_uri() + "?mode=ro",
    uri=True,
    timeout=10,
)) as db:

    check(
        db.execute(
            "SELECT version_num FROM alembic_version"
        ).fetchall() == [(REVISION,)],
        "Production native admin revision",
    )

    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table'"
        )
    }

    check(
        {
            "wccr_terminal_employee_delete_scope_v1",
            "wccr_terminal_admin_replacement_continuation_v1",
        } <= tables,
        "Required native admin tables installed",
    )

    check(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "Production database integrity",
    )

print("\nCORE 2: EXISTING ACCOUNT ACTIVITY CONTRACT")

# Do not import app.py or initialize production ORM.
# Verify the existing User model uses Flask-Login's
# standard account activity contract.

models = []

for path in (
    root / "models.py",
    root / "models" / "user.py",
    root / "models" / "__init__.py",
):

    if not path.is_file():
        continue

    source = path.read_text(encoding="utf-8-sig")

    for node in ast.parse(source).body:

        if isinstance(node, ast.ClassDef) and node.name == "User":

            models.append((path, node))

check(
    len(models) == 1,
    "Unique ERP User model located",
)

model_path, user_class = models[0]

print("USER MODEL:", model_path)

bases = [
    ast.unparse(base)
    for base in user_class.bases
]

check(
    "UserMixin" in bases
    or "flask_login.UserMixin" in bases,
    "Existing Flask-Login UserMixin contract",
)

check(
    set(bases) <= {
        "UserMixin",
        "flask_login.UserMixin",
        "db.Model",
    },
    "No unknown account activity base class",
)

for node in user_class.body:

    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef),
    ):

        check(
            node.name != "is_active",
            "No custom activity method: " + node.name,
        )

    elif isinstance(node, (ast.Assign, ast.AnnAssign)):

        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
        )

        for target in targets:

            if isinstance(target, ast.Name):

                check(
                    target.id != "is_active",
                    "No activity override: " + target.id,
                )

protected[model_path] = sha(model_path)

print("\nCORE 3: HTTP ROUTE CANDIDATE")

original_routes = route_target.read_bytes()
route_hash = sha(route_target)

source = original_routes.decode("utf-8-sig")
tree = ast.parse(source)

marker = "WCCR_NATIVE_ADMIN_ROUTES_V1"

check(
    marker not in source,
    "Native routes not previously installed",
)

actions = (
    "begin",
    "complete",
    "catalog",
    "register",
    "delete",
    "reregister",
    "close",
)

paths = {
    action:
        "/api/mobile/v2/terminal/admin/" + action
    for action in actions
}

# Ensure the existing source does not already register
# any of these paths.

for node in ast.walk(tree):

    if isinstance(node, ast.Constant):

        if isinstance(node.value, str):

            check_value = node.value not in paths.values()

            if not check_value:

                raise RuntimeError(
                    "Existing native admin route: "
                    + node.value
                )

check(
    True,
    "No duplicate native admin route paths",
)

extension = '''

# WCCR_NATIVE_ADMIN_ROUTES_V1

def _wccr_native_admin_account_active_v1(connection, user_id):

    if type(user_id) is not int or user_id <= 0:
        return False

    if not connection.in_transaction:
        return False

    return connection.execute(
        'SELECT COUNT(*) FROM "user" WHERE id=?',
        (user_id,),
    ).fetchone()[0] == 1


def _wccr_native_admin_service_v1():

    from services.terminal_admin_http_v1 import (
        TransactionSafeAdminHttpService,
    )

    return TransactionSafeAdminHttpService(
        account_active=_wccr_native_admin_account_active_v1,
    )

'''

for action in actions:

    extension += f'''

@mobile_enrollment_v27_bp.route(
    {paths[action]!r},
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_{action}_v1():

    return _wccr_native_admin_service_v1().{action}_http()
'''

extension += "\n# END WCCR_NATIVE_ADMIN_ROUTES_V1\n"

new_routes = source + "\n" + extension

new_tree = ast.parse(new_routes)

check(
    all(
        ast.dump(old) == ast.dump(new)
        for old, new in zip(
            tree.body,
            new_tree.body,
        )
    ),
    "All original route source preserved",
)

compile(
    new_routes,
    str(route_target),
    "exec",
)

compile(
    candidate.read_bytes(),
    str(http_target),
    "exec",
)

print("PASS: Complete candidate Python syntax")

print("\nCORE 4: ISOLATED FLASK ROUTING")

from flask import Flask, Blueprint, jsonify

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate,
)

admin = importlib.util.module_from_spec(spec)

sys.modules[qualified] = admin
spec.loader.exec_module(admin)

check(
    set(admin.PATHS) == {
        "admin." + action
        for action in actions
    },
    "Exact seven signed HTTP actions",
)

for action in actions:

    check(
        admin.PATHS["admin." + action] == paths[action],
        "Exact protocol path: " + action,
    )

blueprint = Blueprint(
    "native_admin_core",
    __name__,
)

namespace = {
    "mobile_enrollment_v27_bp": blueprint,
}

exec(
    compile(
        extension,
        "<native-admin-route-extension>",
        "exec",
    ),
    namespace,
)

app = Flask("native_admin_core")

app.config["TESTING"] = True

app.register_blueprint(blueprint)

service = namespace[
    "_wccr_native_admin_service_v1"
]()

check(
    type(service) is admin.TransactionSafeAdminHttpService,
    "Transaction-safe HTTP service selected",
)

from services import terminal_admin_session_binding_v1 as binding

check(
    service.sessions is binding.bound_admin_sessions,
    "Shared bound admin session storage",
)

for action in actions:

    method = getattr(
        service,
        action + "_http",
    )

    check(
        len(inspect.signature(method).parameters) == 0,
        "Valid HTTP wrapper: " + action,
    )

with app.test_client() as client:

    for action in actions:

        rules = [
            rule for rule in app.url_map.iter_rules()
            if rule.rule == paths[action]
        ]

        check(
            len(rules) == 1,
            "Unique Flask route: " + action,
        )

        check(
            rules[0].methods == {"POST"},
            "POST-only route: " + action,
        )

        def dispatch_probe(self, requested_action):

            return jsonify({
                "action": requested_action,
                "probe": True,
            })

        with patch.object(
            admin.TransactionSafeAdminHttpService,
            "dispatch",
            dispatch_probe,
        ):

            response = client.post(
                paths[action],
                json={},
            )

            check(
                response.status_code == 200
                and response.get_json() == {
                    "action": "admin." + action,
                    "probe": True,
                },
                "Correct service dispatch: " + action,
            )

        check(
            client.get(paths[action]).status_code == 405,
            "GET rejected: " + action,
        )

print("\nCORE 5: ACCOUNT RESOLVER")

resolver = namespace[
    "_wccr_native_admin_account_active_v1"
]

with closing(sqlite3.connect(":memory:")) as db:

    db.execute(
        'CREATE TABLE "user"(id INTEGER PRIMARY KEY)'
    )

    db.execute(
        'INSERT INTO "user" VALUES (101)'
    )

    db.commit()

    check(
        resolver(db, 101) is False,
        "Resolver requires active transaction",
    )

    db.execute("BEGIN")

    check(
        resolver(db, 101) is True,
        "Existing account accepted",
    )

    check(
        resolver(db, 999) is False,
        "Unknown account rejected",
    )

    check(
        resolver(db, True) is False
        and resolver(db, "101") is False
        and resolver(db, 0) is False,
        "Invalid account identities rejected",
    )

    db.execute(
        'DELETE FROM "user" WHERE id=101'
    )

    check(
        resolver(db, 101) is False,
        "Deleted account immediately rejected",
    )

    db.rollback()

print("\nCORE 6: GUARDED SOURCE INSTALLATION")

backup = stage / "original"
backup.mkdir()

http_backup = backup / http_target.name
route_backup = backup / route_target.name

shutil.copy2(http_target, http_backup)
shutil.copy2(route_target, route_backup)

check(
    sha(http_backup) == ORIGINAL_HTTP_HASH,
    "Original HTTP backup verified",
)

check(
    sha(route_backup) == route_hash,
    "Original blueprint backup verified",
)

for path, expected in protected.items():

    check(
        sha(path) == expected,
        "Protected checkpoint: " + path.name,
    )

check(
    sha(http_target) == ORIGINAL_HTTP_HASH
    and sha(route_target) == route_hash,
    "Original sources unchanged before installation",
)

check(
    sha(candidate) == HTTP_HASH,
    "Final candidate unchanged before installation",
)

http_installed = False
routes_installed = False

try:

    atomic_write(
        http_target,
        candidate.read_bytes(),
    )

    http_installed = True

    atomic_write(
        route_target,
        new_routes.encode("utf-8"),
    )

    routes_installed = True

    check(
        sha(http_target) == HTTP_HASH,
        "Installed HTTP service verified",
    )

    check(
        route_target.read_text(encoding="utf-8")
        == new_routes,
        "Installed blueprint verified",
    )

    compile(
        http_target.read_bytes(),
        str(http_target),
        "exec",
    )

    compile(
        route_target.read_bytes(),
        str(route_target),
        "exec",
    )

    for path, expected in protected.items():

        check(
            sha(path) == expected,
            "Production protected: " + path.name,
        )

except BaseException:

    if routes_installed:

        atomic_write(
            route_target,
            route_backup.read_bytes(),
        )

        check(
            sha(route_target) == route_hash,
            "Original blueprint restored",
        )

    if http_installed:

        atomic_write(
            http_target,
            http_backup.read_bytes(),
        )

        check(
            sha(http_target) == ORIGINAL_HTTP_HASH,
            "Original HTTP service restored",
        )

    raise

print("\nHTTP SHA256:", sha(http_target))
print("BLUEPRINT SHA256:", sha(route_target))
print("BACKUP:", backup)

print("=" * 76)
print("PRODUCTION MIGRATION CHECKPOINT: PASS")
print("SEVEN HTTP ROUTES: INSTALLED")
print("ISOLATED FLASK ROUTING: PASS")
print("ACCOUNT RESOLVER CORE: PASS")
print("TRANSACTION SAFE SERVICE: INSTALLED")
print("PROTECTED SOURCE INTEGRITY: PASS")
print("LIVE HTTP VERIFICATION: PENDING")
print("RESULT: STEP 24.8C INSTALLATION PASS")
print("=" * 76)