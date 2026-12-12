import ast
import base64
import hashlib
import importlib
import io
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
BACKUP = Path(sys.argv[2]).resolve()

sys.path.insert(0, str(ROOT))

TARGET = ROOT / "services" / "terminal_attendance_http_v1.py"
DB = ROOT / "instance" / "inventory.db"

EXPECTED = (
    "0D59A7345C698DBD3B82285E80BDB645EB"
    "068647F963B1A1EEB76F255725D51E"
)

STORE_EXPECTED = (
    "D5547C30A1A2EA12F9C582A514FB537690"
    "0DFF7480700C7C06E844B1782A5176"
)

installed = False
candidate_bytes = None
original_bytes = None


def sha(data):
    return hashlib.sha256(data).hexdigest().upper()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)

    print("PASS:", message, flush=True)


def atomic_write(path, data):
    fd, temporary = tempfile.mkstemp(
        prefix=".wccr_photo_",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    global installed, candidate_bytes, original_bytes

    print("=" * 80)
    print("WCCR TERMINAL - STEP 19.2E")
    print("SECURE EMPLOYEE PHOTO TRANSFER")
    print("MODE: GUARDED INSTALL + CORE TESTS")
    print("=" * 80)

    original_bytes = TARGET.read_bytes()

    check(
        sha(original_bytes) == EXPECTED,
        "Exact production attendance HTTP checkpoint",
    )

    source = original_bytes.decode("utf-8")

    check(
        "WCCR_TERMINAL_EMPLOYEE_PHOTO_V1" not in source,
        "Photo transfer not previously installed",
    )

    # Locate the previously verified private photo store
    # by its exact SHA256, not an assumed filename.

    stores = []

    for path in (ROOT / "services").rglob("*.py"):
        if sha(path.read_bytes()) == STORE_EXPECTED:
            stores.append(path)

    check(
        len(stores) == 1,
        "Unique verified private employee photo store",
    )

    store_path = stores[0]

    store_module = ".".join(
        store_path.relative_to(ROOT).with_suffix("").parts
    )

    store = importlib.import_module(store_module)

    check(
        hasattr(store, "EmployeePhotoStore"),
        "Actual private photo store API",
    )

    print("PHOTO STORE:", store_module)

    from PIL import Image

    protected = {
        path: sha(path.read_bytes())
        for path in (ROOT / "services").rglob("*.py")
        if path != TARGET
    }

    newline = "\r\n" if "\r\n" in source else "\n"
    source = source.replace("\r\n", "\n")

    class_anchor = "class AttendanceHttpService:"

    check(
        source.count(class_anchor) == 1,
        "Unique attendance HTTP service boundary",
    )

    old_branch = (
        'if action == "attendance.identify":\n'
        '                    return _attendance_display_identity'
        '(connection, identity)'
    )

    new_branch = (
        'if action == "attendance.identify":\n'
        '                    return _attendance_photo_identity(\n'
        '                        connection,\n'
        '                        _attendance_display_identity(\n'
        '                            connection, identity\n'
        '                        ),\n'
        '                    )'
    )

    check(
        source.count(old_branch) == 1,
        "Exact signed Identify response branch",
    )

    helper = '''
# WCCR_TERMINAL_EMPLOYEE_PHOTO_V1
# Optional presentation data after verified employee identification.
# No public URL, no fingerprint data, no attendance mutation.

def _attendance_photo_identity(connection, identity):
    try:
        import base64
        import io
        import json
        from pathlib import Path
        from PIL import Image
        from __PHOTO_STORE_MODULE__ import EmployeePhotoStore

        if not isinstance(identity, dict):
            return identity

        user_id = identity.get("user_id")

        if type(user_id) is not int or user_id <= 0:
            return identity

        # Resolve the photo store from the actual SQLite database.
        database_path = None

        for row in connection.execute("PRAGMA database_list"):
            if row[1] == "main":
                database_path = row[2]
                break

        if not database_path:
            return identity

        database = Path(database_path).resolve()

        if database.name.lower() != "inventory.db":
            return identity

        photo_store = EmployeePhotoStore(database.parent)
        raw = photo_store.read(user_id)

        if not raw or len(raw) > 8 * 1024 * 1024:
            return identity

        with Image.open(io.BytesIO(raw)) as opened:
            if opened.format != "JPEG":
                return identity

            width, height = opened.size

            if not (32 <= width <= 512 and 32 <= height <= 512):
                return identity

            if getattr(opened, "n_frames", 1) != 1:
                return identity

            opened.load()
            image = opened.convert("RGB")

        for size in (256, 192, 160):
            thumbnail = image.copy()

            thumbnail.thumbnail(
                (size, size),
                Image.Resampling.LANCZOS,
            )

            if min(thumbnail.size) < 32:
                continue

            for quality in (85, 75, 65, 55, 45, 35):
                buffer = io.BytesIO()

                thumbnail.save(
                    buffer,
                    format="JPEG",
                    quality=quality,
                    optimize=True,
                )

                jpeg = buffer.getvalue()

                if not (4 <= len(jpeg) <= 10240):
                    continue

                encoded = base64.b64encode(jpeg).decode("ascii")

                if len(encoded) > 13656:
                    continue

                result = dict(identity)
                result["employee_photo"] = encoded

                # Conservative response size check for Android decoder.
                wire = json.dumps(
                    result,
                    ensure_ascii=True,
                    sort_keys=True,
                ).encode("utf-8")

                if len(wire) > 16384:
                    continue

                return result

        return identity

    except Exception:
        # Optional photo failure must never block attendance.
        return identity


'''

    helper = helper.replace(
        "__PHOTO_STORE_MODULE__",
        store_module,
    )

    candidate = source.replace(
        class_anchor,
        helper + class_anchor,
        1,
    ).replace(
        old_branch,
        new_branch,
        1,
    )

    check(
        candidate.replace(
            helper,
            "",
            1,
        ).replace(
            new_branch,
            old_branch,
            1,
        ) == source,
        "All original attendance logic preserved",
    )

    tree = ast.parse(candidate)

    compile(candidate, str(TARGET), "exec")

    check(True, "Candidate Python syntax")

    # Execute only the new helper for isolated tests.
    helper_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_attendance_photo_identity"
    )

    namespace = {}

    exec(
        compile(
            ast.Module(
                body=[helper_node],
                type_ignores=[],
            ),
            "<isolated-photo-helper>",
            "exec",
        ),
        namespace,
    )

    transfer = namespace["_attendance_photo_identity"]

    identity = {
        "user_id": 6,
        "clocked_in": False,
        "shift_id": None,
        "available_action": "in",
        "employee_name": "TEST",
    }

    def verify_photo(result, original):
        check(
            "employee_photo" in result,
            "Employee photo included in Identify response",
        )

        restored = dict(result)
        encoded = restored.pop("employee_photo")

        check(
            restored == original,
            "Original identity fields unchanged",
        )

        check(
            len(encoded) <= 13656,
            "Base64 response limit",
        )

        jpeg = base64.b64decode(encoded, validate=True)

        check(
            4 <= len(jpeg) <= 10240,
            "JPEG byte limit",
        )

        check(
            jpeg.startswith(b"\xff\xd8")
            and jpeg.endswith(b"\xff\xd9"),
            "JPEG framing",
        )

        with Image.open(io.BytesIO(jpeg)) as image:
            image.load()

            check(
                image.format == "JPEG",
                "JPEG decoded successfully",
            )

            check(
                32 <= image.width <= 256
                and 32 <= image.height <= 256,
                "Android bitmap dimensions",
            )

            print("PHOTO DIMENSIONS:", image.size)

        wire = json.dumps(
            result,
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")

        check(
            len(wire) <= 16384,
            "Android full response size limit",
        )

        print("JPEG BYTES:", len(jpeg))
        print("BASE64 CHARACTERS:", len(encoded))
        print("RESPONSE BYTES:", len(wire))

    # ----------------------------------------------------------
    # Isolated tests. No production database writes.
    # ----------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="wccr_photo_test_"
    ) as directory:

        instance = Path(directory)
        isolated_db = instance / "inventory.db"

        connection = sqlite3.connect(str(isolated_db))

        try:
            test_store = store.EmployeePhotoStore(instance)

            check(
                transfer(connection, identity) == identity,
                "Missing photo preserves legacy response",
            )

            image = Image.new(
                "RGB",
                (512, 512),
                (90, 120, 150),
            )

            buffer = io.BytesIO()
            image.save(buffer, format="JPEG")

            test_store.save(6, buffer.getvalue())

            result = transfer(connection, identity)

            verify_photo(result, identity)

            check(
                "employee_photo" not in identity,
                "Original identity object not mutated",
            )

            another = dict(identity, user_id=7)

            check(
                transfer(connection, another) == another,
                "No photo leakage between employees",
            )

            clocked_in = dict(
                identity,
                clocked_in=True,
                shift_id=123,
                available_action="out",
            )

            result = transfer(connection, clocked_in)

            verify_photo(result, clocked_in)

            photo_path = (
                instance
                / "private_employee_photos_v1"
                / "6.jpg"
            )

            check(
                photo_path.is_file(),
                "Private test photo path verified",
            )

            photo_path.write_bytes(b"invalid jpeg")

            check(
                transfer(connection, identity) == identity,
                "Corrupted photo does not block attendance",
            )

            check(
                transfer(connection, {"user_id": -1})
                == {"user_id": -1},
                "Invalid employee ID rejected safely",
            )

        finally:
            connection.close()

    # ----------------------------------------------------------
    # Actual production TEST employee photo, read-only.
    # ----------------------------------------------------------

    check(DB.is_file(), "Production SQLite database exists")

    connection = sqlite3.connect(
        DB.as_uri() + "?mode=ro",
        uri=True,
        timeout=5,
    )

    try:
        connection.execute("PRAGMA query_only=ON")

        check(
            connection.execute(
                "PRAGMA query_only"
            ).fetchone()[0] == 1,
            "Production database read-only protection",
        )

        employee = connection.execute(
            'SELECT id, username FROM "user" WHERE id=?',
            (6,),
        ).fetchone()

        check(
            employee is not None
            and employee[1] == "TEST",
            "Actual TEST employee verified",
        )

        production_store = store.EmployeePhotoStore(
            DB.parent
        )

        original_photo = production_store.read(6)

        check(
            bool(original_photo),
            "Actual TEST employee photo exists",
        )

        photo_hash = sha(original_photo)

        result = transfer(connection, identity)

        verify_photo(result, identity)

        check(
            sha(production_store.read(6)) == photo_hash,
            "Original employee photo unchanged",
        )

        print("ACTUAL TEST PHOTO TRANSFER: PASS")

    finally:
        connection.close()

    # ----------------------------------------------------------
    # Guarded source installation.
    # ----------------------------------------------------------

    candidate_bytes = candidate.replace(
        "\n",
        newline,
    ).encode("utf-8")

    backup_file = BACKUP / TARGET.name
    candidate_file = BACKUP / "candidate.py"

    backup_file.write_bytes(original_bytes)
    candidate_file.write_bytes(candidate_bytes)

    check(
        sha(backup_file.read_bytes()) == EXPECTED,
        "Original production source backup verified",
    )

    check(
        sha(TARGET.read_bytes()) == EXPECTED,
        "Production source unchanged before installation",
    )

    atomic_write(TARGET, candidate_bytes)

    installed = True

    check(
        TARGET.read_bytes() == candidate_bytes,
        "Exact tested candidate installed",
    )

    compile(
        TARGET.read_bytes(),
        str(TARGET),
        "exec",
    )

    check(True, "Installed production Python syntax")

    for path, expected_hash in protected.items():
        check_hash = sha(path.read_bytes())

        if check_hash != expected_hash:
            raise RuntimeError(
                "Protected source changed: " + str(path)
            )

    check(
        True,
        f"{len(protected)} protected service files unchanged",
    )

    print("=" * 80)
    print("BACKUP:", BACKUP)
    print("SOURCE SHA256:", sha(TARGET.read_bytes()))
    print("PHOTO TRANSFER SOURCE: INSTALLED")
    print("ACTUAL TEST PHOTO ENCODING: PASS")
    print("PRODUCTION DATABASE WRITES: NO")
    print("ORIGINAL PHOTO MODIFIED: NO")
    print("CLOCK IN/OUT LOGIC MODIFIED: NO")
    print("PUBLIC PHOTO ENDPOINT ADDED: NO")
    print("ERP RESTARTED: NO")
    print("LIVE TERMINAL PHOTO DISPLAY: PENDING")
    print("=" * 80)
    print("RESULT: PASS")


try:
    main()

except Exception as error:
    print("FAIL:", str(error), flush=True)

    if installed:
        try:
            if TARGET.read_bytes() == candidate_bytes:
                atomic_write(TARGET, original_bytes)

                check(
                    sha(TARGET.read_bytes()) == EXPECTED,
                    "Original production source restored",
                )

            else:
                print(
                    "ROLLBACK BLOCKED: Source changed externally"
                )

        except Exception as rollback_error:
            print("ROLLBACK ERROR:", str(rollback_error))

    print("RESULT: FAIL")
    sys.exit(1)