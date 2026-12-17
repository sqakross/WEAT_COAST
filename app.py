from mobile_api.employee_http_v25 import mobile_employee_v25_bp
from mobile_api.enrollment_http_v27 import mobile_enrollment_v27_bp, mobile_enrollment_admin_v27_bp

from dotenv import load_dotenv
load_dotenv(override=False)
from flask import (
    Flask,
    request,
    redirect,
    url_for,
    send_file,
    abort,
    g,
    session,
    jsonify,
)
from config import Config
import os, sys, io, logging, time, ipaddress
from logging.handlers import TimedRotatingFileHandler
from extensions import db, login_manager
from flask_login import current_user, logout_user
from flask_migrate import Migrate

# Sentry
import sentry_sdk
from sentry_sdk.integrations.flask import FlaskIntegration
from sentry_sdk.integrations.logging import LoggingIntegration

from security import is_technician  # (если где-то ещё используется)

from datetime import datetime
from zoneinfo import ZoneInfo
from jinja2 import ChoiceLoader, FileSystemLoader

# -------------------------------------------------------------------
# 1) Форсируем UTF-8 для stdout/stderr (кириллица в print)
# -------------------------------------------------------------------
def _force_utf8_stdio():
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        else:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

_force_utf8_stdio()

# -------------------------------------------------------------------
# 2) Директории (instance, uploads, logs)
# -------------------------------------------------------------------
os.makedirs(os.path.join(Config.BASE_DIR, 'instance'), exist_ok=True)
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)

LOG_DIR = os.path.join(Config.BASE_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

# -------------------------------------------------------------------
# DEBUG-флаг из окружения (используем и для логирования, и для run)
# -------------------------------------------------------------------
DEBUG_ENV = os.getenv("DEBUG", "false").strip().lower() in ("1", "true", "yes", "on")

# -------------------------------------------------------------------
# 3) Логирование: console + app.log + error.log, ротация по дням
# -------------------------------------------------------------------
class MaxLevelFilter(logging.Filter):
    def __init__(self, max_level):
        super().__init__()
        self.max_level = max_level

    def filter(self, record):
        return record.levelno <= self.max_level


formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(module)s:%(lineno)d | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

root = logging.getLogger()

# Защита от дублей при повторном импорте / reloader
for h in list(root.handlers):
    root.removeHandler(h)
    try:
        h.close()
    except Exception:
        pass

root.setLevel(logging.INFO)

logging.getLogger("app").setLevel(logging.INFO)
logging.getLogger("inventory").setLevel(logging.INFO)
logging.getLogger("accounting").setLevel(logging.INFO)
logging.getLogger("supplier_returns").setLevel(logging.INFO)

# Не засоряем лог каждым GET /static и обычными запросами
logging.getLogger("werkzeug").setLevel(logging.WARNING)

# Console
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
root.addHandler(console_handler)

# app.log — INFO + WARNING
app_handler = TimedRotatingFileHandler(
    os.path.join(LOG_DIR, "app.log"),
    when="midnight",
    interval=1,
    backupCount=7,
    encoding="utf-8",
    delay=True,
    utc=False,
)
app_handler.setLevel(logging.INFO)
app_handler.addFilter(MaxLevelFilter(logging.WARNING))
app_handler.setFormatter(formatter)
root.addHandler(app_handler)

# error.log — только ERROR + CRITICAL
error_handler = TimedRotatingFileHandler(
    os.path.join(LOG_DIR, "error.log"),
    when="midnight",
    interval=1,
    backupCount=14,
    encoding="utf-8",
    delay=True,
    utc=False,
)
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(formatter)
root.addHandler(error_handler)

logging.info("Logging subsystem initialized.")


# -------------------------------------------------------------------
# Global exception logger
# -------------------------------------------------------------------
def log_uncaught_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    logging.critical(
        "UNHANDLED EXCEPTION",
        exc_info=(exc_type, exc_value, exc_traceback),
    )


sys.excepthook = log_uncaught_exception

# -------------------------------------------------------------------
# 4) Flask app init
# -------------------------------------------------------------------
ROOT_TEMPLATES = os.path.join(Config.BASE_DIR, "templates")
ROOT_STATIC    = os.path.join(Config.BASE_DIR, "static")

app = Flask(
    __name__,
    instance_relative_config=True,
    template_folder=ROOT_TEMPLATES,
    static_folder=ROOT_STATIC,
)
app.config.from_object(Config)
app.config.from_pyfile('config.py', silent=True)  # instance/config.py (если есть)

from license_client.runtime_bridge import require_application_state
from license_client.periodic import refresh_if_due


# -------------------------------------------------------------------
# REQUEST PERFORMANCE PROFILER
# -------------------------------------------------------------------
@app.before_request
def start_request_timer():
    g.request_started_at = time.perf_counter()


@app.before_request
def refresh_runtime_state_periodically():
    t0 = time.perf_counter()

    refresh_if_due(
        app_version="1.1.1.45",
    )

    elapsed = time.perf_counter() - t0

    if elapsed >= 0.05:
        logging.warning(
            "LICENSE_HOOK PERF refresh_if_due=%.3fs | "
            "endpoint=%s path=%s",
            elapsed,
            request.endpoint,
            request.path,
        )


@app.before_request
def verify_runtime_state():
    t0 = time.perf_counter()

    require_application_state(
        app_version="1.1.1.45",
    )

    elapsed = time.perf_counter() - t0

    if elapsed >= 0.05:
        logging.warning(
            "LICENSE_HOOK PERF require_application_state=%.3fs | "
            "endpoint=%s path=%s",
            elapsed,
            request.endpoint,
            request.path,
        )

@app.after_request
def log_request_duration(response):
    started_at = getattr(g, "request_started_at", None)

    if started_at is None:
        return response

    elapsed = time.perf_counter() - started_at

    is_static = (
        request.endpoint == "static"
        or request.path.startswith("/static/")
    )

    # Static ne logiruem.
    # Obychnye stranicy logiruem tolko esli medlennee 1 sekundy.
    if not is_static and elapsed >= 1.0:
        logging.warning(
            "SLOW_REQUEST %.3fs | %s %s | endpoint=%s | "
            "status=%s | bytes=%s",
            elapsed,
            request.method,
            request.path,
            request.endpoint,
            response.status_code,
            response.calculate_content_length(),
        )

    return response

# флаги импорта
app.config['WCCR_IMPORT_ENABLED'] = 1
app.config['WCCR_IMPORT_DRY_RUN'] = 0

# Ограничим размер аплоадов
app.config.setdefault("MAX_CONTENT_LENGTH", 32 * 1024 * 1024)

# Таймзона отображения времени
app.config.setdefault("DISPLAY_TZ", "America/Los_Angeles")

logging.info(
    "WCCR flags (FINAL): enabled=%s, dry=%s",
    app.config.get("WCCR_IMPORT_ENABLED"),
    app.config.get("WCCR_IMPORT_DRY_RUN"),
)

# -------------------------------------------------------------------
# 4.1) Доп. пути для шаблонов (inventory + supplier_returns)
# -------------------------------------------------------------------
extra_templates = [
    os.path.join(Config.BASE_DIR, "inventory", "templates"),
    os.path.join(Config.BASE_DIR, "supplier_returns", "templates"),
]
extra_loaders = [FileSystemLoader(p) for p in extra_templates if os.path.isdir(p)]
if extra_loaders:
    app.jinja_loader = ChoiceLoader([app.jinja_loader, *extra_loaders])
    try:
        searchpath = getattr(app.jinja_loader, "searchpath", None)
        logging.info("Jinja searchpath: %s", searchpath)
    except Exception:
        pass
else:
    logging.debug(
        "No additional template directories found."
    )

# -------------------------------------------------------------------
# 5) Sentry (если задан SENTRY_DSN)
# -------------------------------------------------------------------
SENTRY_DSN = os.getenv("SENTRY_DSN", "").strip()
if SENTRY_DSN:
    sentry_sdk.init(
        dsn=SENTRY_DSN,
        integrations=[FlaskIntegration(), LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)],
        traces_sample_rate=float(os.getenv("SENTRY_TRACES", "0.0")),
        profiles_sample_rate=float(os.getenv("SENTRY_PROFILES", "0.0")),
        send_default_pii=False,
        environment=os.getenv("ENVIRONMENT", "development"),
    )
    logging.info("Sentry initialized.")
else:
    logging.info("Sentry DSN not set; skipping Sentry init.")

# -------------------------------------------------------------------
# 6) DB / Login manager
# -------------------------------------------------------------------
os.makedirs(app.instance_path, exist_ok=True)

app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "connect_args": {
        "timeout": 30,
        "check_same_thread": False,
    },
    "pool_pre_ping": True,
}

# WCCR SQLITE TRANSACTION SAFETY V1G4
from sqlalchemy import event as _wccr_sqlite_event
from sqlalchemy.engine import Engine as _WCCR_SQLAlchemyEngine

@_wccr_sqlite_event.listens_for(_WCCR_SQLAlchemyEngine, "connect")
def _wccr_sqlite_connect(dbapi_connection, connection_record):
    if isinstance(dbapi_connection, __import__("sqlite3").Connection):
        dbapi_connection.isolation_level = None

@_wccr_sqlite_event.listens_for(_WCCR_SQLAlchemyEngine, "begin")
def _wccr_sqlite_begin(connection):
    # WCCR_WO_SQLITE_WRITE_TRANSACTION_V1
    if connection.dialect.name != "sqlite":
        return

    from flask import has_request_context, request

    # WCCR_JOB_RESERVE_WRITE_TRANSACTION_V2
    write_first = (
        has_request_context()
        and (request.method, request.endpoint) in (
            ("POST", "inventory.wo_save"),
            ("GET", "inventory.api_job_reserve"),
            # WCCR_RECEIVING_ATOMIC_V2
            ("POST", "inventory.import_parts_upload"),
            ("POST", "inventory.receiving_save"),
            ("POST", "inventory.receiving_import_apply"),
            ("POST", "inventory.receiving_post"),
            ("POST", "inventory.receiving_unpost"),
        )
    )

    connection.exec_driver_sql(
        "BEGIN IMMEDIATE" if write_first else "BEGIN"
    )

# END WCCR SQLITE TRANSACTION SAFETY V1G4

db.init_app(app)          # <<< ЭТА СТРОКА ПРОПАЛА


# Alembic / Flask-Migrate uses this same canonical Flask app.
migrate = Migrate(app, db)

login_manager.init_app(app)
login_manager.login_view = "auth.login"

logging.info(
    "WCCR flags: enabled=%s, dry=%s",
    app.config.get("WCCR_IMPORT_ENABLED"),
    app.config.get("WCCR_IMPORT_DRY_RUN"),
)

# -------------------------------------------------------------------
# 7) Jinja-фильтры локального времени
# -------------------------------------------------------------------
UTC_TZ = ZoneInfo("UTC")
DISPLAY_TZ = ZoneInfo(
    app.config.get("DISPLAY_TZ", "America/Los_Angeles")
)


def _to_local(dt: datetime, fmt: str):
    if not dt:
        return "—"

    try:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_TZ)

        return dt.astimezone(DISPLAY_TZ).strftime(fmt)

    except Exception:
        return dt.strftime(fmt)

@app.template_filter("local_dt")
def jinja_local_dt(dt: datetime, fmt: str = "%Y-%m-%d %H:%M"):
    return _to_local(dt, fmt)

@app.template_filter("local_date")
def jinja_local_date(dt: datetime, fmt: str = "%Y-%m-%d"):
    return _to_local(dt, fmt)

# -------------------------------------------------------------------
# 7.1) Глобальные флаги ролей для шаблонов
# -------------------------------------------------------------------
@app.context_processor
def inject_role_flags():
    """
    Делаем роль пользователя доступной в шаблонах:
    IS_SUPERADMIN, IS_ADMIN, IS_TECHNICIAN, IS_VIEWER, current_role.
    """
    try:
        role_raw = getattr(current_user, "role", "") or ""
    except Exception:
        role_raw = ""

    role = role_raw.strip().lower()

    return {
        "current_role": role,
        "IS_SUPERADMIN": role == "superadmin",
        "IS_ADMIN": role in ("admin", "superadmin"),
        "IS_TECHNICIAN": role == "technician",
        "IS_VIEWER": role == "viewer",
    }


# -------------------------------------------------------------------
# ERP ACCESS 03B PREP - JINJA HELPER
# -------------------------------------------------------------------
def erp_access_allowed(user, permission_code, default_allowed=False):
    from services.erp_access_service import ErpAccessService

    try:
        is_authenticated = bool(
            getattr(user, "is_authenticated", False)
        )
    except Exception:
        is_authenticated = False

    if not is_authenticated:
        return False

    return ErpAccessService.is_allowed(
        user,
        permission_code,
        default_allowed=bool(default_allowed),
    )


app.jinja_env.globals["erp_access_allowed"] = erp_access_allowed


# APPLIANCE NAV ACCESS - JINJA HELPER
def appliance_access_allowed(user, permission_code):
    """
    Template-safe Appliance permission check.

    Uses the existing Appliance / Warehouse access-control layer.
    Superadmin bypass remains handled by AccessControlService.
    """
    from services.access_control_service import AccessControlService

    try:
        is_authenticated = bool(
            getattr(user, "is_authenticated", False)
        )
    except Exception:
        is_authenticated = False

    if not is_authenticated:
        return False

    return AccessControlService.has_permission(
        user,
        permission_code,
    )


app.jinja_env.globals[
    "appliance_access_allowed"
] = appliance_access_allowed


# -------------------------------------------------------------------
# 8) Blueprints
# -------------------------------------------------------------------
from auth.routes import auth_bp
from inventory.routes import inventory_bp
from appliance import appliance_bp
from accounting.routes import accounting_bp

app.register_blueprint(auth_bp)
app.register_blueprint(inventory_bp)
app.register_blueprint(appliance_bp)
app.register_blueprint(accounting_bp)
# WCCR_MOBILE_V32_2_BLUEPRINT
from mobile_api.enrollment_api_v1 import mobile_enrollment_bp
app.register_blueprint(mobile_enrollment_bp)
# END_WCCR_MOBILE_V32_2_BLUEPRINT

# Supplier Returns — используем один blueprint из routes, префикс задаём здесь
from supplier_returns.routes import supplier_returns_bp
app.register_blueprint(supplier_returns_bp, url_prefix="/supplier_returns")

app.register_blueprint(mobile_employee_v25_bp)
app.register_blueprint(mobile_enrollment_v27_bp)
app.register_blueprint(mobile_enrollment_admin_v27_bp)
# WCCR_V38_9_4_ATTESTATION_BLUEPRINT
from mobile_api.mobile_clock_attestation_http_v37 import attestation_v37_bp
app.register_blueprint(attestation_v37_bp)
from mobile_api.mobile_clock_api_v37 import mobile_clock_v37_bp
app.register_blueprint(mobile_clock_v37_bp)


# -------------------------------------------------------------------
# TEMP: измерение каждого template context processor
# -------------------------------------------------------------------


logging.info("Flask app configured and blueprints registered.")
# from flask import redirect, url_for

@app.get("/")
def home():
    # гость -> на логин
    if not getattr(current_user, "is_authenticated", False):
        return redirect(url_for("auth.login"))
    # залогинен -> стартовая Work Orders
    return redirect(url_for("inventory.wo_list"))


# -------------------------------------------------------------------
# Раздача КОРНЕВОГО CA-корня клиентам (для установки доверия)
# -------------------------------------------------------------------
@app.get("/_download_ca")
def download_ca():
    """
    Скачивание корневого CA для установки на клиентских ПК.
    Ищи файл ssl/ca.crt (PEM) или ssl/wccr-root.cer (DER).
    Открой в браузере: https://<IP>:<PORT>/_download_ca
    """
    # Предпочтительно DER (для Windows). Если нет — отдадим PEM.
    der_path = os.path.join("ssl", "wccr-root.cer")
    pem_path = os.path.join("ssl", "ca.crt")

    if os.path.exists(der_path):
        send_path = der_path
        mtype = "application/x-x509-ca-cert"
        dname = "wccr-root.cer"
    elif os.path.exists(pem_path):
        send_path = pem_path
        mtype = "application/x-x509-ca-cert"
        dname = "wccr-root.cer"
    else:
        return "CA file not found. Put ssl/wccr-root.cer or ssl/ca.crt on server.", 404

    # (опционально) ограничим скачивание локальными/приватными адресами
    try:
        ip = ipaddress.ip_address(request.remote_addr or "127.0.0.1")
        if not (ip.is_private or ip.is_loopback):
            return abort(403)
    except Exception:
        pass

    return send_file(send_path, mimetype=mtype, as_attachment=True, download_name=dname, max_age=0)

# -------------------------------------------------------------------
# 9) Ограничение навигации для роли technician / viewer
# -------------------------------------------------------------------
ALLOWED_TECH_ENDPOINTS = {
    "inventory.wo_list",
    "inventory.wo_detail",
    "inventory.wo_notes_save",
    "inventory.wo_confirm_lines",
    "inventory.issued_confirm_toggle",
    "inventory.reports_grouped",
    "inventory.view_invoice_pdf",
    "inventory.change_password",
    "auth.logout",
    "auth.login",
    "static",
}

ALLOWED_VIEWER_ENDPOINTS = {
    "inventory.wo_list",
    "inventory.wo_detail",
    "inventory.wo_notes_save",
    "inventory.reports_grouped",
    "inventory.change_password",
    "auth.logout",
    "static",
}

# WCCR_TECH_INACTIVITY_BACKEND
# Technician auto logout after 180 seconds of real inactivity.
TECH_INACTIVITY_TIMEOUT_SECONDS = 180


@app.route("/tech-session-activity", methods=["POST"])
def tech_session_activity():
    if not getattr(current_user, "is_authenticated", False):
        return jsonify({"ok": False}), 401

    role = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    if role != "technician":
        return jsonify({
            "ok": True,
            "tracked": False,
        })

    session["tech_last_activity"] = time.time()
    session.modified = True

    return jsonify({
        "ok": True,
        "tracked": True,
    })


@app.before_request
def enforce_technician_inactivity_timeout():
    # WCCR_ANDROID_JSON_GUARD_V29_12
    # Enrollment Blueprint enforces superadmin authorization.
    # Avoid web redirects on mobile administration endpoints.
    if request.path.startswith("/api/mobile/admin/"):
        return

    ep = (request.endpoint or "").strip()

    if ep in {
        "static",
        "auth.login",
        "auth.logout",
        "tech_session_activity",
    }:
        return

    if request.path.startswith("/static/"):
        return

    if not getattr(current_user, "is_authenticated", False):
        return

    role = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    if role != "technician":
        return

    now = time.time()
    last_activity = session.get("tech_last_activity")

    if last_activity is None:
        session["tech_last_activity"] = now
        session.modified = True
        return

    try:
        idle_seconds = now - float(last_activity)
    except (TypeError, ValueError):
        session["tech_last_activity"] = now
        session.modified = True
        return

    if idle_seconds >= TECH_INACTIVITY_TIMEOUT_SECONDS:
        logout_user()
        session.pop("tech_last_activity", None)
        session.modified = True
        return redirect(url_for("auth.login"))


@app.before_request
def restrict_role_routes():
    # WCCR_ANDROID_JSON_GUARD_V29_12
    # Enrollment Blueprint enforces superadmin authorization.
    # Avoid web redirects on mobile administration endpoints.
    if request.path.startswith("/api/mobile/admin/"):
        return

    """
    Ограничиваем доступ по ролям technician/viewer.
    TEMP PERF: измеряем загрузку current_user.
    """
    t0 = time.perf_counter()

    try:
        ep = (request.endpoint or "").strip()

        if ep == "static" or request.path.startswith("/static/"):
            return

        t_user = time.perf_counter()

        is_authenticated = getattr(
            current_user,
            "is_authenticated",
            False,
        )

        user_load_time = time.perf_counter() - t_user

        if user_load_time >= 0.1:
            logging.warning(
                "AUTH PERF endpoint=%s current_user_load=%.3fs",
                ep,
                user_load_time,
            )

        if not is_authenticated:
            return

        role = (
            getattr(current_user, "role", "") or ""
        ).strip().lower()

        if role == "technician":
            if (
                ep in ALLOWED_TECH_ENDPOINTS
                or ep.endswith(".health")
                or ep.endswith(".ping")
            ):
                return

            return redirect(url_for("inventory.wo_list"))

        if role == "viewer":
            if (
                ep in ALLOWED_VIEWER_ENDPOINTS
                or ep.endswith(".health")
                or ep.endswith(".ping")
            ):
                return

            return redirect(url_for("inventory.wo_list"))

        g.role_check_finished_at = time.perf_counter()
        return

    except Exception:
        logging.exception(
            "ROLE_RESTRICTION_ERROR endpoint=%r path=%r",
            request.endpoint,
            request.path,
        )

        try:
            return redirect(url_for("inventory.wo_list"))
        except Exception:
            return

    finally:
        total = time.perf_counter() - t0

        if total >= 0.1:
            logging.warning(
                "ROLE PERF endpoint=%s total=%.3fs",
                request.endpoint,
                total,
            )
# -------------------------------------------------------------------
# 10) Вспомогательные миграции (безопасные автополевые апдейты)
# -------------------------------------------------------------------
def _ensure_column(table: str, column: str, ddl_type: str):
    try:
        row = db.session.execute(
            db.text("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name=:t"),
            {"t": table}
        ).fetchone()
        if not row:
            logging.info("Skip ensure column %s.%s: table does not exist", table, column)
            return

        rows = db.session.execute(db.text(f"PRAGMA table_info({table})")).fetchall()
        names = {r[1] for r in rows}
        if column in names:
            return

        logging.info("Adding column %s to %s ...", column, table)
        db.session.execute(db.text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}"))
        db.session.commit()
        logging.info("Added column %s to %s.", column, table)
    except Exception as e:
        logging.exception("Failed to ensure column %s.%s: %s", table, column, e)

def _backfill_units_for_legacy_parts():
    from models import WorkOrder, WorkUnit
    orders = WorkOrder.query.all()
    created_units = 0

    for wo in orders:
        if not wo.units:
            unit = WorkUnit(
                work_order_id=wo.id,
                brand=getattr(wo, "brand", "") or "",
                model=getattr(wo, "model", "") or "",
                serial=getattr(wo, "serial", "") or "",
            )
            db.session.add(unit)
            db.session.flush()
            created_units += 1

    res = db.session.execute(db.text("""
        UPDATE work_order_parts
        SET unit_id = (
            SELECT wu.id
            FROM work_units wu
            WHERE wu.work_order_id = work_order_parts.work_order_id
            ORDER BY wu.id ASC
            LIMIT 1
        )
        WHERE unit_id IS NULL AND work_order_id IS NOT NULL
    """))
    db.session.commit()
    logging.info("Backfill: created %s units; updated %s parts", created_units, res.rowcount)

def _boot_ensure_core_columns():
    try:
        with app.app_context():
            _ensure_column("work_order_parts", "ordered_flag", "INTEGER DEFAULT 0")
            _ensure_column("work_order_parts", "ordered_date", "DATE")
            _ensure_column("work_orders", "ordered_date", "DATE")
    except Exception:
        logging.exception("Boot ensure columns failed")

def _ensure_consumption_columns():
    try:
        with app.app_context():
            _ensure_column("issued_part_record", "consumed_qty",  "INTEGER")
            _ensure_column("issued_part_record", "consumed_flag", "INTEGER DEFAULT 0")
            _ensure_column("issued_part_record", "consumed_at",   "DATETIME")
            _ensure_column("issued_part_record", "consumed_by",   "TEXT")
            _ensure_column("issued_part_record", "consumed_note", "TEXT")

            _ensure_column("issued_batch", "consumed_flag", "INTEGER DEFAULT 0")
            _ensure_column("issued_batch", "consumed_at",   "DATETIME")
            _ensure_column("issued_batch", "consumed_by",   "TEXT")
            _ensure_column("issued_batch", "is_stock", "INTEGER DEFAULT 0")
    except Exception:
        logging.exception("Ensure consumption columns failed")

_boot_ensure_core_columns()
_ensure_consumption_columns()

# -------------------------------------------------------------------
# 11) Чистка старых .docx из uploads
# -------------------------------------------------------------------
def cleanup_old_reports(folder: str, days_old: int = 3):
    try:
        now_ts = time.time()
        max_age_seconds = days_old * 24 * 60 * 60

        for name in os.listdir(folder):
            if not name.lower().endswith(".docx"):
                continue
            full_path = os.path.join(folder, name)
            if not os.path.isfile(full_path):
                continue
            try:
                stat = os.stat(full_path)
                age_seconds = now_ts - stat.st_mtime
                if age_seconds > max_age_seconds:
                    os.remove(full_path)
                    logging.info("CLEANUP: removed old report %s", full_path)
            except Exception as e:
                logging.warning("CLEANUP: failed to remove %s: %s", full_path, e)
    except Exception as e:
        logging.warning("CLEANUP: general failure: %s", e)

# -------------------------------------------------------------------
# 12) Локальный запуск (dev, HTTPS с локальным сертификатом)
# -------------------------------------------------------------------

# === WO SAVE ERROR MONITOR START ===
#
# Lightweight diagnostic for intermittent /work_orders/save failures.
#
# Normal successful saves are NOT written to the diagnostic file.
# We record:
#   - 405 responses
#   - 3xx redirects
#   - 4xx / 5xx responses
#
# This does NOT change the response or Work Order save logic.
#

@app.after_request
def _wo_save_error_monitor(response):
    from flask import request
    from datetime import datetime, timezone
    import os
    import traceback

    if request.path != "/work_orders/save":
        return response

    status = int(response.status_code or 0)

    # Normal POST -> 302 -> Work Order detail is successful.
    # Only log HTTP errors or redirects back to the Save endpoint.
    location = response.headers.get("Location") or ""

    from urllib.parse import urlsplit

    redirect_path = urlsplit(location).path

    suspicious_redirect = (
        300 <= status < 400
        and redirect_path.rstrip("/") == "/work_orders/save"
    )

    interesting = (
        status >= 400
        or suspicious_redirect
    )

    if not interesting:
        return response

    try:
        log_path = os.path.join(
            app.instance_path,
            "wo_save_http_error.log"
        )

        os.makedirs(
            os.path.dirname(log_path),
            exist_ok=True
        )

        form_keys = []

        if request.method == "POST":
            try:
                form_keys = sorted(request.form.keys())
            except Exception:
                form_keys = ["<unable to read form keys>"]

        lines = [
            "",
            "=" * 100,
            "WO SAVE HTTP ERROR / REDIRECT",
            "=" * 100,
            f"TIME_UTC       : {datetime.now(timezone.utc).isoformat()}",
            f"METHOD         : {request.method}",
            f"PATH           : {request.path}",
            f"FULL_PATH      : {request.full_path}",
            f"ENDPOINT       : {request.endpoint!r}",
            f"STATUS         : {status}",
            f"LOCATION       : {response.headers.get('Location')!r}",
            f"ALLOW          : {response.headers.get('Allow')!r}",
            f"CONTENT_TYPE   : {response.headers.get('Content-Type')!r}",
            f"REFERRER       : {request.referrer!r}",
            f"REMOTE_ADDR    : {request.remote_addr!r}",
            f"USER_AGENT     : {request.headers.get('User-Agent')!r}",
            f"X_REQUESTED    : {request.headers.get('X-Requested-With')!r}",
            "",
            "FORM SUMMARY",
            "-" * 100,
            f"wo_id          : {(request.form.get('wo_id') if request.method == 'POST' else None)!r}",
            f"_ajax_save     : {(request.form.get('_ajax_save') if request.method == 'POST' else None)!r}",
            f"_operation     : {(request.form.get('_operation') if request.method == 'POST' else None)!r}",
            f"_save_clicked  : {(request.form.get('_save_clicked') if request.method == 'POST' else None)!r}",
            f"job_numbers    : {(request.form.get('job_numbers') if request.method == 'POST' else None)!r}",
            f"FORM_KEY_COUNT : {len(form_keys)}",
            f"FORM_KEYS      : {form_keys[:200]!r}",
            "",
            "RESPONSE",
            "-" * 100,
            f"STATUS         : {response.status}",
            f"LOCATION       : {response.headers.get('Location')!r}",
            f"ALLOW          : {response.headers.get('Allow')!r}",
            "=" * 100,
            "",
        ]

        with open(
            log_path,
            "a",
            encoding="utf-8"
        ) as fp:
            fp.write("\n".join(lines))

        app.logger.error(
            "WO_SAVE_MONITOR | method=%s | status=%s | "
            "endpoint=%s | location=%r | referrer=%r",
            request.method,
            status,
            request.endpoint,
            response.headers.get("Location"),
            request.referrer,
        )

    except Exception:
        app.logger.exception(
            "WO_SAVE_MONITOR itself failed"
        )

    return response


@app.errorhandler(405)
def _wo_save_405_monitor(error):
    from flask import request
    from datetime import datetime, timezone
    import os

    if request.path == "/work_orders/save":
        try:
            log_path = os.path.join(
                app.instance_path,
                "wo_save_http_error.log"
            )

            os.makedirs(
                os.path.dirname(log_path),
                exist_ok=True
            )

            with open(
                log_path,
                "a",
                encoding="utf-8"
            ) as fp:
                fp.write(
                    "\n"
                    + "=" * 100 + "\n"
                    + "405 ERROR HANDLER\n"
                    + "=" * 100 + "\n"
                    + f"TIME_UTC     : {datetime.now(timezone.utc).isoformat()}\n"
                    + f"METHOD       : {request.method}\n"
                    + f"PATH         : {request.path}\n"
                    + f"FULL_PATH    : {request.full_path}\n"
                    + f"ENDPOINT     : {request.endpoint!r}\n"
                    + f"REFERRER     : {request.referrer!r}\n"
                    + f"REMOTE_ADDR  : {request.remote_addr!r}\n"
                    + f"USER_AGENT   : {request.headers.get('User-Agent')!r}\n"
                    + f"X_REQUESTED  : {request.headers.get('X-Requested-With')!r}\n"
                    + f"ERROR        : {error!r}\n"
                    + "=" * 100 + "\n"
                )

        except Exception:
            app.logger.exception(
                "WO_SAVE 405 diagnostic failed"
            )

    # Preserve Flask's normal 405 response.
    return error


# === WO SAVE ERROR MONITOR END ===

if __name__ == "__main__":
    # WCCR_RUNTIME_STATE_E1
    # Production process authorization is established before
    # startup maintenance or the HTTP server is allowed to run.
    from license_client.runtime_bridge import prime_application_state

    _runtime_boot_state = prime_application_state(
        app_version="1.1.1.45",
    )

    with app.app_context():
        # Database schema is managed by Alembic migrations.
        # Do NOT call db.create_all() here: it bypasses migration history.
        logging.info("DB schema management: Alembic migrations.")

        _ensure_column("work_order_parts", "unit_label", "TEXT")
        _ensure_column("work_order_parts", "unit_id", "INTEGER")
        _ensure_column("work_order_parts", "unit_cost", "REAL")

        try:
            _backfill_units_for_legacy_parts()
        except Exception:
            logging.exception("Backfill failed")

        cleanup_old_reports(app.config["UPLOAD_FOLDER"], days_old=3)
        logging.info("Old .docx cleanup complete.")

    port = int(os.environ.get("PORT", 5000))
    debug = DEBUG_ENV
    use_ssl = os.getenv("USE_SSL", "1").lower() in ("1", "true", "yes")

    import platform

    logging.info("=" * 70)
    logging.info("WEST COAST CHIEF REPAIR ERP")
    logging.info("Version : 1.1.1.45")
    logging.info("Python  : %s", platform.python_version())
    logging.info("PID     : %s", os.getpid())
    logging.info("Debug   : %s", debug)
    logging.info("SSL     : %s", use_ssl)
    logging.info("Port    : %s", port)
    logging.info("=" * 70)

    if use_ssl:
        cert_path = os.path.join("ssl", "server.crt")
        key_path = os.path.join("ssl", "server.key")

        if os.path.exists(cert_path) and os.path.exists(key_path):
            logging.info(f"Starting secure server on https://0.0.0.0:{port}, debug={debug}")

            try:
                app.run(
                    host="0.0.0.0",
                    port=port,
                    debug=debug,
                    use_reloader=False,
                    ssl_context=(cert_path, key_path),
                )
            finally:
                logging.info("Server stopped.")
        else:
            logging.warning("SSL server cert not found (ssl/server.crt|server.key). Falling back to HTTP.")

            try:
                app.run(
                    host="0.0.0.0",
                    port=port,
                    debug=debug,
                    use_reloader=False,
                )
            finally:
                logging.info("Server stopped.")
    else:
        logging.info(f"Starting HTTP server on http://0.0.0.0:{port}, debug={debug}")

        try:
            app.run(
                host="0.0.0.0",
                port=port,
                debug=debug,
                use_reloader=False,
            )
        finally:
            logging.info("Server stopped.")
