from __future__ import annotations
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import func, or_, and_
from models import IssuedPartRecord, WorkOrder, WorkOrderPart, TechReceiveLog, IssuedBatch, Part, ReceivingBatch, \
    ReceivingItem, OrderItem, IssuedBatch
from services.receiving import unpost_receiving_batch
import json
from services.receiving import post_receiving_batch
from flask import (
    Blueprint, render_template, request, redirect, url_for,
    flash, send_file, jsonify, after_this_request,
    current_app,abort, session,current_app, send_from_directory,                  # NEW
)
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from werkzeug.exceptions import abort
from werkzeug.security import generate_password_hash, check_password_hash
from urllib.parse import urlencode
import re,sqlite3,os
import smtplib
from email.message import EmailMessage
import pandas as pd
from io import BytesIO
from datetime import datetime, timedelta, time, date
from extensions import db
from utils.invoice_generator import generate_invoice_pdf
from models import (
    User,
    ROLE_SUPERADMIN,
    ROLE_ADMIN,
    ROLE_ACCOUNTING,
    ROLE_USER,
    ROLE_VIEWER,
    ROLE_TECHNICIAN,
    Part,
    WorkOrder,
    WorkUnit,
    WorkOrderPart,
    EmailOutbox,
    WorkOrderAudit,
    TechnicianLedgerEntry,
)
from security import (
    current_role,
    is_accounting,
    can_modify_operational_data,
)
from reportlab.lib.pagesizes import letter, landscape
from compare_cart.run_compare import get_marcone_items, check_cart_items, export_to_docx
from compare_cart.run_compare_reliable import get_reliable_items
from .import_rules import load_table, normalize_table, build_receive_movements
from .import_ledger import has_key, add_key
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

# email
def _send_email_smtp(to_email: str, subject: str, body: str):
    msg = EmailMessage()
    msg["Subject"] = (subject or "").strip()
    msg["From"] = current_app.config.get("SMTP_FROM")
    msg["To"] = (to_email or "").strip()
    msg.set_content(body or "")

    with smtplib.SMTP(
        current_app.config.get("SMTP_HOST"),
        int(current_app.config.get("SMTP_PORT", 587)),
        timeout=10,
    ) as smtp:
        smtp.starttls()
        smtp.login(
            current_app.config.get("SMTP_USERNAME"),
            current_app.config.get("SMTP_PASSWORD"),
        )
        smtp.send_message(msg)


def process_email_queue(limit: int = 10):
    now = datetime.utcnow()

    rows = (
        EmailOutbox.query
        .filter(
            EmailOutbox.status == "pending",
            or_(
                EmailOutbox.next_retry_at.is_(None),
                EmailOutbox.next_retry_at <= now
            )
        )
        .order_by(EmailOutbox.created_at.asc())
        .limit(limit)
        .all()
    )

    sent_count = 0
    error_count = 0

    for row in rows:
        try:
            _send_email_smtp(row.to_email, row.subject, row.body)

            # âœ… SUCCESS
            row.status = "sent"
            row.sent_at = datetime.utcnow()
            row.error = None
            row.next_retry_at = None

            if row.work_order_id:
                _add_wo_audit(
                    wo_id=row.work_order_id,
                    action="email_sent",
                    message=f"Email sent to {row.to_email}",
                    meta={
                        "batch_id": row.batch_id,
                        "subject": row.subject,
                        "email_outbox_id": row.id,
                    },
                    actor_username="system",
                )

            db.session.commit()
            sent_count += 1

        except Exception as e:
            # âŒ FAIL â†’ retry logic
            row.attempt_count = int(row.attempt_count or 0) + 1
            row.last_attempt_at = datetime.utcnow()
            row.error = str(e)[:1000]

            if row.attempt_count >= 3:
                row.status = "error"
                row.next_retry_at = None
            else:
                row.status = "pending"
                delay_minutes = [2, 10, 30][row.attempt_count - 1]
                row.next_retry_at = datetime.utcnow() + timedelta(minutes=delay_minutes)

            db.session.commit()
            error_count += 1

    return {
        "sent": sent_count,
        "errors": error_count,
        "processed": len(rows),
    }

def _add_wo_audit(
    wo_id: int,
    action: str,
    message: str,
    meta: dict | None = None,
    actor_user_id: int | None = None,
    actor_username: str | None = None,
):
    row = WorkOrderAudit(
        work_order_id=wo_id,
        action=(action or "note")[:40],
        message=(message or "")[:255],
        meta_json=json.dumps(meta or {}, ensure_ascii=False),
        actor_user_id=actor_user_id if actor_user_id is not None else getattr(current_user, "id", None),
        actor_username=(
            (actor_username or "").strip()[:64]
            or ((getattr(current_user, "username", None) or "").strip()[:64] or None)
        ),
        created_at=datetime.utcnow(),
    )
    db.session.add(row)
    return row

def _enqueue_email_once(
    *,
    unique_key: str,
    to_email: str,
    subject: str,
    body: str,
    work_order_id: int | None = None,
    batch_id: int | None = None,
    kind: str = "tech_first_confirm",
):
    existing = EmailOutbox.query.filter_by(unique_key=(unique_key or "").strip()).first()
    if existing:
        return existing, False

    row = EmailOutbox(
        kind=(kind or "tech_first_confirm")[:50],
        unique_key=(unique_key or "").strip()[:120],
        to_email=(to_email or "").strip()[:255],
        subject=(subject or "").strip()[:255],
        body=(body or "").strip(),
        status="pending",
        created_at=datetime.utcnow(),
        work_order_id=work_order_id,
        batch_id=batch_id,
    )
    db.session.add(row)
    return row, True
# email end

UPLOAD_DIR = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

inventory_bp = Blueprint('inventory', __name__)
EPORT_PATH = os.path.join(os.path.dirname(__file__), '..', 'marcone_inventory_report.docx')

DB_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "instance", "inventory.db"))

_MARKER_RX = re.compile(r'^\s*shipment\s*mark(?:ing)?\s*[:\-]?', re.I)


_PREFIX_RE = re.compile(r'^\s*(wo|job|pn|model|brand|serial)\s*:\s*(.+)\s*$', re.I)
_PN_TOKEN_RX = re.compile(r'^([A-Za-z0-9][A-Za-z0-9\-\/\._]*)\s+(.+)$')

_units_re = re.compile(r"^units\[(\d+)\]\[(brand|model|serial)\]$")
_rows_re  = re.compile(
    r"^units\[(\d+)\]\[rows\]\[(\d+)\]\[(part_number|part_name|quantity|alt_numbers|supplier|backorder_flag|line_status|unit_cost|unit_cost_base|location)\]$"
)
_rows_flat_re = re.compile(
    r"^rows\[(\d+)\]\[(part_number|part_name|quantity|alt_numbers|supplier|backorder_flag|line_status|unit_cost|unit_cost_base|location)\]$"
)

_PN_FIRST_TOKEN_RX = re.compile(r'^([A-Za-z0-9][A-Za-z0-9\-\/\._]*)\s+(.+)$')
_PN_SPLIT_RX  = re.compile(r'^([A-Za-z0-9][A-Za-z0-9\-\/\._]*)\s+(.+)$')
_TOTALS_RX    = re.compile(r'^\s*(order\s*total|orderinetot|ordertot|subtotal|total)\b', re.I)


# --- Invoice numbering baseline ---
INVOICE_START_AT = 140  # Ð½Ð¾Ð²Ñ‹Ðµ Ð¸Ð½Ð²Ð¾Ð¹ÑÑ‹ Ð½Ð°Ñ‡Ð½ÑƒÑ‚ÑÑ Ñ 000140

ALLOWED_PDF = {".pdf"}

# ÐšÐ»ÑŽÑ‡ â†’ Ð´ÐµÑ„Ð¾Ð»Ñ‚Ð½Ð°Ñ Ð»Ð¾ÐºÐ°Ñ†Ð¸Ñ
SUPPLIER_LOC_DEFAULTS = {
    "reliable": "REL",
    "marcone":  "MAR",
    "marcon":   "MAR",
    "amazon": "AMAZ",
    "encompass": "ENC",
}

# inventory/routes.py  (Ð´Ð¾Ð±Ð°Ð²ÑŒ Ñ€ÑÐ´Ð¾Ð¼ Ñ _create_batch_for_records)
# --- TECH ROLE HELPER (fallback, ÐµÑÐ»Ð¸ Ð½ÐµÑ‚ security.py) ---
try:
    from security import is_technician  # Ð¾ÑÐ½Ð¾Ð²Ð½Ð¾Ð¹ Ð¿ÑƒÑ‚ÑŒ
except Exception:
    from flask_login import current_user
    def is_technician() -> bool:
        return (getattr(current_user, "role", "") or "").strip().lower() == "technician"



def _query_technicians():
    """Return list of (id, username) for users with 'technician' role."""
    return (
        db.session.query(User.id, User.username)
        .filter(func.lower(func.trim(User.role)) == "technician")
        .order_by(func.lower(func.trim(User.username)).asc())
        .all()
    )

def _back_to_invoice(inv_no=None):
    # 1) prefer invoice anchor
    if inv_no is not None:
        u = url_for('inventory.reports_grouped', invoice_number=inv_no)
        return redirect(u + f"#invoice-{inv_no}")

    # 2) fallback to referrer (keeps current scroll sometimes, and keeps filters if GET)
    ref = request.referrer
    if ref:
        return redirect(ref)

    # 3) last fallback
    return redirect(url_for('inventory.reports_grouped'))


def _job_tokens_from_text(s: str) -> list[str]:
    raw = (s or "").upper()
    # Ð±ÐµÑ€Ñ‘Ð¼ Ñ‡Ð¸ÑÐ»Ð° (Ñ‚Ð²Ð¾Ñ canonical_job Ð½Ð° ÑÑ‚Ð¾Ð¼ Ð¶Ðµ Ð¿Ñ€Ð¸Ð½Ñ†Ð¸Ð¿Ðµ)
    nums = re.findall(r"\d+", raw)
    # ÑƒÐ½Ð¸ÐºÐ°Ð»ÑŒÐ½Ñ‹Ðµ, ÑÐ¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ Ð¿Ð¾Ñ€ÑÐ´Ð¾Ðº
    out = []
    for n in nums:
        n = n.strip()
        if n and n not in out:
            out.append(n)
    return out

def _job_tokens(raw: str) -> list[str]:
    s = (raw or "").upper()
    tokens = re.findall(r"\d+[A-Za-z]?", s)  # 986238 or 986238A
    out = []
    for t in tokens:
        t = t.strip().upper()
        if t and t not in out:
            out.append(t)
    return out



# Ñ€ÑÐ´Ð¾Ð¼ Ñ Ð´Ñ€ÑƒÐ³Ð¸Ð¼Ð¸ ÑƒÑ‚Ð¸Ð»Ð¸Ñ‚Ð°Ð¼Ð¸
def _is_superadmin_user(u) -> bool:
    role = (getattr(u, "role", "") or "").strip().lower()
    # Ð¿Ð¾Ð´Ð´ÐµÑ€Ð¶Ð¸Ð²Ð°ÐµÐ¼ Ð²ÑÐµ Ñ‚Ð²Ð¾Ð¸ Ð²Ð°Ñ€Ð¸Ð°Ð½Ñ‚Ñ‹ Ñ„Ð»Ð°Ð³Ð¾Ð²
    return (
        role in ("superadmin", "super admin")
        or bool(getattr(u, "is_superadmin", False))
        or bool(getattr(u, "is_super_admin", False))
    )


def _supplier_to_default_location(supplier_hint: str | None) -> str:
    """ÐŸÐ¾ Ð¸Ð¼ÐµÐ½Ð¸/Ð¿Ð¾Ð´ÑÐºÐ°Ð·ÐºÐµ Ð¿Ð¾ÑÑ‚Ð°Ð²Ñ‰Ð¸ÐºÐ° Ð²Ñ‹Ð±Ñ€Ð°Ñ‚ÑŒ Ð´ÐµÑ„Ð¾Ð»Ñ‚Ð½ÑƒÑŽ Ð»Ð¾ÐºÐ°Ñ†Ð¸ÑŽ."""
    s = (supplier_hint or "").lower()
    for key, loc in SUPPLIER_LOC_DEFAULTS.items():
        if key in s:
            return loc
    return "MAIN"

def _reserve_invoice_number():
    # WCCR INVOICE SEQUENCE V1C
    from services.wccr_invoice_sequence import reserve_invoice_number as _wccr_reserve
    return _wccr_reserve(db.session)


def _apply_default_location(obj, default_loc: str):
    """
    ÐŸÑ€Ð¾ÑÑ‚Ð°Ð²Ð¸Ñ‚ÑŒ default_loc Ñ‚ÑƒÐ´Ð°, Ð³Ð´Ðµ location Ð¿ÑƒÑÑ‚Ð°Ñ.
    Ð Ð°Ð±Ð¾Ñ‚Ð°ÐµÑ‚ Ð¸ Ñ DataFrame, Ð¸ ÑÐ¾ ÑÐ¿Ð¸ÑÐºÐ¾Ð¼ dict.
    """
    try:
        import pandas as pd  # Ð»Ð¾ÐºÐ°Ð»ÑŒÐ½Ñ‹Ð¹ Ð¸Ð¼Ð¿Ð¾Ñ€Ñ‚ â€” Ð½Ðµ Ð¼ÐµÑˆÐ°ÐµÐ¼ Ð¾ÑÑ‚Ð°Ð»ÑŒÐ½Ð¾Ð¼Ñƒ
        if hasattr(obj, "copy") and hasattr(obj, "columns"):  # Ð²ÐµÑ€Ð¾ÑÑ‚Ð½Ð¾, DataFrame
            df = obj.copy()
            if "location" not in df.columns:
                df["location"] = ""
            df["location"] = df["location"].fillna("").replace("", default_loc)
            return df
    except Exception:
        pass

    # ÑÐ¿Ð¸ÑÐ¾Ðº ÑÐ»Ð¾Ð²Ð°Ñ€ÐµÐ¹
    if isinstance(obj, list):
        for r in obj:
            if not (r.get("location") or "").strip():
                r["location"] = default_loc
        return obj

    return obj

def _resolve_default_loc(df, default_loc: str | None, saved_path: str, supplier_hint: str | None = None) -> str:
    """
    ÐÐ°Ð´Ñ‘Ð¶Ð½Ð¾ Ð²Ñ‹Ð±Ð¸Ñ€Ð°ÐµÐ¼ Ð´ÐµÑ„Ð¾Ð»Ñ‚Ð½ÑƒÑŽ Ð»Ð¾ÐºÐ°Ñ†Ð¸ÑŽ:
    1) Ð¯Ð²Ð½Ñ‹Ð¹ default_loc (ÐµÑÐ»Ð¸ Ð¿ÐµÑ€ÐµÐ´Ð°Ð»Ð¸)
    2) supplier_hint (Ð¸Ð· ÐºÐ¾Ð½Ñ‚ÐµÐ½Ñ‚Ð° / Ñ„Ð¾Ñ€Ð¼Ñ‹)
    3) df['supplier'] (ÐµÑÐ»Ð¸ Ñ€Ð°ÑÐ¿Ð¾Ð·Ð½Ð°Ð»ÑÑ Ñ‚ÐµÐºÑÑ‚Ð¾Ð¼)
    4) Ð¸Ð¼Ñ Ñ„Ð°Ð¹Ð»Ð° (contains 'reliable'/'marcone' Ð¸ Ñ‚.Ð¿.)
    5) MAIN
    """
    # 1) ÑƒÐ¶Ðµ Ð¿ÐµÑ€ÐµÐ´Ð°Ð½Ð½Ñ‹Ð¹ default_loc
    if default_loc:
        return str(default_loc).strip().upper()

    # 2) supplier_hint
    loc = _supplier_to_default_location(supplier_hint)
    if loc and loc != "MAIN":
        return loc

    # 3) ÐºÐ¾Ð»Ð¾Ð½ÐºÐ° supplier Ð² DF
    try:
        if df is not None and "supplier" in df.columns:
            vals = " ".join(str(x) for x in df["supplier"].dropna().astype(str).tolist()).lower()
            loc3 = _supplier_to_default_location(vals)
            if loc3 and loc3 != "MAIN":
                return loc3
    except Exception:
        pass

    # 4) Ð¸Ð¼Ñ Ñ„Ð°Ð¹Ð»Ð°
    base = (saved_path or "").lower()
    loc4 = _supplier_to_default_location(base)
    if loc4 and loc4 != "MAIN":
        return loc4

    # 5) Ð·Ð°Ð¿Ð°ÑÐ½Ð¾Ð¹ Ð²Ð°Ñ€Ð¸Ð°Ð½Ñ‚
    return "MAIN"


def _clear_dedup_keys_for_batch(batch_id: int, supplier: str | None = None, invoice: str | None = None) -> int:
    """
    Ð£Ð´Ð°Ð»ÑÐµÑ‚ Ð·Ð°Ð¿Ð¸ÑÐ¸ Ð°Ð½Ñ‚Ð¸-Ð´ÐµÐ´ÑƒÐ¿Ð°, ÑÐ²ÑÐ·Ð°Ð½Ð½Ñ‹Ðµ Ñ batch_id / supplier / invoice.
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾ ÑƒÐ´Ð°Ð»Ñ‘Ð½Ð½Ñ‹Ñ… Ð·Ð°Ð¿Ð¸ÑÐµÐ¹.
    Ð¡Ñ‚Ñ€Ð°Ñ‚ÐµÐ³Ð¸Ð¸:
      1) ImportDedupKey (ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ).
      2) inventory.dedup_store (ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ).
      3) Ð ÐµÑ„Ð»ÐµÐºÑÐ¸Ñ Ð‘Ð” Ð¿Ð¾ 'dedup' + 'import' + 'processed' + 'parse' + 'lock' + 'invoice' Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ð°Ð¼.
         ÐœÐ°Ñ‚Ñ‡ Ð¿Ð¾:
           - batch_id/receiving_batch_id/goods_receipt_id
           - supplier/supplier_name/vendor/vendor_name
           - invoice/invoice_number/inv_no/inv_number/invoice_no/order_no
           - key/hash/fingerprint
           - source_file/filename/file_path
           - JSON-Ð¿Ð¾Ð»Ñ (meta_json/meta/data) Ð¿Ð¾ batch_id/supplier/invoice
    """
    deleted = 0
    sup = (supplier or "").strip()
    inv = (invoice  or "").strip()

    # --- Ð¡Ñ‚Ñ€Ð°Ñ‚ÐµÐ³Ð¸Ñ 1: ImportDedupKey (ÐµÑÐ»Ð¸ Ð¼Ð¾Ð´ÐµÐ»ÑŒ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÐµÑ‚) ---
    try:
        from models import ImportDedupKey
        from sqlalchemy import or_, cast, String, func

        q = ImportDedupKey.query
        or_conds = []

        # JSON-Ð¿Ð¾Ð»Ñ: batch_id, supplier, invoice
        for mc in ("meta_json", "meta", "data"):
            if hasattr(ImportDedupKey, mc):
                col = getattr(ImportDedupKey, mc)
                or_conds.append(cast(col, String).ilike(f'%\"batch_id\": {batch_id}%'))
                or_conds.append(cast(col, String).ilike(f'%\"batch_id\":\"{batch_id}\"%'))
                if sup:
                    or_conds.append(cast(col, String).ilike(f'%\"supplier\":\"{sup}\"%'))
                    or_conds.append(cast(col, String).ilike(f'%\"supplier_name\":\"{sup}\"%'))
                if inv:
                    or_conds.append(cast(col, String).ilike(f'%\"invoice\":\"{inv}\"%'))
                    or_conds.append(cast(col, String).ilike(f'%\"invoice_number\":\"{inv}\"%'))
                    or_conds.append(cast(col, String).ilike(f'%\"invoice_no\":\"{inv}\"%'))
                    or_conds.append(cast(col, String).ilike(f'%\"order_no\":\"{inv}\"%'))

        # key/hash
        for name in ("key", "hash", "fingerprint"):
            if hasattr(ImportDedupKey, name):
                col = getattr(ImportDedupKey, name)
                if batch_id:
                    or_conds.append(col.ilike(f"%|B{batch_id}"))
                if sup and inv:
                    or_conds.append(func.upper(col) == (sup + inv).upper())

        # supplier/invoice Ð¿Ñ€ÑÐ¼Ñ‹Ð¼Ð¸ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ°Ð¼Ð¸
        if sup and hasattr(ImportDedupKey, "supplier"):
            or_conds.append(func.upper(getattr(ImportDedupKey, "supplier")) == sup.upper())
        if sup and hasattr(ImportDedupKey, "supplier_name"):
            or_conds.append(func.upper(getattr(ImportDedupKey, "supplier_name")) == sup.upper())
        for inv_col in ("invoice_number", "invoice", "invoice_no", "order_no"):
            if inv and hasattr(ImportDedupKey, inv_col):
                or_conds.append(func.upper(getattr(ImportDedupKey, inv_col)) == inv.upper())

        # Ñ„Ð°Ð¹Ð»Ð¾Ð²Ñ‹Ðµ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ¸
        for file_col in ("source_file", "filename", "file_path"):
            if hasattr(ImportDedupKey, file_col):
                col = getattr(ImportDedupKey, file_col)
                # ÐµÑÐ»Ð¸ Ð² meta Ð½ÐµÑ‚ - Ð²ÑÑ‘ Ñ€Ð°Ð²Ð½Ð¾ Ð¿Ð¾Ñ‡Ð¸ÑÑ‚Ð¸Ð¼ Ð¿Ð¾ Ð½Ð°Ð»Ð¸Ñ‡Ð¸ÑŽ Ñ„Ð°Ð¹Ð»Ð°, ÑÐ¼. Ð¾Ñ‚ÐºÑƒÐ´Ð° Ð²Ñ‹Ð·Ñ‹Ð²Ð°ÐµÑ‚ Ð¿Ð°Ñ€ÑÐµÑ€
                # Ð¾ÑÑ‚Ð°Ð²Ð»ÑÐµÐ¼ Ð±ÐµÐ· ÑƒÑÐ»Ð¾Ð²Ð¸Ñ â€” Ð·Ð°Ð²Ð¸ÑÐ¸Ñ‚ Ð¾Ñ‚ Ñ‚Ð²Ð¾ÐµÐ³Ð¾ ÐºÐµÐ¹ÑÐ°

        if or_conds:
            rows = q.filter(or_(*or_conds)).all()
            for row in rows:
                db.session.delete(row)
                deleted += 1
            if rows:
                db.session.commit()
    except ImportError:
        pass
    except Exception:
        db.session.rollback()

    # --- Ð¡Ñ‚Ñ€Ð°Ñ‚ÐµÐ³Ð¸Ñ 2: dedup_store API (ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ) ---
    try:
        try:
            from inventory.dedup_store import iter_keys, del_key  # type: ignore
        except Exception:
            from inventory.import_ledger import iter_keys, del_key  # fallback

        for k, meta in iter_keys():
            try:
                meta = meta or {}
                bid = str(meta.get("batch_id", ""))
                if bid == str(batch_id) or f"|B{batch_id}" in str(k):
                    if sup and str(meta.get("supplier", "")).strip():
                        if str(meta.get("supplier")).strip().upper() != sup.upper():
                            continue
                    if inv and str(meta.get("invoice", "")).strip():
                        if str(meta.get("invoice")).strip().upper() != inv.upper():
                            continue
                    if del_key(k):
                        deleted += 1
            except Exception:
                continue
    except Exception:
        pass

    # 2b) del_keys_by_batch
    try:
        try:
            from inventory.dedup_store import del_keys_by_batch  # type: ignore
        except Exception:
            from inventory.import_ledger import del_keys_by_batch  # fallback
        deleted += int(del_keys_by_batch(batch_id) or 0)
    except Exception:
        pass

    # --- Ð¡Ñ‚Ñ€Ð°Ñ‚ÐµÐ³Ð¸Ñ 3: Ñ€Ð°ÑÑˆÐ¸Ñ€ÐµÐ½Ð½Ð°Ñ Ñ€ÐµÑ„Ð»ÐµÐºÑÐ¸Ñ Ð‘Ð” ---
    try:
        import sqlalchemy as sa
        engine = db.session.get_bind()
        insp   = sa.inspect(engine)

        TABLE_NAME_HINTS = ("dedup", "import", "processed", "parse", "lock", "invoice")
        POSSIBLE_BATCH   = ("batch_id", "goods_receipt_id", "receiving_batch_id")
        POSSIBLE_SUP     = ("supplier", "supplier_name", "vendor", "vendor_name")
        POSSIBLE_INV     = ("invoice", "invoice_number", "inv_no", "inv_number", "invoice_no", "order_no")
        POSSIBLE_KEY     = ("key", "hash", "fingerprint")
        POSSIBLE_FILE    = ("source_file", "filename", "file_path")
        META_CANDS       = ("meta_json", "meta", "data")

        for tname in insp.get_table_names():
            lname = tname.lower()
            if not any(h in lname for h in TABLE_NAME_HINTS):
                continue

            meta = sa.MetaData()
            try:
                table = sa.Table(tname, meta, autoload_with=engine)
            except Exception:
                continue

            cols = {c.name.lower(): c for c in table.columns}

            col_batch = next((cols[n] for n in POSSIBLE_BATCH if n in cols), None)
            col_sup   = next((cols[n] for n in POSSIBLE_SUP   if n in cols), None)
            col_inv   = next((cols[n] for n in POSSIBLE_INV   if n in cols), None)
            col_key   = next((cols[n] for n in POSSIBLE_KEY   if n in cols), None)
            col_file  = next((cols[n] for n in POSSIBLE_FILE  if n in cols), None)

            or_conds = []
            if col_batch is not None:
                or_conds.append(col_batch == int(batch_id))
            if sup and col_sup is not None:
                or_conds.append(sa.func.upper(col_sup) == sup.upper())
            if inv and col_inv is not None:
                or_conds.append(sa.func.upper(col_inv) == inv.upper())
            if col_key is not None:
                # Ð´Ð²Ð° Ð¿Ð¾Ð¿ÑƒÐ»ÑÑ€Ð½Ñ‹Ñ… Ð¿Ð°Ñ‚Ñ‚ÐµÑ€Ð½Ð° ÐºÐ»ÑŽÑ‡ÐµÐ¹
                if batch_id:
                    or_conds.append(sa.cast(col_key, String).ilike(f"%|B{batch_id}"))
                if sup and inv:
                    or_conds.append(sa.func.upper(col_key) == (sup + inv).upper())
            # JSON-Ð¿Ð¾Ð»Ñ
            for mc in META_CANDS:
                if mc in cols:
                    jcol = cols[mc]
                    or_conds.append(sa.cast(jcol, String).ilike(f'%\"batch_id\": {batch_id}%'))
                    or_conds.append(sa.cast(jcol, String).ilike(f'%\"batch_id\":\"{batch_id}\"%'))
                    if sup:
                        or_conds.append(sa.cast(jcol, String).ilike(f'%\"supplier\":\"{sup}\"%'))
                        or_conds.append(sa.cast(jcol, String).ilike(f'%\"supplier_name\":\"{sup}\"%'))
                    if inv:
                        for invk in ("invoice", "invoice_number", "invoice_no", "order_no"):
                            or_conds.append(sa.cast(jcol, String).ilike(f'%\"{invk}\":\"{inv}\"%'))

            if not or_conds:
                continue

            stmt = sa.delete(table).where(sa.or_(*or_conds))
            try:
                res = engine.execute(stmt)
                deleted += int(getattr(res, "rowcount", 0) or 0)
            except Exception:
                continue

        if deleted:
            db.session.commit()
    except Exception:
        pass

    return int(deleted or 0)


# ============================================================
# ERP ACCESS - GLOBAL SERVICE IMPORT
# Required by ERP route authorization guards.
# ============================================================
from services.erp_access_service import ErpAccessService

@inventory_bp.get("/parts/model-research", endpoint="model_research")
@login_required
def model_research():
    # MODEL RESEARCH ACCESS V1 - ROUTE START
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.model_research",
        default_allowed=True,
    ):
        abort(403)
    # MODEL RESEARCH ACCESS V1 - ROUTE END

    model_query = (request.args.get("model") or "").strip().upper()
    search_mode = (request.args.get("mode") or "contains").strip().lower()

    if search_mode not in {"contains", "exact"}:
        search_mode = "contains"

    grouped = {}
    total_unique_parts = 0
    total_matches = 0

    if model_query:
        q = (
            db.session.query(
                WorkUnit.model.label("model"),
                WorkOrderPart.part_number.label("part_number"),
                WorkOrderPart.part_name.label("part_name"),
            )
            .join(WorkOrderPart, WorkOrderPart.unit_id == WorkUnit.id)
            .filter(WorkOrderPart.part_number.isnot(None))
            .filter(func.trim(WorkOrderPart.part_number) != "")
        )

        if search_mode == "exact":
            q = q.filter(
                func.upper(func.trim(WorkUnit.model)) == model_query
            )
        else:
            q = q.filter(
                func.upper(WorkUnit.model).like(f"%{model_query}%")
            )

        rows = (
            q.order_by(
                func.upper(WorkUnit.model).asc(),
                func.upper(WorkOrderPart.part_number).asc(),
            )
            .all()
        )

        # Temporary structure:
        #
        # {
        #     "MODEL": {
        #         "PART_NUMBER": {
        #             "part_number": "...",
        #             "names": {
        #                 "normalized name": {
        #                     "display": "Original Name",
        #                     "count": 3,
        #                 }
        #             }
        #         }
        #     }
        # }
        collected = {}

        for row in rows:
            model = " ".join((row.model or "").strip().upper().split())
            part_number = " ".join(
                (row.part_number or "").strip().upper().split()
            )
            part_name = " ".join((row.part_name or "").strip().split())

            if not model or not part_number:
                continue

            model_parts = collected.setdefault(model, {})

            part_data = model_parts.setdefault(
                part_number,
                {
                    "part_number": part_number,
                    "names": {},
                },
            )

            if part_name:
                normalized_name = part_name.casefold()

                name_data = part_data["names"].setdefault(
                    normalized_name,
                    {
                        "display": part_name,
                        "count": 0,
                    },
                )

                name_data["count"] += 1

        for model, model_parts in collected.items():
            grouped[model] = []

            for part_number in sorted(model_parts):
                part_data = model_parts[part_number]
                name_entries = list(part_data["names"].values())

                # Main name:
                # 1. most frequently used;
                # 2. longer/more descriptive name;
                # 3. alphabetical fallback.
                name_entries.sort(
                    key=lambda item: (
                        -item["count"],
                        -len(item["display"]),
                        item["display"].casefold(),
                    )
                )

                if name_entries:
                    primary_name = name_entries[0]["display"]
                    alternate_names = [
                        item["display"]
                        for item in name_entries[1:]
                    ]
                else:
                    primary_name = ""
                    alternate_names = []

                match_count = len(name_entries) if name_entries else 1

                grouped[model].append(
                    {
                        "part_number": part_number,
                        "part_name": primary_name,
                        "alternate_names": alternate_names,
                        "match_count": match_count,
                    }
                )

                total_unique_parts += 1
                total_matches += match_count

    return render_template(
        "model_research.html",
        model_query=model_query,
        search_mode=search_mode,
        grouped=grouped,
        total_unique_parts=total_unique_parts,
        total_matches=total_matches,
    )

@inventory_bp.get("/api/job_reserve", endpoint="api_job_reserve")
@login_required
def api_job_reserve():
    from sqlalchemy.orm.exc import StaleDataError
    from sqlalchemy import or_
    from flask import request, jsonify, current_app, make_response
    from models import JobReservation, WorkOrder
    from extensions import db
    from datetime import datetime, timedelta, timezone
    import time

    started = time.perf_counter()

    role = (getattr(current_user, "role", "") or "").strip().lower()

    def _response(payload, status=200):
        resp = make_response(jsonify(payload), status)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
        return resp

    if role not in ("admin", "superadmin"):
        return _response(
            {"ok": False, "error": "Access denied"},
            403,
        )

    job_numbers = (request.args.get("job_numbers") or "").strip()
    tokens = _job_tokens_from_text(job_numbers)

    if not tokens:
        return _response({
            "ok": True,
            "tokens": [],
            "status": "empty",
        })

    now = datetime.utcnow()

    ttl_minutes = 20
    ttl = timedelta(minutes=ttl_minutes)
    exp = now + ttl

    uid = getattr(current_user, "id", None)
    uname = getattr(current_user, "username", None)

    def _iso_utc_z(dt):
        if not dt:
            return None

        return (
            dt.replace(tzinfo=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )

    # ============================================================
    # OPTIONAL EXPIRED CLEANUP
    # ============================================================

    if request.args.get("cleanup") == "1":
        JobReservation.query.filter(
            JobReservation.expires_at < now
        ).delete(
            synchronize_session=False
        )

    # ============================================================
    # DUPLICATE WORK ORDER CHECK
    #
    # IMPORTANT:
    # One SQL query for all tokens instead of one query per token.
    # ============================================================

    duplicate_started = time.perf_counter()

    duplicate_filters = [
        WorkOrder.job_numbers.ilike(f"%{token}%")
        for token in tokens
    ]

    possible_work_orders = []

    if duplicate_filters:
        possible_work_orders = (
            WorkOrder.query
            .filter(or_(*duplicate_filters))
            .order_by(WorkOrder.id.desc())
            .limit(100)
            .all()
        )

    # Exact token comparison in Python so:
    # job 123 does not incorrectly match 1234.
    token_set = set(tokens)

    for wo in possible_work_orders:
        existing_tokens = set(
            _job_tokens_from_text(
                getattr(wo, "job_numbers", "") or ""
            )
        )

        intersection = token_set & existing_tokens

        if intersection:
            existing_token = sorted(intersection)[0]

            current_app.logger.info(
                "API_JOB_RESERVE EXISTS | "
                "token=%s | wo_id=%s | duplicate_check=%.3fs",
                existing_token,
                wo.id,
                time.perf_counter() - duplicate_started,
            )

            return _response({
                "ok": True,
                "status": "exists",
                "existing_id": wo.id,
                "token": existing_token,
            })

    # ============================================================
    # LOAD ALL CURRENT RESERVATIONS IN ONE QUERY
    # ============================================================

    reservations_started = time.perf_counter()

    # ============================================================
    # CONNECTION CHECKOUT
    # ============================================================

    connection_started = time.perf_counter()

    conn = db.session.connection()

    connection_elapsed = (
            time.perf_counter()
            - connection_started
    )

    # ============================================================
    # RAW SQL CHECK
    # ============================================================

    from sqlalchemy import text

    raw_query_started = time.perf_counter()

    placeholders = ", ".join(
        f":token_{i}"
        for i in range(len(tokens))
    )

    params = {
        f"token_{i}": token
        for i, token in enumerate(tokens)
    }

    raw_rows = (
        conn.execute(
            text(
                f"""
                SELECT
                    id,
                    job_token,
                    holder_user_id,
                    holder_username,
                    expires_at
                FROM job_reservation
                WHERE job_token IN ({placeholders})
                """
            ),
            params,
        )
        .all()
    )

    raw_query_elapsed = (
            time.perf_counter()
            - raw_query_started
    )

    # ============================================================
    # ORM QUERY
    # ============================================================

    reservation_query_started = time.perf_counter()

    with db.session.no_autoflush:
        existing_rows = (
            JobReservation.query
            .filter(
                JobReservation.job_token.in_(tokens)
            )
            .all()
        )

    reservation_query_elapsed = (
            time.perf_counter()
            - reservation_query_started
    )

    reservation_process_started = time.perf_counter()

    rows_by_token = {
        row.job_token: row
        for row in existing_rows
    }

    blocked = []
    reserved = []

    for token in tokens:
        row = rows_by_token.get(token)

        if (
                row
                and row.expires_at
                and row.expires_at >= now
        ):
            if row.holder_user_id == uid:
                row.expires_at = exp
                row.holder_username = uname
                reserved.append(token)

            else:
                blocked.append({
                    "token": token,
                    "holder": (
                            row.holder_username
                            or "unknown"
                    ),
                    "expires_at": _iso_utc_z(
                        row.expires_at
                    ),
                })

        else:
            if row:
                row.holder_user_id = uid
                row.holder_username = uname
                row.expires_at = exp

            else:
                row = JobReservation(
                    job_token=token,
                    holder_user_id=uid,
                    holder_username=uname,
                    expires_at=exp,
                )

                db.session.add(row)

            reserved.append(token)

    # ============================================================
    # COMMIT
    # ============================================================

    reservation_process_elapsed = (
            time.perf_counter()
            - reservation_process_started
    )

    commit_started = time.perf_counter()

    try:
        db.session.commit()

    except StaleDataError:
        db.session.rollback()

        current_app.logger.warning(
            "API_JOB_RESERVE STALE | "
            "user_id=%r | tokens=%r",
            uid,
            tokens,
        )

        return _response({
            "ok": False,
            "status": "retry",
            "error": (
                "Reservation changed by another request. "
                "Please try again."
            ),
        }, 409)

    except Exception:
        db.session.rollback()

        current_app.logger.exception(
            "API_JOB_RESERVE FAILED | "
            "user_id=%r | tokens=%r",
            uid,
            tokens,
        )

        return _response({
            "ok": False,
            "error": "Failed to reserve job number.",
        }, 500)

    total_elapsed = time.perf_counter() - started

    # Log only slow reserve requests.
    if total_elapsed >= 0.5:
        current_app.logger.warning(
            "API_JOB_RESERVE PERF | "
            "total=%.3fs | "
            "duplicate_check=%.3fs | "
            "connection_checkout=%.3fs | "
            "raw_query=%.3fs | "
            "orm_query=%.3fs | "
            "reservation_process=%.3fs | "
            "commit=%.3fs | "
            "raw_rows=%s | "
            "existing_rows=%s | "
            "tokens=%r | "
            "user_id=%r",
            total_elapsed,
            reservations_started - duplicate_started,
            connection_elapsed,
            raw_query_elapsed,
            reservation_query_elapsed,
            reservation_process_elapsed,
            time.perf_counter() - commit_started,
            len(raw_rows),
            len(existing_rows),
            tokens,
            uid,
        )

    payload = {
        "ok": True,
        "status": "locked" if blocked else "reserved",
        "reserved": reserved,
        "blocked": blocked,
        "ttl_seconds": ttl_minutes * 60,
        "expires_at": _iso_utc_z(exp),
    }

    return _response(payload)

@inventory_bp.post("/api/job_release", endpoint="api_job_release")
@login_required
def api_job_release():
    from flask import request, jsonify, current_app
    from models import JobReservation
    from extensions import db
    import time

    started = time.perf_counter()

    role = (
        getattr(current_user, "role", "")
        or ""
    ).strip().lower()

    if role not in ("admin", "superadmin"):
        return jsonify({
            "ok": False,
            "error": "Access denied",
        }), 403

    job_numbers = (
        request.form.get("job_numbers")
        or ""
    ).strip()

    tokens = _job_tokens_from_text(job_numbers)

    if not tokens:
        return jsonify({"ok": True})

    uid = getattr(current_user, "id", None)

    delete_started = time.perf_counter()

    # One DELETE for all tokens.
    deleted_count = (
        JobReservation.query
        .filter(
            JobReservation.job_token.in_(tokens),
            JobReservation.holder_user_id == uid,
        )
        .delete(
            synchronize_session=False
        )
    )

    commit_started = time.perf_counter()

    try:
        db.session.commit()

    except Exception:
        db.session.rollback()

        current_app.logger.exception(
            "API_JOB_RELEASE FAILED | "
            "user_id=%r | tokens=%r",
            uid,
            tokens,
        )

        return jsonify({
            "ok": False,
            "error": (
                "Failed to release job reservation."
            ),
        }), 500

    total_elapsed = time.perf_counter() - started

    if total_elapsed >= 0.5:
        current_app.logger.warning(
            "API_JOB_RELEASE PERF | "
            "total=%.3fs | "
            "delete=%.3fs | "
            "commit=%.3fs | "
            "deleted=%s | "
            "tokens=%r | "
            "user_id=%r",
            total_elapsed,
            commit_started - delete_started,
            time.perf_counter() - commit_started,
            deleted_count,
            tokens,
            uid,
        )

    return jsonify({
        "ok": True,
        "deleted": int(deleted_count or 0),
    })

@inventory_bp.post("/receiving/<int:batch_id>/delete", endpoint="receiving_delete")
@login_required
def receiving_delete(batch_id: int):
    from flask import current_app, flash, redirect, url_for
    from flask_login import current_user
    from extensions import db
    # from sqlalchemy import func
    from models import ReceivingBatch
    from services.receiving import unpost_receiving_batch

    # --- Ð´Ð¾ÑÑ‚ÑƒÐ¿ ---
    role = (getattr(current_user, "role", "") or "").lower()
    if not (
        role == "superadmin"
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    ):
        flash("Only superadmin can delete receiving.", "danger")
        return redirect(url_for("inventory.receiving_list"))

    batch = db.session.get(ReceivingBatch, batch_id)
    if not batch:
        flash("Batch not found.", "warning")
        return redirect(url_for("inventory.receiving_list"))

    supplier = (getattr(batch, "supplier_name", "") or "").strip()
    invoice  = (getattr(batch, "invoice_number", "") or "").strip()
    status   = (getattr(batch, "status", "") or "").lower()

    # helper: Ð²Ñ‹Ñ‚Ð°Ñ‰Ð¸Ñ‚ÑŒ ÑÑ‚Ñ€Ð¾ÐºÐ¸ batch-Ð° (Ð´Ð»Ñ Ð»Ð¾Ð³Ð¾Ð², Ð¸ Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð¿Ð¾Ñ‚Ð¾Ð¼ Ð½Ðµ Ð»Ð°Ð·Ð¸Ñ‚ÑŒ Ð² ÑƒÐ¶Ðµ ÑƒÐ´Ð°Ð»Ñ‘Ð½Ð½Ñ‹Ð¹ Ð¾Ð±ÑŠÐµÐºÑ‚)
    def _get_lines_for_batch(b):
        try:
            return list(b.items or [])
        except Exception:
            pass
        try:
            from models import GoodsReceiptLine
            return list(GoodsReceiptLine.query.filter_by(goods_receipt_id=b.id).all())
        except Exception:
            return []

    # WCCR_RECEIVING_SAFETY_V1
    from services.receiving import _wccr_receiving_has_issued_parts

    if _wccr_receiving_has_issued_parts(batch):
        flash(
            "Cannot delete receiving: parts from this supplier "
            "invoice have already been issued. "
            "Use an audited correction.",
            "danger",
        )
        return redirect(
            url_for("inventory.receiving_detail", batch_id=batch_id)
        )

    lines = _get_lines_for_batch(batch)

    pns = {
        (getattr(it, "part_number", "") or "").strip().upper()
        for it in lines
        if (getattr(it, "part_number", "") or "").strip()
    }

    current_app.logger.info(
        "[DELETE RECEIVING] start: batch_id=%s, status=%s, supplier=%s, invoice=%s, pns=%s",
        batch_id, status, supplier, invoice, sorted(pns)
    )

    # 1. Ð•ÑÐ»Ð¸ Ð±Ð°Ñ‚Ñ‡ Ð±Ñ‹Ð» posted â†’ Ð°ÐºÐºÑƒÑ€Ð°Ñ‚Ð½Ð¾ Ð¾Ñ‚ÐºÐ°Ñ‚Ñ‹Ð²Ð°ÐµÐ¼ Ð¡ÐšÐ›ÐÐ” Ñ‡ÐµÑ€ÐµÐ· Ð¾Ñ„Ð¸Ñ†Ð¸Ð°Ð»ÑŒÐ½Ñ‹Ð¹ ÑÐµÑ€Ð²Ð¸Ñ.
    #    Ð’ÐÐ–ÐÐž: ÑÑ‚Ð¾ ÑƒÐ¶Ðµ Ð´ÐµÐ»Ð°ÐµÑ‚ Ð¼Ð¸Ð½ÑƒÑ qty Ð¿Ð¾ ÐºÐ°Ð¶Ð´Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐµ.
    #    ÐŸÐ¾ÑÐ»Ðµ ÑÑ‚Ð¾Ð³Ð¾ qty Ð² Ð¸Ð½Ð²ÐµÐ½Ñ‚Ð°Ñ€Ðµ Ð´Ð¾Ð»Ð¶ÐµÐ½ ÑÑ‚Ð°Ñ‚ÑŒ (ÑÑ‚Ð°Ñ€Ñ‹Ð¹ - Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð° ÑÑ‚Ð¾Ð³Ð¾ Ð±Ð°Ñ‚Ñ‡Ð°).
    if status == "posted":
        try:
            unpost_receiving_batch(batch.id, getattr(current_user, "id", None))
            current_app.logger.info("[DELETE RECEIVING] unposted batch_id=%s", batch_id)
            # Ð¿ÐµÑ€ÐµÑ‡Ð¸Ñ‚Ð°ÐµÐ¼ batch Ð¿Ð¾ÑÐ»Ðµ unpost (Ð¾Ð½ Ñ‚ÐµÐ¿ÐµÑ€ÑŒ draft)
            batch = db.session.get(ReceivingBatch, batch_id)
        except Exception as e:
            current_app.logger.exception(
                "[DELETE RECEIVING] unpost failed for batch_id=%s",
                batch_id
            )
            flash(f"Unable to delete: auto-unpost failed: {e}", "danger")
            return redirect(url_for("inventory.receiving_detail", batch_id=batch_id))

    # 2. Ð•ÑÐ»Ð¸ Ð±Ð°Ñ‚Ñ‡ ÑƒÐ¶Ðµ Ð±Ñ‹Ð» draft (Ð½Ðµ posted), Ð¼Ñ‹ ÐÐ˜Ð§Ð•Ð“Ðž Ð½Ðµ Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼ Ð² Ð¾ÑÑ‚Ð°Ñ‚ÐºÐ°Ñ….
    #    ÐŸÐ¾Ñ‡ÐµÐ¼Ñƒ? draft Ð½Ðµ Ð´Ð¾Ð»Ð¶ÐµÐ½ Ð±Ñ‹Ñ‚ÑŒ Ð² Ð¸Ð½Ð²ÐµÐ½Ñ‚Ð°Ñ€Ðµ. Ð•ÑÐ»Ð¸ Ð¾Ð½ ÐºÐ°Ðº-Ñ‚Ð¾ Ð¿Ð¾Ð¿Ð°Ð» Ñ‚ÑƒÐ´Ð° Ñ€Ð°Ð½Ð½Ð¸Ð¼ Ð±Ð°Ð³Ð¾Ð¼ â€”
    #    Ð¼Ñ‹ Ð½Ðµ Ð±ÑƒÐ´ÐµÐ¼ Ð´ÐµÐ»Ð°Ñ‚ÑŒ Ð²Ñ‚Ð¾Ñ€Ð¾Ð¹ Ð¼Ð¸Ð½ÑƒÑ. Ð­Ñ‚Ð¾ Ð»ÑƒÑ‡ÑˆÐµ, Ñ‡ÐµÐ¼ ÑÐ»ÑƒÑ‡Ð°Ð¹Ð½Ð¾ Ð¾Ð±Ð½ÑƒÐ»Ð¸Ñ‚ÑŒ ÑÑ‚Ð¾Ðº.

    # 3. Safely detach receipt-lot links before deleting Receiving.
    #
    # SQLite FK enforcement may be disabled. Therefore we cannot rely
    # only on ON DELETE SET NULL: an old source_receipt_line_id could
    # survive deletion and later point to a reused SQLite row ID.
    try:
        from models import GoodsReceiptLine, IssuedPartRecord

        batch = db.session.get(ReceivingBatch, batch_id)

        if batch:
            receipt_line_ids = [
                row[0]
                for row in (
                    db.session.query(GoodsReceiptLine.id)
                    .filter(
                        GoodsReceiptLine.goods_receipt_id == batch_id
                    )
                    .all()
                )
            ]

            detached_count = 0

            if receipt_line_ids:
                detached_count = (
                    db.session.query(IssuedPartRecord)
                    .filter(
                        IssuedPartRecord.source_receipt_line_id.in_(
                            receipt_line_ids
                        )
                    )
                    .update(
                        {
                            IssuedPartRecord.source_receipt_line_id: None
                        },
                        synchronize_session=False,
                    )
                )

            current_app.logger.info(
                "[DELETE RECEIVING] detached source receipt links: "
                "batch_id=%s, line_ids=%s, detached=%s",
                batch_id,
                receipt_line_ids,
                detached_count,
            )

            # WCCR_RECEIVING_PDF_DELETE_FIX_V1
            # Archive the exact original PDF before removing its DB row.
            # PDF deletion and batch deletion share the same DB transaction.
            from sqlalchemy import text as _pdf_sql
            from pathlib import Path as _PdfPath
            import hashlib as _pdf_hashlib
            import zlib as _pdf_zlib
            import uuid as _pdf_uuid
            import json as _pdf_json
            from datetime import datetime as _PdfDateTime

            _pdf_row = db.session.execute(
                _pdf_sql(
                    "SELECT filename, data, compression, sha256, "
                    "original_size FROM receiving_invoice_document "
                    "WHERE receipt_id = :rid"
                ),
                {"rid": batch_id},
            ).mappings().first()

            if _pdf_row is not None:
                _stored = bytes(_pdf_row["data"])
                _compression = _pdf_row["compression"]

                if _compression == "zlib":
                    _original_pdf = _pdf_zlib.decompress(_stored)
                elif _compression == "none":
                    _original_pdf = _stored
                else:
                    raise RuntimeError(
                        "Unknown receiving PDF compression"
                    )

                _digest = _pdf_hashlib.sha256(
                    _original_pdf
                ).hexdigest()

                if (
                    _digest.lower()
                    != str(_pdf_row["sha256"]).lower()
                    or len(_original_pdf)
                    != int(_pdf_row["original_size"])
                    or not _original_pdf.startswith(b"%PDF-")
                ):
                    raise RuntimeError(
                        "Receiving PDF integrity check failed"
                    )

                _archive_dir = (
                    _PdfPath(current_app.root_path).parent
                    / "_patch_backups"
                    / "receiving_deleted_pdfs"
                )
                _archive_dir.mkdir(
                    parents=True, exist_ok=True
                )

                _archive_name = (
                    "receipt_" + str(batch_id) + "_"
                    + _PdfDateTime.utcnow().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )
                    + "_" + _pdf_uuid.uuid4().hex[:12]
                )

                _archive_file = (
                    _archive_dir / (_archive_name + ".pdf")
                )
                _archive_meta = (
                    _archive_dir / (_archive_name + ".json")
                )

                with _archive_file.open("xb") as _f:
                    _f.write(_original_pdf)

                if _pdf_hashlib.sha256(
                    _archive_file.read_bytes()
                ).hexdigest() != _digest:
                    raise RuntimeError(
                        "Receiving PDF archive verification failed"
                    )

                _archive_meta.write_text(
                    _pdf_json.dumps(
                        {
                            "receipt_id": batch_id,
                            "filename": _pdf_row["filename"],
                            "sha256": _digest,
                            "size": len(_original_pdf),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                _deleted_pdf = db.session.execute(
                    _pdf_sql(
                        "DELETE FROM receiving_invoice_document "
                        "WHERE receipt_id = :rid AND sha256 = :sha"
                    ),
                    {"rid": batch_id, "sha": _pdf_row["sha256"]},
                )

                if _deleted_pdf.rowcount != 1:
                    raise RuntimeError(
                        "Receiving PDF deletion failed"
                    )

                current_app.logger.info(
                    "[DELETE RECEIVING] PDF archived: batch=%s file=%s",
                    batch_id, str(_archive_file),
                )

            db.session.delete(batch)

        db.session.commit()

        current_app.logger.info(
            "[DELETE RECEIVING] batch deleted batch_id=%s",
            batch_id,
        )

    except Exception as e:
        db.session.rollback()
        current_app.logger.exception(
            "[DELETE RECEIVING] delete failed for batch_id=%s",
            batch_id,
        )
        flash(f"Failed to delete batch: {e}", "danger")
        return redirect(
            url_for(
                "inventory.receiving_detail",
                batch_id=batch_id,
            )
        )

    # 4. Ð§Ð¸ÑÑ‚Ð¸Ð¼ dedup-ÐºÐ»ÑŽÑ‡Ð¸ (Ñ‡Ñ‚Ð¾Ð± Ð¼Ð¾Ð¶Ð½Ð¾ Ð±Ñ‹Ð»Ð¾ ÑÐ½Ð¾Ð²Ð° Ð¸Ð¼Ð¿Ð¾Ñ€Ñ‚Ð½ÑƒÑ‚ÑŒ Ñ‚Ð¾Ñ‚ Ð¶Ðµ invoice/file).
    keys_removed = 0
    try:
        fn = globals().get("_clear_dedup_keys_for_batch")
        if fn:
            try:
                removed = fn(batch_id, supplier=supplier, invoice=invoice)
            except TypeError:
                removed = fn(batch_id)
            keys_removed = int(removed or 0)
            current_app.logger.info(
                "[DELETE RECEIVING] dedup removed=%s for batch_id=%s",
                keys_removed, batch_id
            )
        else:
            current_app.logger.info(
                "[DELETE RECEIVING] no _clear_dedup_keys_for_batch; skip dedup cleanup for batch_id=%s",
                batch_id
            )
    except Exception:
        current_app.logger.debug(
            "[DELETE RECEIVING] dedup cleanup failed for batch_id=%s",
            batch_id,
            exc_info=True
        )


    msg = f"Batch #{batch_id} deleted."
    if keys_removed:
        msg += f" Dedup keys removed: {keys_removed}."

    flash(msg, "success")

    current_app.logger.info(
        "[DELETE RECEIVING] done batch_id=%s, keys_removed=%s",
        batch_id, keys_removed
    )

    return redirect(url_for("inventory.receiving_list"))

@inventory_bp.post("/receiving/<int:batch_id>/clear-keys", endpoint="receiving_clear_keys")
@login_required
def receiving_clear_keys(batch_id: int):
    from flask import flash, redirect, url_for
    from flask_login import current_user
    from extensions import db
    from models import ReceivingBatch

    role = (getattr(current_user, "role", "") or "").lower()
    if not (role == "superadmin" or getattr(current_user, "is_superadmin", False) or getattr(current_user, "is_super_admin", False)):
        return ("Forbidden", 403)

    batch = db.session.get(ReceivingBatch, batch_id)
    supplier = (getattr(batch, "supplier_name", "") or "").strip() if batch else ""
    invoice  = (getattr(batch, "invoice_number", "") or "").strip() if batch else ""

    try:
        removed = _clear_dedup_keys_for_batch(batch_id, supplier=supplier, invoice=invoice)
        if removed:
            flash(f"Dedup keys cleared for Batch #{batch_id} (removed: {removed}).", "success")
        else:
            flash(f"No dedup keys found for Batch #{batch_id}.", "info")
    except Exception as e:
        flash(f"Failed to clear keys: {e}", "danger")

    return redirect(url_for("inventory.receiving_list"))

# def _ensure_norm_columns(df, default_loc: str, saved_path: str):
#     import pandas as pd
#     df = _coerce_norm_df(df).copy()
#
#     # Ð‘Ð°Ð·Ð¾Ð²Ñ‹Ð¹ Ð½Ð°Ð±Ð¾Ñ€
#     need_cols = [
#         "part_number", "part_name",
#         "qty", "unit_cost", "location",
#         "row_key", "source_file",
#         "supplier", "order_no", "invoice_no"
#     ]
#     for c in need_cols:
#         if c not in df.columns:
#             df[c] = None
#
#     # qty â†’ int, Ð¾Ñ‚Ñ€Ð¸Ñ†Ð°Ñ‚ÐµÐ»ÑŒÐ½Ñ‹Ðµ Ð² 0
#     df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0).astype(int)
#     df.loc[df["qty"] < 0, "qty"] = 0
#
#     # === ALIASES (Ð’ÐÐ–ÐÐž) =====================================================
#     # build_receive_movements Ð¶Ð´Ñ‘Ñ‚ 'quantity' â†’ Ð´ÐµÐ»Ð°ÐµÐ¼ Ð°Ð»Ð¸Ð°Ñ
#     df["quantity"] = df["qty"]
#
#     # ÐÐ° Ð²ÑÑÐºÐ¸Ð¹ ÑÐ»ÑƒÑ‡Ð°Ð¹ Ð¿Ð¾Ð´Ð´ÐµÑ€Ð¶Ð¸Ð¼ Ñ€Ð°Ð·Ð½Ñ‹Ðµ Ð¸Ð¼ÐµÐ½Ð° Ñ†ÐµÐ½Ñ‹
#     if "unit_cost" not in df.columns or df["unit_cost"].isna().all():
#         for alt in ["unitcost", "unit_price", "unitprice", "price", "cost", "last_cost"]:
#             if alt in df.columns and not df[alt].isna().all():
#                 df["unit_cost"] = df[alt]
#                 break
#     # ========================================================================
#
#     # unit_cost â†’ float
#     df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce")
#
#     # location: Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿ÑƒÑÑ‚Ñ‹Ðµ Ð·Ð°Ð¿Ð¾Ð»Ð½ÑÐµÐ¼ default_loc
#     empty_loc = df["location"].isna() | (df["location"].astype(str).str.strip() == "")
#     df.loc[empty_loc, "location"] = default_loc
#
#     # source_file: Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿ÑƒÑÑ‚Ñ‹Ðµ â€” Ð¿ÑƒÑ‚Ñ‘Ð¼ Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¸
#     empty_sf = df["source_file"].isna() | (df["source_file"].astype(str).str.strip() == "")
#     df.loc[empty_sf, "source_file"] = saved_path
#
#     # row_key: Ð³ÐµÐ½ÐµÑ€Ð¸Ð¼, ÐµÑÐ»Ð¸ Ð¿ÑƒÑÑ‚Ð¾
#     def _mk_key(row):
#         return f"{row.get('part_number','')}/{row.get('location','')}/{row.get('qty',0)}/{row.get('unit_cost','')}"
#     empty_rk = df["row_key"].isna() | (df["row_key"].astype(str).str.strip() == "")
#     df.loc[empty_rk, "row_key"] = df[empty_rk].apply(_mk_key, axis=1)
#
#     return df

# --- Ð–ÐÐ¡Ð¢ÐšÐÐ¯ ÐÐžÐ ÐœÐÐ›Ð˜Ð—ÐÐ¦Ð˜Ð¯ Ð¨ÐÐŸÐžÐš Ð¢ÐÐ‘Ð›Ð˜Ð¦Ð« ---
def _harden_preview_headers(df, default_loc: str, supplier_hint: str | None, source_file: str | None):
    """
    Ð“Ð°Ñ€Ð°Ð½Ñ‚Ð¸Ñ€ÑƒÐµÑ‚ Ð½Ð°Ð»Ð¸Ñ‡Ð¸Ðµ Ð¸ ÐºÐ¾Ñ€Ñ€ÐµÐºÑ‚Ð½Ñ‹Ðµ Ñ‚Ð¸Ð¿Ñ‹ ÐºÐ¾Ð»Ð¾Ð½Ð¾Ðº:
      part_number, part_name, quantity, unit_cost, location, supplier, source_file
    ÐŸÐ¾Ð½Ð¸Ð¼Ð°ÐµÑ‚ PDF-ÑˆÐ°Ð¿ÐºÐ¸: PART #, DESCRIPTION, QTY, UNIT COST, LOCATION.
    """
    import re
    import pandas as pd

    if df is None:
        return df

    # 1) Ñ‚Ð¾Ñ‡Ð½Ñ‹Ðµ Ð·Ð°Ð³Ð¾Ð»Ð¾Ð²ÐºÐ¸ Ð¸Ð· PDF
    hard_map = {
        "PART #": "part_number",
        "PART#": "part_number",
        "DESCRIPTION": "part_name",
        "QTY": "quantity",
        "UNIT COST": "unit_cost",
        "LOCATION": "location",
        "SUPPLIER": "supplier",
        "ORDER #": "order_no",
        "ORDER NO": "order_no",
        "PO": "order_no",
    }
    for col in list(df.columns):
        k = str(col).strip()
        if k.upper() in hard_map:
            df.rename(columns={col: hard_map[k.upper()]}, inplace=True)

    # 2) Ð°Ð»Ð¸Ð°ÑÑ‹ Ð½Ð° Ð²ÑÑÐºÐ¸Ð¹ ÑÐ»ÑƒÑ‡Ð°Ð¹ (Ð²Ð´Ñ€ÑƒÐ³ normalize_table Ð²ÐµÑ€Ð½ÑƒÐ»Ð° Ð¸Ð½Ð°Ñ‡Ðµ)
    alias = {
        "part_number": ["pn", "part", "number", "sku", "code", "item", "item #", "item#"],
        "part_name":   ["name", "descr", "description", "title"],
        "quantity":    ["qty", "count", "on_hand", "onhand", "q-ty"],
        "unit_cost":   ["cost", "price", "unitprice", "last_cost", "unit price", "unitprice"],
        "location":    ["loc", "bin", "shelf", "place"],
        "supplier":    ["vendor", "provider"],
        "order_no":    ["invoice", "invoice_no", "invoice number", "po"],
    }
    for canonical, cands in alias.items():
        if canonical not in df.columns:
            for c in cands:
                if c in df.columns:
                    df.rename(columns={c: canonical}, inplace=True)
                    break

    # 3) Ð¾Ð±ÑÐ·Ð°Ñ‚ÐµÐ»ÑŒÐ½Ñ‹Ðµ Ð¿Ð¾Ð»Ñ â€” ÐµÑÐ»Ð¸ Ð½ÐµÑ‚, ÑÐ¾Ð·Ð´Ð°Ð´Ð¸Ð¼ Ð¿ÑƒÑÑ‚Ñ‹Ðµ
    for col in ("part_number", "part_name", "quantity", "unit_cost", "location", "supplier", "order_no", "source_file"):
        if col not in df.columns:
            df[col] = None

    # 4) ÐµÑÐ»Ð¸ part_number Ð¿ÑƒÑÑ‚ â€” Ð¿Ð¾Ð¿Ñ‹Ñ‚ÐºÐ° ÑƒÐ³Ð°Ð´Ð°Ñ‚ÑŒ Ð¿Ð¾ Â«Ð¿Ð¾Ñ…Ð¾Ð¶ÐµÑÑ‚Ð¸Â» Ð½Ð° Ð°Ñ€Ñ‚Ð¸ÐºÑƒÐ»Ñ‹
    if df["part_number"].isna().all() or (df["part_number"].astype(str).str.strip() == "").all():
        candidate = None
        for c in df.columns:
            if c in ("part_number", "part_name", "quantity", "unit_cost", "location", "supplier", "order_no", "source_file"):
                continue
            s = df[c].astype(str).str.strip()
            mask = s.str.match(r"(?i)^(?=.*\d)[A-Z0-9\-\._/]{3,30}$")
            if mask.mean() >= 0.6:
                candidate = c
                break
        if candidate:
            df["part_number"] = df[candidate].astype(str).str.strip()

    # 5) Ñ‚Ð¸Ð¿Ñ‹
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce").fillna(0.0)

    for col in ("part_number", "part_name", "location", "supplier", "order_no", "source_file"):
        df[col] = df[col].astype(str).replace({"None": ""}).fillna("").str.strip()

    # 6) Ð·Ð½Ð°Ñ‡ÐµÐ½Ð¸Ñ Ð¿Ð¾ ÑƒÐ¼Ð¾Ð»Ñ‡Ð°Ð½Ð¸ÑŽ
    if not default_loc:
        default_loc = "MAIN"
    df.loc[df["location"].eq("") | df["location"].isna(), "location"] = default_loc
    df["location"] = df["location"].str.upper()

    if supplier_hint:
        df.loc[df["supplier"].eq("") | df["supplier"].isna(), "supplier"] = supplier_hint

    if source_file:
        # Ð·Ð°Ð¿Ð¾Ð»Ð½Ð¸Ð¼ Ð¿ÑƒÑÑ‚Ñ‹Ðµ/Ð¿Ñ€Ð¾Ð±ÐµÐ»ÑŒÐ½Ñ‹Ðµ source_file
        empty_sf = (df["source_file"].isna()) | (df["source_file"].astype(str).str.strip() == "")
        df.loc[empty_sf, "source_file"] = source_file

    # 7) Ð¾Ñ‚Ñ„Ð¸Ð»ÑŒÑ‚Ñ€ÑƒÐµÐ¼ Ð¿ÑƒÑÑ‚Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸, Ð½Ð¾ ÐÐ• ÑÐ»Ð¸ÑˆÐºÐ¾Ð¼ Ð°Ð³Ñ€ÐµÑÑÐ¸Ð²Ð½Ð¾
    keep = (
        (~df["part_number"].astype(str).str.strip().eq("")) |
        (~df["part_name"].astype(str).str.strip().eq("")) |
        (df["quantity"] > 0) |
        (df["unit_cost"] > 0)
    )
    return df[keep].copy()

def _job_token_match(col, token: str):
    t = (token or "").strip()
    if not t:
        return False

    return or_(
        func.trim(col) == t,
        col.ilike(f"{t},%"),
        col.ilike(f"%, {t},%"),
        col.ilike(f"%,{t},%"),
        col.ilike(f"%, {t}"),
        col.ilike(f"%,{t}"),
        col.ilike(f"% {t} %"),
        col.ilike(f"{t} %"),
        col.ilike(f"% {t}"),
    )


def _coerce_norm_df(obj) -> pd.DataFrame:
    """Ð“Ð°Ñ€Ð°Ð½Ñ‚Ð¸Ñ€ÑƒÐµÑ‚, Ñ‡Ñ‚Ð¾ Ð½Ð° Ð²Ñ‹Ñ…Ð¾Ð´Ðµ Ð±ÑƒÐ´ÐµÑ‚ DataFrame. None/ÑÐ¿Ð¸ÑÐ¾Ðº/ÑÐ»Ð¾Ð²Ð°Ñ€ÑŒ â†’ DF."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if obj is None:
        return pd.DataFrame([])
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    if isinstance(obj, dict):
        return pd.DataFrame([obj])
    return pd.DataFrame([])


def rows_to_norm_df(rows: list[dict], source_file: str):
    import pandas as pd
    out = []
    for i, r in enumerate(rows):
        pn = (r.get("part_number") or "").strip()
        if not pn:
            continue
        name = (r.get("part_name") or "").strip()
        loc  = (r.get("location") or "").strip()
        sup  = (r.get("supplier") or "").strip() or None

        # qty / unit_cost Ð¼ÑÐ³ÐºÐ¾
        q_raw = r.get("qty", r.get("quantity", 0))
        try:    qty = int(float(str(q_raw).strip() or 0))
        except: qty = 0

        u_raw = r.get("unit_cost", r.get("cost"))
        try:    unit_cost = float(str(u_raw).strip()) if u_raw not in (None, "") else None
        except: unit_cost = None

        out.append({
            "part_number": pn,
            "part_name": name,
            "qty": qty,
            "quantity": qty,
            "unit_cost": unit_cost,
            "location": loc,
            "supplier": sup,
            "source_file": source_file,
            "order_no": (r.get("order_no") or "").strip() or None,
            "invoice_no": (r.get("invoice_no") or "").strip() or None,
            "date": (r.get("date") or "").strip() or None,   # â† Ð”ÐžÐ‘ÐÐ’Ð›Ð•ÐÐž
            "row_key": f"{pn}|{loc or ''}|{i}",
        })
    return pd.DataFrame(out)


def fix_norm_records(records: list[dict], default_loc: str = "MAIN") -> list[dict]:
    """ÐŸÑ€Ð°Ð²Ð¸Ñ‚ Ð·Ð°Ð¿Ð¸ÑÐ¸ ÑƒÐ¶Ðµ ÐŸÐžÐ¡Ð›Ð• normalize_table: Ñ€Ð°Ð·Ð»ÐµÐ¿Ð»ÑÐµÑ‚ PN/NAME, Ñ‡Ð¸ÑÑ‚Ð¸Ñ‚ Ð¼ÑƒÑÐ¾Ñ€/Ð¸Ñ‚Ð¾Ð³Ð¸, Ð´Ð¾Ð¿Ð¸ÑÑ‹Ð²Ð°ÐµÑ‚ LOCATION."""
    out = []
    for r in records:
        pn  = str(r.get("part_number", "") or "").strip()
        nm  = str(r.get("part_name", "") or "").strip()

        # 0) Ð¼ÑƒÑÐ¾Ñ€ Ð¸ Ð¸Ñ‚Ð¾Ð³Ð¸ (Ð½Ð° Ð²ÑÑÐºÐ¸Ð¹ ÑÐ»ÑƒÑ‡Ð°Ð¹)
        if _MARKER_RX.match(pn) or _MARKER_RX.match(nm):
            continue
        if _TOTALS_RX.match(pn) or _TOTALS_RX.match(nm):
            continue

        # 1) PN Ð²Ñ‹Ð³Ð»ÑÐ´Ð¸Ñ‚ ÐºÐ°Ðº "PN rest..." â†’ Ð´ÐµÐ»Ð¸Ð¼
        m = _PN_SPLIT_RX.match(pn)
        if m:
            tok, rest = m.group(1).strip(), m.group(2).strip()
            pn = tok
            if (not nm) or (nm.upper() == r.get("part_number","").upper()) or (nm.upper() == tok.upper()):
                nm = rest
            elif rest and rest not in nm:
                nm = f"{nm} {rest}".strip()

        # 2) PN Ð¿ÑƒÑÑ‚, Ð° NAME = "PN rest..." â†’ Ð¿ÐµÑ€ÐµÐ½Ð¾ÑÐ¸Ð¼
        elif not pn:
            m2 = _PN_SPLIT_RX.match(nm)
            if m2:
                pn, nm = m2.group(1).strip(), m2.group(2).strip()

        # 3) NAME Ð´ÑƒÐ±Ð»Ð¸Ñ€ÑƒÐµÑ‚ PN â†’ Ð¿Ð¾Ñ‡Ð¸ÑÑ‚Ð¸Ð¼
        if pn and nm and pn.upper() == nm.upper():
            nm = ""

        # 4) Ð›Ð¾ÐºÐ°Ñ†Ð¸Ñ Ð¿Ð¾ ÑƒÐ¼Ð¾Ð»Ñ‡Ð°Ð½Ð¸ÑŽ
        loc = (r.get("location") or "").strip() or default_loc

        # 5) Ð—Ð°Ð¿Ð¸ÑÑ‹Ð²Ð°ÐµÐ¼ Ð¾Ð±Ñ€Ð°Ñ‚Ð½Ð¾
        r["part_number"] = pn
        r["part_name"]   = nm
        r["location"]    = loc

        # 6) ÐžÑ‚ÑÐµÐºÐ°ÐµÐ¼ Ð¿Ð¾Ð»Ð½Ð¾ÑÑ‚ÑŒÑŽ Ð¿ÑƒÑÑ‚Ñ‹Ðµ
        if pn or nm or (r.get("quantity") or 0) or (r.get("unit_cost") or 0):
            out.append(r)
    return out

def fix_pn_and_description_in_df(df):
    if df is None or getattr(df, "empty", True):
        return df
    if "part_number" not in df.columns:
        df["part_number"] = ""
    if "part_name" not in df.columns:
        desc_col = None
        for k in df.columns:
            lk = k.lower().strip()
            if lk in ("description", "descr", "desc", "name", "part_name"):
                desc_col = k; break
        df["part_name"] = df[desc_col] if desc_col else ""

    pn = df["part_number"].astype(str); nm = df["part_name"].astype(str)
    new_pn, new_nm = pn.copy(), nm.copy()

    for i in df.index:
        cur_pn = (pn.at[i] or "").strip()
        cur_nm = (nm.at[i] or "").strip()

        m = _PN_FIRST_TOKEN_RX.match(cur_pn)
        if m:
            tok, rest = m.group(1).strip(), m.group(2).strip()
            new_pn.at[i] = tok
            if not cur_nm or cur_nm.upper() in (cur_pn.upper(), tok.upper()):
                new_nm.at[i] = rest
            elif rest and rest not in cur_nm:
                new_nm.at[i] = f"{cur_nm} {rest}"
            continue

        if not cur_pn:
            m2 = _PN_FIRST_TOKEN_RX.match(cur_nm)
            if m2:
                new_pn.at[i] = m2.group(1).strip()
                new_nm.at[i] = m2.group(2).strip()
                continue

        if cur_pn and cur_nm and cur_pn.upper() == cur_nm.upper():
            new_nm.at[i] = ""

    df["part_number"] = new_pn
    df["part_name"]   = new_nm
    return df

def _promote_split_pn_desc(df):
    """
    Ð•ÑÐ»Ð¸ Ð² Ð¸ÑÑ…Ð¾Ð´Ð½Ð¾Ð¹ Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ðµ PN ÑÐºÐ»ÐµÐµÐ½ Ñ Ð¾Ð¿Ð¸ÑÐ°Ð½Ð¸ÐµÐ¼ Ð² Ð¾Ð´Ð½Ð¾Ð¼ Ð¿Ð¾Ð»Ðµ
    (Ð½Ð°Ð¿Ñ€Ð¸Ð¼ÐµÑ€: '60034 1/2FLRX1/2FIPANGG EZI'), ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼/Ð·Ð°Ð¿Ð¾Ð»Ð½ÑÐµÐ¼
    ÑÐ²Ð½Ñ‹Ðµ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ¸ df['part_number'] Ð¸ df['part_name'].
    Ð›Ð¾Ð³Ð¸ÐºÐ° Ð¼ÑÐ³ÐºÐ°Ñ: Ð¿Ñ€Ð¸Ð¼ÐµÐ½ÑÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÐµÑÐ»Ð¸ ÑƒÐ´Ð°Ñ‘Ñ‚ÑÑ Ð½Ð¾Ñ€Ð¼Ð°Ð»ÑŒÐ½Ð¾ ÑÐ¿Ð»Ð¸Ñ‚Ð½ÑƒÑ‚ÑŒ
    Ð·Ð°Ð¼ÐµÑ‚Ð½ÑƒÑŽ Ñ‡Ð°ÑÑ‚ÑŒ ÑÑ‚Ñ€Ð¾Ðº.
    """
    if df is None or getattr(df, "empty", True):
        return df

    # 1) Ð½Ð°Ð¹Ð´Ñ‘Ð¼ Ñ‚ÐµÐºÑÑ‚Ð¾Ð²Ñ‹Ðµ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ¸-ÐºÐ°Ð½Ð´Ð¸Ð´Ð°Ñ‚Ñ‹
    text_cols = [c for c in df.columns if getattr(df[c], "dtype", None) == object]
    if not text_cols:
        return df

    # 2) ÐµÑÐ»Ð¸ ÑƒÐ¶Ðµ ÐµÑÑ‚ÑŒ Ð²Ð½ÑÑ‚Ð½Ñ‹Ðµ part_number/part_name â€” ÑƒÑ…Ð¾Ð´Ð¸Ð¼
    has_pn  = any(c.lower() == "part_number" for c in df.columns)
    has_name= any(c.lower() in ("part_name", "description", "descr", "desc", "name") for c in df.columns)
    if has_pn and has_name:
        return df  # Ð½Ðµ Ð²Ð¼ÐµÑˆÐ¸Ð²Ð°ÐµÐ¼ÑÑ

    # 3) Ð¿Ñ€Ð¾Ð±ÑƒÐµÐ¼ Ð½Ð°Ð¹Ñ‚Ð¸ ÐºÐ¾Ð»Ð¾Ð½ÐºÑƒ, Ð³Ð´Ðµ Ð±Ð¾Ð»ÑŒÑˆÐ¸Ð½ÑÑ‚Ð²Ð¾ ÑÑ‚Ñ€Ð¾Ðº Ð²Ñ‹Ð³Ð»ÑÐ´Ð¸Ñ‚ ÐºÐ°Ðº "TOKEN + Ð¿Ñ€Ð¾Ð±ÐµÐ» + Ñ‚ÐµÐºÑÑ‚"
    best_col = None
    best_score = 0
    for c in text_cols:
        series = df[c].astype(str).str.strip()
        m = series.str.match(_PN_TOKEN_RX, na=False)
        score = float(m.sum()) / max(1, len(series))
        if score > best_score:
            best_score, best_col = score, c

    # Ð¿Ñ€Ð¸Ð¼ÐµÐ½ÑÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÐµÑÐ»Ð¸ >= 0.5 ÑÑ‚Ñ€Ð¾Ðº Ð² ÐºÐ¾Ð»Ð¾Ð½ÐºÐµ ÑÐ¾Ð¾Ñ‚Ð²ÐµÑ‚ÑÑ‚Ð²ÑƒÐµÑ‚ Ð¿Ð°Ñ‚Ñ‚ÐµÑ€Ð½Ñƒ
    if not best_col or best_score < 0.5:
        return df

    # 4) Ð´ÐµÐ»Ð¸Ð¼ Ð²Ñ‹Ð±Ñ€Ð°Ð½Ð½ÑƒÑŽ ÐºÐ¾Ð»Ð¾Ð½ÐºÑƒ Ð½Ð° PN + NAME
    pn_series  = []
    name_series= []
    for s in df[best_col].astype(str).tolist():
        s = s.strip()
        m = _PN_TOKEN_RX.match(s)
        if m:
            pn_series.append(m.group(1))
            name_series.append(m.group(2).strip())
        else:
            pn_series.append("")
            name_series.append(s)

    # 5) Ð¡Ð¾Ð·Ð´Ð°Ñ‘Ð¼/Ð·Ð°Ð¿Ð¾Ð»Ð½ÑÐµÐ¼ ÑÐ²Ð½Ñ‹Ðµ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ¸ â€” Ñ‚Ð°Ðº normalize_table Ð²Ð¾Ð·ÑŒÐ¼Ñ‘Ñ‚ Ð¸Ñ… Ð±ÐµÐ· ÑÐ²Ñ€Ð¸ÑÑ‚Ð¸Ðº
    if "part_number" not in df.columns:
        df["part_number"] = pn_series
    else:
        # Ð·Ð°Ð¿Ð¾Ð»Ð½ÑÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿ÑƒÑÑ‚Ñ‹Ðµ
        df["part_number"] = df["part_number"].astype(str).where(df["part_number"].astype(str).str.strip() != "", pn_series)

    # Ð¸Ð¼Ñ/Ð¾Ð¿Ð¸ÑÐ°Ð½Ð¸Ðµ
    # ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ 'part_name' â€” Ð´Ð¾Ð¿Ð¾Ð»Ð½ÑÐµÐ¼, Ð¸Ð½Ð°Ñ‡Ðµ ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼
    if "part_name" in df.columns:
        cur = df["part_name"].astype(str)
        df["part_name"] = cur.where(cur.str.strip() != "", name_series)
    else:
        df["part_name"] = name_series

    return df

def drop_vendor_noise_rows(df):
    if df is None or getattr(df, "empty", True):
        return df
    text_cols = [c for c in df.columns if getattr(df[c], "dtype", None) == object]
    if not text_cols:
        return df
    has_marker = df[text_cols].apply(lambda s: s.astype(str).str.match(_MARKER_RX, na=False)).any(axis=1)
    return df[~has_marker].reset_index(drop=True)

def detect_supplier_hint(df, fname: str | None = None) -> str | None:
    fn = (fname or "").lower()
    if "reliable" in fn: return "Reliable"
    if "marcone"  in fn: return "Marcone"
    if df is not None and not df.empty:
        sample = " ".join(
            str(x).lower()
            for col in df.columns
            for x in df[col].head(50).astype(str).tolist()
        )
        if "reliable" in sample: return "Reliable"
        if "marcone"  in sample: return "Marcone"
    return None


def _coalesce_same_parts(rows: list[dict]) -> list[dict]:
    """
    Ð¡ÐºÐ»ÐµÐ¸Ð²Ð°ÐµÑ‚ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ñ Ð¾Ð´Ð¸Ð½Ð°ÐºÐ¾Ð²Ñ‹Ð¼ part_number (Ð¸ Ð¾Ð´Ð¸Ð½Ð°ÐºÐ¾Ð²Ð¾Ð¹ Ñ†ÐµÐ½Ð¾Ð¹),
    ÑÑƒÐ¼Ð¼Ð¸Ñ€ÑƒÑ quantity. PN Ð½Ð¾Ñ€Ð¼Ð°Ð»Ð¸Ð·ÑƒÐµÐ¼ Ð² UPPER.
    """
    acc = {}
    for r in rows:
        pn = (r.get("part_number") or r.get("pn") or "").strip().upper()
        if not pn:
            continue
        price = float((r.get("unit_cost") or r.get("price") or 0) or 0)
        key = (pn, price)
        if key not in acc:
            acc[key] = {
                "part_number": pn,
                "part_name": (r.get("part_name") or r.get("description") or r.get("descr") or "").strip(),
                "quantity": 0,
                "unit_cost": price,
                "location": (r.get("location") or r.get("supplier") or "").strip(),
            }
        acc[key]["quantity"] += int((r.get("quantity") or r.get("qty") or 0) or 0)
    # Ð¾Ñ‚Ð±Ñ€Ð°ÑÑ‹Ð²Ð°ÐµÐ¼ Ð¿ÑƒÑÑ‚Ñ‹Ðµ
    return [v for v in acc.values() if v["quantity"] > 0]



def _is_return_row(r) -> bool:
    """Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ð½Ð°Ñ ÑÑ‚Ñ€Ð¾ÐºÐ° â€” ÑÑ‚Ð¾ ÑÑ‚Ñ€Ð¾ÐºÐ° Ñ Ð¾Ñ‚Ñ€Ð¸Ñ†Ð°Ñ‚ÐµÐ»ÑŒÐ½Ñ‹Ð¼ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾Ð¼."""
    try:
        return (r.quantity or 0) < 0
    except Exception:
        return False

def _ensure_column(table: str, column: str, ddl_type: str):
    """Ð‘ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ð¾ Ð´Ð¾Ð±Ð°Ð²Ð»ÑÐµÑ‚ ÐºÐ¾Ð»Ð¾Ð½ÐºÑƒ, ÐµÑÐ»Ð¸ ÐµÑ‘ Ð½ÐµÑ‚ (SQLite).
       Ð•ÑÐ»Ð¸ Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ñ‹ Ð½ÐµÑ‚ â€” Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð»Ð¾Ð³Ð¸Ñ€ÑƒÐµÐ¼ Ð¸ Ð²Ñ‹Ñ…Ð¾Ð´Ð¸Ð¼ (Ð±ÐµÐ· Ð¾ÑˆÐ¸Ð±Ð¾Ðº)."""
    try:
        # ÐµÑÑ‚ÑŒ Ð»Ð¸ Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ð°?
        row = db.session.execute(
            db.text("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name=:t"),
            {"t": table}
        ).fetchone()
        if not row:
            logging.info("Skip ensure column %s.%s: table does not exist", table, column)
            return

        # ÐµÑÑ‚ÑŒ Ð»Ð¸ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ°?
        rows = db.session.execute(db.text(f"PRAGMA table_info({table})")).fetchall()
        names = {r[1] for r in rows}  # name Ð½Ð° Ð¸Ð½Ð´ÐµÐºÑÐµ 1
        if column in names:
            return

        logging.info("Adding column %s to %s ...", column, table)
        db.session.execute(db.text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}"))
        db.session.commit()
        logging.info("Added column %s to %s.", column, table)
    except Exception as e:
        logging.exception("Failed to ensure column %s.%s: %s", table, column, e)


def _ensure_invoice_number_for_records(records, issued_to, issued_by, reference_job, issue_date, location):
    """
    Ð•ÑÐ»Ð¸ Ñƒ Ð²ÑÐµÑ… ÑÑ‚Ñ€Ð¾Ðº invoice_number == None â€” ÑÐ¾Ð·Ð´Ð°Ñ‘Ñ‚ Ð±Ð°Ñ‚Ñ‡ Ð¸ Ð·Ð°ÐºÑ€ÐµÐ¿Ð»ÑÐµÑ‚ ÑƒÐ½Ð¸ÐºÐ°Ð»ÑŒÐ½Ñ‹Ð¹ Ð½Ð¾Ð¼ÐµÑ€.
    Ð˜ÑÑ‚Ð¾Ñ€Ð¸Ñ‡ÐµÑÐºÐ¸Ðµ Ð¸Ð½Ð²Ð¾Ð¹ÑÑ‹ Ñ ÑƒÐ¶Ðµ Ð·Ð°Ð´Ð°Ð½Ð½Ñ‹Ð¼ Ð½Ð¾Ð¼ÐµÑ€Ð¾Ð¼ ÐÐ• Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼.
    """
    from extensions import db
    if not records:
        return

    if all(getattr(r, "invoice_number", None) is None for r in records):
        # Ð˜ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÐ¼ ÑƒÐ¶Ðµ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÑŽÑ‰ÑƒÑŽ Ñƒ Ñ‚ÐµÐ±Ñ Ñ„ÑƒÐ½ÐºÑ†Ð¸ÑŽ
        batch = _create_batch_for_records(
            records=records,
            issued_to=issued_to,
            issued_by=issued_by,
            reference_job=reference_job,
            issue_date=issue_date,
            location=location or None,
        )
        # Ð½Ð¾Ð¼ÐµÑ€ Ð·Ð°ÐºÑ€ÐµÐ¿Ð»Ñ‘Ð½ Ð² batch.invoice_number
        # flush/commit ÑÐ½Ð°Ñ€ÑƒÐ¶Ð¸, Ð² update_invoice


def _format_invoice_no(n: int | None) -> str:
    """UI/PDF Ñ„Ð¾Ñ€Ð¼Ð°Ñ‚: 6 Ñ†Ð¸Ñ„Ñ€ Ñ Ð²ÐµÐ´ÑƒÑ‰Ð¸Ð¼Ð¸ Ð½ÑƒÐ»ÑÐ¼Ð¸; 'â€”' ÐµÑÐ»Ð¸ None."""
    return f"{int(n):06d}" if n else "â€”"


def _tech_norm(s: str) -> str:
    return (s or '').strip().upper()

def _next_invoice_number() -> int:
    # WCCR INVOICE SEQUENCE V1C
    from services.wccr_invoice_sequence import reserve_invoice_number as _wccr_reserve
    return _wccr_reserve(db.session)

def _next_invoice_number() -> int:
    # WCCR INVOICE SEQUENCE V1C
    from services.wccr_invoice_sequence import reserve_invoice_number as _wccr_reserve
    return _wccr_reserve(db.session)

def _create_batch_for_records(
    records: list,
    issued_to: str,
    issued_by: str,
    reference_job: str | None = None,
    issue_date: datetime | None = None,
    location: str | None = None,
    work_order_id: int | None = None,   # âœ… ADD
):
    """
    Ð¡Ð¾Ð·Ð´Ð°Ñ‘Ñ‚ IssuedBatch Ñ ÑƒÐ½Ð¸ÐºÐ°Ð»ÑŒÐ½Ñ‹Ð¼ invoice_number Ð¸ Ð¿Ñ€Ð¸Ð²ÑÐ·Ñ‹Ð²Ð°ÐµÑ‚ Ð²ÑÐµ ÑÑ‚Ñ€Ð¾ÐºÐ¸.
    Ð˜ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÑ‚ SAVEPOINT (begin_nested), Ñ‡Ñ‚Ð¾Ð±Ñ‹ ÐºÐ¾Ð»Ð»Ð¸Ð·Ð¸Ñ unique Ð½Ðµ Ð¾Ñ‚ÐºÐ°Ñ‚Ñ‹Ð²Ð°Ð»Ð° Ð²ÑÑŽ ÑÐµÑÑÐ¸ÑŽ.
    """
    if not records:
        raise ValueError("No records passed to _create_batch_for_records")

    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    LA_TZ = ZoneInfo("America/Los_Angeles")

    if issue_date is None:
        issue_date = datetime.now(LA_TZ).astimezone(timezone.utc).replace(tzinfo=None)

    for _ in range(5):  # Ð½ÐµÑÐºÐ¾Ð»ÑŒÐºÐ¾ Ð¿Ð¾Ð¿Ñ‹Ñ‚Ð¾Ðº Ð½Ð° ÑÐ»ÑƒÑ‡Ð°Ð¹ Ð³Ð¾Ð½ÐºÐ¸ Ð·Ð° Ð½Ð¾Ð¼ÐµÑ€
        inv_no = _next_invoice_number()
        try:
            with db.session.begin_nested():  # SAVEPOINT
                batch = IssuedBatch(
                    invoice_number=inv_no,
                    issued_to=issued_to,
                    issued_by=issued_by or "system",
                    reference_job=reference_job,
                    issue_date=issue_date,
                    location=(location or None),
                    work_order_id=work_order_id,   # âœ… ADD
                )
                db.session.add(batch)
                db.session.flush()  # Ñ€ÐµÐ·ÐµÑ€Ð²Ð¸Ñ€ÑƒÐµÐ¼ ÑƒÐ½Ð¸ÐºÐ°Ð»ÑŒÐ½Ñ‹Ð¹ Ð½Ð¾Ð¼ÐµÑ€ (Ð¼Ð¾Ð¶ÐµÑ‚ ÐºÐ¸Ð½ÑƒÑ‚ÑŒ IntegrityError)

                # Ð¿Ñ€Ð¸Ð²ÑÐ·Ð°Ñ‚ÑŒ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ðº Ð±Ð°Ñ‚Ñ‡Ñƒ + ÑÐ¸Ð½Ñ…Ñ€Ð¾Ð½Ð¸Ð·Ð¸Ñ€Ð¾Ð²Ð°Ñ‚ÑŒ Â«ÑˆÐ°Ð¿ÐºÑƒÂ»
                for r in records:
                    r.batch_id = batch.id
                    r.invoice_number = inv_no
                    r.issued_to = issued_to
                    r.issued_by = issued_by or "system"
                    r.reference_job = reference_job
                    if location:
                        r.location = location

                db.session.flush()

                # Accounting ledger: create CHARGE entries for technician debt
                # Safe: only for positive issued qty/cost; old records are not touched.
                for r in records:
                    qty = int(r.quantity or 0)
                    unit_cost = float(r.unit_cost_at_issue or 0.0)
                    amount = round(qty * unit_cost, 2)

                    if qty <= 0 or amount <= 0:
                        continue

                    already_exists = TechnicianLedgerEntry.query.filter_by(
                        issued_part_record_id=r.id,
                        entry_type="CHARGE",
                    ).first()

                    if already_exists:
                        continue

                    ledger = TechnicianLedgerEntry(
                        technician_name=(r.issued_to or issued_to or "UNKNOWN").strip(),
                        entry_date=batch.issue_date.date() if batch.issue_date else issue_date.date(),
                        entry_type="CHARGE",
                        status="open",
                        amount=amount,
                        paid_amount=0.0,
                        remaining_amount=amount,

                        supplier_name=None,
                        supplier_invoice=(r.inv_ref or None),
                        job_number=(r.reference_job or reference_job or None),

                        issued_part_record_id=r.id,
                        reference_type="issued_part_record",
                        reference_id=r.id,

                        note=f"Issued invoice #{inv_no}",
                    )

                    db.session.add(ledger)

                db.session.flush()

            return batch  # ÑƒÑÐ¿ÐµÑ…

        except IntegrityError:
            db.session.rollback()
            continue

    raise RuntimeError("ÐÐµ ÑƒÐ´Ð°Ð»Ð¾ÑÑŒ ÑÐ³ÐµÐ½ÐµÑ€Ð¸Ñ€Ð¾Ð²Ð°Ñ‚ÑŒ ÑƒÐ½Ð¸ÐºÐ°Ð»ÑŒÐ½Ñ‹Ð¹ invoice_number Ð¿Ð¾ÑÐ»Ðµ Ð½ÐµÑÐºÐ¾Ð»ÑŒÐºÐ¸Ñ… Ð¿Ð¾Ð¿Ñ‹Ñ‚Ð¾Ðº")


def _parse_dt_flex(s: str):
    """Ð‘ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ñ‹Ð¹ Ð¿Ð°Ñ€ÑÐµÑ€ Ð´Ð°Ñ‚Ñ‹/Ð²Ñ€ÐµÐ¼ÐµÐ½Ð¸.
       ÐŸÐ¾Ð´Ð´ÐµÑ€Ð¶Ð¸Ð²Ð°ÐµÑ‚:
         - YYYY-MM-DD HH:MM:SS.%f
         - YYYY-MM-DD HH:MM:SS
         - YYYY-MM-DD
       Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ datetime Ð¸Ð»Ð¸ None.
    """
    if not s:
        return None
    s = str(s).strip()
    for fmt in ('%Y-%m-%d %H:%M:%S.%f',
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d'):
        try:
            dt = datetime.strptime(s, fmt)
            if fmt == '%Y-%m-%d':
                # Ð•ÑÐ»Ð¸ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð´Ð°Ñ‚Ð° â†’ Ð¿Ñ€Ð¸ÐºÑ€ÐµÐ¿Ð»ÑÐµÐ¼ Ð¿Ð¾Ð»Ð½Ð¾Ñ‡ÑŒ
                return datetime.combine(dt.date(), time.min)
            return dt
        except Exception:
            continue
    return None

def _parse_units_form(form):
    """
    ÐŸÑ€ÐµÐ²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ Ð¿Ð»Ð¾ÑÐºÐ¸Ð¹ request.form Ð²Ð¾ Ð²Ð»Ð¾Ð¶ÐµÐ½Ð½ÑƒÑŽ ÑÑ‚Ñ€ÑƒÐºÑ‚ÑƒÑ€Ñƒ:
    [
      {
        "brand": "...", "model": "...", "serial": "...",
        "rows": [
          {"part_number": "...", "part_name": "...", "quantity": 1, "unit_cost": 12.34, ...},
          ...
        ]
      },
      ...
    ]
    """
    units = {}

    # Ð¼ÐµÑ‚Ð°-Ð¿Ð¾Ð»Ñ ÑŽÐ½Ð¸Ñ‚Ð¾Ð² (brand/model/serial)
    for k in form.keys():
        m = _units_re.match(k)
        if not m:
            continue
        ui = int(m.group(1))
        key = m.group(2)
        units.setdefault(ui, {"brand": "", "model": "", "serial": "", "rows": {}})
        units[ui][key] = (form.get(k) or "").strip()

    # ÑÑ‚Ñ€Ð¾ÐºÐ¸
    for k in form.keys():
        m = _rows_re.match(k)
        if not m:
            continue
        ui = int(m.group(1))
        ri = int(m.group(2))
        key = m.group(3)

        units.setdefault(ui, {"brand": "", "model": "", "serial": "", "rows": {}})
        units[ui]["rows"].setdefault(ri, {
            "part_number": "", "part_name": "", "quantity": 0,
            "alt_numbers": "", "supplier": "", "backorder_flag": False,
            "line_status": "search_ordered", "unit_cost": ""
        })

        val = form.get(k)

        if key == "backorder_flag":
            units[ui]["rows"][ri][key] = True  # Ð½Ð°Ð»Ð¸Ñ‡Ð¸Ðµ ÐºÐ»ÑŽÑ‡Ð° = checked
        else:
            units[ui]["rows"][ri][key] = (val or "").strip()

    # Ð¿Ñ€Ð¸Ð²ÐµÑÑ‚Ð¸ ÑÐ»Ð¾Ð²Ð°Ñ€ÑŒ â†’ ÑƒÐ¿Ð¾Ñ€ÑÐ´Ð¾Ñ‡ÐµÐ½Ð½Ñ‹Ð¹ ÑÐ¿Ð¸ÑÐ¾Ðº
    result = []
    for ui in sorted(units.keys()):
        u = units[ui]
        # rows Ð¿Ð¾ Ð¿Ð¾Ñ€ÑÐ´ÐºÑƒ
        rows = [u["rows"][ri] for ri in sorted(u["rows"].keys())]
        u["rows"] = rows
        result.append(u)

    return result

@inventory_bp.post("/issued_batch/<int:batch_id>/update")
@login_required
def issued_batch_update(batch_id):
    from flask import request, jsonify
    from datetime import datetime
    from models import IssuedBatch, IssuedPartRecord

    if current_user.role != "superadmin":
        return jsonify({"error": "forbidden"}), 403

    batch = IssuedBatch.query.get_or_404(batch_id)
    data = request.json or {}

    # === UPDATE BATCH ===
    if "issued_to" in data:
        batch.issued_to = data["issued_to"]

    if "reference_job" in data:
        batch.reference_job = data["reference_job"]

    if "issued_by" in data:
        batch.issued_by = data["issued_by"]

    if "invoice_number" in data:
        try:
            new_inv = int(data["invoice_number"])
        except:
            return jsonify({"error": "invalid invoice_number"}), 400

        exists = IssuedBatch.query.filter(
            IssuedBatch.invoice_number == new_inv,
            IssuedBatch.id != batch.id
        ).first()

        if exists:
            return jsonify({"error": "invoice exists"}), 400

        batch.invoice_number = new_inv

    if "issue_date" in data:
        try:
            batch.issue_date = datetime.strptime(data["issue_date"], "%Y-%m-%d")
        except:
            pass

    # === ðŸ”¥ SYNC WITH IssuedPartRecord ===
    IssuedPartRecord.query.filter_by(batch_id=batch.id).update({
        "issued_to": batch.issued_to,
        "reference_job": batch.reference_job,
        "issued_by": batch.issued_by,
        "invoice_number": batch.invoice_number,
        "issue_date": batch.issue_date,
    })

    # === AUDIT ===
    if getattr(batch, "work_order_id", None):
        from models import WorkOrderAudit

        db.session.add(WorkOrderAudit(
            work_order_id=batch.work_order_id,
            action="batch_updated",
            message=f"Invoice batch #{batch.invoice_number} updated",
            actor_user_id=current_user.id,
            actor_username=current_user.username,
        ))

    db.session.commit()

    return jsonify({"ok": True})


@inventory_bp.post("/api/issued/confirm_toggle", endpoint="issued_confirm_toggle")
@login_required
def issued_confirm_toggle():
    """Ð¢ÐµÑ…Ð½Ð¸Ðº ÑÑ‚Ð°Ð²Ð¸Ñ‚ Ð¿Ð¾Ð´Ñ‚Ð²ÐµÑ€Ð¶Ð´ÐµÐ½Ð¸Ðµ Ñ‡ÐµÑ€ÐµÐ· fetch (one-way), Ð°Ð´Ð¼Ð¸Ð½ Ð¼Ð¾Ð¶ÐµÑ‚ ÑÑ‚Ð°Ð²Ð¸Ñ‚ÑŒ/ÑÐ½Ð¸Ð¼Ð°Ñ‚ÑŒ Ñ‡ÐµÑ€ÐµÐ· Ñ„Ð¾Ñ€Ð¼Ñƒ."""
    from flask import request, redirect, url_for, jsonify, current_app
    from datetime import datetime, timezone
    from flask_login import current_user
    from extensions import db
    from models import IssuedPartRecord, WorkOrder, IssuedBatch
    import re
    import os

    AS_JOB_RE = re.compile(r"\b(?:AS)?00\d{4,}\b|\b00\d{4,}AS\b", re.I)

    def get_orders_email_for_job(value):
        text = str(value or "").upper()
        if AS_JOB_RE.search(text):
            return current_app.config.get("EMAIL_AS_ORDERS_TO") or os.getenv("EMAIL_AS_ORDERS_TO") or "service@appliance-solutions.com"
        return current_app.config.get("EMAIL_ORDERS_TO") or os.getenv("EMAIL_ORDERS_TO") or "orders@chiefappliance.com"

    payload = request.get_json(silent=True) or {}

    def _get(k):
        v = request.form.get(k)
        if v is None:
            v = payload.get(k)
        if v is None:
            v = request.args.get(k)
        return v

    rec_id_raw = _get("record_id")
    wo_id_raw = _get("wo_id")
    state_raw = _get("state")
    send_confirm_message_raw = _get("send_confirm_message")
    send_confirm_message = str(send_confirm_message_raw or "").strip().lower() in ("1", "true", "on", "yes")

    try:
        rec_id = int(rec_id_raw or 0)
    except Exception:
        rec_id = 0

    requested_checked = str(state_raw or "").strip().lower() in ("1", "true", "on", "yes")

    role = (getattr(current_user, "role", "") or "").strip().lower()
    user_id = getattr(current_user, "id", None)
    username = (
        getattr(current_user, "username", "")
        or getattr(current_user, "email", "")
        or getattr(current_user, "name", "")
        or str(user_id)
    )

    is_adminlike = role in ("admin", "superadmin")

    if not wo_id_raw or not rec_id:
        if is_adminlike:
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id_raw or 0))
        return jsonify({"ok": False, "error": "MISSING_PARAMS"}), 400

    wo = WorkOrder.query.get(int(wo_id_raw))
    if not wo:
        if is_adminlike:
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id_raw))
        return jsonify({"ok": False, "error": "WO_NOT_FOUND"}), 404

    wo_tech_id = getattr(wo, "technician_id", None)
    wo_tech_name = (
        (getattr(wo, "technician_username", None) or "") or
        (getattr(wo, "technician_name", None) or "")
    ).strip().lower()

    me_name = (
        (getattr(current_user, "username", "") or "") or
        (getattr(current_user, "email", "") or "") or
        (getattr(current_user, "name", "") or "")
    ).strip().lower()

    is_my_wo = (
        (wo_tech_id is not None and user_id is not None and int(wo_tech_id) == int(user_id))
        or (wo_tech_name and me_name and wo_tech_name == me_name)
    )

    is_techlike = role in ("technician", "tech") and is_my_wo

    rec = IssuedPartRecord.query.filter_by(id=rec_id).first()
    if not rec:
        if is_adminlike:
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id_raw))
        return jsonify({"ok": False, "error": "REC_NOT_FOUND"}), 404

    currently_confirmed = bool(rec.confirmed_by_tech)

    if is_adminlike:
        new_state = bool(requested_checked)
    elif is_techlike:
        # one-way for technician
        new_state = True if requested_checked else currently_confirmed
    else:
        return jsonify({"ok": False, "error": "FORBIDDEN"}), 403

    force_admin_confirm_email = (
            is_adminlike
            and requested_checked
            and currently_confirmed
            and send_confirm_message
    )

    if new_state == currently_confirmed and not force_admin_confirm_email:
        if is_adminlike:
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id_raw))
        return jsonify({"ok": True, "noop": True, "confirmed": currently_confirmed})

    rec.confirmed_by_tech = new_state
    if new_state:
        rec.confirmed_by = username or "tech"
        rec.confirmed_at = datetime.now(timezone.utc)
    else:
        rec.confirmed_by = None
        rec.confirmed_at = None

    try:
        db.session.flush()

        # queue email only once per batch:
        # only for technician, only on first positive confirm, only if record belongs to a batch
        should_send_confirm_email = (
                (is_techlike and new_state)
                or
                (role in ("admin", "superadmin") and requested_checked and send_confirm_message)
        )

        if should_send_confirm_email and getattr(rec, "batch_id", None):
            batch = IssuedBatch.query.filter_by(id=rec.batch_id).first()

            if batch and (
                    not getattr(batch, "first_confirm_email_sent_at", None)
                    or (role in ("admin", "superadmin") and send_confirm_message)
            ):
                tech_name = (
                    (getattr(batch, "issued_to", None) or "").strip()
                    or (getattr(wo, "technician_username", None) or "").strip()
                    or (getattr(wo, "technician_name", None) or "").strip()
                    or (username or "TECH")
                )

                jobs_text = (getattr(wo, "job_numbers", None) or "").strip()
                if not jobs_text:
                    jobs_text = (getattr(batch, "reference_job", None) or "").strip()
                if not jobs_text:
                    jobs_text = (getattr(wo, "canonical_job", None) or "").strip()

                is_as_job = bool(AS_JOB_RE.search(jobs_text))
                is_admin_received_message = (
                        role in ("admin", "superadmin")
                        and send_confirm_message
                )

                if is_as_job and is_admin_received_message:
                    subject = f"All parts arrived - {tech_name} - {jobs_text}"
                    body = f"All parts arrived - {tech_name} - {jobs_text}"
                else:
                    subject = f"Tech has picked up all the parts. â€” {tech_name} â€” {jobs_text}"
                    body = f"{tech_name} {jobs_text} has picked up all the parts.".strip()

                target_email = get_orders_email_for_job(jobs_text)

                issue_stamp = batch.issue_date.isoformat() if getattr(batch, "issue_date", None) else "na"
                unique_key = (
                    f"batch:{batch.id}:"
                    f"inv:{getattr(batch, 'invoice_number', 'na')}:"
                    f"ts:{issue_stamp}:"
                    f"first_confirm_email"
                )

                created_new = False

                if role in ("admin", "superadmin") and send_confirm_message:
                    from models import EmailOutbox

                    email = EmailOutbox(
                        kind="tech_first_confirm",
                        unique_key=f"manual_confirm_{batch.id}_{datetime.utcnow().timestamp()}",
                        to_email=target_email,
                        subject=subject,
                        body=body,
                        status="pending",
                        created_at=datetime.utcnow(),
                    )

                    db.session.add(email)
                    created_new = True

                else:
                    unique_key = (
                        f"batch:{batch.id}:"
                        f"inv:{getattr(batch, 'invoice_number', 'na')}:"
                        f"ts:{issue_stamp}:"
                        f"first_confirm_email"
                    )

                    _, created_new = _enqueue_email_once(
                        unique_key=unique_key,
                        to_email=target_email,
                        subject=subject,
                        body=body,
                        work_order_id=getattr(wo, "id", None),
                        batch_id=getattr(batch, "id", None),
                        kind="tech_first_confirm",
                    )

                if created_new:
                    batch.first_confirm_email_sent_at = datetime.utcnow()

                    target_email = (target_email or "").strip()

                    _add_wo_audit(
                        wo_id=wo.id,
                        action="email_queued",
                        message=f"Queued email to {target_email} after first tech confirm (batch #{batch.invoice_number or batch.id}).",
                        meta={
                            "event": "tech_first_confirm",
                            "batch_id": batch.id,
                            "invoice_number": getattr(batch, "invoice_number", None),
                            "record_id": rec.id,
                            "to_email": target_email,
                            "subject": subject,
                            "technician": tech_name,
                            "job_numbers": jobs_text,
                        },
                    )
        db.session.commit()

    except Exception:
        db.session.rollback()
        if is_adminlike:
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id_raw))
        return jsonify({"ok": False, "error": "CONFIRM_SAVE_FAILED"}), 500

    if is_adminlike:
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id_raw))

    return jsonify({"ok": True, "record_id": rec_id, "confirmed": bool(rec.confirmed_by_tech)})

@inventory_bp.post("/api/issued/send_received_message", endpoint="issued_send_received_message")
@login_required
def issued_send_received_message():
    from flask import request, jsonify, current_app
    from flask_login import current_user
    from datetime import datetime
    from extensions import db
    from models import IssuedPartRecord, WorkOrder, IssuedBatch, EmailOutbox
    import os
    import re

    role = (getattr(current_user, "role", "") or "").strip().lower()
    if role not in ("admin", "superadmin"):
        return jsonify({"ok": False, "error": "FORBIDDEN"}), 403

    AS_JOB_RE = re.compile(r"\b(?:AS)?00\d{4,}\b|\b00\d{4,}AS\b", re.I)

    def get_orders_email_for_job(value):
        text = str(value or "").upper()
        if AS_JOB_RE.search(text):
            return current_app.config.get("EMAIL_AS_ORDERS_TO") or os.getenv("EMAIL_AS_ORDERS_TO") or "service@appliance-solutions.com"
        return current_app.config.get("EMAIL_ORDERS_TO") or os.getenv("EMAIL_ORDERS_TO") or "orders@chiefappliance.com"

    payload = request.get_json(silent=True) or {}

    wo_id = payload.get("wo_id")
    record_ids = payload.get("record_ids") or []

    try:
        wo_id = int(wo_id)
    except Exception:
        return jsonify({"ok": False, "error": "BAD_WO"}), 400

    wo = WorkOrder.query.get(wo_id)
    if not wo:
        return jsonify({"ok": False, "error": "WO_NOT_FOUND"}), 404

    records = IssuedPartRecord.query.filter(
        IssuedPartRecord.id.in_(record_ids)
    ).all()

    if not records:
        return jsonify({"ok": False, "error": "NO_RECORDS"}), 400

    batch_id = getattr(records[0], "batch_id", None)
    batch = IssuedBatch.query.filter_by(id=batch_id).first() if batch_id else None

    if not batch:
        return jsonify({"ok": False, "error": "BATCH_NOT_FOUND"}), 404

    tech_name = (
        (getattr(batch, "issued_to", None) or "").strip()
        or (getattr(wo, "technician_username", None) or "").strip()
        or (getattr(wo, "technician_name", None) or "").strip()
        or "TECH"
    )

    jobs_text = (
        (getattr(wo, "job_numbers", None) or "").strip()
        or (getattr(batch, "reference_job", None) or "").strip()
        or (getattr(wo, "canonical_job", None) or "").strip()
    )

    target_email = get_orders_email_for_job(jobs_text)

    if AS_JOB_RE.search(jobs_text):
        subject = f"All parts arrived - {tech_name} - {jobs_text}"
        body = f"All parts arrived - {tech_name} - {jobs_text}"
    else:
        subject = f"Tech has picked up all the parts. â€” {tech_name} â€” {jobs_text}"
        body = f"{tech_name} {jobs_text} has picked up all the parts."

    email = EmailOutbox(
        kind="manual_received_parts_message",
        unique_key=f"manual_received_{batch.id}_{datetime.utcnow().timestamp()}",
        to_email=target_email,
        subject=subject,
        body=body,
        status="pending",
        created_at=datetime.utcnow(),
    )

    db.session.add(email)
    db.session.commit()

    return jsonify({
        "ok": True,
        "email_id": email.id,
        "to_email": target_email,
        "subject": subject,
    })

@inventory_bp.post("/api/issued/confirm_bulk", endpoint="issued_confirm_bulk")
@login_required
def issued_confirm_bulk():
    from flask import request, jsonify, current_app
    from datetime import datetime, timezone
    from flask_login import current_user
    from extensions import db
    from models import IssuedPartRecord, WorkOrder, IssuedBatch
    import re
    import os

    REAL_JOB_RE = re.compile(r"\b[12]\d{6}\b")
    AS_JOB_RE = re.compile(r"\b(?:AS)?00\d{4,}\b|\b00\d{4,}AS\b", re.I)

    def extract_allowed_jobs(value):
        if not value:
            return ""

        text = str(value).upper()

        jobs = []
        jobs.extend(REAL_JOB_RE.findall(text))
        jobs.extend(AS_JOB_RE.findall(text))

        unique = []
        for job in jobs:
            job = str(job).upper()
            if job not in unique:
                unique.append(job)

        return " ".join(unique)

    def get_orders_email_for_job(value):
        text = str(value or "").upper()

        if AS_JOB_RE.search(text):
            return (
                current_app.config.get("EMAIL_AS_ORDERS_TO")
                or os.getenv("EMAIL_AS_ORDERS_TO")
                or "service@appliance-solutions.com"
            )

        return (
            current_app.config.get("EMAIL_ORDERS_TO")
            or os.getenv("EMAIL_ORDERS_TO")
            or "orders@chiefappliance.com"
        )

    payload = request.get_json(silent=True) or {}

    record_ids = payload.get("record_ids") or []
    wo_id = payload.get("wo_id")
    requested_checked = bool(payload.get("state"))
    send_confirm_message = bool(payload.get("send_confirm_message"))

    role = (getattr(current_user, "role", "") or "").strip().lower()

    if role not in ("admin", "superadmin"):
        return jsonify({"ok": False, "error": "FORBIDDEN"}), 403

    try:
        wo_id = int(wo_id)
    except Exception:
        return jsonify({"ok": False, "error": "BAD_WO"}), 400

    wo = WorkOrder.query.get(wo_id)
    if not wo:
        return jsonify({"ok": False, "error": "WO_NOT_FOUND"}), 404

    username = (
        getattr(current_user, "username", "")
        or getattr(current_user, "email", "")
        or "admin"
    )

    now_utc = datetime.now(timezone.utc)

    updated = []

    try:
        records = IssuedPartRecord.query.filter(
            IssuedPartRecord.id.in_(record_ids)
        ).all()

        for rec in records:
            rec.confirmed_by_tech = requested_checked

            if requested_checked:
                rec.confirmed_by = username
                rec.confirmed_at = now_utc
            else:
                rec.confirmed_by = None
                rec.confirmed_at = None

            updated.append(rec.id)

        email_created = False
        email_skipped_reason = None

        if requested_checked and send_confirm_message and records:
            batch_id = getattr(records[0], "batch_id", None)
            batch = IssuedBatch.query.filter_by(id=batch_id).first() if batch_id else None

            job_source = (
                getattr(wo, "job_numbers", None)
                or (getattr(batch, "reference_job", None) if batch else None)
                or getattr(wo, "canonical_job", None)
                or ""
            )

            allowed_jobs = extract_allowed_jobs(job_source)
            target_email = get_orders_email_for_job(job_source)

            if not allowed_jobs:
                email_skipped_reason = "not_allowed_job"
            elif batch:
                tech_name = (
                    (getattr(batch, "issued_to", None) or "").strip()
                    or (getattr(wo, "technician_username", None) or "").strip()
                    or (getattr(wo, "technician_name", None) or "").strip()
                    or (username or "TECH")
                )

                if AS_JOB_RE.search(job_source):
                    subject = f"All parts arrived - {tech_name} - {allowed_jobs}"
                else:
                    subject = f"Tech has picked up all the parts. â€” {tech_name} â€” {allowed_jobs}"

                body = f"{tech_name} {allowed_jobs} has picked up all the parts."

                issue_stamp = batch.issue_date.isoformat() if getattr(batch, "issue_date", None) else "na"

                unique_key = (
                    f"manual_batch_confirm:"
                    f"batch:{batch.id}:"
                    f"inv:{getattr(batch, 'invoice_number', 'na')}:"
                    f"ts:{issue_stamp}:"
                    f"{datetime.utcnow().timestamp()}"
                )

                _enqueue_email_once(
                    unique_key=unique_key,
                    to_email=target_email,
                    subject=subject,
                    body=body,
                    work_order_id=getattr(wo, "id", None),
                    batch_id=getattr(batch, "id", None),
                    kind="tech_first_confirm",
                )

                email_created = True

        db.session.commit()

        return jsonify({
            "ok": True,
            "updated": updated,
            "email_created": email_created,
            "email_skipped_reason": email_skipped_reason,
        })

    except Exception as e:
        db.session.rollback()
        return jsonify({
            "ok": False,
            "error": str(e)
        }), 500

@inventory_bp.get("/api/stock_hint", endpoint="api_stock_hint")
@login_required
def api_stock_hint():
    pn = (request.args.get("pn") or "").strip().upper()
    qty_needed_raw = (request.args.get("qty") or "").strip()
    wh = (request.args.get("wh") or "").strip().upper()

    try:
        qty_needed = int(qty_needed_raw or 0)
    except ValueError:
        qty_needed = 0

    if not pn:
        return jsonify({
            "ok": False,
            "error": "NO_PN",
            "hint": "WAIT",
            "qty_available": 0,
            "location": None,
            "unit_cost": None,
            "name": None,
            "part_name": None,
        }), 400

    rows = (
        db.session.query(
            Part.part_number,
            Part.name,
            Part.quantity,
            Part.location,
            Part.unit_cost,
        )
        .filter(Part.part_number == pn)
        .all()
    )

    qty_available = 0
    locations = []
    unit_cost = None
    name = None

    for p in rows:
        try:
            part_qty = int(p.quantity or 0)
        except (ValueError, TypeError):
            part_qty = 0

        qty_available += part_qty

        loc = (p.location or "").strip().upper()
        if part_qty > 0 and loc:
            for token in loc.split("/"):
                token = token.strip()
                if token == "AMAZ":
                    token = "AMAZON"
                if token and token not in locations:
                    locations.append(token)

        if unit_cost is None and p.unit_cost is not None:
            unit_cost = float(p.unit_cost)

        if name is None and p.name:
            name = p.name

    is_stock = qty_available >= qty_needed if qty_needed > 0 else qty_available > 0

    return jsonify({
        "ok": True,
        "part_number": pn,
        "qty_available": qty_available,
        "hint": "STOCK" if is_stock else "WAIT",
        "location": "/".join(locations) if locations else None,
        "unit_cost": unit_cost,
        "name": name,
        "part_name": name,
    })


@inventory_bp.post("/api/stock_hint_bulk", endpoint="api_stock_hint_bulk")
@login_required
def api_stock_hint_bulk():
    data = request.get_json(silent=True) or {}
    items = data.get("items") or []

    normalized = []
    pn_set = set()

    for item in items:
        pn = (item.get("pn") or "").strip().upper()
        wh = (item.get("wh") or "").strip().upper()

        try:
            qty_needed = int(item.get("qty") or 0)
        except (ValueError, TypeError):
            qty_needed = 0

        key = f"{pn}|{qty_needed}|{wh}"
        normalized.append((key, pn, qty_needed, wh))

        if pn:
            pn_set.add(pn)

    parts_by_pn = {}

    if pn_set:
        rows = (
            db.session.query(
                Part.part_number,
                Part.name,
                Part.quantity,
                Part.location,
                Part.unit_cost,
            )
            .filter(Part.part_number.in_(pn_set))
            .all()
        )

        for p in rows:
            pnum = (p.part_number or "").strip().upper()
            parts_by_pn.setdefault(pnum, []).append(p)

    result = {}

    for key, pn, qty_needed, wh in normalized:
        if not pn:
            result[key] = {
                "ok": False,
                "error": "NO_PN",
                "hint": "WAIT",
                "qty_available": 0,
                "location": None,
                "unit_cost": None,
                "name": None,
                "part_name": None,
                "part_number": "",
            }
            continue

        parts = parts_by_pn.get(pn, [])

        qty_available = 0
        locations = []
        unit_cost = None
        name = None

        for p in parts:
            part_qty = int(p.quantity or 0)
            qty_available += part_qty

            loc = (p.location or "").strip().upper()
            if part_qty > 0 and loc:
                for token in loc.split("/"):
                    token = token.strip()
                    if token == "AMAZ":
                        token = "AMAZON"
                    if token and token not in locations:
                        locations.append(token)

            if unit_cost is None and p.unit_cost is not None:
                unit_cost = float(p.unit_cost)

            if name is None and p.name:
                name = p.name

        is_stock = qty_available >= qty_needed if qty_needed > 0 else qty_available > 0

        result[key] = {
            "ok": True,
            "part_number": pn,
            "qty_available": qty_available,
            "hint": "STOCK" if is_stock else "WAIT",
            "location": "/".join(locations) if locations else None,
            "unit_cost": unit_cost,
            "name": name,
            "part_name": name,
        }

    return jsonify({"ok": True, "items": result})

@inventory_bp.get("/debug/db_objects")
def debug_db_objects():
    import os, sqlite3
    from flask import jsonify, current_app
    dbp = os.path.normpath(os.path.join(current_app.instance_path, "inventory.db"))
    data = {"db_path": dbp, "tables": [], "views": []}
    with sqlite3.connect(dbp) as con:
        data["tables"] = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
        data["views"] = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name").fetchall()]
    return jsonify(data)


def _db_path() -> str:
    # Ð˜ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÐ¼ instance-Ð¿Ð°Ð¿ÐºÑƒ Flask, Ñ‚Ð°Ð¼ Ñƒ Ñ‚ÐµÐ±Ñ Ð¸ Ð»ÐµÐ¶Ð¸Ñ‚ inventory.db
    p = os.path.join(current_app.instance_path, "inventory.db")
    return os.path.normpath(p)


# >>> ADD HELPERS (ONCE)
def _distinct_suppliers(wo_id: int):
    sql = """
    SELECT DISTINCT supplier
    FROM v_work_order_parts_dto
    WHERE wo_id = ? AND supplier <> ''
    ORDER BY supplier COLLATE NOCASE
    """
    dbp = _db_path()
    with sqlite3.connect(dbp) as con:
        con.row_factory = sqlite3.Row
        try:
            return [r[0] for r in con.execute(sql, (wo_id,)).fetchall()]
        except sqlite3.OperationalError as e:
            current_app.logger.error("distinct_suppliers error: %s", e)
            current_app.logger.error("DB_PATH = %s", dbp)
            exists = con.execute("""
                SELECT name FROM sqlite_master
                WHERE type IN ('view','table') AND name='v_work_order_parts_dto'
            """).fetchone()
            current_app.logger.error("v_work_order_parts_dto exists? %s", bool(exists))
            return []

def _issued_batches_stub(wo_id: int):
    return [{
        "issued_at": "2025-09-16 14:23",
        "technician": "Jane Doe",
        "canonical_ref": str(wo_id),
        "items": 3,
        "report_id": f"RPT-{wo_id}",
    }]


def _parse_q(q: str):
    if not q: return {"type":"text","value":""}
    m = _PREFIX_RE.match(q)
    return {"type": m.group(1).lower(), "value": m.group(2).strip()} if m else {"type":"text","value":q.strip()}

def get_on_hand(part_number: str) -> int:
    """Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ ÑÑƒÐ¼Ð¼Ð°Ñ€Ð½Ñ‹Ð¹ Ð¾ÑÑ‚Ð°Ñ‚Ð¾Ðº Ð¿Ð¾ PN (Ð²ÑÐµÑ… Ð»Ð¾ÐºÐ°Ñ†Ð¸Ð¹) Ð¸Ð· Ñ‚Ð²Ð¾ÐµÐ¹ Ð¼Ð¾Ð´ÐµÐ»Ð¸ Part."""
    try:
        total = db.session.query(db.func.sum(Part.quantity)).filter(
            Part.part_number == part_number.upper()
        ).scalar()
        return int(total or 0)
    except Exception:
        return 0

def compute_availability(work_order: "WorkOrder"):
    """
    Fast bulk version.
    Same output as before, but checks stock with ONE database query
    instead of one query per WO part.
    """
    from sqlalchemy import func
    from models import Part

    rows = []
    check_stock = (getattr(work_order, "status", "") or "").lower() == "ordered"

    wops = list(getattr(work_order, "parts", []) or [])

    # collect unique PN only once
    pns = sorted({
        (wop.part_number or "").strip().upper()
        for wop in wops
        if (wop.part_number or "").strip()
    })

    stock_by_pn = {}

    if check_stock and pns:
        stock_rows = (
            db.session.query(
                func.upper(Part.part_number).label("pn"),
                func.coalesce(func.sum(Part.quantity), 0).label("qty")
            )
            .filter(func.upper(Part.part_number).in_(pns))
            .group_by(func.upper(Part.part_number))
            .all()
        )

        stock_by_pn = {
            (pn or "").strip().upper(): int(qty or 0)
            for pn, qty in stock_rows
        }

    for wop in wops:
        pn = (wop.part_number or "").strip().upper()

        try:
            req = int(wop.quantity or 0)
        except Exception:
            req = 0

        if req < 0:
            req = 0

        if check_stock and pn:
            on = int(stock_by_pn.get(pn, 0) or 0)
            issue = min(req, on)

            if req <= 0:
                hint = "WAIT 0"
            elif on >= req:
                hint = "STOCK"
            else:
                need = req - on
                hint = f"WAIT {need} (stock {on})"
        else:
            on = 0
            issue = 0
            hint = f"WAIT {req} (not ordered)" if req > 0 else "WAIT 0"

        rows.append({
            "wop_id": wop.id,
            "part_number": pn,
            "part_name": (wop.part_name or "").strip(),
            "requested": req,
            "on_hand": on,
            "issue_now": issue,
            "status_hint": hint,
        })

    return rows

def compute_availability_unit(unit: "WorkUnit", wo_status: str):
    """
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ ÑÐ¿Ð¸ÑÐ¾Ðº ÑÑ‚Ñ€Ð¾Ðº Ð¿Ð¾ Ð¾Ð´Ð½Ð¾Ð¼Ñƒ unit:
    [{unit_id, unit_label, part_number, part_name, requested, on_hand, issue_now, status_hint}, ...]
    """
    rows = []
    label = f"{(unit.brand or '').strip()} {(unit.model or '').strip()} / S/N {(unit.serial or '').strip()}".strip()
    label = label or f"UNIT #{unit.id}"

    for wup in (unit.parts or []):
        req = int(wup.quantity or 0)
        on  = get_on_hand((wup.part_number or "").upper())
        issue = 0
        # ÐºÐ°Ðº Ð´Ð¾Ð³Ð¾Ð²Ð°Ñ€Ð¸Ð²Ð°Ð»Ð¸ÑÑŒ: Ð¿Ð¾ÐºÐ° WO Ð½Ðµ Ð² "ordered" â€” Ð½Ðµ Ð²Ñ‹Ð´Ð°Ñ‘Ð¼, Ñ‚Ð¾Ð»ÑŒÐºÐ¾ WAIT ...
        if wo_status == "ordered":
            issue = max(0, min(req, on))
            hint = "STOCK" if on >= req else f"WAIT {req - on} (stock {on})"
        else:
            hint = f"WAIT {req} (not ordered)"

        rows.append({
            "unit_id": unit.id,
            "unit_label": label,
            "part_number": wup.part_number,
            "part_name": wup.part_name or "",
            "requested": req,
            "on_hand": on,
            "issue_now": issue,
            "status_hint": hint,
        })
    return rows

def compute_availability_multi(wo: "WorkOrder"):
    """
    ÐžÐ±ÑŠÐµÐ´Ð¸Ð½ÑÐµÑ‚:
      - ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¿Ð¾ ÑŽÐ½Ð¸Ñ‚Ð°Ð¼ (Ð½Ð¾Ð²Ð°Ñ ÑÑ…ÐµÐ¼Ð°)
      - Ð¸ Ñ‚Ð²Ð¾Ð¸ ÑÑ‚Ð°Ñ€Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ work_order.parts (Ñ‡Ñ‚Ð¾Ð±Ñ‹ legacy Ð½Ðµ ÑÐ»Ð¾Ð¼Ð°Ñ‚ÑŒ)
    """
    all_rows = []

    # ÐÐ¾Ð²Ñ‹Ðµ unit-ÑÑ‚Ñ€Ð¾ÐºÐ¸
    for unit in getattr(wo, "units", []) or []:
        all_rows.extend(compute_availability_unit(unit, wo.status))

    # Legacy-ÑÑ‚Ñ€Ð¾ÐºÐ¸ (ÐµÑÐ»Ð¸ Ñƒ Ð·Ð°ÐºÐ°Ð·Ð° ÐµÑ‰Ñ‘ ÐµÑÑ‚ÑŒ ÑÑ‚Ð°Ñ€Ñ‹Ðµ parts)
    for wop in getattr(wo, "parts", []) or []:
        req = int(wop.quantity or 0)
        on  = get_on_hand((wop.part_number or "").upper())
        if wo.status == "ordered":
            issue = max(0, min(req, on))
            hint  = "STOCK" if on >= req else f"WAIT {req - on} (stock {on})"
        else:
            issue = 0
            hint  = f"WAIT {req} (not ordered)"
        all_rows.append({
            "unit_id": None,
            "unit_label": "LEGACY",
            "part_number": wop.part_number,
            "part_name": wop.part_name or "",
            "requested": req,
            "on_hand": on,
            "issue_now": issue,
            "status_hint": hint,
        })

    return all_rows

def _issue_records_bulk(
    issued_to: str,
    reference_job: str,
    items: list,
    billed_price_per_item: float | None = None,
):
    """
    INV# is REQUIRED per item:

    - STOCK:
        uses current Part.unit_cost;
        if Part.unit_cost is empty, uses latest posted receipt cost.

    - Real supplier invoice:
        strict match to a POSTED receipt;
        cost comes from that exact receipt line;
        quantity cannot exceed the remaining quantity on that invoice.

    This function does NOT commit.
    Caller must commit or rollback the whole transaction.

    Returns:
        tuple[datetime, list[IssuedPartRecord]]
    """
    if not items:
        raise ValueError("No items to issue.")

    from datetime import datetime

    from flask_login import current_user
    from sqlalchemy import func

    from extensions import db
    from models import (
        GoodsReceipt,
        GoodsReceiptLine,
        IssuedPartRecord,
        Part,
    )
    from services.lot_costing import (
        pick_receipt_line_for_issue,
        receipt_line_cost,
    )

    issue_date = datetime.utcnow()
    created_records: list[IssuedPartRecord] = []

    receipt_pick_cache: dict[
        tuple[str, str, bool],
        tuple[object | None, str | None],
    ] = {}

    invoice_reserved_qty: dict[
        tuple[str, str],
        int,
    ] = {}

    part_ids = sorted(
        {
            int(item["part_id"])
            for item in items
            if item.get("part_id")
        }
    )

    if not part_ids:
        raise ValueError("No valid inventory parts were provided.")

    parts = (
        Part.query
        .filter(Part.id.in_(part_ids))
        .all()
    )

    parts_by_id = {
        int(part.id): part
        for part in parts
    }

    for index, item in enumerate(items, start=1):
        raw_part_id = item.get("part_id")

        if not raw_part_id:
            raise ValueError(
                f"Part ID is missing for item #{index}."
            )

        part_id = int(raw_part_id)

        try:
            qty = int(item.get("qty") or 0)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid quantity for item #{index}."
            )

        if qty <= 0:
            raise ValueError(
                f"Quantity must be greater than zero "
                f"for item #{index}."
            )

        part = parts_by_id.get(part_id)

        if part is None:
            raise ValueError(
                f"Inventory part #{part_id} was not found."
            )

        pn = (
            getattr(part, "part_number", "")
            or ""
        ).strip().upper()

        if not pn:
            raise ValueError(
                f"Inventory part #{part.id} has no part number."
            )

        inv_raw = (
            str(item.get("inv_ref") or "")
            .strip()
            .upper()[:32]
        )

        if not inv_raw:
            raise ValueError(
                f"INV# is required for part '{pn}'. "
                f"Use STOCK or a real invoice number."
            )

        is_stock = inv_raw == "STOCK"
        inv_ref = None if is_stock else inv_raw

        on_hand = int(part.quantity or 0)

        if on_hand < qty:
            raise ValueError(
                f"Not enough stock for '{pn}': "
                f"requested {qty}, available {on_hand}."
            )

        issue_now = qty

        base_loc = (
            getattr(part, "location", "")
            or ""
        ).strip() or None

        lot_line = None
        lot_src = None
        chosen_receipt_line_id = None
        chosen_cost_source = None

        cache_key = (
            pn,
            inv_ref or "",
            is_stock,
        )

        if cache_key in receipt_pick_cache:
            lot_line, lot_src = receipt_pick_cache[
                cache_key
            ]
        else:
            lot_line, lot_src = (
                pick_receipt_line_for_issue(
                    part_number=pn,
                    inv_ref=inv_ref,
                    prefer_latest=is_stock,
                )
            )

            receipt_pick_cache[cache_key] = (
                lot_line,
                lot_src,
            )

        if inv_ref:
            # Strict supplier invoice mode.
            if (
                lot_line is None
                or lot_src != "receipt_inv_match"
            ):
                raise ValueError(
                    f"INV# '{inv_ref}' was not found in "
                    f"POSTED receipts for part '{pn}'. "
                    f"Nothing was issued."
                )

            normalized_inv = inv_ref.lstrip("0") or "0"
            invoice_key = (pn, normalized_inv)

            # IMPORTANT:
            # Do not allow SELECT statements below to autoflush
            # IssuedPartRecord rows created earlier in THIS SAME
            # bulk issue operation.
            #
            # Historical issued qty is read from DB.
            # Current-operation qty is tracked separately in
            # invoice_reserved_qty.
            with db.session.no_autoflush:

                received_qty = (
                    db.session.query(
                        func.coalesce(
                            func.sum(
                                GoodsReceiptLine.quantity
                            ),
                            0,
                        )
                    )
                    .join(
                        GoodsReceipt,
                        GoodsReceiptLine.goods_receipt_id
                        == GoodsReceipt.id,
                    )
                    .filter(
                        func.upper(
                            GoodsReceiptLine.part_number
                        )
                        == pn
                    )
                    .filter(
                        func.upper(
                            GoodsReceipt.status
                        )
                        == "POSTED"
                    )
                    .filter(
                        func.ltrim(
                            func.upper(
                                func.coalesce(
                                    GoodsReceipt.invoice_number,
                                    "",
                                )
                            ),
                            "0",
                        )
                        == normalized_inv
                    )
                    .scalar()
                    or 0
                )

                already_issued_qty = (
                    db.session.query(
                        func.coalesce(
                            func.sum(
                                IssuedPartRecord.quantity
                            ),
                            0,
                        )
                    )
                    .join(
                        Part,
                        Part.id
                        == IssuedPartRecord.part_id,
                    )
                    .filter(
                        func.upper(
                            Part.part_number
                        )
                        == pn
                    )
                    .filter(
                        func.ltrim(
                            func.upper(
                                func.coalesce(
                                    IssuedPartRecord.inv_ref,
                                    "",
                                )
                            ),
                            "0",
                        )
                        == normalized_inv
                    )
                    .scalar()
                    or 0
                )

            reserved_now = (
                invoice_reserved_qty.get(
                    invoice_key,
                    0,
                )
            )

            available_on_invoice = max(
                int(received_qty)
                - int(already_issued_qty)
                - int(reserved_now),
                0,
            )

            if issue_now > available_on_invoice:
                raise ValueError(
                    f"Cannot issue {issue_now} pcs of "
                    f"'{pn}' from invoice '{inv_ref}'. "
                    f"Received: {int(received_qty)}. "
                    f"Already issued: "
                    f"{int(already_issued_qty)}. "
                    f"Reserved in this operation: "
                    f"{int(reserved_now)}. "
                    f"Available: "
                    f"{available_on_invoice}."
                )

            invoice_reserved_qty[invoice_key] = (
                reserved_now + issue_now
            )

            chosen_receipt_line_id = (
                int(
                    getattr(
                        lot_line,
                        "id",
                        0,
                    )
                    or 0
                )
                or None
            )

            price_to_fix = float(
                receipt_line_cost(lot_line)
            )

            chosen_cost_source = (
                lot_src
                or "receipt_inv_match"
            )[:32]

        else:
            # STOCK mode.
            # The picker already used prefer_latest=True.
            price_to_fix = float(
                part.unit_cost or 0.0
            )

            if (
                price_to_fix <= 0
                and lot_line is not None
            ):
                price_to_fix = float(
                    receipt_line_cost(lot_line)
                )

                chosen_cost_source = (
                    lot_src or "latest"
                )[:32]
            else:
                chosen_cost_source = (
                    "part_unit_cost_stock"
                )

            # STOCK is not tied to one strict receipt line.
            chosen_receipt_line_id = None

        part.quantity = on_hand - issue_now
        db.session.add(part)

        record = IssuedPartRecord(
            part_id=part.id,
            quantity=issue_now,
            issued_to=(
                issued_to or ""
            ).strip(),
            reference_job=(
                reference_job or ""
            ).strip(),
            issued_by=getattr(
                current_user,
                "username",
                "system",
            ),
            issue_date=issue_date,
            unit_cost_at_issue=price_to_fix,
            location=base_loc,
        )

        if hasattr(record, "inv_ref"):
            record.inv_ref = inv_ref

        if hasattr(
            record,
            "source_receipt_line_id",
        ):
            record.source_receipt_line_id = (
                chosen_receipt_line_id
            )

        if hasattr(record, "cost_source"):
            record.cost_source = (
                chosen_cost_source or ""
            )[:32] or None

        db.session.add(record)
        created_records.append(record)

    if not created_records:
        raise ValueError(
            "Nothing available to issue."
        )

    db.session.flush()

    return issue_date, created_records

def _is_return_record(record: IssuedPartRecord) -> bool:
    """ÐŸÑ€Ð¸Ð·Ð½Ð°Ðº 'Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ð½Ð¾Ð¹' ÑÑ‚Ñ€Ð¾ÐºÐ¸ â€” Ð¾Ñ‚Ñ€Ð¸Ñ†Ð°Ñ‚ÐµÐ»ÑŒÐ½Ð¾Ðµ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾ Ð¸Ð»Ð¸ reference_job Ð½Ð°Ñ‡Ð¸Ð½Ð°ÐµÑ‚ÑÑ Ñ RETURN."""
    if record.quantity is not None and record.quantity < 0:
        return True
    ref = (record.reference_job or "").strip().upper()
    return ref.startswith("RETURN")

def _is_return_group(records: list[IssuedPartRecord]) -> bool:
    """Ð“Ñ€ÑƒÐ¿Ð¿Ð° â€” Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ð½Ð°Ñ, ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ Ñ…Ð¾Ñ‚Ñ Ð±Ñ‹ Ð¾Ð´Ð½Ð° Ð¿Ð¾Ð·Ð¸Ñ†Ð¸Ñ Ñ qty<0 Ð¸Ð»Ð¸ ref Ð½Ð°Ñ‡Ð¸Ð½Ð°ÐµÑ‚ÑÑ Ñ RETURN."""
    if not records:
        return False
    if any((r.quantity or 0) < 0 for r in records):
        return True
    ref = (records[0].reference_job or "").strip().upper()
    return ref.startswith("RETURN")

def _fetch_invoice_group(issued_to: str, reference_job: str|None, issued_by: str, issue_date):
    """Ð”Ð¾ÑÑ‚Ð°Ñ‘Ð¼ Ð’Ð¡Ð• Ð·Ð°Ð¿Ð¸ÑÐ¸ Ð½Ð°ÐºÐ»Ð°Ð´Ð½Ð¾Ð¹ Ð·Ð° ÐºÐ¾Ð½ÐºÑ€ÐµÑ‚Ð½Ñ‹Ð¹ Ð´ÐµÐ½ÑŒ Ð¿Ð¾ ÐºÐ»ÑŽÑ‡Ñƒ (issued_to, reference_job, issued_by, Ð´Ð°Ñ‚Ð°)."""
    from datetime import datetime
    start = datetime.combine(issue_date.date(), datetime.min.time())
    end   = datetime.combine(issue_date.date(), datetime.max.time())
    return IssuedPartRecord.query.filter(
        IssuedPartRecord.issued_to == issued_to,
        IssuedPartRecord.reference_job == reference_job,
        IssuedPartRecord.issued_by == issued_by,
        IssuedPartRecord.issue_date.between(start, end)
    ).all()
# ==== /RETURN HELPERS ====


# ---------- Helpers for editable preview ----------


def parse_preview_rows(form):
    """
    Parse rows[*][field] inputs from the preview form into a list of dicts.
    Accepts fields: part_number, part_name, quantity, unit_cost, supplier, location, order_no, date.
    Skips fully empty rows.
    """
    import re
    pattern = re.compile(r'^rows\[(\d+)\]\[(\w+)\]$')
    indexed = {}
    for key, val in form.items():
        m = pattern.match(key)
        if not m:
            continue
        idx = int(m.group(1))
        field = m.group(2)
        indexed.setdefault(idx, {})[field] = (val or "").strip()
    rows = []
    for i in sorted(indexed.keys()):
        r = indexed[i]
        # keep row if any meaningful cell is present
        if any((r.get(k) or "").strip() for k in ("part_number","part_name","quantity","unit_cost","supplier","location","order_no","date")):
            rows.append(r)
    return rows


def rows_to_dataframe(rows):
    """Turn list[dict] into a DataFrame with light type coercion."""
    import pandas as pd
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Ensure all expected columns exist
    for c in ["part_number","part_name","supplier","location","order_no","date","quantity","unit_cost"]:
        if c not in df.columns:
            df[c] = ""
    # Types
    df["quantity"]  = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce")
    for c in ["part_number","part_name","supplier","location","order_no","date"]:
        df[c] = df[c].astype(str).fillna("").str.strip()
    return df


# --- PDF items table fixer ----------------------------------------------------
def coerce_invoice_items(df_raw):
    """
    Find an invoice line-items header inside a noisy DataFrame (from pdfplumber)
    and rebuild a clean items table with canonical column names that your
    normalize_table() already understands.

    Canonical headers we try to produce:
      "QTY", "PART #", "DESCRIPTION", "UNIT COST", "TOTAL", plus optional
      "ORDER #", "DATE", "LOCATION".
    If nothing recognizable is found, returns df_raw unchanged.
    """
    import pandas as pd
    import numpy as np
    import re

    if df_raw is None or getattr(df_raw, "empty", True):
        return df_raw

    # Make a string-only view for scanning and cleanup (keeps original untouched)
    str_df = df_raw.copy()
    for j in range(str_df.shape[1]):
        s = str_df.iloc[:, j].astype(str).str.replace("\xa0", " ", regex=False)
        str_df.iloc[:, j] = s.fillna("").str.strip()

    # Canonical buckets (keys are the final column names we want to emit)
    BUCKETS = {
        "QTY":         ["QTY", "QUANTITY", "Q-ty", "QTY ORDERED", "ORDERED QTY"],
        "PART #":      ["PART #", "PART", "PART NO", "PART NUMBER", "ITEM", "ITEM #", "ITEM NO", "SKU", "MODEL", "MODEL #"],
        "DESCRIPTION": ["DESCRIPTION", "DESCR.", "ITEM DESCRIPTION", "DESC", "PRODUCT", "NAME"],
        "UNIT COST":   ["UNIT COST", "UNIT PRICE", "PRICE", "COST", "PRICE $", "PRICE USD"],
        "TOTAL":       ["TOTAL", "EXT", "EXTENDED", "LINE TOTAL", "AMOUNT"],

        # Optional extras â€” if present we keep them, else no problem
        "ORDER #":     ["ORDER #", "ORDER", "PO #", "SO #", "WORK ORDER", "WO"],
        "DATE":        ["DATE", "ORDER DATE", "INVOICE DATE"],
        "LOCATION":    ["LOCATION", "BIN", "SHELF", "PLACE", "LOC"],
    }

    def norm_key(s: str) -> str:
        # Normalize for fuzzy match: remove non-alphanumerics and uppercase
        return re.sub(r"[\W_]+", "", s.upper())

    # Pre-map all tokens to their bucket (final canonical name)
    token2bucket = {}
    for bucket_name, tokens in BUCKETS.items():
        for t in tokens:
            token2bucket[norm_key(t)] = bucket_name

    # Choose the "best" header row: the one covering the largest number of buckets
    best_idx, best_score = None, -1
    for i in range(str_df.shape[0]):
        seen = set()
        for val in str_df.iloc[i, :].tolist():
            k = norm_key(str(val))
            for token, bucket in token2bucket.items():
                if token and token in k:
                    seen.add(bucket)
        score = len(seen)
        if score > best_score:
            best_score, best_idx = score, i

    # If we cannot find a reasonable header (at least 2 buckets), bail out
    if best_idx is None or best_score < 2:
        return df_raw

    header_row = str_df.iloc[best_idx, :].tolist()

    # Map each header cell to a canonical bucket if possible
    def map_header_cell(s):
        ks = norm_key(str(s))
        for token, bucket in token2bucket.items():
            if token and token in ks:
                return bucket
        return ""  # unknown/unused

    mapped = [map_header_cell(v) for v in header_row]

    # Ensure uniqueness and fill blanks as col_<index>
    seen = {}
    final_cols = []
    for idx, m in enumerate(mapped):
        name = m if m else f"col_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        final_cols.append(name)

    # Body = rows under the header
    body = str_df.iloc[best_idx + 1 : ].copy()
    if body.empty:
        return df_raw

    # Rectangularize to header width
    if body.shape[1] < len(final_cols):
        for _ in range(len(final_cols) - body.shape[1]):
            body[f"pad_{_}"] = ""
    body = body.iloc[:, :len(final_cols)]
    body.columns = final_cols

    # Light type coercion for filters
    def to_int_safe(x):
        try:
            sx = str(x).replace(",", "").strip()
            if sx == "": return np.nan
            return int(float(sx))
        except:
            return np.nan

    def to_float_safe(x):
        try:
            sx = str(x).replace("$", "").replace(",", "").strip()
            if sx == "": return np.nan
            return float(sx)
        except:
            return np.nan

    if "QTY" in body.columns:
        body["QTY_num"] = body["QTY"].apply(to_int_safe)
    if "UNIT COST" in body.columns:
        body["UNIT_COST_num"] = body["UNIT COST"].apply(to_float_safe)

    # Keep rows that look like real items:
    keep_mask = False
    if "QTY_num" in body.columns:
        keep_mask = (body["QTY_num"].notna()) | (body["QTY"].astype(str).str.len() > 0)
    if "UNIT_COST_num" in body.columns:
        keep_mask = keep_mask | (body["UNIT_COST_num"].notna())
    if "PART #" in body.columns:
        keep_mask = keep_mask | (body["PART #"].astype(str).str.strip() != "")
    if "DESCRIPTION" in body.columns:
        keep_mask = keep_mask | (body["DESCRIPTION"].astype(str).str.strip() != "")

    if hasattr(keep_mask, "any"):
        body = body[keep_mask]

    # Drop fully empty rows
    body = body.replace("", np.nan).dropna(how="all").fillna("")

    return body if not body.empty else df_raw



def dataframe_from_pdf(path, try_ocr: bool = False):
    """
    1) Try extracting tables from a text-based PDF (pdfplumber).
    2) If no tables and try_ocr=True: OCR with poppler+Tesseract and then:
       - try to parse Marcone-like rows into PART # / DESCR. / QTY / UNIT COST / SUPPLIER
       - fallback to a generic table (at least 'text' column) so preview is never empty.
    """
    import os, re
    import pdfplumber
    import pandas as pd
    import numpy as np
    from flask import current_app
    from config import Config

    def log(msg: str):
        try:
            current_app.logger.debug(msg)
        except Exception:
            pass

    def unique_headers(headers):
        seen = {}
        out = []
        for i, h in enumerate(headers):
            h = (h or "").strip() or f"col_{i}"
            if h in seen:
                seen[h] += 1
                h = f"{h}_{seen[h]}"
            else:
                seen[h] = 0
            out.append(h)
        return out

    # ---------- A) TEXT-PDF ----------
    frames = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables(table_settings={
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "intersection_tolerance": 5,
                }) or []
                if not tables:
                    tables = page.extract_tables(table_settings={
                        "vertical_strategy": "text",
                        "horizontal_strategy": "text",
                        "snap_tolerance": 3,
                        "intersection_tolerance": 3,
                        "join_tolerance": 3,
                    }) or []

                for t in tables:
                    rows = [r for r in t if any((c or "").strip() for c in r)]
                    if len(rows) < 2:
                        continue
                    w = max(len(r) for r in rows)
                    rows = [list(r) + [""] * (w - len(r)) for r in rows]

                    header = unique_headers([(h or "").strip() for h in rows[0]])
                    df = pd.DataFrame(rows[1:], columns=header)

                    for j in range(df.shape[1]):
                        s = df.iloc[:, j].astype(str)
                        s = s.str.replace("\xa0", " ", regex=False).str.strip()
                        s = s.mask(s.str.lower().isin(["nan", "none", "null"]), "")
                        df.iloc[:, j] = s

                    df = df.replace("", np.nan).dropna(how="all").fillna("")
                    if not df.empty:
                        frames.append(df)
    except Exception as e:
        log(f"[PDF] text-parse failed: {e}")

    # ---------- AMAZON PARSER ----------
    try:
        full_text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                full_text += "\n" + (page.extract_text() or "")

        lines = [x.strip() for x in full_text.splitlines() if x.strip()]

        amazon_rows = []
        money_re = r"\$[\d,]+\.\d{2}"
        item_start_re = re.compile(r"^\s*(?P<qty>\d+)\s+of:\s+(?P<body>.+)$", re.I)

        i = 0
        while i < len(lines):
            m = item_start_re.match(lines[i])
            if not m:
                i += 1
                continue

            qty = int(m.group("qty") or 1)
            body = m.group("body").strip()

            block = [body]
            j = i + 1

            while j < len(lines):
                if item_start_re.match(lines[j]):
                    break
                if lines[j].lower().startswith("shipping address:"):
                    break
                block.append(lines[j])
                j += 1

            # price: prefer money AFTER "Condition: New"
            price = 0.0
            for k, b in enumerate(block):
                if b.lower().startswith("condition:"):
                    for x in block[k + 1:]:
                        mp = re.search(money_re, x)
                        if mp:
                            price = float(mp.group(0).replace("$", "").replace(",", ""))
                            break
                    break

            # fallback: last money inside this item block
            if price == 0.0:
                all_prices = []
                for b in block:
                    for mp in re.finditer(money_re, b):
                        all_prices.append(mp.group(0))
                if all_prices:
                    price = float(all_prices[-1].replace("$", "").replace(",", ""))

            # clean description: remove seller/condition/price lines
            clean_parts = []
            for b in block:
                bl = b.lower()
                if bl.startswith("sold by"):
                    continue
                if bl.startswith("condition:"):
                    continue
                if re.fullmatch(money_re, b):
                    continue
                clean_parts.append(b)

            desc = " ".join(clean_parts).strip()

            # part number: take first useful code after "of:"
            # Skip marketing words like Upgraded, Compatible, etc.
            pn = ""
            tokens = re.findall(r"[A-Z0-9][A-Z0-9\-]{4,24}", body.upper())
            skip_words = {
                "UPGRADED", "COMPATIBLE", "REFRIGERATOR", "DRYER",
                "REPLACES", "MOTOR", "PARTS", "ALLIANCE"
            }
            for t in tokens:
                if t not in skip_words:
                    pn = t
                    break

            amazon_rows.append({
                "PART #": pn,
                "DESCR.": desc,
                "QTY": qty,
                "UNIT COST": price,
                "SUPPLIER": "Amazon",
            })

            i = j

        if amazon_rows:
            df_amz = pd.DataFrame(amazon_rows)
            log(f"[PDF-AMAZON] parsed rows={len(df_amz)}")
            return df_amz

    except Exception as e:
        log(f"[PDF-AMAZON] failed: {e}")

        # ---------- ENCOMPASS PARSER ----------
    try:
        full_text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                full_text += "\n" + (page.extract_text() or "")

        tl = full_text.lower()
        if "encompass" in tl:
            lines = [x.strip() for x in full_text.splitlines() if x.strip()]
            text_one = " ".join(lines)

            enc_rows = []

            pat = re.compile(
                r"\b(?P<seq>\d+)\s+(?P<ord>\d+)\s+(?P<ship>\d+)\s+(?P<bo>\d+)\s+"
                r"(?P<mfg>[A-Z0-9]{2,10})\s+"
                r"(?P<pn>[A-Z0-9\-]{3,25})\s+"
                r"(?P<desc>.+?)\s+"
                r"(?P<core>\d+\.\d{2})\s+"
                r"(?P<price>\d+\.\d{2})\s+"
                r"(?P<ext>\d+\.\d{2})",
                re.I,
            )

            for m in pat.finditer(text_one):
                enc_rows.append({
                    "PART #": m.group("pn").strip().upper(),
                    "DESCR.": m.group("desc").strip(),
                    "QTY": int(m.group("ship") or 0),
                    "UNIT COST": float(m.group("price")),
                    "SUPPLIER": "Encompass",
                })

            if enc_rows:
                df_enc = pd.DataFrame(enc_rows)
                log(f"[PDF-ENCOMPASS] parsed rows={len(df_enc)}")
                return df_enc

    except Exception as e:
        log(f"[PDF-ENCOMPASS] failed: {e}")
    # ---------- A2) MARCONE TEXT PARSER FALLBACK ----------
    # Some Marcone PDFs do not expose page 2 as a real table.
    # So parse full text from ALL pages before returning extracted tables.
    try:
        full_text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                full_text += "\n" + (page.extract_text() or "")

        marcone_rows = []
        lines = [x.strip() for x in full_text.splitlines() if x.strip()]

        money_re = r"\$[\d,]+\.\d{2}"
        part_re = r"[A-Z0-9][A-Z0-9\-\/\.]{2,24}"

        # Example:
        # 1 1 0 WP74009917 THRMST-OVN $116.06 $224.76 $116.06
        # or:
        # 1 WR14X29372 REFRIGERATOR DOOR
        # GASKET WHITE
        # 1 0 $44.63 $93.55 $44.63

        i = 0
        while i < len(lines):
            ln = lines[i]

            m = re.match(
                rf"^\s*(?P<ord>\d+)\s+(?P<ship>\d+)\s+(?P<bo>\d+)\s+"
                rf"(?P<pn>{part_re})\s+(?P<desc>.+?)\s+"
                rf"(?P<unit>{money_re})\s+(?P<msrp>{money_re})\s+(?P<total>{money_re})\s*$",
                ln,
                flags=re.I,
            )

            if m:
                qty = int(m.group("ship") or 0)
                marcone_rows.append({
                    "PART #": m.group("pn").strip().upper(),
                    "DESCR.": m.group("desc").strip(),
                    "QTY": qty,
                    "UNIT COST": float(m.group("unit").replace("$", "").replace(",", "")),
                    "SUPPLIER": "Marcone",
                })
                i += 1
                continue

            # multiline format:
            # 1 WR14X29372 REFRIGERATOR DOOR
            # GASKET WHITE
            # 1 0 $44.63 $93.55 $44.63
            m2 = re.match(
                rf"^\s*(?P<ord>\d+)\s+(?P<pn>{part_re})\s+(?P<desc>.+?)\s*$",
                ln,
                flags=re.I,
            )

            if m2 and i + 1 < len(lines):
                desc = m2.group("desc").strip()
                j = i + 1

                # collect description continuation lines until money line
                while j < len(lines) and not re.search(money_re, lines[j]):
                    if not lines[j].startswith("REF:"):
                        desc += " " + lines[j].strip()
                    j += 1

                if j < len(lines):
                    price_line = lines[j]
                    m3 = re.match(
                        rf"^\s*(?P<ship>\d+)\s+(?P<bo>\d+)\s+"
                        rf"(?P<unit>{money_re})\s+(?P<msrp>{money_re})\s+(?P<total>{money_re})\s*$",
                        price_line,
                        flags=re.I,
                    )

                    if m3:
                        marcone_rows.append({
                            "PART #": m2.group("pn").strip().upper(),
                            "DESCR.": desc.strip(),
                            "QTY": int(m3.group("ship") or 0),
                            "UNIT COST": float(m3.group("unit").replace("$", "").replace(",", "")),
                            "SUPPLIER": "Marcone",
                        })
                        i = j + 1
                        continue

            i += 1

        if marcone_rows:
            df_marcone = pd.DataFrame(marcone_rows)
            log(f"[PDF-MARCONE-TEXT] parsed rows={len(df_marcone)}")
            return df_marcone

    except Exception as e:
        log(f"[PDF-MARCONE-TEXT] failed: {e}")

    if frames:
        out = pd.concat(frames, ignore_index=True)
        log(f"[PDF] text tables found, shape={out.shape}")
        return out

    # ---------- B) OCR ----------
    if not try_ocr:
        log("[OCR] try_ocr=False â†’ skipping OCR")
        return pd.DataFrame()

    from pdf2image import convert_from_path
    import pytesseract

    poppler_bin = current_app.config.get("POPPLER_BIN") or getattr(
        Config, "POPPLER_BIN", r"C:\Program Files\poppler\bin"
    )
    tess_exe = current_app.config.get("TESSERACT_EXE") or getattr(
        Config, "TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    pytesseract.pytesseract.tesseract_cmd = tess_exe

    try:
        images = convert_from_path(path, dpi=400, poppler_path=poppler_bin)
        log(f"[OCR] pages={len(images)} poppler_bin={poppler_bin}")
    except Exception as e:
        log(f"[OCR] convert_from_path failed: {e}")
        # Ð²ÐµÑ€Ð½Ñ‘Ð¼ ÑÐ¿ÐµÑ†-Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ñƒ, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð² Ð¿Ñ€ÐµÐ²ÑŒÑŽ Ð²Ð¸Ð´Ð½Ð¾ Ð±Ñ‹Ð»Ð¾ Ð¿Ñ€Ð¸Ñ‡Ð¸Ð½Ñƒ
        return pd.DataFrame({"error": [f"OCR init failed: {e}"]})

    tesseract_cfg = r"--oem 3 --psm 6"
    lines: list[str] = []
    for idx, img in enumerate(images, start=1):
        try:
            text = pytesseract.image_to_string(img, lang="eng", config=tesseract_cfg)
        except Exception as e:
            log(f"[OCR] page {idx} failed: {e}")
            continue
        for ln in text.splitlines():
            s = (ln or "").strip()
            if s:
                lines.append(s)

    # Dump raw OCR text (ÑƒÐ´Ð¾Ð±Ð½Ð¾ Ð¿Ñ€Ð¾Ð²ÐµÑ€ÑÑ‚ÑŒ Ð³Ð»Ð°Ð·Ð°Ð¼Ð¸)
    dump_path = os.path.splitext(path)[0] + ".ocr.txt"
    try:
        with open(dump_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        log(f"[OCR] lines={len(lines)} dump={dump_path}")
    except Exception:
        pass

    # ---- C) Try parsing Marcone-style rows
    base = os.path.basename(path).lower()
    supplier_guess = "Marcone" if "marcone" in base else ("ReliableParts" if "reliable" in base else "")

    money = r"\$[\d,]+\.\d{2}"
    pat_marcone = re.compile(
        rf"""
        ^\s*
        (?P<qty>\d+)\s+                      # qty
        (?P<pn>[A-Za-z0-9\-\/\.]+)\s+        # part number
        (?P<descr>.+?)\s+                    # description
        (?P<unit>{money})\s+                 # unit price
        (?:{money}\s+)?                      # optional MSRP/total
        (?P<price>{money})\s+                # total (ignored)
        (?P<bo>\d+)\s+(?P<ship>\d+)          # backorder / shipped (ignored)
        \s*$""",
        re.VERBOSE,
    )

    rows = []
    for ln in lines:
        m = pat_marcone.match(ln)
        if not m:
            continue
        rows.append({
            "PART #": m.group("pn").strip(),
            "DESCR.": m.group("descr").strip(),
            "QTY": int(m.group("qty")),
            "UNIT COST": float(m.group("unit").replace("$", "").replace(",", "")),
            "SUPPLIER": supplier_guess or "Marcone",
        })

    if rows:
        df = pd.DataFrame(rows)
        for c in ["PART #", "DESCR.", "SUPPLIER"]:
            df[c] = df[c].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
        log(f"[OCR-MARCONE] parsed rows={len(df)}")
        return df

    # ---- D) Generic heuristic: "<qty> <pn> <descr...> <price$>" Ð˜Ð›Ð˜ "<pn> <descr...> <qty> <price$>"
    pat1 = re.compile(rf"^\s*(?P<qty>\d+)\s+(?P<pn>[A-Za-z0-9\-\/\.]+)\s+(?P<descr>.+?)\s+(?P<unit>{money})\s*$")
    pat2 = re.compile(rf"^\s*(?P<pn>[A-Za-z0-9\-\/\.]+)\s+(?P<descr>.+?)\s+(?P<qty>\d+)\s+(?P<unit>{money})\s*$")

    rows = []
    for ln in lines:
        m = pat1.match(ln) or pat2.match(ln)
        if not m:
            continue
        qty = int(m.group("qty"))
        pn = m.group("pn").strip()
        descr = m.group("descr").strip()
        unit = float(m.group("unit").replace("$", "").replace(",", ""))
        rows.append({
            "PART #": pn,
            "DESCR.": descr,
            "QTY": qty,
            "UNIT COST": unit,
            "SUPPLIER": supplier_guess or "OCR",
        })

    if rows:
        df = pd.DataFrame(rows)
        for c in ["PART #", "DESCR.", "SUPPLIER"]:
            df[c] = df[c].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
        log(f"[OCR-GENERIC] parsed rows={len(df)}")
        return df

    # ---- E) Last resort: show raw text so preview is not empty
    if lines:
        log("[OCR] fallback to raw text table")
        return pd.DataFrame({"text": lines})

    log("[OCR] no lines recognized")
    return pd.DataFrame()

def _settings_path():
    return os.path.join(current_app.instance_path, "app_settings.json")

def get_setting(key, default=None):
    try:
        with open(_settings_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    return data.get(key, default)

def set_setting(key, value):
    p = _settings_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    data[key] = value
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _recompute_batch_consumption(batch: "IssuedBatch") -> None:
    """
    Ð£ÑÑ‚Ð°Ð½Ð°Ð²Ð»Ð¸Ð²Ð°ÐµÑ‚ batch.consumed_flag = True, ÐµÑÐ»Ð¸ Ð²ÑÐµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð² Ð±Ð°Ñ‚Ñ‡Ðµ Ð¿Ð¾Ð»Ð½Ð¾ÑÑ‚ÑŒÑŽ ÑÐ¿Ð¸ÑÐ°Ð½Ñ‹ (Ð¸Ð»Ð¸ qty<=0),
    Ð¸Ð½Ð°Ñ‡Ðµ False. Ð¢Ð°ÐºÐ¶Ðµ Ð¾Ð±Ð½Ð¾Ð²Ð»ÑÐµÑ‚ consumed_at/by Ð¿Ð¾ Ð¿Ð¾ÑÐ»ÐµÐ´Ð½ÐµÐ¼Ñƒ Ð´ÐµÐ¹ÑÑ‚Ð²Ð¸ÑŽ.
    """
    if not batch:
        return
    # Ð¡Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼ ÑÑƒÐ¼Ð¼Ñƒ Ð¿Ð¾Ð·Ð¸Ñ‚Ð¸Ð²Ð½Ñ‹Ñ… qty Ð¸ ÑÑƒÐ¼Ð¼Ñƒ consumed Ð¿Ð¾ Ð²ÑÐµÐ¼ ÑÑ‚Ñ€Ð¾ÐºÐ°Ð¼
    total_qty = 0
    total_used = 0
    last_when = None
    last_who  = None

    for it in (batch.parts or []):
        q = int(it.quantity or 0)
        used = int(it.consumed_qty or 0)
        if q > 0:
            total_qty  += q
            total_used += min(q, used)
        # Ð²Ð¾Ð·ÑŒÐ¼Ñ‘Ð¼ ÑÐ°Ð¼Ð¾Ðµ Ð¿Ð¾Ð·Ð´Ð½ÐµÐµ consumed_at
        if it.consumed_at and (last_when is None or it.consumed_at > last_when):
            last_when = it.consumed_at
            last_who  = it.consumed_by

    fully = (total_qty > 0 and total_used >= total_qty)
    batch.consumed_flag = bool(fully)
    batch.consumed_at   = last_when
    batch.consumed_by   = last_who

@inventory_bp.post("/reports/consume/reset")
@login_required
def unconsume_invoice():
    """
    Ð§Ð°ÑÑ‚Ð¸Ñ‡Ð½Ð¾ ÑÐ½Ð¸Ð¼Ð°ÐµÑ‚ consumed_* Ñƒ Ð²Ñ‹Ð±Ñ€Ð°Ð½Ð½Ñ‹Ñ… ÑÑ‚Ñ€Ð¾Ðº Ð¸Ð½Ð²Ð¾Ð¹ÑÐ°, Ð»Ð¸Ð±Ð¾ Ñƒ Ð²ÑÐµÐ³Ð¾ Ð¸Ð½Ð²Ð¾Ð¹ÑÐ° (Ð¿Ð¾ Ð³Ñ€ÑƒÐ¿Ð¿Ðµ).
    Ð¡Ð½Ð¸Ð¼Ð°ÐµÑ‚ ÐÐ• Ð²ÑÑ‘, Ð° Ñ€Ð¾Ð²Ð½Ð¾ qty_<id> Ð´Ð»Ñ ÐºÐ°Ð¶Ð´Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¸ (ÐºÐ°Ðº Ð¾Ð±Ñ€Ð°Ñ‚Ð½Ð°Ñ Ð¾Ð¿ÐµÑ€Ð°Ñ†Ð¸Ñ Ðº consume_invoice).
    Ð”Ð¾ÑÑ‚ÑƒÐ¿: Ñ‚Ð¾Ð»ÑŒÐºÐ¾ superadmin.
    """
    from flask_login import current_user
    role = (getattr(current_user, "role", "") or "").strip().lower()
    # Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÑÑƒÐ¿ÐµÑ€-Ð°Ð´Ð¼Ð¸Ð½
    if role not in ("superadmin", "user", "delivery"):
        flash("Access denied (unconsume is superadmin only).", "danger")
        return redirect(url_for("inventory.reports_grouped"))

    # from sqlalchemy import func
    from extensions import db
    from models import IssuedPartRecord, IssuedBatch, IssuedConsumptionLog

    form = request.form

    # Ð“Ñ€ÑƒÐ¿Ð¿Ð° (Ð´Ð»Ñ Ñ€ÐµÐ¶Ð¸Ð¼Ð° "Entire invoice")
    issued_to     = (form.get("group_issued_to") or "").strip()
    reference_job = (form.get("group_reference_job") or "").strip()
    issued_by     = (form.get("group_issued_by") or "").strip()
    issue_date_s  = (form.get("group_issue_date") or "").strip()
    location      = (form.get("location") or "").strip()

    invoice_number = form.get("invoice_number", type=int)

    apply_scope = (form.get("apply_scope") or "all").strip().lower()  # all|selected
    selected_ids = [int(x) for x in form.getlist("record_ids[]") if str(x).isdigit()]

    # Ð‘Ð°Ð·Ð¾Ð²Ñ‹Ð¹ Ð·Ð°Ð¿Ñ€Ð¾Ñ
    q = IssuedPartRecord.query

    if invoice_number:
        q = q.filter(IssuedPartRecord.invoice_number == invoice_number)
    else:
        # ÑÑƒÐ¿ÐµÑ€-Ñ‚Ð¾Ñ‡Ð½Ð¾Ðµ ÑÐ¾Ð²Ð¿Ð°Ð´ÐµÐ½Ð¸Ðµ Ð³Ñ€ÑƒÐ¿Ð¿Ñ‹
        q = q.filter(
            IssuedPartRecord.issued_to == issued_to,
            IssuedPartRecord.issued_by == issued_by,
            IssuedPartRecord.reference_job == (reference_job or None),
            func.strftime("%Y-%m-%d %H:%M:%S", IssuedPartRecord.issue_date) == issue_date_s
        )
        if location:
            q = q.filter(func.coalesce(IssuedPartRecord.location, Part.location) == location)

    # Ð¡ÐºÐ¾ÑƒÐ¿: Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð²Ñ‹Ð±Ñ€Ð°Ð½Ð½Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¸Ð»Ð¸ Ð²ÐµÑÑŒ Ð¸Ð½Ð²Ð¾Ð¹Ñ
    rows = q.all()
    if apply_scope == "selected" and selected_ids:
        sel = set(selected_ids)
        rows = [r for r in rows if r.id in sel]

    if not rows:
        flash("No rows matched for unconsume.", "warning")
        return redirect(url_for("inventory.reports_grouped"))

    changed = 0
    touched_batches = set()

    for r in rows:
        # Ð¸Ð³Ð½Ð¾Ñ€Ð¸Ñ€ÑƒÐµÐ¼ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ñ‹
        if (r.quantity or 0) <= 0:
            continue

        used = int(r.consumed_qty or 0)
        if used <= 0:
            continue

        # ÑÐºÐ¾Ð»ÑŒÐºÐ¾ ÑÐ½ÑÑ‚ÑŒ â€” Ð°Ð½Ð°Ð»Ð¾Ð³Ð¸Ñ‡Ð½Ð¾ consume_invoice: qty_<id>, Ð¿Ð¾ ÑƒÐ¼Ð¾Ð»Ñ‡Ð°Ð½Ð¸ÑŽ 1
        try:
            dec_qty = int(form.get(f"qty_{r.id}", "1"))
        except Exception:
            dec_qty = 1

        if dec_qty <= 0:
            continue

        # Ð½Ðµ ÑÐ½Ð¸Ð¼Ð°ÐµÐ¼ Ð±Ð¾Ð»ÑŒÑˆÐµ, Ñ‡ÐµÐ¼ ÑƒÐ¶Ðµ ÑÐ¿Ð¸ÑÐ°Ð½Ð¾
        dec_qty = min(dec_qty, used)
        new_used = used - dec_qty

        # Ð¾Ð±Ð½Ð¾Ð²Ð»ÑÐµÐ¼ consumed_* Ð¿Ð¾Ð»Ñ
        r.consumed_qty = new_used if new_used > 0 else None
        # ÐµÑÐ»Ð¸ Ð²ÑÑ‘ ÑÐ½ÑÐ»Ð¸ â€” Ñ‡Ð¸ÑÑ‚Ð¸Ð¼ Ð¼ÐµÑ‚Ð°Ð´Ð°Ð½Ð½Ñ‹Ðµ
        if new_used <= 0:
            r.consumed_flag = False
            r.consumed_at = None
            r.consumed_by = None
            r.consumed_note = None
        else:
            # Ð¿Ñ€Ð¾ÑÑ‚Ð¾ ÑÐ¸Ð½Ñ…Ñ€Ð¾Ð½Ð¸Ð·Ð¸Ñ€ÑƒÐµÐ¼ Ñ„Ð»Ð°Ð³
            r.consumed_flag = (new_used >= int(r.quantity or 0))

        # Ð¿Ñ€Ð°Ð²Ð¸Ð¼ Ð»Ð¾Ð³Ð¸ IssuedConsumptionLog (LIFO â€” Ð¿Ð¾ÑÐ»ÐµÐ´Ð½Ð¸Ðµ ÑÐ¿Ð¸ÑÐ°Ð½Ð¸Ñ ÑÐ½Ð¸Ð¼Ð°ÐµÐ¼ Ð¿ÐµÑ€Ð²Ñ‹Ð¼Ð¸)
        logs = (IssuedConsumptionLog.query
                .filter_by(issued_part_id=r.id)
                .order_by(IssuedConsumptionLog.id.desc())
                .all())

        to_remove = dec_qty
        for log in logs:
            if to_remove <= 0:
                break

            log_qty = int(log.qty or 0)
            if log_qty <= 0:
                continue

            if log_qty <= to_remove:
                # Ð¿Ð¾Ð»Ð½Ð¾ÑÑ‚ÑŒÑŽ ÑƒÐ±Ð¸Ñ€Ð°ÐµÐ¼ Ð»Ð¾Ð³
                to_remove -= log_qty
                db.session.delete(log)
            else:
                # ÑƒÐ¼ÐµÐ½ÑŒÑˆÐ°ÐµÐ¼ qty Ð² Ð»Ð¾Ð³Ðµ
                log.qty = log_qty - to_remove
                to_remove = 0
                db.session.add(log)

        changed += 1
        if r.batch_id:
            touched_batches.add(r.batch_id)
        db.session.add(r)

    # ÐŸÐµÑ€ÐµÑÑ‡Ñ‘Ñ‚ consumed_flag Ð½Ð° Ð±Ð°Ñ‚Ñ‡Ð°Ñ…
    if touched_batches:
        batches = IssuedBatch.query.filter(IssuedBatch.id.in_(list(touched_batches))).all()
        for b in batches:
            # ÐµÑÐ»Ð¸ Ñƒ Ñ‚ÐµÐ±Ñ ÐµÑÑ‚ÑŒ _recompute_batch_consumption(b) â€” Ð¾ÑÑ‚Ð°Ð²Ð»ÑÐµÐ¼
            try:
                _recompute_batch_consumption(b)
            except NameError:
                # ÐµÑÐ»Ð¸ ÐµÐ³Ð¾ Ð½ÐµÑ‚, Ð½Ð¾ ÐµÑÑ‚ÑŒ _sync_batches_consumed_flag â€” Ð¼Ð¾Ð¶Ð½Ð¾ Ð²Ñ‹Ð·Ð²Ð°Ñ‚ÑŒ ÐµÑ‘ Ð²Ð¼ÐµÑÑ‚Ð¾
                pass

    db.session.commit()
    flash(f"Unconsumed {changed} row(s).", "success")
    return redirect(url_for("inventory.reports_grouped"))

@inventory_bp.get("/stock_trace/<int:part_id>", endpoint="stock_trace")
@login_required
def stock_trace(part_id):
    from sqlalchemy import func, case
    from models import Part, GoodsReceipt, GoodsReceiptLine, IssuedPartRecord

    part = db.session.get(Part, part_id)
    if not part:
        flash("Part not found.", "warning")
        return redirect(url_for("inventory.dashboard"))

    pn = (part.part_number or "").strip().upper()

    # ============================================================
    # 1. ALL POSTED RECEIVING LINES FOR THIS PART
    # ============================================================
    receipt_lines = (
        db.session.query(GoodsReceiptLine, GoodsReceipt)
        .join(
            GoodsReceipt,
            GoodsReceipt.id == GoodsReceiptLine.goods_receipt_id,
        )
        .filter(
            func.upper(func.trim(GoodsReceiptLine.part_number)) == pn,
            GoodsReceipt.status == "posted",
        )
        .order_by(
            GoodsReceipt.invoice_date.asc().nullsfirst(),
            GoodsReceipt.id.asc(),
            GoodsReceiptLine.id.asc(),
        )
        .all()
    )

    receipt_line_ids = [
        line.id
        for line, receipt in receipt_lines
        if line.id is not None
    ]

    # ============================================================
    # 2. LINKED ISSUES / RETURNS BY RECEIPT LINE
    #
    # positive quantity = issued out
    # negative quantity = returned
    # ============================================================
    movement_by_line = {}

    if receipt_line_ids:
        movement_rows = (
            db.session.query(
                IssuedPartRecord.source_receipt_line_id,

                func.coalesce(
                    func.sum(
                        case(
                            (
                                IssuedPartRecord.quantity > 0,
                                IssuedPartRecord.quantity,
                            ),
                            else_=0,
                        )
                    ),
                    0,
                ).label("issued_qty"),

                func.coalesce(
                    func.sum(
                        case(
                            (
                                IssuedPartRecord.quantity < 0,
                                -IssuedPartRecord.quantity,
                            ),
                            else_=0,
                        )
                    ),
                    0,
                ).label("returned_qty"),
            )
            .filter(
                IssuedPartRecord.part_id == part.id,
                IssuedPartRecord.source_receipt_line_id.in_(
                    receipt_line_ids
                ),
            )
            .group_by(
                IssuedPartRecord.source_receipt_line_id
            )
            .all()
        )

        for row in movement_rows:
            movement_by_line[row.source_receipt_line_id] = {
                "issued_qty": int(row.issued_qty or 0),
                "returned_qty": int(row.returned_qty or 0),
            }

    # ============================================================
    # 3. BUILD LOT TRACE
    # ============================================================
    lots = []

    total_received = 0
    total_linked_issued = 0
    total_linked_returned = 0
    total_lot_remaining = 0

    for line, receipt in receipt_lines:
        received_qty = int(
            getattr(line, "applied_qty", 0)
            or getattr(line, "quantity", 0)
            or 0
        )

        mv = movement_by_line.get(
            line.id,
            {
                "issued_qty": 0,
                "returned_qty": 0,
            },
        )

        issued_qty = int(mv["issued_qty"])
        returned_qty = int(mv["returned_qty"])

        remaining_qty = (
            received_qty
            - issued_qty
            + returned_qty
        )

        total_received += received_qty
        total_linked_issued += issued_qty
        total_linked_returned += returned_qty
        total_lot_remaining += remaining_qty

        lots.append(
            {
                "line_id": line.id,
                "receipt_id": receipt.id,
                "invoice_number": (
                    receipt.invoice_number or ""
                ).strip(),
                "invoice_date": receipt.invoice_date,
                "supplier": (
                    receipt.supplier_name or ""
                ).strip(),
                "location": (
                    line.location or ""
                ).strip(),
                "received_qty": received_qty,
                "issued_qty": issued_qty,
                "returned_qty": returned_qty,
                "remaining_qty": remaining_qty,
                "unit_cost": float(
                    getattr(
                        line,
                        "actual_unit_cost",
                        None,
                    )
                    or getattr(
                        line,
                        "unit_cost",
                        0.0,
                    )
                    or 0.0
                ),
            }
        )

    # ============================================================
    # 4. UNLINKED MOVEMENTS
    #
    # This is important because STOCK issue currently may have
    # source_receipt_line_id = NULL.
    # ============================================================
    unlinked_records = (
        IssuedPartRecord.query
        .filter(
            IssuedPartRecord.part_id == part.id,
            IssuedPartRecord.source_receipt_line_id.is_(None),
        )
        .order_by(
            IssuedPartRecord.issue_date.desc(),
            IssuedPartRecord.id.desc(),
        )
        .all()
    )

    unlinked_issued_qty = 0
    unlinked_returned_qty = 0

    for rec in unlinked_records:
        qty = int(rec.quantity or 0)

        if qty > 0:
            unlinked_issued_qty += qty
        elif qty < 0:
            unlinked_returned_qty += abs(qty)

    # ============================================================
    # 5. DIFFERENCE / AUDIT STATUS
    # ============================================================
    actual_on_hand = int(part.quantity or 0)

    calculated_from_all_known_movements = (
        total_received
        - total_linked_issued
        - unlinked_issued_qty
        + total_linked_returned
        + unlinked_returned_qty
    )

    difference = (
        actual_on_hand
        - calculated_from_all_known_movements
    )

    return render_template(
        "stock_trace.html",
        part=part,
        lots=lots,
        unlinked_records=unlinked_records,
        total_received=total_received,
        total_linked_issued=total_linked_issued,
        total_linked_returned=total_linked_returned,
        total_lot_remaining=total_lot_remaining,
        unlinked_issued_qty=unlinked_issued_qty,
        unlinked_returned_qty=unlinked_returned_qty,
        calculated_on_hand=calculated_from_all_known_movements,
        actual_on_hand=actual_on_hand,
        difference=difference,
    )

@inventory_bp.post("/reports/consume/log/<int:log_id>/undo")
@login_required
def undo_consumption_log(log_id):
    from flask import request, redirect, url_for, flash
    from flask_login import current_user

    from extensions import db
    from models import IssuedPartRecord, IssuedBatch, IssuedConsumptionLog

    role = (getattr(current_user, "role", "") or "").strip().lower()
    if role not in ("superadmin", "user", "delivery"):
        flash("Access denied.", "danger")
        return redirect(url_for("inventory.reports_grouped"))

    log = IssuedConsumptionLog.query.get_or_404(log_id)
    r = IssuedPartRecord.query.get(log.issued_part_id)

    if not r:
        flash("Issued row not found.", "warning")
        return redirect(url_for("inventory.reports_grouped"))

    log_qty = int(log.qty or 0)
    used = int(r.consumed_qty or 0)

    if log_qty > 0 and used > 0:
        new_used = max(0, used - log_qty)
        r.consumed_qty = new_used if new_used > 0 else None

        if new_used <= 0:
            r.consumed_flag = False
            r.consumed_at = None
            r.consumed_by = None
            r.consumed_note = None
        else:
            r.consumed_flag = (new_used >= int(r.quantity or 0))

        db.session.add(r)

    batch_id = r.batch_id

    db.session.delete(log)

    if batch_id:
        b = IssuedBatch.query.get(batch_id)
        if b:
            try:
                _recompute_batch_consumption(b)
            except NameError:
                pass

    db.session.commit()

    flash("Consumption entry was undone.", "success")

    invoice_number = request.form.get("invoice_number", type=int)
    if invoice_number:
        return redirect(url_for("inventory.reports_grouped", q=invoice_number))

    return redirect(url_for("inventory.reports_grouped"))

# ====== CONSUME (partial usage) ===============================================
@inventory_bp.post("/invoices/consume")
@login_required
def consume_invoice():
    """
    Ð£Ð²ÐµÐ»Ð¸Ñ‡Ð¸Ð²Ð°ÐµÑ‚ consumed_qty Ð¿Ð¾ Ð²Ñ‹Ð±Ñ€Ð°Ð½Ð½Ñ‹Ð¼ ÑÑ‚Ñ€Ð¾ÐºÐ°Ð¼ (Ð¸Ð»Ð¸ Ð¿Ð¾ Ð²ÑÐµÐ¼Ñƒ Ð¸Ð½Ð²Ð¾Ð¹ÑÑƒ â€” Ð¿Ð¾ radio apply_scope).
    Ð˜ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÑ‚ Ð·Ð½Ð°Ñ‡ÐµÐ½Ð¸Ñ qty_<id> Ð¸Ð· Ñ„Ð¾Ñ€Ð¼Ñ‹. ÐÐ¸ÐºÐ¾Ð³Ð´Ð° Ð½Ðµ Ð¿Ñ€ÐµÐ²Ñ‹ÑˆÐ°ÐµÑ‚ Ð¸ÑÑ…Ð¾Ð´Ð½Ñ‹Ð¹ quantity.
    Ð˜Ð³Ð½Ð¾Ñ€Ð¸Ñ€ÑƒÐµÑ‚ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ñ‹ (quantity < 0).
    Ð”Ð¾ÑÑ‚ÑƒÐ¿Ð½Ð¾ Ð´Ð»Ñ admin/superadmin/user.
    """
    from flask_login import current_user
    # from sqlalchemy import func
    from models import IssuedPartRecord, IssuedBatch, IssuedConsumptionLog

    role = (getattr(current_user, "role", "") or "").strip().lower()
    if role not in ("admin", "superadmin", "user", "delivery"):
        flash("Access denied", "danger")
        return redirect(url_for("inventory.reports_grouped"))

    form = request.form

    # ÐºÐ»ÑŽÑ‡Ð¸ Ð³Ñ€ÑƒÐ¿Ð¿Ñ‹ (Ð´Ð»Ñ Ñ€ÐµÐ¶Ð¸Ð¼Ð° 'Entire invoice')
    group_issued_to     = (form.get("group_issued_to") or "").strip()
    group_reference_job = (form.get("group_reference_job") or "").strip()
    group_issued_by     = (form.get("group_issued_by") or "").strip()
    group_issue_date_s  = (form.get("group_issue_date") or "").strip()
    location            = (form.get("location") or "").strip()

    # âš ï¸ Job ÐžÐ‘Ð¯Ð—ÐÐ¢Ð•Ð›Ð•Ð
    job_ref_raw = (form.get("job_ref") or "").strip()
    if not job_ref_raw:
        flash("Job number is required to mark parts as consumed.", "warning")
        return redirect(url_for("inventory.reports_grouped"))
    job_ref = job_ref_raw

    # Ñ€Ð°Ð´Ð¸Ð¾ÐºÐ½Ð¾Ð¿ÐºÐ° Ð¾Ð±Ð»Ð°ÑÑ‚Ð¸: all | selected
    apply_scope = (form.get("apply_scope") or "all").strip().lower()
    # ÑÐ¿Ð¸ÑÐ¾Ðº Ð²Ñ‹Ð±Ñ€Ð°Ð½Ð½Ñ‹Ñ… Ð·Ð°Ð¿Ð¸ÑÐµÐ¹ Ð´Ð»Ñ Ñ€ÐµÐ¶Ð¸Ð¼Ð° 'selected'
    selected_ids = [int(x) for x in form.getlist("record_ids[]") if str(x).isdigit()]

    # Ð¡Ð¾Ð±Ð¸Ñ€Ð°ÐµÐ¼ ÐºÐ°Ð½Ð´Ð¸Ð´Ð°Ñ‚Ð½Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸
    q = db.session.query(IssuedPartRecord).options(
        db.joinedload(IssuedPartRecord.part),
        db.joinedload(IssuedPartRecord.batch),
    )

    if apply_scope == "selected" and selected_ids:
        q = q.filter(IssuedPartRecord.id.in_(selected_ids))
    else:
        # Entire invoice (legacy-Ð³Ñ€ÑƒÐ¿Ð¿Ð° Ð¿Ð¾ ÐºÐ»ÑŽÑ‡Ð°Ð¼)
        try:
            grp_dt = datetime.strptime(group_issue_date_s, "%Y-%m-%d %H:%M:%S")
        except Exception:
            grp_dt = None

        if grp_dt is None:
            flash("Invalid group date for invoice consume.", "warning")
            return redirect(url_for("inventory.reports_grouped"))

        q = q.filter(
            func.trim(IssuedPartRecord.issued_to) == group_issued_to,
            func.trim(IssuedPartRecord.issued_by) == group_issued_by,
            func.date(IssuedPartRecord.issue_date) == grp_dt.date(),
        )
        # reference_job Ð¼Ð¾Ð¶ÐµÑ‚ Ð±Ñ‹Ñ‚ÑŒ Ð¿ÑƒÑÑ‚Ñ‹Ð¼
        if group_reference_job:
            q = q.filter(func.trim(IssuedPartRecord.reference_job) == group_reference_job)
        else:
            q = q.filter(func.coalesce(IssuedPartRecord.reference_job, "") == "")

        # Ð•ÑÐ»Ð¸ Ð² ÐºÐ°Ñ€Ñ‚Ð¾Ñ‡ÐºÐµ Ð±Ñ‹Ð» location â€” Ð±ÐµÑ€Ñ‘Ð¼ ÐµÐ³Ð¾ ÐºÐ°Ðº scope.
        if location:
            q = q.filter(func.trim(IssuedPartRecord.location) == location)

    rows = q.all()
    if not rows:
        flash("No rows matched for consumption.", "warning")
        return redirect(url_for("inventory.reports_grouped"))

    changed = 0
    now_user = (getattr(current_user, "username", "") or "").strip()

    for r in rows:
        # Ð˜Ð³Ð½Ð¾Ñ€Ð¸Ñ€ÑƒÐµÐ¼ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ñ‹
        if (r.quantity or 0) <= 0:
            continue

        # Ð¡ÐºÐ¾Ð»ÑŒÐºÐ¾ ÑƒÐ²ÐµÐ»Ð¸Ñ‡Ð¸Ñ‚ÑŒ â€” Ð±ÐµÑ€Ñ‘Ð¼ qty_<id> Ð¸Ð· Ñ„Ð¾Ñ€Ð¼Ñ‹, Ð¿Ð¾ ÑƒÐ¼Ð¾Ð»Ñ‡Ð°Ð½Ð¸ÑŽ 1
        try:
            add_qty = int(form.get(f"qty_{r.id}", "1"))
        except Exception:
            add_qty = 1
        if add_qty <= 0:
            continue

        # Ð¾Ð³Ñ€Ð°Ð½Ð¸Ñ‡Ð¸Ð¼ Ð¿Ð¾ Ð¾ÑÑ‚Ð°Ð²ÑˆÐµÐ¼ÑƒÑÑ
        q_total = int(r.quantity or 0)
        used    = int(r.consumed_qty or 0)
        remain  = max(0, q_total - used)
        if remain <= 0:
            continue

        add_qty = min(add_qty, remain)

        # ÐžÐ±Ð½Ð¾Ð²Ð»ÑÐµÐ¼ Ð°Ð³Ñ€ÐµÐ³Ð°Ñ‚ Ð² IssuedPartRecord
        if r.apply_consume(add_qty, user=now_user, note="consume via reports_grouped"):
            changed += 1
            db.session.add(r)

            # Ð›Ð¾Ð³Ð¸Ñ€ÑƒÐµÐ¼ ÑÑ‚Ð¾ Ñ‡Ð°ÑÑ‚Ð¸Ñ‡Ð½Ð¾Ðµ ÑÐ¿Ð¸ÑÐ°Ð½Ð¸Ðµ Ð² IssuedConsumptionLog
            log = IssuedConsumptionLog(
                issued_part_id=r.id,
                qty=add_qty,
                job_ref=job_ref,
                consumed_by=now_user,
                note="consume via reports_grouped",
            )
            db.session.add(log)

    if changed:
        # ÐŸÐµÑ€ÐµÑÑ‡Ñ‘Ñ‚ consumed_flag Ð½Ð° Ð±Ð°Ñ‚Ñ‡Ð°Ñ… (ÐºÐ°Ðº Ð² unconsume_invoice)
        touched_batches = set()
        for r in rows:
            if r.batch_id:
                touched_batches.add(r.batch_id)

        if touched_batches:
            batches = IssuedBatch.query.filter(
                IssuedBatch.id.in_(list(touched_batches))
            ).all()
            for b in batches:
                _recompute_batch_consumption(b)

        db.session.commit()
        flash(f"Marked consumed on {changed} row(s).", "success")
    else:
        flash("Nothing to consume (all selected rows already fully consumed).", "info")

    return redirect(url_for("inventory.reports_grouped"))

# --- Confirm selected lines / whole invoice ---
@inventory_bp.post("/work_orders/<int:wo_id>/confirm")
@login_required
def wo_confirm_lines(wo_id: int):
    from flask import request, flash, redirect, url_for
    from datetime import datetime
    # from sqlalchemy import func, or_
    from flask_login import current_user
    from extensions import db
    from models import WorkOrder, IssuedPartRecord, IssuedBatch

    wo = db.session.get(WorkOrder, wo_id)
    if not wo:
        flash(f"Work Order #{wo_id} not found.", "danger")
        return redirect(url_for("inventory.wo_list"))

    role = current_role()

    if role == ROLE_ACCOUNTING:
        flash(
            "Accounting access is read-only.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_detail",
                wo_id=wo_id,
            )
        )

    is_admin_like = role in (
        ROLE_ADMIN,
        ROLE_SUPERADMIN,
    )

    # Ð¿Ñ€Ð¾Ð²ÐµÑ€ÐºÐ° Â«ÑÐ²Ð¾Ð¹ Ð»Ð¸ WOÂ» Ð´Ð»Ñ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ°
    if role == "technician":
        me_id = getattr(current_user, "id", None)
        me_name = (current_user.username or "").strip().lower()
        wo_tech_id = getattr(wo, "technician_id", None)
        wo_name = (wo.technician_username or wo.technician_name or "").strip().lower()
        is_my_wo = (
            (wo_tech_id and me_id and wo_tech_id == me_id)
            or (me_name and wo_name and me_name == wo_name)
        )
        if not is_my_wo:
            flash("Access denied", "danger")
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    # Ð°Ð»Ð¸Ð°ÑÑ‹ Ð¸Ð¼ÐµÐ½Ð¸ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ° â€” Ñ‡Ñ‚Ð¾Ð±Ñ‹ ÑÐ¾Ð²Ð¿Ð°Ð»Ð¾ Ñ issued_to
    me_aliases = {
        (current_user.username or "").strip().lower(),
        (wo.technician_username or "").strip().lower(),
        (wo.technician_name or "").strip().lower(),
    }
    me_aliases = {a for a in me_aliases if a}

    tech_display = (current_user.username or "").strip()
    if not tech_display:
        flash("Your account has no username; cannot confirm.", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    canonical_job = (wo.canonical_job or "").strip()

    raw_ids = request.form.getlist("record_ids[]") or request.form.getlist("record_ids")
    sel_ids = [int(x) for x in raw_ids if str(x).isdigit()]
    inv_s = (request.form.get("invoice_number") or "").strip()
    inv_no = int(inv_s) if inv_s.isdigit() else None

    q = db.session.query(IssuedPartRecord).outerjoin(
        IssuedBatch, IssuedBatch.id == IssuedPartRecord.batch_id
    )

    if canonical_job:
        q = q.filter(
            or_(
                func.trim(IssuedPartRecord.reference_job) == canonical_job,
                func.trim(IssuedPartRecord.reference_job).like(f"%{canonical_job}%"),
                func.trim(IssuedBatch.reference_job) == canonical_job,
            )
        )

    if sel_ids:
        q = q.filter(IssuedPartRecord.id.in_(sel_ids))
    elif inv_no is not None:
        q = q.filter(IssuedPartRecord.invoice_number == inv_no)
    else:
        flash("Nothing to confirm (no IDs or invoice number).", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    if not is_admin_like and me_aliases:
        # Ñ‚ÐµÑ…Ð½Ð¸Ðº Ð¿Ð¾Ð´Ñ‚Ð²ÐµÑ€Ð¶Ð´Ð°ÐµÑ‚ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÑÐ²Ð¾Ð¸ ÑÑ‚Ñ€Ð¾ÐºÐ¸ (Ð±ÐµÐ· Ñ€ÐµÐ³Ð¸ÑÑ‚Ñ€Ð°)
        q = q.filter(func.lower(func.trim(IssuedPartRecord.issued_to)).in_(list(me_aliases)))

    rows = q.all()
    if not rows:
        flash("No matching lines found to confirm.", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    now = datetime.utcnow()
    updated = 0
    for r in rows:
        if not getattr(r, "confirmed_by_tech", False):
            r.confirmed_by_tech = True
            r.confirmed_at = now
            r.confirmed_by = tech_display
            updated += 1

    try:
        db.session.commit()
        msg = f"Confirmed {updated} line(s)"
        if inv_no is not None:
            msg += f" in invoice #{inv_no:06d}"
        flash(msg + ("" if updated else " (no changes)."), "success" if updated else "info")
    except Exception as e:
        db.session.rollback()
        flash(f"Database error: {e}", "danger")

    return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

@inventory_bp.get("/api/job_duplicate_check", endpoint="api_job_duplicate_check")
@login_required
def api_job_duplicate_check():
    """
    ÐŸÑ€Ð¾Ð²ÐµÑ€ÑÐµÑ‚, Ð¿ÐµÑ€ÐµÑÐµÐºÐ°ÐµÑ‚ÑÑ Ð»Ð¸ Ð»ÑŽÐ±Ð¾Ð¹ Ð¸Ð· Ð¿ÐµÑ€ÐµÐ´Ð°Ð½Ð½Ñ‹Ñ… job numbers Ñ ÑƒÐ¶Ðµ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÑŽÑ‰Ð¸Ð¼Ð¸ Work Orders.
    ÐŸÐ°Ñ€Ð°Ð¼ÐµÑ‚Ñ€Ñ‹:
      - job_numbers: ÑÑ‚Ñ€Ð¾ÐºÐ° Ñ Ð½Ð¾Ð¼ÐµÑ€Ð°Ð¼Ð¸ Ñ‡ÐµÑ€ÐµÐ· Ð·Ð°Ð¿ÑÑ‚ÑƒÑŽ/Ð¿Ñ€Ð¾Ð±ÐµÐ»/; (Ð½Ð°Ð¿Ñ€Ð¸Ð¼ÐµÑ€ '984891, 989898')
      - current_wo_id (Ð¾Ð¿Ñ†.): id Ñ‚ÐµÐºÑƒÑ‰ÐµÐ¹ WO â€” Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ ÑÑ‡Ð¸Ñ‚Ð°Ñ‚ÑŒ ÐµÑ‘ Ð¶Ðµ Ð´ÑƒÐ±Ð»ÐµÐ¼ Ð¿Ñ€Ð¸ Ñ€ÐµÐ´Ð°ÐºÑ‚Ð¸Ñ€Ð¾Ð²Ð°Ð½Ð¸Ð¸

    ÐžÑ‚Ð²ÐµÑ‚:
      { "duplicate": true, "existing_id": 123, "existing_jobs": "984891, 989898" }
      Ð¸Ð»Ð¸
      { "duplicate": false }
    """
    from flask import request, jsonify
    from flask_login import current_user
    from sqlalchemy import or_
    from models import WorkOrder
    import re

    role = (getattr(current_user, "role", "") or "").strip().lower()
    if role not in ("admin", "superadmin"):
        return jsonify({"duplicate": False})

    raw_jobs = (request.args.get("job_numbers") or "").strip()
    current_wo_id = (request.args.get("current_wo_id") or "").strip()

    def _parse_jobs(raw: str) -> list[str]:
        s = (raw or "").upper()
        parts = re.split(r"[,\s;]+", s)
        cleaned, seen = [], set()
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if p not in seen:
                seen.add(p)
                cleaned.append(p)
        return cleaned

    def _parse_jobs_from_wo(wo: WorkOrder) -> set[str]:
        return set(_parse_jobs(wo.job_numbers or ""))

    jobs_list = _parse_jobs(raw_jobs)
    if not jobs_list:
        return jsonify({"duplicate": False})
    jobs_set = set(jobs_list)

    # Ð£Ð·ÐºÐ¾Ðµ SQL-Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ð¾Ð²Ð°Ð½Ð¸Ðµ Ð¿Ð¾ LIKE, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ Ð³Ñ€ÑƒÐ·Ð¸Ñ‚ÑŒ Ð²ÑÐµ WOs
    like_filters = [WorkOrder.job_numbers.ilike(f"%{j}%") for j in jobs_list]
    q = WorkOrder.query.filter(or_(*like_filters))
    if current_wo_id.isdigit():
        q = q.filter(WorkOrder.id != int(current_wo_id))

    possibles = q.order_by(WorkOrder.created_at.desc()).limit(50).all()

    for wo in possibles:
        exist_set = _parse_jobs_from_wo(wo)
        overlap = sorted(exist_set.intersection(jobs_set))
        if overlap:
            return jsonify({
                "duplicate": True,
                "existing_id": wo.id,
                "existing_jobs": wo.job_numbers or ", ".join(overlap),
            })

    return jsonify({"duplicate": False})

@inventory_bp.get("/work_orders/new", endpoint="wo_new")
@login_required
def wo_new():
    # ERP ACCESS PATCH 05 STEP 2 - WO NEW
    role = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    # Keep the existing technician workflow unchanged.
    # ERP override must not turn a technician into a WO creator.
    if role == "technician":
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Work Orders access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    legacy_create_allowed = (
        role in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.create",
        default_allowed=legacy_create_allowed,
    ):
        flash(
            "Access denied: Create Work Order permission is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.wo_list"))


    # Ð¼Ð¸Ð½Ð¸Ð¼Ð°Ð»ÑŒÐ½Ñ‹Ð¹ "Ð¿ÑƒÑÑ‚Ð¾Ð¹" Ð¾Ð±ÑŠÐµÐºÑ‚, Ñ‡Ñ‚Ð¾Ð±Ñ‹ ÑˆÐ°Ð±Ð»Ð¾Ð½ Ð¼Ð¾Ð³ Ð¾Ñ‚Ñ€Ð¸ÑÐ¾Ð²Ð°Ñ‚ÑŒ Ð¿Ð¾Ð»Ñ
    class _WO:
        id = None
        technician_id = None
        technician_name = ""
        brand = ""
        model = ""
        serial = ""
        job_numbers = ""
        job_type = "BASE"
        delivery_fee = 0.0
        markup_percent = 0.0
        status = "search_ordered"
        note = ""

    wo = _WO()

    technicians = _query_technicians()
    recent_suppliers = session.get("recent_suppliers", []) or []

    # Ð¾Ð´Ð¸Ð½ Ð¿ÑƒÑÑ‚Ð¾Ð¹ unit Ñ Ð¾Ð´Ð½Ð¾Ð¹ Ð¿ÑƒÑÑ‚Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¾Ð¹ parts Ð´Ð»Ñ Ñ„Ð¾Ñ€Ð¼Ñ‹
    units = [{
        "brand":  "",
        "model":  "",
        "serial": "",
        "rows": [{
            "id": None,
            "part_number": "",
            "part_name": "",
            "quantity": 1,
            "alt_numbers": "",
            "warehouse": "",
            "supplier": "",
            "backorder_flag": False,
            "line_status": "search_ordered",
            "unit_cost": 0.0,
        }],
    }]

    return render_template(
        "wo_form_units.html",
        wo=wo,
        units=units,
        recent_suppliers=recent_suppliers,
        readonly=False,
        technicians=technicians,
        selected_tech_id=None,
        selected_tech_username=None,
    )

@inventory_bp.get("/api/technicians")
@login_required
def api_technicians():
    from models import WorkOrder
    q = (request.args.get("q") or "").strip().upper()

    qry = (db.session.query(WorkOrder.technician_name)
           .filter(WorkOrder.technician_name.isnot(None),
                   WorkOrder.technician_name != ""))

    if q:
        qry = qry.filter(db.func.upper(WorkOrder.technician_name).like(q + "%"))

    names = sorted({(r[0] or "").strip().upper() for r in qry.limit(25).all() if r[0]})
    return jsonify({"items": names}), 200


@inventory_bp.get("/debug/db")
@login_required
def debug_db():
    import sqlite3, json, os
    from flask import jsonify, current_app
    dbp = os.path.join(current_app.instance_path, "inventory.db")
    dbp = os.path.normpath(dbp)
    views = []
    try:
        with sqlite3.connect(dbp) as con:
            views = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('view','table')").fetchall()]
    except Exception as e:
        return jsonify({"db_path": dbp, "error": str(e)})
    return jsonify({"db_path": dbp, "objects": views})



@inventory_bp.get("/search")
@login_required
def search():
    q = (request.args.get("q") or "").strip()
    status = (request.args.get("status") or "").strip()
    supplier = (request.args.get("supplier") or "").strip()
    scope = (request.args.get("scope") or "global").strip()
    wo_id = request.args.get("wo_id", type=int)
    limit = min(max(request.args.get("limit", type=int) or 50, 1), 200)
    offset = max(0, request.args.get("offset", type=int) or 0)

    if scope == "order" and not wo_id:
        abort(400, "wo_id required when scope=order")

    crit = _parse_q(q)
    where, params = [], {"limit":limit, "offset":offset}

    if scope == "order": where.append("wo_id=:wo_id"); params["wo_id"]=wo_id
    if status:           where.append("status=:status"); params["status"]=status
    if supplier:         where.append("supplier=:supplier COLLATE NOCASE"); params["supplier"]=supplier

    if crit["type"]=="text" and crit["value"]:
        params["v"]=f"%{crit['value']}%"
        where.append("(pn LIKE :v OR part_name LIKE :v OR brand LIKE :v OR model LIKE :v OR serial LIKE :v)")
    elif crit["type"]=="pn":
        params["pn"]=crit["value"].replace("-","").upper()+"%"
        where.append("UPPER(REPLACE(pn,'-','')) LIKE :pn")
    elif crit["type"] in {"brand","model","serial"}:
        params["v"]=f"%{crit['value']}%"; where.append(f"{crit['type']} LIKE :v")
    elif crit["type"] in {"wo","job"}:
        try: params["qwo"]=int(crit["value"]); where.append("wo_id=:qwo")
        except ValueError: pass

    where_sql=" WHERE "+ " AND ".join(where) if where else ""
    sql=f"""
      SELECT id, wo_id, pn, part_name, brand, model, serial,
             qty_needed, qty_issued, to_issue, unit_cost,
             on_hand, ordered_qty, eta, location, supplier, status
      FROM v_work_order_parts_dto
      {where_sql}
      ORDER BY wo_id DESC, brand, model, serial, pn
      LIMIT :limit OFFSET :offset
    """

    with sqlite3.connect(_db_path()) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(sql, params).fetchall()

    return jsonify({"items":[dict(r) for r in rows],
                    "limit":limit,"offset":offset,"scope":scope,"wo_id":wo_id})

@inventory_bp.get("/inventory/search", endpoint="search_alias")
@login_required
def search_alias():
    # Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð¿Ñ€Ð¾ÐºÑÐ¸Ñ€ÑƒÐµÐ¼ Ð½Ð° Ð½Ð¾Ð²Ñ‹Ð¹ Ð¾Ð±Ñ€Ð°Ð±Ð¾Ñ‚Ñ‡Ð¸Ðº, ÑÐ¾Ñ…Ñ€Ð°Ð½ÑÑ query params
    return search()

# --- toggle "Ordered" for a single WorkOrderPart ---
@inventory_bp.post("/work_orders/<int:wo_id>/parts/<int:wop_id>/toggle_ordered", endpoint="wo_toggle_ordered")
@login_required
def wo_toggle_ordered(wo_id: int, wop_id: int):
    from flask import request, flash, redirect, url_for
    from datetime import date
    from extensions import db
    from models import WorkOrderPart, WorkOrder
    from flask_login import current_user

    wop = db.session.get(WorkOrderPart, wop_id)
    if not wop or getattr(wop, "work_order_id", None) != wo_id:
        flash("Part row not found for this Work Order.", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    wo = db.session.get(WorkOrder, wo_id)
    me   = (getattr(current_user, "username", "") or "").strip().lower()
    role = (getattr(current_user, "role", "") or "").strip().lower()
    tech = (getattr(wo, "technician_name", "") or "").strip().lower()

    # ERP ACCESS PATCH 05 STEP 4A-v2 - WO TOGGLE ORDERED
    # Existing assigned-technician branch (me == tech) is preserved.
    # ERP edit permission replaces only the legacy admin/superadmin branch.
    if not ((
            role != "technician"
            and ErpAccessService.is_allowed(
                current_user,
                "erp.work_orders.access",
                default_allowed=True,
            )
            and ErpAccessService.is_allowed(
                current_user,
                "erp.work_orders.edit",
                default_allowed=(
                    role in ("admin", "superadmin")
                ),
            )
        ) or (me and me == tech)):
        flash("You are not allowed to change ordered status for this WO.", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    new_state = (request.form.get("state") or "0").strip().lower() in ("1","true","on","yes")

    try:
        # sync Ñ„Ð»Ð°Ð³Ð¸/ÑÑ‚Ð°Ñ‚ÑƒÑÑ‹
        if hasattr(wop, "ordered_flag"):
            wop.ordered_flag = bool(new_state)
        if hasattr(wop, "status"):
            wop.status = "ordered" if new_state else "search_ordered"
        if hasattr(wop, "line_status"):
            wop.line_status = "ordered" if new_state else "search_ordered"

        # Ð´Ð°Ñ‚Ð°:
        if hasattr(wop, "ordered_date"):
            if new_state:
                # ÐµÑÐ»Ð¸ Ð´Ð°Ñ‚Ñ‹ Ð½ÐµÑ‚ â€” Ð¿Ð¾ÑÑ‚Ð°Ð²Ð¸Ð¼ ÑÐµÐ³Ð¾Ð´Ð½Ñ; ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ â€” Ð½Ðµ Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼
                if not wop.ordered_date:
                    wop.ordered_date = date.today()
            else:
                # ÑÐ½ÑÑ‚Ð¸Ðµ Ñ‡ÐµÐºÐ±Ð¾ÐºÑÐ° â€” Ñ‡Ð¸ÑÑ‚Ð¸Ð¼ Ð´Ð°Ñ‚Ñƒ
                wop.ordered_date = None

        db.session.commit()
        flash(("Ordered set" if new_state else "Ordered cleared") + " for the part.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"Failed to update: {e}", "danger")

    return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

def _auto_assign_invoice_for_wo(wo, current_user):
    """
    ÐÐ°Ñ…Ð¾Ð´Ð¸Ñ‚ Â«ÑÐ²ÐµÐ¶Ð¸ÐµÂ» ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð²Ñ‹Ð´Ð°Ñ‡Ð¸ Ð´Ð»Ñ ÑÑ‚Ð¾Ð³Ð¾ WO Ð±ÐµÐ· invoice_number/batch
    Ð¸ Ð³Ñ€ÑƒÐ¿Ð¿Ð°Ð¼Ð¸ Ð¿Ñ€Ð¸ÑÐ²Ð°Ð¸Ð²Ð°ÐµÑ‚ Ð¸Ð¼ Ð½Ð¾Ð¼ÐµÑ€ Ñ‡ÐµÑ€ÐµÐ· _create_batch_for_records(...).
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚: ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾ ÑÐ¾Ð·Ð´Ð°Ð½Ð½Ñ‹Ñ… Ð±Ð°Ñ‚Ñ‡ÐµÐ¹.
    """
    from extensions import db
    from models import IssuedPartRecord

    canon = (wo.canonical_job or "").strip()
    if not canon:
        return 0

    # ÐÐ¾Ñ€Ð¼Ð°Ð»Ð¸Ð·ÑƒÐµÐ¼ Ð¸Ð¼Ñ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ° (ÐºÑƒÐ´Ð° Ð²Ñ‹Ð´Ð°Ð²Ð°Ð»Ð¸)
    issued_to = (wo.technician_username or wo.technician_name or "").strip()
    if not issued_to:
        return 0

    # ÐŸÐ¾Ð´ÑÐºÐ¾Ð¿ Â«ÑÐ²ÐµÐ¶ÐµÑÑ‚Ð¸Â»: Ð·Ð° Ð¿Ð¾ÑÐ»ÐµÐ´Ð½Ð¸Ð¹ Ð´ÐµÐ½ÑŒ (Ð¼Ð¾Ð¶Ð½Ð¾ ÑÑƒÐ·Ð¸Ñ‚ÑŒ Ð´Ð¾ ÑÐµÐ³Ð¾Ð´Ð½ÑÑˆÐ½ÐµÐ¹ Ð´Ð°Ñ‚Ñ‹)
    now = datetime.utcnow()
    start = datetime.combine(now.date(), _time.min)
    end   = datetime.combine(now.date(), _time.max)

    # ÐšÐ°Ð½Ð´Ð¸Ð´Ð°Ñ‚Ñ‹: ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¿Ð¾ ÑÑ‚Ð¾Ð¼Ñƒ Ñ€ÐµÑ„Ñƒ, Ð±ÐµÐ· Ð½Ð¾Ð¼ÐµÑ€Ð° Ð¸ Ð±ÐµÐ· Ð±Ð°Ñ‚Ñ‡Ð°, Ð·Ð° ÑÐµÐ³Ð¾Ð´Ð½Ñ
    q = (
        db.session.query(IssuedPartRecord)
        .filter(
            or_(
                func.trim(IssuedPartRecord.reference_job) == canon,
                func.trim(IssuedPartRecord.reference_job).like(f"%{canon}%"),
            ),
            or_(IssuedPartRecord.invoice_number.is_(None),
                IssuedPartRecord.invoice_number == 0),
            IssuedPartRecord.batch_id.is_(None),
            IssuedPartRecord.issue_date.between(start, end),
        )
        .order_by(IssuedPartRecord.id.asc())
    )
    cand = q.all()
    if not cand:
        return 0

    # Ð¤Ð¸Ð»ÑŒÑ‚Ñ€ÑƒÐµÐ¼ Ñ€ÐµÐ°Ð»ÑŒÐ½Ð¾ Â«Ð½Ð°ÑˆÐ¸Â» ÑÑ‚Ñ€Ð¾ÐºÐ¸ (Ð½Ð° ÑÐ»ÑƒÑ‡Ð°Ð¹ Ð¾Ð±Ñ‰Ð¸Ñ… Ñ€ÐµÑ„Ð¾Ð²)
    # Ð§Ð°Ñ‰Ðµ Ð²ÑÐµÐ³Ð¾ issued_to ÑÐ¾Ð²Ð¿Ð°Ð´Ð°ÐµÑ‚ Ñ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ¾Ð¼ WO:
    same_to = [r for r in cand if (r.issued_to or "").strip().lower() == issued_to.strip().lower()]
    if not same_to:
        # ÐµÑÐ»Ð¸ Ð½Ð¸Ñ‡ÐµÐ³Ð¾ Ð½Ðµ Ð½Ð°ÑˆÐ»Ð¸ Ð¿Ð¾ issued_to â€” Ð½Ðµ Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼ (Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ ÑÑ…Ð²Ð°Ñ‚Ð¸Ñ‚ÑŒ Ñ‡ÑƒÐ¶Ð¸Ðµ)
        return 0

    # Ð“Ñ€ÑƒÐ¿Ð¿Ð¸Ñ€Ð¾Ð²ÐºÐ° Ð¿Ð¾ (issued_to, issued_by, reference_job, Ð´Ð°Ñ‚Ð°)
    def _key(r):
        d = r.issue_date.date() if r.issue_date else now.date()
        return (
            (r.issued_to or issued_to).strip(),
            (r.issued_by or (getattr(current_user, "username", "") or "system")).strip(),
            (r.reference_job or canon).strip(),
            d,
            (r.location or None),
        )

    groups = {}
    for r in same_to:
        groups.setdefault(_key(r), []).append(r)

    created = 0
    for (issued_to_k, issued_by_k, ref_k, day_k, location_k), records in groups.items():
        try:
            issue_dt = datetime.combine(day_k, _time.min)
            _create_batch_for_records(
                records=records,
                issued_to=issued_to_k,
                issued_by=issued_by_k or "system",
                reference_job=ref_k,
                issue_date=issue_dt,
                location=location_k,
            )
            created += 1
        except Exception:
            db.session.rollback()
            continue

    if created:
        from extensions import db
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            created = 0

    return created

# --- helper: build 'batches' payload for wo_detail (adds issued_at_dt) ---
from datetime import datetime

def _serialize_batches_for_wo_detail(db_batches, wo):
    """
    db_batches: iterable IssuedBatch (Ð¸Ð»Ð¸ Ñ‚Ð²Ð¾Ñ ÑÑ‚Ñ€ÑƒÐºÑ‚ÑƒÑ€Ð°), Ñƒ ÐºÐ¾Ñ‚Ð¾Ñ€Ð¾Ð¹ ÐµÑÑ‚ÑŒ:
      - id, technician (Ð¸Ð¼Ñ/username), canonical_ref/reference_job, invoice_number, issued_at
      - items/records: ÑÐ¿Ð¸ÑÐ¾Ðº IssuedPartRecord (Ð¸Ð»Ð¸ ÑÐºÐ²Ð¸Ð²Ð°Ð»ÐµÐ½Ñ‚) Ñ Ð¿Ð¾Ð»ÑÐ¼Ð¸:
          id, part (obj) Ð¸Ð»Ð¸ part_id, quantity, unit_cost_at_issue, issue_date, confirmed
    wo: Ñ‚ÐµÐºÑƒÑ‰Ð¸Ð¹ WorkOrder (Ð´Ð»Ñ Ñ„Ð¾Ð»Ð±ÑÐºÐ¾Ð² Ð½Ð° canonical_job/technician_name)

    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ ÑÐ¿Ð¸ÑÐ¾Ðº ÑÐ»Ð¾Ð²Ð°Ñ€ÐµÐ¹ Ð´Ð»Ñ Jinja:
      keys: is_return, items, total_value, technician, canonical_ref, reference_job,
            invoice_number, issued_at_dt  (+ Ð¾ÑÑ‚Ð°Ð²Ð¸Ð¼ issued_at Ð´Ð»Ñ Ð±ÑÐº-ÑÐ¾Ð²Ð¼ÐµÑÑ‚Ð¸Ð¼Ð¾ÑÑ‚Ð¸)
    """
    result = []
    for b in db_batches:
        # --- Ð±ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ð¾ ÑÐ¾Ð±Ð¸Ñ€Ð°ÐµÐ¼ ÑÐ¿Ð¸ÑÐ¾Ðº Ð·Ð°Ð¿Ð¸ÑÐµÐ¹ (IssuedPartRecord)
        recs = getattr(b, "records", None) or getattr(b, "items", None) or []

        items = []
        total_value = 0.0
        any_confirmed = False
        all_confirmed = True if recs else False
        is_return_batch = False

        # ÐžÐ¿Ñ€ÐµÐ´ÐµÐ»ÑÐµÐ¼ issued_at_dt: Ð¿Ñ€Ð¸Ð¾Ñ€Ð¸Ñ‚ÐµÑ‚ â€” Ð¿Ð¾Ð»Ðµ Ð±Ð°Ñ‚Ñ‡Ð°; Ð¸Ð½Ð°Ñ‡Ðµ Ð¿Ð¾ Ð¿ÐµÑ€Ð²Ð¾Ð¹ Ð·Ð°Ð¿Ð¸ÑÐ¸
        issued_at_dt = getattr(b, "issued_at", None)
        if not issued_at_dt and recs:
            # Ð²Ð¾Ð·ÑŒÐ¼Ñ‘Ð¼ Ð¼Ð¸Ð½Ð¸Ð¼Ð°Ð»ÑŒÐ½ÑƒÑŽ Ð´Ð°Ñ‚Ñƒ Ð·Ð°Ð¿Ð¸ÑÐ¸ ÐºÐ°Ðº Â«Ð²Ñ€ÐµÐ¼Ñ Ð±Ð°Ñ‚Ñ‡Ð°Â»
            issued_at_dt = min((getattr(r, "issue_date", None) for r in recs if getattr(r, "issue_date", None)), default=None)

        # Ð¡Ð¾Ð±Ð¸Ñ€Ð°ÐµÐ¼ Ð°Ð¹Ñ‚ÐµÐ¼Ñ‹
        for r in recs:
            qty = getattr(r, "quantity", 0) or 0
            unit = getattr(r, "unit_cost_at_issue", None)
            name = None
            pn = None

            part_obj = getattr(r, "part", None)
            if part_obj is not None:
                pn = getattr(part_obj, "part_number", None) or getattr(part_obj, "id", None) or getattr(r, "part_id", None)
                name = getattr(part_obj, "name", None) or ""
            else:
                pn = getattr(r, "part_id", None)
                name = ""

            line_val = (unit or 0.0) * qty
            total_value += line_val

            if qty < 0:
                is_return_batch = True

            confirmed = bool(getattr(r, "confirmed", False))
            any_confirmed = any_confirmed or confirmed
            if not confirmed:
                all_confirmed = False

            items.append({
                "id": getattr(r, "id", None),
                "pn": pn or "",
                "name": name or "",
                "qty": qty,
                "unit_price": unit,
                "confirmed": confirmed,
                "negative": qty < 0,
            })

        # Ð¤Ð¾Ð»Ð±ÑÐºÐ¸ Ð¿Ð¾ Ñ‚ÐµÑ…Ð½Ð¸ÐºÑƒ/Ñ€ÐµÑ„ÐµÑ€ÐµÐ½ÑÑƒ
        tech = getattr(b, "technician", None) or getattr(wo, "technician_name", None) or ""
        canonical_ref = getattr(b, "canonical_ref", None) or getattr(b, "reference_job", None) or getattr(wo, "canonical_job", None) or ""
        reference_job = getattr(b, "reference_job", None) or getattr(wo, "canonical_job", None) or ""

        result.append({
            "is_return": is_return_batch,
            "items": items,
            "total_value": float(total_value),
            "technician": tech,
            "canonical_ref": canonical_ref,
            "reference_job": reference_job,
            "invoice_number": getattr(b, "invoice_number", None),

            # ÐºÐ»ÑŽÑ‡ Ð´Ð»Ñ Ð½Ð¾Ð²Ð¾Ð³Ð¾ ÑˆÐ°Ð±Ð»Ð¾Ð½Ð° (Ð±ÑƒÐ´ÐµÑ‚ Ð¾Ñ‚Ñ€ÐµÐ½Ð´ÐµÑ€ÐµÐ½ Ñ‡ÐµÑ€ÐµÐ· |local_dt):
            "issued_at_dt": issued_at_dt,

            # Ð¾ÑÑ‚Ð°Ð²Ð¸Ð¼ ÑÑ‚Ð°Ñ€Ñ‹Ð¹, ÐµÑÐ»Ð¸ Ð³Ð´Ðµ-Ñ‚Ð¾ ÐµÑ‰Ñ‘ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÑ‚ÑÑ:
            "issued_at": getattr(b, "issued_at", None) or (
                issued_at_dt.strftime("%Y-%m-%d %H:%M") if isinstance(issued_at_dt, datetime) else None
            ),
            # Ð´Ð»Ñ ÑÐ¾Ð²Ð¼ÐµÑÑ‚Ð¸Ð¼Ð¾ÑÑ‚Ð¸ Ð¼Ð¾Ð¶Ð½Ð¾ Ð²ÐµÑ€Ð½ÑƒÑ‚ÑŒ Ð¸ Â«issued_byÂ», ÐµÑÐ»Ð¸ Ð½ÑƒÐ¶Ð½Ð¾ Ð² legacy-Ð¿ÐµÑ‡Ð°Ñ‚ÑÑ…
            "issued_by": getattr(b, "issued_by", None),
        })
    return result

@inventory_bp.get("/api/work_orders/<int:wo_id>/stamp", endpoint="api_work_order_stamp")
@login_required
def api_work_order_stamp(wo_id):
    from flask import jsonify
    from flask_login import current_user
    from extensions import db
    from models import WorkOrder

    wo = db.session.query(WorkOrder).get(wo_id)
    if not wo:
        return jsonify({"ok": False, "error": "NOT_FOUND"}), 404

    role_raw = (getattr(current_user, "role", "") or "").strip().lower()
    me_id = getattr(current_user, "id", None)
    me_name = (getattr(current_user, "username", "") or "").strip().lower()

    wo_tech_id = getattr(wo, "technician_id", None)
    wo_tech_name = (wo.technician_username or wo.technician_name or "").strip().lower()

    is_admin_like = role_raw in ("admin", "superadmin")
    is_technician = role_raw in ("technician", "tech")
    is_user = (role_raw in ("user", "delivery"))

    is_my_wo = False
    if wo_tech_id and me_id and wo_tech_id == me_id:
        is_my_wo = True
    elif wo_tech_name and me_name and wo_tech_name == me_name:
        is_my_wo = True

    if is_technician and not is_my_wo:
        return jsonify({"ok": False, "error": "FORBIDDEN"}), 403

    can_view = is_admin_like or is_my_wo or is_user
    if not can_view:
        return jsonify({"ok": False, "error": "FORBIDDEN"}), 403

    return jsonify({
        "ok": True,
        "wo_id": wo.id,
        "updated_at": wo.updated_at.isoformat() if wo.updated_at else None,
    })

# --- Work Order details ---

# === APPLIANCE HISTORY API ===
@inventory_bp.get("/api/appliance-history", endpoint="appliance_history_api")
@login_required
def appliance_history_api():
    """
    Return previous Work Orders for the same physical appliance.

    Identity rule:
        normalized Serial # is the primary key for matching.

    Model is returned for visual verification only.
    We intentionally DO NOT search by model alone because many different
    appliances can share the same model number.
    """
    from flask import request, jsonify, url_for
    from sqlalchemy import func
    from sqlalchemy.orm import selectinload
    from extensions import db
    from models import WorkOrder, WorkUnit

    serial_raw = (request.args.get("serial") or "").strip()
    exclude_wo = request.args.get("exclude_wo", type=int)

    # Normalize exactly as comparison value:
    # trim outer whitespace + case insensitive.
    serial_norm = serial_raw.upper()

    invalid_serials = {
        "",
        "*",
        "-",
        "--",
        "N/A",
        "NA",
        "NONE",
        "UNKNOWN",
        "NO SERIAL",
        "NO SERIAL NUMBER",
        "NOT AVAILABLE",
        "NOT APPLICABLE",
    }

    if serial_norm in invalid_serials:
        return jsonify({
            "ok": True,
            "serial": serial_norm,
            "count": 0,
            "items": [],
            "invalid_serial": True,
        })

    normalized_db_serial = func.upper(
        func.trim(
            func.coalesce(WorkUnit.serial, "")
        )
    )

    q = (
        db.session.query(WorkUnit)
        .join(
            WorkOrder,
            WorkOrder.id == WorkUnit.work_order_id
        )
        .options(
            selectinload(WorkUnit.parts)
        )
        .filter(
            normalized_db_serial == serial_norm
        )
    )

    # Previous service history only:
    # exclude the Work Order currently being viewed/edited.
    if exclude_wo:
        q = q.filter(
            WorkUnit.work_order_id != exclude_wo
        )

    # Limit protects Edit/View from an unexpectedly huge history.
    matched_units = (
        q.order_by(
            WorkUnit.work_order_id.desc()
        )
        .limit(25)
        .all()
    )

    if not matched_units:
        return jsonify({
            "ok": True,
            "serial": serial_norm,
            "count": 0,
            "items": [],
        })

    wo_ids = list({
        int(u.work_order_id)
        for u in matched_units
        if getattr(u, "work_order_id", None)
    })

    work_orders = (
        db.session.query(WorkOrder)
        .filter(WorkOrder.id.in_(wo_ids))
        .all()
    )

    wo_map = {
        int(w.id): w
        for w in work_orders
    }

    items = []

    for unit in matched_units:
        wo = wo_map.get(int(unit.work_order_id))

        if not wo:
            continue

        parts = []

        for p in (getattr(unit, "parts", None) or []):
            pn = (
                getattr(p, "part_number", None)
                or getattr(p, "pn", None)
                or ""
            ).strip()

            part_name = (
                getattr(p, "part_name", None)
                or getattr(p, "name", None)
                or ""
            ).strip()

            qty = getattr(p, "quantity", None)

            if qty is None:
                qty = getattr(p, "qty", None)

            status = (
                getattr(p, "line_status", None)
                or getattr(p, "status", None)
                or ""
            ).strip()

            parts.append({
                "part_number": pn,
                "part_name": part_name,
                "quantity": qty,
                "status": status,
            })

        created_at = getattr(wo, "created_at", None)

        items.append({
            "wo_id": wo.id,
            "url": url_for(
                "inventory.wo_detail",
                wo_id=wo.id
            ),
            "job_numbers": (
                getattr(wo, "job_numbers", "") or ""
            ).strip(),
            "canonical_job": (
                getattr(wo, "canonical_job", "") or ""
            ).strip(),
            "status": (
                getattr(wo, "status", "") or ""
            ).strip(),
            "technician": (
                getattr(wo, "technician_name", "") or ""
            ).strip(),
            "created_at": (
                created_at.strftime("%Y-%m-%d")
                if created_at else ""
            ),
            "brand": (
                getattr(unit, "brand", "") or ""
            ).strip(),
            "model": (
                getattr(unit, "model", "") or ""
            ).strip(),
            "serial": (
                getattr(unit, "serial", "") or ""
            ).strip(),
            "parts": parts,
        })

    return jsonify({
        "ok": True,
        "serial": serial_norm,
        "count": len(items),
        "items": items,
    })



# ============================================================
# WCCR_WO_NOTES_V1
# Inline Work Order Notes - independent, permission controlled
# ============================================================

@inventory_bp.post(
    "/work_orders/<int:wo_id>/notes",
    endpoint="wo_notes_save",
)
@login_required
def wo_notes_save(wo_id):
    import hmac
    import hashlib
    from flask import request, session, abort, redirect, url_for, flash
    from flask_login import current_user
    from sqlalchemy import update, or_
    from extensions import db
    from models import WorkOrder

    role = (getattr(current_user, "role", "") or "").lower().strip()

    # Never grant editing by role alone (except existing
    # ErpAccessService superadmin policy).
    if role not in ("technician", "tech"):
        if not ErpAccessService.is_allowed(
            current_user,
            "erp.work_orders.access",
            default_allowed=True,
        ):
            abort(403)

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.edit_notes",
        default_allowed=False,
    ):
        abort(403)

    wo = db.session.get(WorkOrder, wo_id)
    if wo is None:
        abort(404)

    # Preserve existing technician own-WO restriction.
    if role in ("technician", "tech"):
        me_id = getattr(current_user, "id", None)
        me_name = (
            getattr(current_user, "username", "") or ""
        ).strip().lower()
        tech_id = getattr(wo, "technician_id", None)
        tech_name = (
            getattr(wo, "technician_username", None)
            or getattr(wo, "technician_name", None)
            or ""
        ).strip().lower()

        if not (
            (me_id and tech_id and me_id == tech_id)
            or (me_name and tech_name and me_name == tech_name)
        ):
            abort(403)

    token = request.form.get("wo_notes_csrf", "")
    expected = session.get("wo_notes_csrf", "")

    if not (
        expected
        and token
        and hmac.compare_digest(str(token), str(expected))
    ):
        abort(400, "Invalid Notes security token")

    new_note = (request.form.get("note") or "").strip()
    old_note = request.form.get("original_note", "")

    if len(new_note) > 20000:
        abort(400, "Notes exceed 20000 characters")

    if len(old_note) > 20000:
        abort(400, "Invalid original note")

    actual_old = wo.note or ""

    # Protect against changes since the form was opened.
    if actual_old != old_note:
        flash(
            "Notes were changed by another user. "
            "Reload and review before saving.",
            "warning",
        )
        return redirect(
            url_for("inventory.wo_detail", wo_id=wo_id)
        )

    if new_note == actual_old:
        flash("No changes to Notes.", "info")
        return redirect(
            url_for("inventory.wo_detail", wo_id=wo_id)
        )

    try:
        # Compare-and-swap at database level: only update
        # when the current note still matches the old note.
        result = db.session.execute(
            update(WorkOrder)
            .where(WorkOrder.id == wo_id)
            .where(
                or_(
                    WorkOrder.note == old_note,
                    (
                        WorkOrder.note.is_(None)
                        if old_note == ""
                        else WorkOrder.id == -1
                    ),
                )
            )
            .values(
                note=new_note or None,
                updated_at=datetime.utcnow(),
                updated_by_id=current_user.id,
            )
        )

        if result.rowcount != 1:
            db.session.rollback()
            flash(
                "Notes changed before saving. Reload and retry.",
                "warning",
            )
            return redirect(
                url_for("inventory.wo_detail", wo_id=wo_id)
            )

        _add_wo_audit(
            wo_id,
            "note",
            "Work Order Notes updated",
            meta={
                "field": "note",
                "old_value": actual_old,
                "new_value": new_note,
            },
        )

        db.session.commit()

    except Exception:
        db.session.rollback()
        current_app.logger.exception(
            "WO Notes save failed: WO %s", wo_id
        )
        flash("Unable to save Notes.", "danger")
        return redirect(
            url_for("inventory.wo_detail", wo_id=wo_id)
        )

    flash("Work Order Notes saved.", "success")
    return redirect(
        url_for("inventory.wo_detail", wo_id=wo_id)
    )


@inventory_bp.get("/work_orders/<int:wo_id>", endpoint="wo_detail")
@login_required
def wo_detail(wo_id):
    # WCCR_WO_NOTES_V1 - session-bound form token
    import secrets
    from flask import session
    if "wo_notes_csrf" not in session:
        session["wo_notes_csrf"] = secrets.token_urlsafe(32)

    # ERP ACCESS FIX 05 STEP 1A - WO DETAIL current_user import
    from flask_login import current_user

    # ERP ACCESS PATCH 05 STEP 1A - WO DETAIL ACCESS
    # Technician workflow is intentionally preserved unchanged.
    # Existing own-WO restrictions below remain the source of truth
    # for technicians.
    role_access_low = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    if role_access_low != "technician":
        if not ErpAccessService.is_allowed(
            current_user,
            "erp.work_orders.access",
            default_allowed=True,
        ):
            flash(
                "Access denied: Work Orders access is disabled.",
                "danger",
            )
            return redirect(
                url_for("inventory.dashboard")
            )

    from flask import render_template, flash, redirect, url_for, session
    from sqlalchemy import func, or_, and_, case
    from sqlalchemy.orm import selectinload, joinedload, lazyload
    from flask_login import current_user
    from extensions import db
    from models import WorkOrder, WorkUnit, WorkOrderPart, Part, IssuedPartRecord, IssuedBatch, WorkOrderAudit
    from collections import defaultdict
    import re
    import json
    from datetime import datetime
    # 1) load WO
    wo = (
        db.session.query(WorkOrder)
        .options(
            selectinload(WorkOrder.parts),
            selectinload(WorkOrder.units)
            .selectinload(WorkUnit.parts),
        )
        .filter(WorkOrder.id == wo_id)
        .first()
    )
    if not wo:
        flash(f"Work Order #{wo_id} not found.", "danger")
        return redirect(url_for("inventory.wo_list"))



    # 2) access
    role_raw = current_role()

    me_id = getattr(current_user, "id", None)
    me_name = (
            getattr(current_user, "username", "") or ""
    ).strip().lower()

    wo_tech_id = getattr(wo, "technician_id", None)
    wo_tech_name = (
            wo.technician_username
            or wo.technician_name
            or ""
    ).strip().lower()

    is_admin_like = role_raw in (
        ROLE_ADMIN,
        ROLE_SUPERADMIN,
    )

    is_accounting_user = role_raw == ROLE_ACCOUNTING
    is_technician_user = role_raw in (
        ROLE_TECHNICIAN,
        "tech",
    )
    is_user = role_raw in (ROLE_USER, "delivery")

    is_my_wo = False
    if wo_tech_id and me_id and wo_tech_id == me_id:
        is_my_wo = True
    elif wo_tech_name and me_name and wo_tech_name == me_name:
        is_my_wo = True

    if is_technician_user and not is_my_wo:
        flash("You don't have access to this Work Order.", "danger")
        return redirect(url_for("inventory.wo_list"))

    can_confirm_any = role_raw == ROLE_SUPERADMIN

    can_view_docs = (
            is_admin_like
            or is_accounting_user
            or is_my_wo
            or is_user
    )


    # ------------------------------------------------------------
    # 3b) Activity log (WorkOrderAudit)
    # ------------------------------------------------------------
    audit_rows = (
        db.session.query(
            WorkOrderAudit.id,
            WorkOrderAudit.created_at,
            WorkOrderAudit.action,
            WorkOrderAudit.message,
            WorkOrderAudit.actor_username,
        )
        .filter(WorkOrderAudit.work_order_id == wo.id)
        .order_by(WorkOrderAudit.id.desc())
        .limit(30)
        .all()
    )

    audit_log = []

    for a in (audit_rows or []):
        parsed_json = None
        pretty_message = a.message or ""

        try:
            parsed_json = json.loads(pretty_message)

            if isinstance(parsed_json, list):
                lines = []

                for row in parsed_json:
                    txt = (row or {}).get("text")
                    if txt:
                        lines.append(txt)

                if lines:
                    pretty_message = "\n".join(lines)

        except Exception:
            parsed_json = None

        audit_log.append({
            "id": a.id,
            "ts": a.created_at,
            "action": (a.action or ""),
            "message": pretty_message,
            "message_json": parsed_json,
            "actor": (a.actor_username or "â€”"),
            "meta": "",
        })


    # ------------------------------------------------------------
    # 4) Issued / Batches â€” FIXED (work_order_id + safe fallback)
    # ------------------------------------------------------------
    canon = (wo.canonical_job or "").strip()
    raw_jobs = (getattr(wo, "job_numbers", "") or "").strip()

    job_tokens = []
    for t in re.findall(r"\d+[A-Za-z]?", raw_jobs):
        tt = (t or "").strip().upper()
        if tt:
            job_tokens.append(tt)

    if canon:
        cu = canon.strip().upper()
        if cu and cu not in job_tokens:
            job_tokens.insert(0, cu)

    seen = set()
    job_tokens = [x for x in job_tokens if not (x in seen or seen.add(x))]

    def _token_match(col, tok: str):
        tok = (tok or "").strip().upper()

        if not tok:
            return False

        normalized = func.upper(
            func.trim(
                func.coalesce(col, "")
            )
        )

        return or_(
            normalized == tok,
            normalized.like(f"{tok},%"),
            normalized.like(f"%,{tok}"),
            normalized.like(f"%,{tok},%"),
            normalized.like(f"{tok} %"),
            normalized.like(f"% {tok}"),
            normalized.like(f"% {tok} %"),
        )

    # ------------------------------------------------------------
    # 4) Issued records
    #
    # Ð¡Ð½Ð°Ñ‡Ð°Ð»Ð° Ð±Ñ‹ÑÑ‚Ñ€Ð¾ Ð¿Ð¾Ð»ÑƒÑ‡Ð°ÐµÐ¼ Ð½Ð¾Ð²Ñ‹Ðµ Ð·Ð°Ð¿Ð¸ÑÐ¸ Ñ‡ÐµÑ€ÐµÐ· work_order_id.
    # Legacy-Ð¿Ð¾Ð¸ÑÐº Ð²Ñ‹Ð¿Ð¾Ð»Ð½ÑÐµÐ¼ Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½Ð¾ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð´Ð»Ñ Ð·Ð°Ð¿Ð¸ÑÐµÐ¹,
    # ÐºÐ¾Ñ‚Ð¾Ñ€Ñ‹Ðµ ÐµÑ‰Ñ‘ Ð½Ðµ ÑÐ²ÑÐ·Ð°Ð½Ñ‹ Ð½Ð°Ð¿Ñ€ÑÐ¼ÑƒÑŽ Ñ Work Order.
    # ------------------------------------------------------------

    def _issued_base_query():
        return (
            db.session.query(IssuedPartRecord)
            .options(
                joinedload(IssuedPartRecord.part),
                joinedload(IssuedPartRecord.batch),
            )
            .outerjoin(
                IssuedBatch,
                IssuedBatch.id == IssuedPartRecord.batch_id,
            )
        )

    def _apply_technician_safety(query):
        tech_aliases = set()

        if wo.technician_name:
            tech_aliases.add(
                wo.technician_name.strip().lower()
            )

        if wo.technician_username:
            tech_aliases.add(
                wo.technician_username.strip().lower()
            )

        technician_obj = getattr(wo, "technician", None)

        if technician_obj and getattr(technician_obj, "username", None):
            tech_aliases.add(
                technician_obj.username.strip().lower()
            )

        if technician_obj and getattr(technician_obj, "username", None):
            tech_aliases.add(
                technician_obj.username.strip().lower()
            )

        tech_aliases = {
            value
            for value in tech_aliases
            if value
        }

        if not tech_aliases:
            return query

        issued_to_norm = func.lower(
            func.trim(
                func.coalesce(
                    IssuedPartRecord.issued_to,
                    "",
                )
            )
        )

        ref_norm = func.upper(
            func.trim(
                func.coalesce(
                    IssuedPartRecord.reference_job,
                    "",
                )
            )
        )

        return query.filter(
            or_(
                issued_to_norm.in_(list(tech_aliases)),
                issued_to_norm == "",
                ref_norm.op("GLOB")("STOCK*"),
                ref_norm.op("GLOB")("RETURN*"),
            )
        )

    issued_by_id = []

    # Ð‘Ñ‹ÑÑ‚Ñ€Ñ‹Ð¹ Ð¾ÑÐ½Ð¾Ð²Ð½Ð¾Ð¹ Ð·Ð°Ð¿Ñ€Ð¾Ñ Ð´Ð»Ñ Ð½Ð¾Ð²Ñ‹Ñ… Ð·Ð°Ð¿Ð¸ÑÐµÐ¹.
    if "work_order_id" in IssuedBatch.__table__.c:
        linked_query = (
            _issued_base_query()
            .filter(
                IssuedBatch.work_order_id == wo.id
            )
        )

        linked_query = _apply_technician_safety(
            linked_query
        )

        issued_by_id = (
            linked_query
            .order_by(
                IssuedPartRecord.issue_date.asc(),
                IssuedPartRecord.id.asc(),
            )
            .all()
        )

    # ------------------------------------------------------------
    # Legacy records
    # ------------------------------------------------------------
    legacy_items = []

    token_ors = []

    for tok in job_tokens:
        token_ors.append(
            _token_match(
                IssuedPartRecord.reference_job,
                tok,
            )
        )

        token_ors.append(
            _token_match(
                IssuedBatch.reference_job,
                tok,
            )
        )

    if token_ors:
        legacy_query = _issued_base_query()

        # ÐÐµ Ð¿Ð¾Ð²Ñ‚Ð¾Ñ€ÑÐµÐ¼ Ð·Ð°Ð¿Ð¸ÑÐ¸, ÑƒÐ¶Ðµ ÑÐ²ÑÐ·Ð°Ð½Ð½Ñ‹Ðµ Ñ‡ÐµÑ€ÐµÐ· work_order_id.
        if "work_order_id" in IssuedBatch.__table__.c:
            legacy_query = legacy_query.filter(
                or_(
                    IssuedBatch.id.is_(None),
                    IssuedBatch.work_order_id.is_(None),
                )
            )

        legacy_query = legacy_query.filter(
            or_(*token_ors)
        )

        legacy_query = _apply_technician_safety(
            legacy_query
        )

        legacy_items = (
            legacy_query
            .order_by(
                IssuedPartRecord.issue_date.asc(),
                IssuedPartRecord.id.asc(),
            )
            .all()
        )

    issued_by_record_id = {
        record.id: record
        for record in issued_by_id
    }

    for record in legacy_items:
        issued_by_record_id.setdefault(
            record.id,
            record,
        )

    issued_items = sorted(
        issued_by_record_id.values(),
        key=lambda record: (
            record.issue_date or datetime.min,
            record.id or 0,
        ),
    )

    # ------------------------------------------------------------
    # 4d) Asset Assignments (NEW)
    # ------------------------------------------------------------
    from models import AssetAssignment

    asset_assignments = (
        db.session.query(AssetAssignment)
        .options(
            lazyload("*"),
            joinedload(AssetAssignment.asset),
            joinedload(AssetAssignment.receipt),
        )
        .filter(
            AssetAssignment.work_order_id == wo.id
        )
        .order_by(
            AssetAssignment.assigned_at.asc(),
            AssetAssignment.id.asc(),
        )
        .all()
    )

    # ------------------------------------------------------------
    # 4c) Totals from already loaded issued_items
    # Avoid second heavy aggregate SQL query
    # ------------------------------------------------------------
    issued_total = 0.0
    returned_total = 0.0
    issued_qty = 0
    returned_qty = 0

    for rec in issued_items:
        qty = int(getattr(rec, "quantity", 0) or 0)
        cost = float(
            getattr(rec, "unit_cost_at_issue", 0.0)
            or 0.0
        )

        batch_obj = getattr(rec, "batch", None)

        reference = (
                getattr(batch_obj, "reference_job", None)
                or getattr(rec, "reference_job", None)
                or ""
        ).upper()

        is_return = qty < 0 or "RETURN" in reference

        if is_return:
            returned_qty += abs(qty)
            returned_total += abs(qty) * cost

        elif qty > 0:
            issued_qty += qty
            issued_total += qty * cost

    net_total = issued_total - returned_total
    net_qty = issued_qty - returned_qty

    def _fmt(dt):
        return dt.strftime("%Y-%m-%d %H:%M") if dt else "â€”"

    def _extract(rec):
        return (
            rec.id,
            (getattr(rec.part, "part_number", None) or "").strip().upper(),
            getattr(rec.part, "name", None) or "",
            int(rec.quantity or 0),
            float(rec.unit_cost_at_issue or 0.0),
            bool(getattr(rec, "confirmed_by_tech", False)),
            getattr(rec, "confirmed_by", None) or None,
            _fmt(getattr(rec, "confirmed_at", None)),
        )

    grouped = defaultdict(list)
    for r in issued_items:
        if getattr(r, "batch_id", None):
            key = ("batch", r.batch_id)
        elif getattr(r, "invoice_number", None):
            key = ("inv", r.invoice_number)
        else:
            issue_key = (
                r.issue_date.strftime("%Y%m%d%H%M%S")
                if r.issue_date
                else f"NO_DATE_{r.id or 0}"
            )

            key = (
                "ungrouped",
                f"{issue_key}-{r.issued_to or ''}-{r.reference_job or ''}",
            )
        grouped[key].append(r)

    net_by_pn = defaultdict(int)
    issued_info_by_pn = {}
    batches = []
    for _, recs in grouped.items():
        b = recs[0].batch if recs and getattr(recs[0], "batch", None) else None
        issued_at = (b.issue_date if b else recs[0].issue_date)
        issued_at_str = _fmt(issued_at)
        tech = recs[0].issued_to
        ref = (b.reference_job if b else (recs[0].reference_job or "")) or ""
        report_id = (b.invoice_number if b else recs[0].invoice_number)
        location = getattr(b, "location", None)

        ref_is_return = "RETURN" in ref.upper()

        items = []
        total_value_raw = 0.0
        unconfirmed_count = 0

        for rec in recs:
            rid, pn, name, qty, price, confirmed, who, when_s = _extract(rec)
            if not pn or qty == 0:
                continue
            line_total = qty * price
            info = issued_info_by_pn.get(pn)
            if not info:
                info = {"qty": 0, "value": 0.0}
                issued_info_by_pn[pn] = info
            info["qty"] += qty
            info["value"] += line_total
            total_value_raw += line_total

            is_item_return = ref_is_return or (qty < 0)
            eff_sign = -1 if is_item_return else 1
            net_by_pn[pn] += eff_sign * abs(qty)

            if (not confirmed) and qty > 0:
                unconfirmed_count += 1

            items.append(
                {
                    "id": rid,
                    "pn": pn,
                    "name": name or "â€”",
                    "qty": abs(qty),
                    "unit_price": price,
                    "negative": (line_total < 0) or is_item_return,
                    "confirmed": confirmed,
                    "confirmed_by": who,
                    "confirmed_at": when_s,
                }
            )

        is_group_return = (total_value_raw < 0) or ref_is_return
        all_conf = (unconfirmed_count == 0) and bool(items)
        any_conf = any(it.get("confirmed") for it in items) if items else False

        batches.append(
            {
                "issued_at_dt": issued_at,
                "issued_at": issued_at_str,
                "technician": tech,
                "canonical_ref": canon,
                "reference_job": ref,
                "location": location,
                "report_id": report_id,
                "invoice_number": report_id,
                "is_return": is_group_return,
                "total_value": total_value_raw,
                "items": items,
                "all_confirmed": all_conf,
                "any_confirmed": any_conf,
                "unconfirmed_count": unconfirmed_count,
            }
        )



    invoiced_pns = sorted([pn for pn, net in net_by_pn.items() if net > 0])

    # 5) BLENDED PRICING + INS-ÑÑ‚Ñ€Ð¾ÐºÐ¸
    all_rows = []
    if wo.units:
        for u in wo.units:
            if getattr(u, "parts", None):
                all_rows.extend(u.parts)
    if (not all_rows) and getattr(wo, "parts", None):
        all_rows.extend(wo.parts)

    suppliers = sorted({
        (getattr(row, "supplier", "") or "").strip()
        for row in all_rows
        if (getattr(row, "supplier", "") or "").strip()
    })

    pn_list = sorted({
        (
                getattr(row, "part_number", "")
                or ""
        ).strip().upper()
        for row in all_rows
        if (
                getattr(row, "part_number", "")
                or ""
        ).strip()
    })


    inv_cost_map = {}
    if pn_list:
        part_rows = (
            db.session.query(
                Part.part_number,
                Part.unit_cost,
            )
            .filter(
                Part.part_number.in_(pn_list)
            )
            .all()
        )
        for part_number, unit_cost in part_rows:
            key = (part_number or "").strip().upper()
            if key:
                inv_cost_map[key] = float(unit_cost or 0.0)

    display_parts = []
    grand_total_display = 0.0

    for r in all_rows:
        pn = (getattr(r, "part_number", "") or "").strip().upper()
        qty_planned = int(getattr(r, "quantity", 0) or 0)

        is_ins = bool(getattr(r, "is_insurance_supplied", False))

        ii = issued_info_by_pn.get(pn)
        issued_qty_raw = int(ii["qty"] or 0) if ii else 0
        issued_val_raw = float(ii["value"] or 0.0) if ii else 0.0

        issued_qty_eff = issued_qty_raw if issued_qty_raw > 0 else 0
        issued_val_eff = issued_val_raw if issued_qty_raw > 0 else 0.0

        inv_cost = inv_cost_map.get(pn)
        if inv_cost is None:
            inv_cost = float(getattr(r, "unit_cost", 0.0) or 0.0)

        if qty_planned > 0:
            not_issued_qty = max(0, qty_planned - issued_qty_eff)
            not_issued_val = not_issued_qty * inv_cost
            blended_total_val = issued_val_eff + not_issued_val
            blended_unit_price = blended_total_val / qty_planned
        else:
            blended_total_val = 0.0
            blended_unit_price = 0.0

        # ÑÑ‚Ñ€Ð°Ñ…Ð¾Ð²Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð² ÑÑ‚Ñ€Ð°Ñ…Ð¾Ð²Ð¾Ð¹ Ñ€Ð°Ð±Ð¾Ñ‚Ðµ â€” ÐºÐ»Ð¸ÐµÐ½Ñ‚ = 0$
        if wo.job_type == "INSURANCE" and is_ins:
            blended_total_val = 0.0
            blended_unit_price = 0.0

        grand_total_display += blended_total_val

        raw_oflag = getattr(r, "ordered_flag", None)
        ordered_flag_truthy = raw_oflag not in (None, False, 0, "0", "", "false", "False")
        is_ordered = (
            ordered_flag_truthy
            or (str(getattr(r, "status", "")).strip().lower() == "ordered")
            or (str(getattr(r, "line_status", "")).strip().lower() == "ordered")
        )
        is_invoiced = pn in invoiced_pns

        display_parts.append(
            {
                "item_type": (getattr(r, "item_type", "part") or "part").strip().lower(),
                "part_number": getattr(r, "part_number", "") or "",
                "alt_part_numbers": (
                    getattr(r, "alt_part_numbers", "") or
                    getattr(r, "alt_numbers", "") or
                    getattr(r, "alt_pn", "") or
                    ""
                ),
                "part_name": getattr(r, "part_name", "") or getattr(r, "name", "") or "\u2014",
                "qty": qty_planned,
                "unit_price_display": blended_unit_price,
                "total_display": blended_total_val,
                "supplier": getattr(r, "supplier", "") or "",
                "is_ordered": is_ordered,
                "ordered_date": getattr(r, "ordered_date", None) or getattr(r, "ordered_on", None),
                "eta_date": getattr(r, "eta_date", None),
                "backorder_flag": bool(getattr(r, "backorder_flag", False)),
                "is_invoiced": is_invoiced,
                "is_insurance_supplied": is_ins,

                # âœ… INV# from WorkOrderPart.invoice_number
                "invoice_number": (getattr(r, "invoice_number", "") or "").strip(),
                "inv_ref": (getattr(r, "invoice_number", "") or "").strip(),
            }
        )

    return render_template(
        "wo_detail.html",
        wo=wo,
        display_parts=display_parts,
        grand_total_display=grand_total_display,
        issued_items=issued_items,
        asset_assignments=asset_assignments,
        issued_total=issued_total,
        returned_total=returned_total,
        net_total=net_total,
        issued_qty=issued_qty,
        returned_qty=returned_qty,
        net_qty=net_qty,
        batches=batches,
        suppliers=suppliers,
        invoiced_pns=invoiced_pns,
        is_my_wo=is_my_wo,
        can_confirm=can_confirm_any,
        can_confirm_any=can_confirm_any,
        can_view_docs=can_view_docs,
        current_user=current_user,
        audit_log=audit_log,
    )

import time

_ALERTS_COUNT_CACHE = {
    "value": 0,
    "expires_at": 0.0,
}

_RECEIVING_USER_MAP_CACHE = {
    "expires_at": 0.0,
    "value": {},
}



def _wccr_alert_unique_wo_count():
    from datetime import date, timedelta
    from sqlalchemy import or_, func, case
    from models import WorkOrder, WorkOrderPart, IssuedBatch, IssuedPartRecord

    today = date.today()

    base = (
        db.session.query(WorkOrderPart.work_order_id.label("wo_id"))
        .join(WorkOrder, WorkOrder.id == WorkOrderPart.work_order_id)
        .filter(
            WorkOrder.status.notin_(["done", "cancel_job"]),
            WorkOrderPart.ordered_date.isnot(None),
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,
            or_(
                WorkOrderPart.invoice_number.is_(None),
                WorkOrderPart.invoice_number == "",
            ),
        )
    )

    overdue = base.filter(
        WorkOrderPart.backorder_flag.is_(False),
        WorkOrderPart.ordered_date <= today - timedelta(days=3),
    )

    backorders = base.filter(
        WorkOrderPart.backorder_flag.is_(True),
        WorkOrderPart.ordered_date <= today - timedelta(days=14),
    )

    eta = (
        db.session.query(WorkOrderPart.work_order_id.label("wo_id"))
        .join(WorkOrder, WorkOrder.id == WorkOrderPart.work_order_id)
        .filter(
            WorkOrder.status == "ordered",
            WorkOrderPart.ordered_date.isnot(None),
            WorkOrderPart.eta_date.isnot(None),
            WorkOrderPart.eta_date < today,
            WorkOrderPart.invoice_number.is_(None),
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,
        )
    )

    ready = (
        db.session.query(WorkOrder.id.label("wo_id"))
        .join(WorkOrderPart, WorkOrderPart.work_order_id == WorkOrder.id)
        .filter(
            WorkOrder.status == "ordered",
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,
        )
        .group_by(WorkOrder.id)
        .having(
            func.sum(
                case(
                    (
                        or_(
                            WorkOrderPart.invoice_number.is_(None),
                            WorkOrderPart.invoice_number == "",
                        ),
                        1,
                    ),
                    else_=0,
                )
            ) == 0
        )
    )

    pending = (
        db.session.query(IssuedBatch.work_order_id.label("wo_id"))
        .join(WorkOrder, WorkOrder.id == IssuedBatch.work_order_id)
        .join(IssuedPartRecord, IssuedPartRecord.batch_id == IssuedBatch.id)
        .filter(
            WorkOrder.status != "cancel_job",
            IssuedBatch.issue_date <= today - timedelta(days=3),
        )
        .group_by(IssuedBatch.id, IssuedBatch.work_order_id)
        .having(
            func.sum(
                case(
                    (IssuedPartRecord.confirmed_by_tech == False, 1),
                    else_=0,
                )
            ) > 0
        )
    )

    combined = overdue.union(
        backorders, eta, ready, pending
    ).subquery()

    return int(
        db.session.query(
            func.count(func.distinct(combined.c.wo_id))
        ).scalar() or 0
    )


@inventory_bp.app_context_processor
def inject_alerts_count():
    # ERP ACCESS ALERTS STEP 1 - BADGE
    if not getattr(current_user, "is_authenticated", False):
        return {
            "alerts_count": 0
        }

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.alerts.access",
        default_allowed=True,
    ):
        return {
            "alerts_count": 0
        }

    """
    Alert badge Ð´Ð»Ñ Ð²ÐµÑ€Ñ…Ð½ÐµÐ³Ð¾ Ð¼ÐµÐ½ÑŽ.

    Ð—Ð½Ð°Ñ‡ÐµÐ½Ð¸Ðµ ÐºÑÑˆÐ¸Ñ€ÑƒÐµÑ‚ÑÑ Ð½Ð° 30 ÑÐµÐºÑƒÐ½Ð´, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð¾Ð´Ð¸Ð½ Ð¸ Ñ‚Ð¾Ñ‚ Ð¶Ðµ COUNT
    Ð½Ðµ Ð²Ñ‹Ð¿Ð¾Ð»Ð½ÑÐ»ÑÑ Ð¿Ñ€Ð¸ ÐºÐ°Ð¶Ð´Ð¾Ð¼ Ð¾Ñ‚ÐºÑ€Ñ‹Ñ‚Ð¸Ð¸ CSS-heavy ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñ‹ Ð¸ ÐºÐ°Ð¶Ð´Ð¾Ð³Ð¾ Ñ€Ð°Ð·Ð´ÐµÐ»Ð°.
    """
    from datetime import date, timedelta
    from sqlalchemy import func
    from models import WorkOrderPart, WorkOrder

    now = time.monotonic()

    if now < _ALERTS_COUNT_CACHE["expires_at"]:
        return {
            "alerts_count": _ALERTS_COUNT_CACHE["value"]
        }

    count = _wccr_alert_unique_wo_count()

    _ALERTS_COUNT_CACHE["value"] = int(count)
    _ALERTS_COUNT_CACHE["expires_at"] = now + 30.0

    return {
        "alerts_count": int(count)
    }


# WCCR_ALERTS_LIVE_COUNTER_V1
@inventory_bp.get("/work_orders/alerts/live-count")
@login_required
def wccr_alerts_live_count_v1():
    from flask import jsonify

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.alerts.access",
        default_allowed=True,
    ):
        return jsonify({"ok": False}), 403

    result = inject_alerts_count()
    return jsonify({
        "ok": True,
        "count": int(result.get("alerts_count", 0))
    })


@inventory_bp.get("/work_orders/alerts", endpoint="wo_alerts")
@login_required
def wo_alerts():
    # ERP ACCESS ALERTS STEP 1 - BACKEND
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.alerts.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Alerts access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from flask import request, render_template
    from datetime import date, timedelta
    from sqlalchemy import or_, func, case
    from models import WorkOrder, WorkOrderPart, WorkUnit, IssuedBatch, IssuedPartRecord

    def _days_int(name, default):
        try:
            v = int(request.args.get(name, default))
            return max(v, 1)
        except Exception:
            return default

    overdue_days = _days_int("overdue_days", 3)
    bo_days = _days_int("bo_days", 14)
    pending_days = _days_int("pending_days", 3)

    today = date.today()
    overdue_cutoff = today - timedelta(days=overdue_days)
    bo_cutoff = today - timedelta(days=bo_days)
    pending_cutoff = today - timedelta(days=pending_days)

    def sort_alert_rows(rows):
        groups = {}

        for p, wo, unit in rows:
            groups.setdefault(wo.id, {
                "wo": wo,
                "rows": [],
                "oldest_days": 0,
                "worst_eta": None,
            })

            groups[wo.id]["rows"].append((p, wo, unit))

            if p.ordered_date:
                d = (today - p.ordered_date).days
                groups[wo.id]["oldest_days"] = max(groups[wo.id]["oldest_days"], d)

            if p.eta_date:
                ed = (today - p.eta_date).days
                if groups[wo.id]["worst_eta"] is None or ed > groups[wo.id]["worst_eta"]:
                    groups[wo.id]["worst_eta"] = ed

        def severity_rank(g):
            worst_eta = g["worst_eta"]
            oldest_days = g["oldest_days"]

            if worst_eta is not None and worst_eta > 0:
                return 0  # Red: ETA passed
            if oldest_days > 7:
                return 1  # Yellow: ordered > 7 days
            if worst_eta is not None and worst_eta < 0:
                return 2  # Green: ETA future
            return 3  # No color

        sorted_groups = sorted(
            groups.values(),
            key=lambda g: (
                severity_rank(g),
                (g["wo"].technician_name or "").lower(),
                g["wo"].id,
            )
        )

        return [row for g in sorted_groups for row in g["rows"]]

    base_q = (
        db.session.query(WorkOrderPart, WorkOrder, WorkUnit)
        .join(WorkOrder, WorkOrder.id == WorkOrderPart.work_order_id)
        .outerjoin(WorkUnit, WorkUnit.id == WorkOrderPart.unit_id)
        .filter(
            WorkOrder.status.notin_(["done", "cancel_job"]),
            WorkOrderPart.ordered_date.isnot(None),
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,

            # not received yet: no INV/STOCK
            or_(
                WorkOrderPart.invoice_number.is_(None),
                WorkOrderPart.invoice_number == "",
            ),
        )
        .order_by(
            WorkOrder.technician_name.asc(),
            WorkOrderPart.eta_date.asc(),
            WorkOrderPart.ordered_date.asc(),
        )
    )

    overdue_rows = (
        base_q
        .filter(
            WorkOrderPart.backorder_flag.is_(False),
            WorkOrderPart.ordered_date <= overdue_cutoff,
        )
        .all()
    )

    backorder_rows = (
        base_q
        .filter(
            WorkOrderPart.backorder_flag.is_(True),
            WorkOrderPart.ordered_date <= bo_cutoff,
        )
        .all()
    )

    eta_passed_rows = (
        db.session.query(WorkOrderPart, WorkOrder, WorkUnit)
        .join(WorkOrder, WorkOrder.id == WorkOrderPart.work_order_id)
        .outerjoin(WorkUnit, WorkUnit.id == WorkOrderPart.unit_id)
        .filter(
            WorkOrder.status == "ordered",
            WorkOrderPart.ordered_date.isnot(None),
            WorkOrderPart.eta_date.isnot(None),
            WorkOrderPart.eta_date < today,
            WorkOrderPart.invoice_number.is_(None),
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,
        )
        .order_by(WorkOrderPart.eta_date.asc())
        .all()
    )

    received_ready_wo_ids = (
        db.session.query(WorkOrder.id)
        .join(WorkOrderPart, WorkOrderPart.work_order_id == WorkOrder.id)
        .filter(
            WorkOrder.status == "ordered",
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,
        )
        .group_by(WorkOrder.id)
        .having(
            func.sum(
                case(
                    (
                        or_(
                            WorkOrderPart.invoice_number.is_(None),
                            WorkOrderPart.invoice_number == "",
                        ),
                        1,
                    ),
                    else_=0,
                )
            ) == 0
        )
        .all()
    )

    received_ready_wo_ids = [x[0] for x in received_ready_wo_ids]
    received_ready_wo_ids_set = set(received_ready_wo_ids)

    overdue_rows = [
        row for row in overdue_rows
        if row[1].id not in received_ready_wo_ids_set
    ]

    backorder_rows = [
        row for row in backorder_rows
        if row[1].id not in received_ready_wo_ids_set
    ]


    # WCCR ALERTS V2.1 - MERGED ORDER DELAYS
    delay_by_part = {}

    for row in overdue_rows + eta_passed_rows:
        part, wo, unit = row
        if wo.id not in received_ready_wo_ids_set:
            delay_by_part[part.id] = row

    overdue_rows = sort_alert_rows(list(delay_by_part.values()))
    backorder_rows = sort_alert_rows(backorder_rows)
    eta_passed_rows = []


    received_not_issued_rows = (
        db.session.query(WorkOrderPart, WorkOrder, WorkUnit)
        .join(WorkOrder, WorkOrder.id == WorkOrderPart.work_order_id)
        .outerjoin(WorkUnit, WorkUnit.id == WorkOrderPart.unit_id)
        .filter(
            WorkOrder.id.in_(received_ready_wo_ids),
            WorkOrderPart.quantity > 0,
            WorkOrderPart.issued_qty < WorkOrderPart.quantity,
        )
        .order_by(
            WorkOrder.technician_name.asc(),
            WorkOrder.id.asc(),
        )
        .all()
    )

    received_not_issued_rows = sort_alert_rows(received_not_issued_rows)

    pending_confirm_rows = (
        db.session.query(
            IssuedBatch,
            WorkOrder,
            func.count(IssuedPartRecord.id).label("items_count"),
            func.sum(
                case(
                    (IssuedPartRecord.confirmed_by_tech == True, 1),
                    else_=0
                )
            ).label("confirmed_count")
        )
        .join(WorkOrder, WorkOrder.id == IssuedBatch.work_order_id)
        .join(IssuedPartRecord, IssuedPartRecord.batch_id == IssuedBatch.id)
        .filter(
            WorkOrder.status != "cancel_job",
            IssuedBatch.issue_date <= pending_cutoff,
        )
        .group_by(IssuedBatch.id, WorkOrder.id)
        .having(
            func.sum(
                case(
                    (IssuedPartRecord.confirmed_by_tech == False, 1),
                    else_=0
                )
            ) > 0
        )
        .order_by(IssuedBatch.issue_date.desc())
        .all()
    )


    alert_counts = {
        "delays": len({wo.id for p, wo, unit in overdue_rows}),
        "backorders": len({wo.id for p, wo, unit in backorder_rows}),
        "received": len({wo.id for p, wo, unit in received_not_issued_rows}),
        "pending": len({wo.id for batch, wo, total, confirmed in pending_confirm_rows}),
    }

    alert_wo_ids = (
        {wo.id for p, wo, unit in overdue_rows}
        | {wo.id for p, wo, unit in backorder_rows}
        | {wo.id for p, wo, unit in received_not_issued_rows}
        | {wo.id for batch, wo, total, confirmed in pending_confirm_rows}
    )
    unique_alerts_count = len(alert_wo_ids)

    return render_template(
        "wo_alerts.html",
        alert_counts=alert_counts,
        unique_alerts_count=unique_alerts_count,
        overdue_rows=overdue_rows,
        backorder_rows=backorder_rows,
        pending_days=pending_days,
        eta_passed_rows=eta_passed_rows,
        received_not_issued_rows=received_not_issued_rows,
        pending_confirm_rows=pending_confirm_rows,
        overdue_days=overdue_days,
        bo_days=bo_days,
        today=today,
    )

def _load_asset_assignment_receipt(receipt_number: str):
    """
    Fast, controlled loading of one Asset Assignment Receipt.

    Overrides model-level lazy='joined' relationships and loads only
    the relationships required by HTML/PDF.
    """
    from sqlalchemy.orm import (
        joinedload,
        lazyload,
        selectinload,
    )

    from models import (
        AssetAssignment,
        AssetAssignmentReceipt,
    )

    return (
        db.session.query(AssetAssignmentReceipt)
        .options(
            # Prevent automatic loading of every joined relationship
            # declared on the models.
            lazyload("*"),

            joinedload(
                AssetAssignmentReceipt.assigned_to
            ),

            joinedload(
                AssetAssignmentReceipt.work_order
            ),

            selectinload(
                AssetAssignmentReceipt.assignments
            ).options(
                lazyload("*"),
                joinedload(AssetAssignment.asset),
            ),
        )
        .filter(
            AssetAssignmentReceipt.receipt_number == receipt_number
        )
        .first()
    )

@inventory_bp.get(
    "/assets/receipt/<receipt_number>",
    endpoint="asset_receipt",
)

@inventory_bp.get(
    "/assets/receipt/<receipt_number>",
    endpoint="asset_receipt",
)
@login_required
def asset_receipt(receipt_number):
    from flask import abort, render_template

    receipt = _load_asset_assignment_receipt(receipt_number)

    if receipt is None:
        abort(404)

    return render_template(
        "documents/asset_assignment.html",
        receipt=receipt,
    )

@inventory_bp.get(
    "/assets/receipt/<receipt_number>/pdf",
    endpoint="asset_receipt_pdf",
)
@login_required
def asset_receipt_pdf(receipt_number):
    from io import BytesIO

    from flask import abort, send_file
    from sqlalchemy.orm import joinedload, selectinload

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    from models import (
        AssetAssignment,
        AssetAssignmentReceipt,
    )

    receipt = _load_asset_assignment_receipt(receipt_number)

    if receipt is None:
        abort(404)

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=14 * mm,
        leftMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"Asset Assignment Receipt {receipt.receipt_number}",
        author="WEST COAST CHIEF REPAIR ERP",
    )

    styles = getSampleStyleSheet()

    company_style = ParagraphStyle(
        "AssetCompany",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=17,
        textColor=colors.HexColor("#111827"),
        spaceAfter=2,
    )

    title_style = ParagraphStyle(
        "AssetTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=25,
        textColor=colors.HexColor("#111827"),
    )

    section_style = ParagraphStyle(
        "AssetSection",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#4B5563"),
        spaceBefore=4,
        spaceAfter=4,
    )

    normal_style = ParagraphStyle(
        "AssetNormal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#111827"),
    )

    small_style = ParagraphStyle(
        "AssetSmall",
        parent=normal_style,
        fontSize=8,
        leading=10,
    )

    small_bold_style = ParagraphStyle(
        "AssetSmallBold",
        parent=small_style,
        fontName="Helvetica-Bold",
    )

    center_style = ParagraphStyle(
        "AssetCenter",
        parent=small_style,
        alignment=TA_CENTER,
    )

    right_style = ParagraphStyle(
        "AssetRight",
        parent=small_style,
        alignment=TA_RIGHT,
    )

    story = []

    def safe_text(value, fallback="-"):
        text = str(value or "").strip()
        return text if text else fallback

    def formatted_datetime(value):
        if not value:
            return "-"
        return value.strftime("%m/%d/%Y %I:%M %p")

    def status_label(value):
        return safe_text(value, "Unknown").replace("_", " ").title()

    def paragraph(value, style=normal_style):
        return Paragraph(safe_text(value), style)

    # ---------------------------------------------------------
    # Header
    # ---------------------------------------------------------
    header_left = [
        Paragraph("WEST COAST CHIEF REPAIR", company_style),
        Paragraph("Asset Assignment Receipt", title_style),
    ]

    header_meta = Table(
        [
            [
                Paragraph("RECEIPT", small_bold_style),
                Paragraph(
                    safe_text(receipt.receipt_number),
                    small_style,
                ),
            ],
            [
                Paragraph("STATUS", small_bold_style),
                Paragraph(
                    status_label(receipt.status),
                    small_style,
                ),
            ],
            [
                Paragraph("ASSIGNED", small_bold_style),
                Paragraph(
                    formatted_datetime(receipt.assigned_at_local),
                    small_style,
                ),
            ],
        ],
        colWidths=[24 * mm, 40 * mm],
    )

    header_meta.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )

    header_table = Table(
        [
            [
                header_left,
                header_meta,
            ]
        ],
        colWidths=[114 * mm, 64 * mm],
    )

    header_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )

    story.append(header_table)
    story.append(Spacer(1, 8 * mm))

    # ---------------------------------------------------------
    # Assigned To / Reference
    # ---------------------------------------------------------
    assigned_to_role = (
        receipt.assigned_to.role
        if receipt.assigned_to and receipt.assigned_to.role
        else "-"
    )

    assigned_table = Table(
        [
            [
                Paragraph("ASSIGNED TO", section_style),
                "",
            ],
            [
                Paragraph("Employee", small_bold_style),
                paragraph(receipt.assigned_to_name, small_style),
            ],
            [
                Paragraph("Role", small_bold_style),
                paragraph(
                    assigned_to_role.replace("_", " ").title(),
                    small_style,
                ),
            ],
            [
                Paragraph("Issued By", small_bold_style),
                paragraph(receipt.issued_by_name, small_style),
            ],
        ],
        colWidths=[28 * mm, 57 * mm],
    )

    assigned_table.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (1, 0)),
                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 1), (-1, -1), 0.25, colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )

    work_order = receipt.work_order

    reference_table = Table(
        [
            [
                Paragraph("REFERENCE", section_style),
                "",
            ],
            [
                Paragraph("Work Order", small_bold_style),
                paragraph(
                    f"#{work_order.id}" if work_order else "-",
                    small_style,
                ),
            ],
            [
                Paragraph("Job Number", small_bold_style),
                paragraph(
                    work_order.job_numbers if work_order else "-",
                    small_style,
                ),
            ],
            [
                Paragraph("Job Type", small_bold_style),
                paragraph(
                    work_order.job_type if work_order else "-",
                    small_style,
                ),
            ],
        ],
        colWidths=[28 * mm, 57 * mm],
    )

    reference_table.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (1, 0)),
                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 1), (-1, -1), 0.25, colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )

    info_table = Table(
        [[assigned_table, reference_table]],
        colWidths=[88 * mm, 88 * mm],
    )

    info_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("RIGHTPADDING", (0, 0), (0, 0), 3),
                ("LEFTPADDING", (1, 0), (1, 0), 3),
                ("RIGHTPADDING", (1, 0), (1, 0), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )

    story.append(info_table)
    story.append(Spacer(1, 8 * mm))

    # ---------------------------------------------------------
    # Assets
    # ---------------------------------------------------------
    story.append(Paragraph("ASSIGNED ASSETS", section_style))

    asset_rows = [
        [
            Paragraph("ASSET #", small_bold_style),
            Paragraph("DESCRIPTION", small_bold_style),
            Paragraph("SERIAL NUMBER", small_bold_style),
            Paragraph("CONDITION", small_bold_style),
            Paragraph("QTY", small_bold_style),
            Paragraph("STATUS", small_bold_style),
        ]
    ]

    total_qty = 0

    for assignment in receipt.assignments or []:
        asset = assignment.asset
        quantity = int(assignment.quantity or 1)
        total_qty += quantity

        asset_rows.append(
            [
                paragraph(
                    asset.asset_number if asset else "-",
                    small_style,
                ),
                paragraph(
                    asset.name if asset else "Asset record unavailable",
                    small_style,
                ),
                paragraph(
                    asset.serial_number if asset else "-",
                    small_style,
                ),
                paragraph(
                    (
                        asset.condition.replace("_", " ").title()
                        if asset and asset.condition
                        else "-"
                    ),
                    small_style,
                ),
                Paragraph(str(quantity), center_style),
                paragraph(
                    status_label(assignment.status),
                    small_style,
                ),
            ]
        )

    if len(asset_rows) == 1:
        asset_rows.append(
            [
                Paragraph("No assets are attached to this receipt.", center_style),
                "",
                "",
                "",
                "",
                "",
            ]
        )

    assets_table = Table(
        asset_rows,
        colWidths=[
            22 * mm,
            68 * mm,
            29 * mm,
            23 * mm,
            11 * mm,
            25 * mm,
        ],
        repeatRows=1,
    )

    asset_style_commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ALIGN", (4, 1), (4, -1), "CENTER"),
    ]

    if len(asset_rows) == 2 and not receipt.assignments:
        asset_style_commands.append(("SPAN", (0, 1), (-1, 1)))

    assets_table.setStyle(TableStyle(asset_style_commands))

    story.append(assets_table)
    story.append(Spacer(1, 2.5 * mm))

    total_table = Table(
        [
            [
                Paragraph("TOTAL ASSIGNED QUANTITY", small_bold_style),
                Paragraph(str(total_qty), center_style),
            ]
        ],
        colWidths=[50 * mm, 12 * mm],
        hAlign="RIGHT",
    )

    total_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#F8FAFC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )

    story.append(total_table)

    # ---------------------------------------------------------
    # Note
    # ---------------------------------------------------------
    if receipt.note:
        story.append(Spacer(1, 3.5 * mm))
        story.append(Paragraph("ASSIGNMENT NOTE", section_style))

        note_table = Table(
            [[paragraph(receipt.note, small_style)]],
            colWidths=[178 * mm],
        )

        note_table.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )

        story.append(note_table)

    # ---------------------------------------------------------
    # Agreement
    # ---------------------------------------------------------
    story.append(Spacer(1, 3.5 * mm))
    story.append(Paragraph("ASSET CUSTODY AGREEMENT", section_style))

    agreement_text = (
        "I acknowledge receipt of the company assets listed above and understand "
        "that they remain the property of WEST COAST CHIEF REPAIR. I agree to use "
        "them only for authorized business purposes, protect them from loss, theft, "
        "misuse and damage, report any problem immediately, not transfer them without "
        "authorization, and return them upon request, reassignment, or termination "
        "of employment."
    )

    agreement_table = Table(
        [[Paragraph(agreement_text, small_style)]],
        colWidths=[178 * mm],
    )

    agreement_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    story.append(agreement_table)

    # ---------------------------------------------------------
    # Signatures
    # ---------------------------------------------------------
    story.append(Spacer(1, 18 * mm))

    signature_line = "_" * 47
    date_line = "_" * 22

    signatures = Table(
        [
            [
                Paragraph(signature_line, center_style),
                Paragraph(signature_line, center_style),
            ],
            [
                Paragraph("Issued By Signature", center_style),
                Paragraph("Employee Signature", center_style),
            ],
            [
                Paragraph(
                    safe_text(receipt.issued_by_name),
                    center_style,
                ),
                Paragraph(
                    safe_text(receipt.assigned_to_name),
                    center_style,
                ),
            ],
            [
                Paragraph(f"Date {date_line}", center_style),
                Paragraph(f"Date {date_line}", center_style),
            ],
        ],
        colWidths=[86 * mm, 86 * mm],
    )

    signatures.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]
        )
    )

    story.append(signatures)
    story.append(Spacer(1, 7 * mm))

    # ---------------------------------------------------------
    # Footer
    # ---------------------------------------------------------
    footer_table = Table(
        [
            [
                Paragraph(
                    f"Document: {safe_text(receipt.receipt_number)}",
                    small_style,
                ),
                Paragraph(
                    "WEST COAST CHIEF REPAIR ERP",
                    right_style,
                ),
            ]
        ],
        colWidths=[89 * mm, 89 * mm],
    )

    footer_table.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 0.4, colors.HexColor("#CBD5E1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )

    story.append(footer_table)

    document.build(story)

    buffer.seek(0)

    filename = (
        f"{receipt.receipt_number or 'asset-assignment-receipt'}.pdf"
    )

    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=filename,
        max_age=0,
    )

@inventory_bp.get("/reports_grouped/xlsx", endpoint="download_report_xlsx")
@login_required
def download_report_xlsx():

    # ERP ACCESS REPORTS STEP 1B - VIEW COSTS EXPORT
    # Current report exports contain financial cost data.
    from flask import flash as _erp_cost_flash
    from flask import redirect as _erp_cost_redirect
    from flask import url_for as _erp_cost_url_for
    from flask_login import current_user as _erp_cost_current_user

    if not ErpAccessService.is_allowed(
        _erp_cost_current_user,
        "erp.reports.view_costs",
        default_allowed=True,
    ):
        _erp_cost_flash(
            "Access denied: report cost data is disabled.",
            "danger",
        )
        return _erp_cost_redirect(
            _erp_cost_url_for("inventory.reports_grouped")
        )

    # ERP ACCESS REPORTS STEP 1A
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.export",
        default_allowed=True,
    ):
        flash(
            "Access denied: Report export is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.reports_grouped"))

    from flask import request, send_file, flash, redirect, url_for
    from datetime import datetime, timedelta
    from io import BytesIO
    from sqlalchemy import or_, func
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from sqlalchemy.orm import selectinload
    from extensions import db
    from models import IssuedPartRecord, Part

    # --------- filters (unified, matches reports_grouped) ---------
    q_s = (request.args.get("q") or "").strip() or None
    location = (request.args.get("location") or "").strip() or None
    status = (request.args.get("status") or "").strip().upper() or ""

    start_date_str = request.args.get("start_date") or None
    end_date_str = request.args.get("end_date") or None

    start_dt = None
    end_dt = None
    if start_date_str:
        try:
            start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
        except ValueError:
            start_dt = None
    if end_date_str:
        try:
            end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
        except ValueError:
            end_dt = None

    # ============================================================
    # XLSX SAFETY GUARD
    # Full-history Excel exports can overload the ERP.
    # Require an explicit reporting period, maximum 366 days.
    # ============================================================
    if not start_dt or not end_dt:
        flash(
            "Please select Start Date and End Date before exporting Excel.",
            "warning",
        )
        return redirect(url_for("inventory.reports_grouped"))

    if end_dt < start_dt:
        flash(
            "End Date cannot be earlier than Start Date.",
            "warning",
        )
        return redirect(url_for("inventory.reports_grouped"))

    if (end_dt - start_dt).days > 366:
        flash(
            "Excel export is limited to a maximum period of 1 year.",
            "warning",
        )
        return redirect(url_for("inventory.reports_grouped"))

    end_dt_exclusive = end_dt + timedelta(days=1)

    # --------- Ð·Ð°Ð¿Ñ€Ð¾Ñ ---------
    q = (
        db.session.query(IssuedPartRecord)
        .join(Part, IssuedPartRecord.part_id == Part.id)
        .options(
            selectinload(IssuedPartRecord.part),
            selectinload(IssuedPartRecord.return_destination),
        )
    )

    q = q.filter(
        IssuedPartRecord.issue_date >= start_dt,
        IssuedPartRecord.issue_date < end_dt_exclusive,
    )

    # ---------- unified search q ----------
    if q_s:
        like = f"%{q_s}%"
        inv_no = None
        try:
            inv_no = int(q_s)
        except Exception:
            inv_no = None

        conds = [
            IssuedPartRecord.issued_to.ilike(like),
            IssuedPartRecord.reference_job.ilike(like),
            func.coalesce(IssuedPartRecord.inv_ref, "").ilike(like),
            Part.part_number.ilike(like),
            Part.name.ilike(like),
            func.coalesce(IssuedPartRecord.location, "").ilike(like),
        ]
        if inv_no is not None:
            conds.append(IssuedPartRecord.invoice_number == inv_no)

        q = q.filter(or_(*conds))

    # ---------- location filter ----------
    if location:
        q = q.filter(IssuedPartRecord.location == location)

    # ---------- status filter ----------
    if status == "OPEN":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) == 0
        )
    elif status == "PARTIAL":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) < IssuedPartRecord.quantity
        )
    elif status == "CONSUMED":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) >= IssuedPartRecord.quantity
        )

    q = q.order_by(
        IssuedPartRecord.invoice_number.asc().nullsfirst(),
        IssuedPartRecord.issue_date.asc(),
        IssuedPartRecord.id.asc(),
    )

    rows = q.all()

    # --------- Excel ---------
    wb = Workbook()
    ws_grouped = wb.active
    ws_grouped.title = "Grouped by Invoice"
    ws_flat = wb.create_sheet("Flat Data")

    header_fill = PatternFill("solid", fgColor="FFD9D9D9")
    invoice_header_fill = PatternFill("solid", fgColor="FFEBF1DE")
    subtotal_fill = PatternFill("solid", fgColor="FFFCE4D6")
    grand_total_fill = PatternFill("solid", fgColor="FFE2EFDA")

    return_fill = PatternFill("solid", fgColor="FFF8CBAD")
    stock_fill = PatternFill("solid", fgColor="FFDEEBF7")

    bold_font = Font(bold=True)
    title_font = Font(bold=True, size=14)
    filters_font = Font(italic=True, size=11)

    right_align = Alignment(horizontal="right")
    center_align = Alignment(horizontal="center")

    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    # >>> Ð¸Ñ‚Ð¾Ð³Ð¾Ð²Ñ‹Ð¹ Ð½Ð°Ð±Ð¾Ñ€ ÐºÐ¾Ð»Ð¾Ð½Ð¾Ðº (13) <<<
    header = [
        "Date",             # A
        "Invoice #",        # B
        "Part #",           # C
        "Name",             # D
        "Qty",              # E
        "Unit Cost",        # F
        "Total",            # G
        "Issued To",        # H
        "Job Ref.",         # I
        "Location",         # J
        "INV# (vendor)",    # K
        "Return To",        # L
        "Return Company",   # M
    ]

    # ÑÑ‚Ñ€Ð¾ÐºÐ° Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ð¾Ð²
    filters_parts = []
    if start_date_str or end_date_str:
        filters_parts.append(f"from {start_date_str or 'â€¦'} to {end_date_str or 'â€¦'}")
    if q_s:
        filters_parts.append(f"Search q = '{q_s}'")
    if location:
        filters_parts.append(f"Location = '{location}'")
    if status:
        filters_parts.append(f"Status = {status}")

    filters_line = "Filters: " + ("; ".join(filters_parts) if filters_parts else "(none)")

    def fmt_invoice_num(inv):
        if inv is None:
            return ""
        try:
            return f"{int(inv):06d}"
        except (TypeError, ValueError):
            return str(inv)

    # ===== 1) GROUPED =====
    ws_grouped["A1"] = "Issued Parts Report (Grouped by Invoice)"
    ws_grouped.merge_cells("A1:M1")
    ws_grouped["A1"].font = title_font
    ws_grouped["A1"].alignment = center_align

    ws_grouped["A2"] = filters_line
    ws_grouped.merge_cells("A2:M2")
    ws_grouped["A2"].font = filters_font

    ws_grouped.append([])
    ws_grouped.append(header)
    header_row_grouped = ws_grouped.max_row

    for cell in ws_grouped[header_row_grouped]:
        cell.fill = header_fill
        cell.font = bold_font
        cell.alignment = center_align
        cell.border = thin_border

    ws_grouped.freeze_panes = f"A{header_row_grouped + 1}"

    # ===== 2) FLAT =====
    ws_flat["A1"] = "Issued Parts Report (Flat Data)"
    ws_flat.merge_cells("A1:M1")
    ws_flat["A1"].font = title_font
    ws_flat["A1"].alignment = center_align

    ws_flat["A2"] = filters_line
    ws_flat.merge_cells("A2:M2")
    ws_flat["A2"].font = filters_font

    ws_flat.append([])
    ws_flat.append(header)
    header_row_flat = ws_flat.max_row

    for cell in ws_flat[header_row_flat]:
        cell.fill = header_fill
        cell.font = bold_font
        cell.alignment = center_align
        cell.border = thin_border

    ws_flat.freeze_panes = f"A{header_row_flat + 1}"

    # ===== 3) DATA =====
    total_sum = 0.0
    current_invoice = None
    current_invoice_total = 0.0

    for rec in rows:
        part = rec.part
        qty = rec.quantity or 0
        unit_cost = rec.unit_cost_at_issue or 0
        line_total = qty * unit_cost
        total_sum += float(line_total)

        inv_val = rec.invoice_number
        inv_str = fmt_invoice_num(inv_val)

        # GROUPED: Ð½Ð¾Ð²Ð°Ñ ÑˆÐ°Ð¿ÐºÐ° Ð¸Ð½Ð²Ð¾Ð¹ÑÐ°
        if inv_val != current_invoice:
            # subtotal Ð¿Ñ€ÐµÐ´Ñ‹Ð´ÑƒÑ‰ÐµÐ³Ð¾ Ð¸Ð½Ð²Ð¾Ð¹ÑÐ°
            if current_invoice is not None:
                ws_grouped.append([
                    "", "", "", "Invoice subtotal:",
                    "", "", round(current_invoice_total, 2),
                    "", "", "", "", "", ""
                ])
                for cell in ws_grouped[ws_grouped.max_row]:
                    cell.fill = subtotal_fill
                    cell.font = bold_font
                    cell.border = thin_border
                ws_grouped[ws_grouped.max_row][6].alignment = right_align  # G (Total)

                ws_grouped.append([])

            header_text = f"Invoice {inv_str or '(no number)'}"
            ws_grouped.append([header_text] + [""] * 12)  # 13 ÐºÐ¾Ð»Ð¾Ð½Ð¾Ðº
            for cell in ws_grouped[ws_grouped.max_row]:
                cell.fill = invoice_header_fill
                cell.font = bold_font
                cell.border = thin_border

            current_invoice = inv_val
            current_invoice_total = 0.0

        current_invoice_total += float(line_total)

        row_common = [
            rec.issue_date.date().isoformat() if rec.issue_date else "",
            inv_str,
            part.part_number if part else "",
            part.name if part else "",
            qty,
            float(f"{unit_cost:.2f}"),
            float(f"{line_total:.2f}"),
            rec.issued_to or "",
            rec.reference_job or "",
            rec.location or (part.location if part else ""),
            rec.inv_ref or "",
            (getattr(rec, "return_to", None) or ""),
            (rec.return_destination.name if getattr(rec, "return_destination", None) else ""),
        ]

        # GROUPED append
        ws_grouped.append(row_common)
        row_idx_grouped = ws_grouped.max_row

        # FLAT append
        ws_flat.append(list(row_common))
        row_idx_flat = ws_flat.max_row

        # return/stock flags
        is_return = (qty or 0) < 0 or ((rec.reference_job or "").upper().startswith("RETURN"))
        loc_upper = (rec.location or "").upper()
        ref_upper = (rec.reference_job or "").upper()
        is_stock = loc_upper.startswith("STOCK") or ref_upper.startswith("STOCK")

        # styles grouped
        for cell in ws_grouped[row_idx_grouped]:
            cell.border = thin_border
            if is_return:
                cell.fill = return_fill
            elif is_stock:
                cell.fill = stock_fill

        # align numeric (Qty E, UnitCost F, Total G)
        ws_grouped[row_idx_grouped][4].alignment = right_align  # E Qty
        ws_grouped[row_idx_grouped][5].alignment = right_align  # F Unit Cost
        ws_grouped[row_idx_grouped][6].alignment = right_align  # G Total

        # styles flat
        for cell in ws_flat[row_idx_flat]:
            cell.border = thin_border
            if is_return:
                cell.fill = return_fill
            elif is_stock:
                cell.fill = stock_fill

        ws_flat[row_idx_flat][4].alignment = right_align
        ws_flat[row_idx_flat][5].alignment = right_align
        ws_flat[row_idx_flat][6].alignment = right_align

    # subtotal Ð¿Ð¾ÑÐ»ÐµÐ´Ð½ÐµÐ³Ð¾ Ð¸Ð½Ð²Ð¾Ð¹ÑÐ°
    if current_invoice is not None:
        ws_grouped.append([
            "", "", "", "Invoice subtotal:",
            "", "", round(current_invoice_total, 2),
            "", "", "", "", "", ""
        ])
        for cell in ws_grouped[ws_grouped.max_row]:
            cell.fill = subtotal_fill
            cell.font = bold_font
            cell.border = thin_border
        ws_grouped[ws_grouped.max_row][6].alignment = right_align

    # GRAND TOTAL
    if rows:
        ws_grouped.append([])
        ws_grouped.append([
            "", "", "", "GRAND TOTAL:",
            "", "", round(total_sum, 2),
            "", "", "", "", "", ""
        ])
        for cell in ws_grouped[ws_grouped.max_row]:
            cell.fill = grand_total_fill
            cell.font = bold_font
            cell.border = thin_border
        ws_grouped[ws_grouped.max_row][6].alignment = right_align

    # filters
    ws_grouped.auto_filter.ref = f"A{header_row_grouped}:M{ws_grouped.max_row}"
    ws_flat.auto_filter.ref = f"A{header_row_flat}:M{ws_flat.max_row}"

    # widths A..M
    for sheet in (ws_grouped, ws_flat):
        sheet.column_dimensions["A"].width = 12  # Date
        sheet.column_dimensions["B"].width = 10  # Invoice #
        sheet.column_dimensions["C"].width = 14  # Part #
        sheet.column_dimensions["D"].width = 32  # Name
        sheet.column_dimensions["E"].width = 8   # Qty
        sheet.column_dimensions["F"].width = 10  # Unit Cost
        sheet.column_dimensions["G"].width = 12  # Total
        sheet.column_dimensions["H"].width = 18  # Issued To
        sheet.column_dimensions["I"].width = 16  # Job Ref.
        sheet.column_dimensions["J"].width = 14  # Location
        sheet.column_dimensions["K"].width = 16  # INV# (vendor)
        sheet.column_dimensions["L"].width = 12  # Return To
        sheet.column_dimensions["M"].width = 22  # Return Company

    output = BytesIO()
    wb.save(output)
    output.seek(0)

    if start_date_str or end_date_str:
        fname = f"issued_parts_{start_date_str or ''}_{end_date_str or ''}.xlsx"
    else:
        fname = "issued_parts_report.xlsx"

    return send_file(
        output,
        as_attachment=True,
        download_name=fname,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

@inventory_bp.get("/reports_grouped/returns_xlsx", endpoint="download_returns_xlsx")
@login_required
def download_returns_xlsx():

    # ERP ACCESS REPORTS STEP 1B - VIEW COSTS EXPORT
    # Current report exports contain financial cost data.
    from flask import flash as _erp_cost_flash
    from flask import redirect as _erp_cost_redirect
    from flask import url_for as _erp_cost_url_for
    from flask_login import current_user as _erp_cost_current_user

    if not ErpAccessService.is_allowed(
        _erp_cost_current_user,
        "erp.reports.view_costs",
        default_allowed=True,
    ):
        _erp_cost_flash(
            "Access denied: report cost data is disabled.",
            "danger",
        )
        return _erp_cost_redirect(
            _erp_cost_url_for("inventory.reports_grouped")
        )

    # ERP ACCESS REPORTS STEP 1A
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.export",
        default_allowed=True,
    ):
        flash(
            "Access denied: Report export is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.reports_grouped"))

    from flask import request, send_file, flash, redirect, url_for
    from datetime import datetime, timedelta
    from io import BytesIO

    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

    from sqlalchemy import or_, func
    from sqlalchemy.orm import selectinload

    from extensions import db
    from models import IssuedPartRecord, Part

    # ============================================================
    # FILTERS
    # ============================================================

    q_s = (request.args.get("q") or "").strip() or None
    location = (request.args.get("location") or "").strip() or None
    status = (request.args.get("status") or "").strip().upper() or ""

    start_date_str = (request.args.get("start_date") or "").strip() or None
    end_date_str = (request.args.get("end_date") or "").strip() or None

    start_dt = None
    end_dt = None

    if start_date_str:
        try:
            start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
        except ValueError:
            start_dt = None

    if end_date_str:
        try:
            end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
        except ValueError:
            end_dt = None

    # ============================================================
    # XLSX SAFETY GUARD
    #
    # Full-history exports can overload the ERP.
    # Require explicit dates and limit export to maximum 1 year.
    # ============================================================

    if not start_dt or not end_dt:
        flash(
            "Please select Start Date and End Date before exporting Returns Excel.",
            "warning",
        )
        return redirect(url_for("inventory.reports_grouped"))

    if end_dt < start_dt:
        flash(
            "End Date cannot be earlier than Start Date.",
            "warning",
        )
        return redirect(url_for("inventory.reports_grouped"))

    if (end_dt - start_dt).days > 366:
        flash(
            "Returns Excel export is limited to a maximum period of 1 year.",
            "warning",
        )
        return redirect(url_for("inventory.reports_grouped"))

    # Exclusive upper boundary.
    # Example:
    # end_date = 2026-08-10
    # query uses < 2026-08-11 00:00:00
    end_dt_exclusive = end_dt + timedelta(days=1)

    # ============================================================
    # QUERY
    # ============================================================

    q = (
        db.session.query(IssuedPartRecord)
        .join(
            Part,
            IssuedPartRecord.part_id == Part.id,
        )
        .options(
            selectinload(IssuedPartRecord.part),
            selectinload(IssuedPartRecord.return_destination),
        )
        .filter(
            IssuedPartRecord.issue_date >= start_dt,
            IssuedPartRecord.issue_date < end_dt_exclusive,
        )
    )

    # ============================================================
    # SEARCH
    # ============================================================

    if q_s:
        like = f"%{q_s}%"

        inv_no = None
        try:
            inv_no = int(q_s)
        except Exception:
            inv_no = None

        conds = [
            IssuedPartRecord.issued_to.ilike(like),
            IssuedPartRecord.reference_job.ilike(like),
            func.coalesce(
                IssuedPartRecord.inv_ref,
                "",
            ).ilike(like),
            Part.part_number.ilike(like),
            Part.name.ilike(like),
            func.coalesce(
                IssuedPartRecord.location,
                "",
            ).ilike(like),
        ]

        if inv_no is not None:
            conds.append(
                IssuedPartRecord.invoice_number == inv_no
            )

        q = q.filter(or_(*conds))

    # ============================================================
    # LOCATION
    # ============================================================

    if location:
        q = q.filter(
            IssuedPartRecord.location == location
        )

    # ============================================================
    # STATUS
    # ============================================================

    if status == "OPEN":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) == 0,
        )

    elif status == "PARTIAL":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) < IssuedPartRecord.quantity,
        )

    elif status == "CONSUMED":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) >= IssuedPartRecord.quantity,
        )

    # ============================================================
    # RETURNS ONLY
    # ============================================================

    q = q.filter(
        or_(
            IssuedPartRecord.quantity < 0,
            IssuedPartRecord.reference_job.ilike("RETURN%"),
        )
    )

    q = q.order_by(
        IssuedPartRecord.issue_date.asc(),
        IssuedPartRecord.invoice_number.asc().nullsfirst(),
        IssuedPartRecord.id.asc(),
    )

    rows = q.all()

    # ============================================================
    # EXCEL
    # ============================================================

    wb = Workbook()
    ws = wb.active
    ws.title = "Returns"

    header_fill = PatternFill(
        "solid",
        fgColor="FFD9D9D9",
    )

    return_fill = PatternFill(
        "solid",
        fgColor="FFF8CBAD",
    )

    bold_font = Font(bold=True)
    title_font = Font(bold=True, size=14)
    filters_font = Font(italic=True, size=11)

    right_align = Alignment(horizontal="right")
    center_align = Alignment(horizontal="center")

    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    header = [
        "Date",
        "Invoice #",
        "Part #",
        "Name",
        "Qty",
        "Unit Cost",
        "Total",
        "Issued To",
        "Job Ref.",
        "Location",
        "INV# (vendor)",
        "Return To",
        "Return Company",
    ]

    # ============================================================
    # FILTER DESCRIPTION
    # ============================================================

    filters_parts = [
        f"from {start_date_str} to {end_date_str}"
    ]

    if q_s:
        filters_parts.append(
            f"Search q = '{q_s}'"
        )

    if location:
        filters_parts.append(
            f"Location = '{location}'"
        )

    if status:
        filters_parts.append(
            f"Status = {status}"
        )

    filters_line = (
        "Filters: " + "; ".join(filters_parts)
    )

    ws["A1"] = "Returns Report"
    ws.merge_cells("A1:M1")
    ws["A1"].font = title_font
    ws["A1"].alignment = center_align

    ws["A2"] = filters_line
    ws.merge_cells("A2:M2")
    ws["A2"].font = filters_font

    ws.append([])
    ws.append(header)

    header_row = ws.max_row

    for cell in ws[header_row]:
        cell.fill = header_fill
        cell.font = bold_font
        cell.alignment = center_align
        cell.border = thin_border

    ws.freeze_panes = f"A{header_row + 1}"

    total_sum = 0.0

    def fmt_invoice_num(inv):
        if inv is None:
            return ""

        try:
            return f"{int(inv):06d}"
        except (TypeError, ValueError):
            return str(inv)

    # ============================================================
    # DATA
    # ============================================================

    for rec in rows:
        part = rec.part

        qty = rec.quantity or 0
        unit_cost = rec.unit_cost_at_issue or 0
        line_total = qty * unit_cost

        total_sum += float(line_total)

        inv_str = fmt_invoice_num(
            rec.invoice_number
        )

        return_destination = getattr(
            rec,
            "return_destination",
            None,
        )

        ws.append([
            (
                rec.issue_date.date().isoformat()
                if rec.issue_date
                else ""
            ),
            inv_str,
            part.part_number if part else "",
            part.name if part else "",
            qty,
            float(f"{unit_cost:.2f}"),
            float(f"{line_total:.2f}"),
            rec.issued_to or "",
            rec.reference_job or "",
            (
                rec.location
                or (part.location if part else "")
            ),
            rec.inv_ref or "",
            getattr(rec, "return_to", None) or "",
            (
                return_destination.name
                if return_destination
                else ""
            ),
        ])

        row_idx = ws.max_row

        for cell in ws[row_idx]:
            cell.border = thin_border
            cell.fill = return_fill

        # Qty / Unit Cost / Total
        ws[row_idx][4].alignment = right_align
        ws[row_idx][5].alignment = right_align
        ws[row_idx][6].alignment = right_align

    # ============================================================
    # TOTAL
    # ============================================================

    if rows:
        ws.append([])

        ws.append([
            "",
            "",
            "",
            "TOTAL RETURNS:",
            "",
            "",
            round(total_sum, 2),
            "",
            "",
            "",
            "",
            "",
            "",
        ])

        total_row = ws.max_row

        for cell in ws[total_row]:
            cell.font = bold_font
            cell.border = thin_border

        ws[total_row][6].alignment = right_align

    # ============================================================
    # FILTER / COLUMN WIDTHS
    # ============================================================

    ws.auto_filter.ref = (
        f"A{header_row}:M{ws.max_row}"
    )

    widths = {
        "A": 12,
        "B": 10,
        "C": 14,
        "D": 32,
        "E": 8,
        "F": 10,
        "G": 12,
        "H": 18,
        "I": 16,
        "J": 14,
        "K": 16,
        "L": 12,
        "M": 22,
    }

    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    # ============================================================
    # OUTPUT
    # ============================================================

    output = BytesIO()

    wb.save(output)
    output.seek(0)

    filename = (
        f"returns_{start_date_str}_{end_date_str}.xlsx"
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
    )
@inventory_bp.get("/reports_grouped/stock_xlsx", endpoint="download_stock_xlsx")
@login_required
def download_stock_xlsx():

    # ERP ACCESS REPORTS STEP 1B - VIEW COSTS EXPORT
    # Current report exports contain financial cost data.
    from flask import flash as _erp_cost_flash
    from flask import redirect as _erp_cost_redirect
    from flask import url_for as _erp_cost_url_for
    from flask_login import current_user as _erp_cost_current_user

    if not ErpAccessService.is_allowed(
        _erp_cost_current_user,
        "erp.reports.view_costs",
        default_allowed=True,
    ):
        _erp_cost_flash(
            "Access denied: report cost data is disabled.",
            "danger",
        )
        return _erp_cost_redirect(
            _erp_cost_url_for("inventory.reports_grouped")
        )

    # ERP ACCESS REPORTS STEP 1A
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.export",
        default_allowed=True,
    ):
        flash(
            "Access denied: Report export is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.reports_grouped"))

    from flask import request, send_file
    from datetime import datetime
    from io import BytesIO
    # from sqlalchemy import func
    from sqlalchemy import func, or_
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

    from extensions import db
    from models import IssuedPartRecord, Part

    # --------- filters (unified, matches reports_grouped) ---------
    q_s = (request.args.get("q") or "").strip() or None
    location = (request.args.get("location") or "").strip() or None
    status = (request.args.get("status") or "").strip().upper() or ""

    start_date_str = request.args.get("start_date") or None
    end_date_str = request.args.get("end_date") or None

    start_dt = None
    end_dt = None
    if start_date_str:
        try:
            start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
        except ValueError:
            start_dt = None
    if end_date_str:
        try:
            end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
        except ValueError:
            end_dt = None

    q = (
        db.session.query(IssuedPartRecord)
        .join(Part, IssuedPartRecord.part_id == Part.id)
    )

    if start_dt:
        q = q.filter(
            IssuedPartRecord.issue_date >= start_dt
        )

    if end_dt:
        q = q.filter(
            IssuedPartRecord.issue_date < end_dt + timedelta(days=1)
        )

    # ---------- unified search q ----------
    if q_s:
        like = f"%{q_s}%"
        inv_no = None

        try:
            inv_no = int(q_s)
        except (TypeError, ValueError):
            inv_no = None

        conds = [
            IssuedPartRecord.issued_to.ilike(like),
            IssuedPartRecord.reference_job.ilike(like),
            func.coalesce(
                IssuedPartRecord.inv_ref,
                "",
            ).ilike(like),
            Part.part_number.ilike(like),
            Part.name.ilike(like),
            func.coalesce(
                IssuedPartRecord.location,
                "",
            ).ilike(like),
        ]

        if inv_no is not None:
            conds.append(
                IssuedPartRecord.invoice_number == inv_no
            )

        q = q.filter(or_(*conds))

    # ---------- location filter ----------
    if location:
        q = q.filter(
            IssuedPartRecord.location == location
        )

    # ---------- status filter ----------
    if status == "OPEN":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) == 0,
        )

    elif status == "PARTIAL":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) < IssuedPartRecord.quantity,
        )

    elif status == "CONSUMED":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(
                IssuedPartRecord.consumed_qty,
                0,
            ) >= IssuedPartRecord.quantity,
        )

    # ---------- internal stock issued ----------
    q = q.filter(
        IssuedPartRecord.quantity > 0,
        func.trim(
            func.coalesce(
                IssuedPartRecord.inv_ref,
                "",
            )
        ) == "",
    )

    q = q.order_by(
        IssuedPartRecord.issue_date.asc(),
        IssuedPartRecord.invoice_number.asc().nullsfirst(),
        IssuedPartRecord.id.asc(),
    )

    rows = q.all()

    wb = Workbook()
    ws = wb.active
    ws.title = "Stock Issued"

    header_fill = PatternFill("solid", fgColor="FFD9D9D9")
    stock_fill = PatternFill("solid", fgColor="FFDEEBF7")

    bold_font = Font(bold=True)
    title_font = Font(bold=True, size=14)
    filters_font = Font(italic=True, size=11)

    right_align = Alignment(horizontal="right")
    center_align = Alignment(horizontal="center")

    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    header = [
        "Date",         # A
        "Location",     # B
        "Invoice #",    # C
        "Part #",       # D
        "Name",         # E
        "Qty",          # F
        "Unit Cost",    # G
        "Total",        # H
        "Issued To",    # I
        "Job Ref.",     # J
    ]

    filters_parts = []
    if start_date_str or end_date_str:
        filters_parts.append(f"from {start_date_str or 'â€¦'} to {end_date_str or 'â€¦'}")
    if q_s:
        filters_parts.append(f"Search q = '{q_s}'")
    if location:
        filters_parts.append(f"Location = '{location}'")
    if status:
        filters_parts.append(f"Status = {status}")

    filters_line = "Filters: " + ("; ".join(filters_parts) if filters_parts else "(none)")

    ws["A1"] = "Stock Issued Report"
    ws.merge_cells("A1:J1")
    ws["A1"].font = title_font
    ws["A1"].alignment = center_align

    ws["A2"] = filters_line
    ws.merge_cells("A2:J2")
    ws["A2"].font = filters_font

    ws.append([])
    ws.append(header)

    header_row = ws.max_row
    for cell in ws[header_row]:
        cell.fill = header_fill
        cell.font = bold_font
        cell.alignment = center_align
        cell.border = thin_border

    ws.freeze_panes = f"A{header_row + 1}"

    total_sum = 0.0

    def fmt_invoice_num(inv):
        if inv is None:
            return ""
        try:
            return f"{int(inv):06d}"
        except (TypeError, ValueError):
            return str(inv)

    for rec in rows:
        part = rec.part
        qty = rec.quantity or 0
        unit_cost = rec.unit_cost_at_issue or 0
        line_total = qty * unit_cost
        total_sum += float(line_total)

        inv_str = fmt_invoice_num(rec.invoice_number)

        ws.append([
            rec.issue_date.date().isoformat() if rec.issue_date else "",
            rec.location or (part.location if part else ""),
            inv_str,
            part.part_number if part else "",
            part.name if part else "",
            qty,
            float(f"{unit_cost:.2f}"),
            float(f"{line_total:.2f}"),
            rec.issued_to or "",
            rec.reference_job or "",
        ])

        row_idx = ws.max_row

        for cell in ws[row_idx]:
            cell.border = thin_border
            cell.fill = stock_fill

        # align numeric columns: Qty(F), Unit Cost(G), Total(H)
        ws[row_idx][5].alignment = right_align
        ws[row_idx][6].alignment = right_align
        ws[row_idx][7].alignment = right_align

    if rows:
        ws.append([])
        ws.append([
            "", "", "", "", "TOTAL STOCK ISSUED:",
            "", "", round(total_sum, 2),
            "", ""
        ])
        for cell in ws[ws.max_row]:
            cell.font = bold_font
            cell.border = thin_border
        ws[ws.max_row][7].alignment = right_align  # H

    ws.auto_filter.ref = f"A{header_row}:J{ws.max_row}"

    widths = {
        "A": 12,  # Date
        "B": 14,  # Location
        "C": 10,  # Invoice #
        "D": 14,  # Part #
        "E": 32,  # Name
        "F": 8,   # Qty
        "G": 10,  # Unit Cost
        "H": 12,  # Total
        "I": 18,  # Issued To
        "J": 16,  # Job Ref
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    output = BytesIO()
    wb.save(output)
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name="stock_issued_report.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

@inventory_bp.post("/work_orders/new", endpoint="wo_create")
@login_required
def wo_create():
    # ERP ACCESS PATCH 05 STEP 2 - WO CREATE
    role = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    # Keep the existing technician workflow unchanged.
    # ERP override must not turn a technician into a WO creator.
    if role == "technician":
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Work Orders access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    legacy_create_allowed = (
        role in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.create",
        default_allowed=legacy_create_allowed,
    ):
        flash(
            "Access denied: Create Work Order permission is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.wo_list"))


    f = request.form

    # NEW: prefer technician_id; fallback to technician_name
    tech_id_raw = (f.get("technician_id") or "").strip()
    technician_id = int(tech_id_raw) if tech_id_raw.isdigit() else None
    technician_name = (f.get("technician_name") or "").strip()

    if technician_id:
        tech_obj = db.session.get(User, technician_id)
        if not tech_obj or (tech_obj.role or "").lower() != "technician":
            flash("Selected technician is invalid.", "danger")
            return redirect(url_for("inventory.wo_new"))
        technician_name = tech_obj.username  # normalize to username
    else:
        # require at least a name when no id provided
        if not technician_name:
            flash("Technician is required.", "danger")
            return redirect(url_for("inventory.wo_new"))

    job_numbers   = (f.get("job_numbers")   or "").strip()
    brand         = (f.get("brand")         or "").strip()
    model         = (f.get("model")         or "").strip()
    serial        = (f.get("serial")        or "").strip()
    job_type      = (f.get("job_type")      or "BASE").strip().upper()

    def _f(x, default=0.0):
        try: return float(x)
        except Exception: return float(default)

    delivery_fee   = _f(f.get("delivery_fee"), 0)
    markup_percent = _f(f.get("markup_percent"), 0)

    if not job_numbers:
        flash("Job(s) are required.", "danger")
        return redirect(url_for("inventory.wo_new"))

    # normalize job list
    jobs = [j.strip() for j in job_numbers.replace(",", " ").split() if j.strip()]

    # create WO
    wo = WorkOrder(
        technician_id=technician_id,       # NEW
        technician_name=technician_name,   # keep legacy compatibility
        job_numbers=", ".join(jobs),
        brand=brand, model=model, serial=serial,
        job_type=job_type if job_type in ("BASE", "INSURANCE") else "BASE",
        delivery_fee=delivery_fee,
        markup_percent=markup_percent,
        status="search_ordered",
    )
    db.session.add(wo)
    db.session.flush()

    # parse part rows
    import re
    pat = re.compile(r"^rows\[(\d+)\]\[(\w+)\]$")
    tmp = {}
    for k, v in f.items():
        m = pat.match(k)
        if not m: continue
        i = int(m.group(1)); field = m.group(2)
        tmp.setdefault(i, {})[field] = (v or "").strip()

    def _clip20(s: str) -> str: return (s or "").strip()[:20]
    def _clip6(s: str)  -> str: return (s or "").strip()[:6]

    for i in sorted(tmp.keys()):
        row = tmp[i]
        pn = _clip20((row.get("part_number") or "").upper())
        if not pn:
            continue

        alt_raw = (row.get("alt_numbers") or row.get("alt_part_numbers") or "")
        alt_tokens = [_clip20(t) for t in alt_raw.split(",") if t is not None]
        alt_joined = ",".join(alt_tokens)

        try:
            qty = int(row.get("quantity") or 0)
        except Exception:
            qty = 0

        part = WorkOrderPart(
            work_order_id=wo.id,
            part_number=pn,
            alt_numbers=alt_joined,
            part_name=(row.get("part_name") or "").strip(),
            quantity=qty,
            supplier=_clip6(row.get("supplier") or ""),
            backorder_flag=bool(row.get("backorder_flag")),
            status="search_ordered",
        )
        db.session.add(part)

    db.session.commit()
    flash("Work order created.", "success")
    return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

def _render_new_wo_form(prefill=None, units_prefill=None, flash_msg=None):
    """
    Ð ÐµÐ½Ð´ÐµÑ€ Ñ‚Ð¾Ð¹ ÑÐ°Ð¼Ð¾Ð¹ multi-appliance Ñ„Ð¾Ñ€Ð¼Ñ‹ /work_orders/new
    Ð±ÐµÐ· Ñ€ÐµÐ´Ð¸Ñ€ÐµÐºÑ‚Ð°, Ñ ÑƒÐ¶Ðµ Ð²Ð²ÐµÐ´Ñ‘Ð½Ð½Ñ‹Ð¼Ð¸ Ð´Ð°Ð½Ð½Ñ‹Ð¼Ð¸.
    """
    from flask import session, render_template, flash
    from flask_login import current_user
    from models import User

    # recent suppliers (Ñ‡Ñ‚Ð¾Ð± datalist Ð¸ Ñ‚.Ð¿. Ð¾ÑÑ‚Ð°Ð»Ð¸ÑÑŒ ÐºÐ°Ðº Ñ€Ð°Ð½ÑŒÑˆÐµ)
    recent_suppliers = session.get("recent_suppliers", [])

    if flash_msg:
        flash(flash_msg, "warning")

    # ---------- technician dropdown ----------
    # Ñƒ Ñ‚ÐµÐ±Ñ Ð² ÑˆÐ°Ð±Ð»Ð¾Ð½Ðµ "This list includes only users with the technician role."
    tech_users = User.query.filter(
        (User.role == "technician") | (User.role == "TECHNICIAN")
    ).order_by(User.username.asc()).all()

    # ---------- ÑˆÐ°Ð¿ÐºÐ° Ð¾Ñ€Ð´ÐµÑ€Ð° ----------
    # prefill Ð¼Ð¾Ð¶ÐµÑ‚ Ð±Ñ‹Ñ‚ÑŒ WorkOrder (Ð½ÐµÑÐ¾Ñ…Ñ€Ð°Ð½Ñ‘Ð½Ð½Ñ‹Ð¹) Ð¸Ð»Ð¸ dict
    wo_hdr = {
        "technician_id":    "",
        "technician_name":  "",
        "job_numbers":      "",
        "job_type":         "BASE",
        "delivery_fee":     0.0,
        "markup_percent":   0.0,
        "status":           "search_ordered",
    }
    if prefill:
        # Ð°ÐºÐºÑƒÑ€Ð°Ñ‚Ð½Ð¾ ÐºÐ¾Ð¿Ð¸Ñ€ÑƒÐµÐ¼ Ð¿Ð¾Ð»Ñ, ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ
        wo_hdr["technician_id"]   = getattr(prefill, "technician_id",   "") or ""
        wo_hdr["technician_name"] = getattr(prefill, "technician_name", "") or ""
        wo_hdr["job_numbers"]     = getattr(prefill, "job_numbers",     "") or ""
        wo_hdr["job_type"]        = getattr(prefill, "job_type",        "BASE") or "BASE"
        wo_hdr["delivery_fee"]    = getattr(prefill, "delivery_fee",    0.0) or 0.0
        wo_hdr["markup_percent"]  = getattr(prefill, "markup_percent",  0.0) or 0.0
        wo_hdr["status"]          = getattr(prefill, "status",          "search_ordered") or "search_ordered"

    # ---------- Ð±Ð»Ð¾ÐºÐ¸ appliances / units / rows ----------
    # Ð­Ñ‚Ð¾ Ñ‚Ð¾, Ñ‡Ñ‚Ð¾ Ñ‚Ñ‹ ÑÐ¾Ð±Ð¸Ñ€Ð°ÐµÑˆÑŒ Ð²Ð½ÑƒÑ‚Ñ€Ð¸ wo_save Ð² units_payload.
    # Ð•ÑÐ»Ð¸ Ñƒ Ð½Ð°Ñ ÑƒÐ¶Ðµ ÐµÑÑ‚ÑŒ units_prefill (ÑÐ¿Ð°Ñ€ÑÐ¸Ð»Ð¸ Ð¸Ð· Ñ„Ð¾Ñ€Ð¼Ñ‹ Ð¿ÐµÑ€ÐµÐ´ Ð²Ð°Ð»Ð¸Ð´Ð°Ñ†Ð¸ÐµÐ¹),
    # Ñ‚Ð¾ Ð¾Ñ‚Ð´Ð°Ñ‘Ð¼ ÐµÐ³Ð¾; Ð¸Ð½Ð°Ñ‡Ðµ Ð¾Ñ‚Ð´Ð°Ñ‘Ð¼ Ð´ÐµÑ„Ð¾Ð»Ñ‚ Ñ Ð¾Ð´Ð½Ð¸Ð¼ appliance Ð¸ Ð¾Ð´Ð½Ð¾Ð¹ Ð¿ÑƒÑÑ‚Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¾Ð¹.
    if units_prefill:
        units_for_template = units_prefill
    else:
        units_for_template = [{
            "brand": "",
            "model": "",
            "serial": "",
            "rows": [{
                "part_number": "",
                "part_name": "",
                "quantity": 1,
                "alt_numbers": "",
                "warehouse": "",
                "supplier": "",
                "backorder_flag": False,
                "ordered_flag": False,
                "unit_cost": "",
                "line_status": "search_ordered",
                "stock_hint": "",
            }],
        }]

    # Ð’ÐÐ–ÐÐž: ÑÑ‚Ð¾Ñ‚ ÑˆÐ°Ð±Ð»Ð¾Ð½ Ð´Ð¾Ð»Ð¶ÐµÐ½ Ð±Ñ‹Ñ‚ÑŒ Ð¢ÐžÐ§ÐÐž Ñ‚Ð¾Ð¹ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†ÐµÐ¹, ÐºÐ¾Ñ‚Ð¾Ñ€Ð°Ñ Ñƒ Ñ‚ÐµÐ±Ñ Ð½Ð° /work_orders/new ÑÐµÐ¹Ñ‡Ð°Ñ.
    # Ð•ÑÐ»Ð¸ Ð¾Ð½ Ñƒ Ñ‚ÐµÐ±Ñ Ð½Ð°Ð·Ñ‹Ð²Ð°ÐµÑ‚ÑÑ Ð¸Ð½Ð°Ñ‡Ðµ â€“ Ð¿Ð¾Ð´ÑÑ‚Ð°Ð²ÑŒ Ð¿Ñ€Ð°Ð²Ð¸Ð»ÑŒÐ½Ñ‹Ð¹ Ð¿ÑƒÑ‚ÑŒ.
    return render_template(
        "work_orders/new.html",
        wo=wo_hdr,
        units=units_for_template,
        tech_users=tech_users,
        recent_suppliers=recent_suppliers,
        readonly=False,
    )

@inventory_bp.get("/work_orders/newx", endpoint="wo_newx")
@login_required
def wo_newx(prefill_wo=None, prefill_units=None):
    from flask import session, render_template
    recent_suppliers = session.get("recent_suppliers", [])

    # ERP ACCESS PATCH 05 STEP 2 - WO NEWX
    role_low = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    # Keep the existing technician workflow unchanged.
    # ERP override must not turn a technician into a WO creator.
    if role_low == "technician":
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Work Orders access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    legacy_create_allowed = (
        role_low in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.create",
        default_allowed=legacy_create_allowed,
    ):
        flash(
            "Access denied: Create Work Order permission is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.wo_list"))


    if prefill_wo is not None:
        wo = prefill_wo
    else:
        wo = None

    if prefill_units is not None:
        units = prefill_units
    else:
        units = [{
            "brand": "",
            "model": "",
            "serial": "",
            "rows": [{
                "part_number": "",
                "part_name": "",
                "quantity": 1,
                "alt_numbers": "",
                "supplier": "",
                "backorder_flag": False,
                "line_status": "search_ordered",
                "warehouse": "",
                "unit_cost": "",
            }],
        }]

    return render_template(
        "wo_form.html",
        wo=wo,
        units=units,
        readonly=False,
        recent_suppliers=recent_suppliers,
    )

@inventory_bp.post("/work_orders/save", endpoint="wo_save")
@login_required
def wo_save():
    from flask import (
        request,
        session,
        redirect,
        url_for,
        flash,
        current_app,
        render_template,
        jsonify,
    )
    from models import (
        WorkOrder,
        WorkUnit,
        WorkOrderPart,
        User,
        JobReservation,
        WorkOrderAudit,
        WorkOrderEditSession,
    )
    from extensions import db
    from datetime import datetime, timedelta
    from flask_login import current_user
    import re
    from datetime import date
    from sqlalchemy import or_
    from sqlalchemy.orm import selectinload
    import json
    import os


    # ---------- helpers ----------
    def _clip(s, n):
        return (s or "").strip()[:n]

    def _date_or_none(x):
        x = (x or "").strip()
        if not x:
            return None
        try:
            return date.fromisoformat(x)
        except Exception:
            return None

    def _wo_audit(wo_id: int, action: str, message: str, meta: dict | None = None):
        if isinstance(message, str):
            audit_message = message
        else:
            audit_message = json.dumps(message, ensure_ascii=False)

        a = WorkOrderAudit(
            work_order_id=wo_id,
            action=(action or "note")[:40],
            message=audit_message[:4000],
            meta_json=json.dumps(meta or {}, ensure_ascii=False),
            actor_user_id=getattr(current_user, "id", None),
            actor_username=((getattr(current_user, "username", None) or "").strip()[:64] or None),
            created_at=datetime.utcnow(),
        )
        db.session.add(a)

    def _i(x, default=0):
        try:
            return int(x)
        except Exception:
            return int(default)

    def _f(x, default=None):
        if x is None or x == "":
            return default
        try:
            return float(x)
        except Exception:
            return default

    def _b(x):
        return str(x).strip().lower() in ("1", "true", "on", "yes", "y")

    def _safe_detail_redirect(work_order):
        wo_id_val = getattr(work_order, "id", None)
        if wo_id_val:
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id_val))
        return redirect(url_for("inventory.wo_list"))

    def _parse_jobs(raw: str) -> list[str]:
        s = (raw or "").upper()
        parts = re.split(r"[,\s;]+", s)
        cleaned, seen = [], set()
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if p not in seen:
                seen.add(p)
                cleaned.append(p)
        return cleaned

    # âœ… IMPORTANT: must exist before _rerender_same_screen uses it (early returns)
    units_payload = None

    def _rerender_same_screen(msg_text: str, errors=None):
        db.session.rollback()

        current_app.logger.warning(
            "WO_SAVE VALIDATION_400 | wo_id=%s | is_new=%s | ajax=%s | "
            "user=%s | message=%s | errors=%s",
            getattr(wo, "id", None),
            is_new,
            ajax_save,
            getattr(current_user, "username", None),
            msg_text,
            errors,
        )

        # AJAX save must always receive JSON.
        # Returning the full HTML edit page here breaks the JS save flow.
        if ajax_save:
            return jsonify({
                "ok": False,
                "validation_error": True,
                "message": msg_text,
                "errors": errors or {},
            }), 400


        actor_id = getattr(current_user, "id", None)
        actor_username = (getattr(current_user, "username", None) or "").strip()
        now = datetime.utcnow()

        actor_username = (getattr(current_user, "username", None) or "").strip()
        actor_role = (getattr(current_user, "role", None) or "").strip()

        _debug_write(
            f"ACTOR: "
            f"id={actor_id!r} "
            f"user={actor_username!r} "
            f"role={actor_role!r}\n"
        )

        _debug_write(
            "WO_BEFORE: "
            f"wo_id={getattr(wo, 'id', None)!r} "
            f"tech_id={getattr(wo, 'technician_id', None)!r} "
            f"created_by_id={getattr(wo, 'created_by_id', None)!r} "
            f"updated_by_id={getattr(wo, 'updated_by_id', None)!r}\n"
        )

        try:
            if is_new and not getattr(wo, "created_by_id", None):
                wo.created_by_id = actor_id
                if not getattr(wo, "created_at", None):
                    wo.created_at = now
            wo.updated_by_id = actor_id
            wo.updated_at = now

            _debug_write(
                "WO_AFTER_SET: "
                f"created_by_id={getattr(wo, 'created_by_id', None)!r} "
                f"updated_by_id={getattr(wo, 'updated_by_id', None)!r}\n"
            )
        except Exception:
            pass

        flash(msg_text, "warning")

        technicians = _query_technicians()
        recent_suppliers = session.get("recent_suppliers", []) or []

        sel_tid = wo.technician_id
        sel_tname = wo.technician_name or None

        safe_units = units_payload if units_payload else [{
            "brand": wo.brand or "",
            "model": wo.model or "",
            "serial": wo.serial or "",
            "rows": [{
                "id": None,
                "part_number": "",
                "part_name": "",
                "quantity": 1,
                "alt_numbers": "",
                "warehouse": "",
                "supplier": "",
                "backorder_flag": False,
                "line_status": "search_ordered",
                "unit_cost": 0.0,
                "ordered_flag": False,
                "is_insurance_supplied": False,
                "invoice_number": "",
            }],
        }]

        return render_template(
            "wo_form_units.html",
            wo=wo,
            units=safe_units,
            recent_suppliers=recent_suppliers,
            readonly=False,
            technicians=technicians,
            selected_tech_id=sel_tid,
            selected_tech_username=sel_tname,
            errors=(errors or {}),
        ), 400

    def _jobs_set_from_wo(wo_obj) -> set[str]:
        return set(_parse_jobs(getattr(wo_obj, "job_numbers", "") or ""))

    # ---------- access control ----------


    f = request.form

    ajax_save = (
        (f.get("_ajax_save") or "").strip() == "1"
    )

    # --- DEBUG FILE (form keys with invoice_number) ---
    WO_SAVE_DEBUG = current_app.config.get("WO_SAVE_DEBUG", False)

    dbg_path = os.path.join(current_app.instance_path, "wo_save_debug.txt")

    def _debug_write(text: str):
        if not WO_SAVE_DEBUG:
            return
        try:
            with open(dbg_path, "a", encoding="utf-8") as fp:
                fp.write(text)
        except Exception:
            pass

    if WO_SAVE_DEBUG:
        inv_keys = [k for k in f.keys() if "invoice_number" in k]
        with open(dbg_path, "a", encoding="utf-8") as fp:
            fp.write("\n" + "=" * 60 + "\n")
            fp.write("TS: " + datetime.now().isoformat() + "\n")
            fp.write("PATH: /work_orders/save hit\n")
            fp.write("INV_KEYS_COUNT: " + str(len(inv_keys)) + "\n")
            fp.write("INV_KEYS_SAMPLE:\n")
            for k in inv_keys[:20]:
                fp.write(f"  {k} = {f.get(k)!r}\n")

            pn_keys = [k for k in f.keys() if k.endswith("[part_number]")]
            fp.write("PN_KEYS_COUNT: " + str(len(pn_keys)) + "\n")
            fp.write("PN+INV SAMPLE:\n")
            for k in pn_keys[:20]:
                inv_k = k.replace("[part_number]", "[invoice_number]")
                fp.write(f"  {k} = {f.get(k)!r} | {inv_k} = {f.get(inv_k)!r}\n")

    log_keys = sorted(f.keys())
    current_app.logger.debug("WO_SAVE keys (%s): %s", len(log_keys), log_keys[:200])

    # new vs edit
    wo_id = (f.get("wo_id") or "").strip()
    is_new = not wo_id

    # ERP ACCESS PATCH 05 STEP 3A - WO SAVE
    role_low = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    # Technician save behavior is intentionally unchanged.
    if role_low == "technician":
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Work Orders access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    legacy_write_allowed = (
        role_low in ("admin", "superadmin")
    )

    write_permission = (
        "erp.work_orders.create"
        if is_new
        else "erp.work_orders.edit"
    )

    if not ErpAccessService.is_allowed(
        current_user,
        write_permission,
        default_allowed=legacy_write_allowed,
    ):
        if is_new:
            flash(
                "Access denied: Create Work Order permission is disabled.",
                "danger",
            )
        else:
            flash(
                "Access denied: Edit Work Order permission is disabled.",
                "danger",
            )

        return redirect(url_for("inventory.wo_list"))

    # Ð²Ð·ÑÑ‚ÑŒ WorkOrder ÑÑ€Ð°Ð·Ñƒ Ð²Ð¼ÐµÑÑ‚Ðµ Ñ appliances Ð¸ parts
    if is_new:
        wo = WorkOrder()
        loaded_units = []
        loaded_parts = []

    else:
        wo = (
            WorkOrder.query
            .options(
                selectinload(WorkOrder.units)
                .selectinload(WorkUnit.parts),
            )
            .filter(WorkOrder.id == int(wo_id))
            .first_or_404()
        )

        # ==================================================
        # WORK ORDER EDIT LOCK â€” SAVE OWNERSHIP CHECK
        # ==================================================
        actor_id = getattr(current_user, "id", None)

        # WCCR_WO_LOCK_V24_ATOMIC_SAVE_GUARD
        # Conditional UPDATE acquires SQLite writer ownership.
        # Keep this transaction open until the main WO commit.
        from sqlalchemy.exc import OperationalError as _WOLockOperationalError

        # WCCR_WO_LOCK_V4_2_STEP2_TOKEN: Save fencing
        from datetime import datetime as _WCCRTokenDatetime
        _wccr_raw_token = request.form.get("edit_lock_token", "")
        try:
            _wccr_token = _WCCRTokenDatetime.fromisoformat(_wccr_raw_token)
            if _wccr_token.tzinfo is not None:
                _wccr_token = _WCCRTokenDatetime.min
        except (ValueError, TypeError):
            _wccr_token = _WCCRTokenDatetime.min
        _wo_lock_now = datetime.utcnow()
        _wo_lock_cutoff = _wo_lock_now - timedelta(
            seconds=WORK_ORDER_EDIT_LOCK_TIMEOUT_SECONDS
        )

        try:
            if actor_id is None:
                _wo_lock_updated = 0
            else:
                _wo_lock_updated = (
                    WorkOrderEditSession.query
                    .filter(
                        WorkOrderEditSession.work_order_id == wo.id,
                        WorkOrderEditSession.user_id == actor_id,
            WorkOrderEditSession.opened_at == _wccr_token,
                        WorkOrderEditSession.last_seen_at >= _wo_lock_cutoff,
                    )
                    .update(
                        {
                            WorkOrderEditSession.last_seen_at:
                                _wo_lock_now
                        },
                        synchronize_session=False,
                    )
                )
        except _WOLockOperationalError as _wo_lock_exc:
            db.session.rollback()
            _wo_lock_error = str(_wo_lock_exc).lower()
            _wo_lock_busy = any(
                token in _wo_lock_error
                for token in (
                    "database is locked",
                    "database is busy",
                    "sqlite_busy",
                    "sqlite_locked",
                )
            )
            if not _wo_lock_busy:
                raise

            return (
                jsonify({
                    "ok": False,
                    "lost_lock": False,
                    "temporary_error": True,
                    "message": (
                        "Work Order is temporarily busy. "
                        "Please retry saving."
                    ),
                }),
                503,
                {"Retry-After": "3"},
            )

        edit_lock_owner = actor_id if _wo_lock_updated == 1 else None

        if edit_lock_owner != actor_id:
            db.session.rollback()

            if ajax_save:
                return jsonify({
                    "ok": False,
                    "lost_lock": True,
                    "message": (
                        "You no longer have the edit lock for this Work Order. "
                        "Reload the Work Order before making changes."
                    ),
                }), 409

            flash(
                "You no longer have the edit lock for this Work Order. "
                "Your changes were NOT saved. Please reopen the Work Order.",
                "warning",
            )

            return redirect(
                url_for(
                    "inventory.wo_detail",
                    wo_id=wo.id,
                )
            )


        # WCCR_WO_SAVE_409_MINIMAL
        # The existing conditional lock UPDATE has acquired
        # SQLite writer ownership. Check the current WO version.

        _wo_client_version = (
            f.get("wo_updated_at") or ""
        ).strip()

        db.session.expire(wo, ["updated_at", "units"])

        _wo_server_version = (
            wo.updated_at.isoformat()
            if wo.updated_at else ""
        )

        if (
            not _wo_client_version
            or _wo_client_version != _wo_server_version
        ):
            db.session.rollback()

            _wo_conflict_message = (
                "This Work Order was changed in another session. "
                "Your unsaved changes remain in the browser. "
                "Download your draft before reloading."
            )

            if ajax_save:
                return jsonify({
                    "ok": False,
                    "stale_version": True,
                    "lost_lock": False,
                    "message": _wo_conflict_message,
                }), 409

            return _wo_conflict_message, 409

        # We still own the lock.
        # Save itself also counts as activity.


        # ==================================================
        # /WORK ORDER EDIT LOCK
        # ==================================================

        loaded_units = list(wo.units or [])
        loaded_parts = [
            part
            for unit in loaded_units
            for part in (unit.parts or [])
        ]

    # ---------- audit snapshot (before) ----------
    before = None
    if not is_new:
        before = {
            "technician_id": getattr(wo, "technician_id", None),
            "technician_name": (getattr(wo, "technician_name", "") or ""),
            "job_numbers": (getattr(wo, "job_numbers", "") or ""),
            "job_type": (getattr(wo, "job_type", "") or ""),
            "delivery_fee": float(getattr(wo, "delivery_fee", 0.0) or 0.0),
            "markup_percent": float(getattr(wo, "markup_percent", 0.0) or 0.0),
            "status": (getattr(wo, "status", "") or ""),
            "customer_po": (getattr(wo, "customer_po", None) or ""),
            "note": (getattr(wo, "note", None) or ""),
            "units_count": len(loaded_units),
            "parts_count": len(loaded_parts),
        }

    # ---------- Ð·Ð°Ð³Ð¾Ð»Ð¾Ð²Ð¾Ðº / ÑˆÐ°Ð¿ÐºÐ° ----------
    tech_id_raw = (f.get("technician_id") or f.get("technician") or "").strip()
    tech_name_raw = (f.get("technician_name") or f.get("technician") or "").strip()

    tech_id_val = None
    tech_name_val = None

    if tech_id_raw.isdigit():
        try:
            tid = int(tech_id_raw)
            u = db.session.get(User, tid)
            if u:
                tech_id_val = tid
                tech_name_val = (u.username or "").strip().upper()
        except Exception:
            pass

    if not tech_name_val:
        if tech_name_raw:
            tech_name_val = tech_name_raw.strip().upper()
        else:
            tech_name_val = None

    wo.technician_id = tech_id_val
    wo.technician_name = (tech_name_val or "").strip().upper() if tech_name_val else ""

    # job_numbers Ð²ÑÐµÐ³Ð´Ð° Ð² UPPER
    wo.job_numbers = (f.get("job_numbers") or "").upper().strip()
    wo.job_type = (f.get("job_type") or "BASE").strip().upper()
    wo.delivery_fee = _f(f.get("delivery_fee"), 0) or 0.0
    wo.markup_percent = _f(f.get("markup_percent"), 0) or 0.0

    st_field = (f.get("status") or "search_ordered").strip()
    ALLOWED_WO_STATUSES = ("search_ordered", "ordered", "done", "cancel_job")
    wo.status = st_field if st_field in ALLOWED_WO_STATUSES else "search_ordered"

    # Customer PO (Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð´Ð»Ñ INSURANCE, Ð¸Ð½Ð°Ñ‡Ðµ Ñ‡Ð¸ÑÑ‚Ð¸Ð¼)
    po = (f.get("customer_po") or "").strip().upper()
    if (wo.job_type or "").upper() == "INSURANCE":
        wo.customer_po = po or None
    else:
        wo.customer_po = None

    note_raw = (f.get("note") or "").strip()
    wo.note = note_raw or None

    # Ð­Ñ‚Ð¸ Ð¿Ð¾Ð»Ñ ÑÐµÐ¹Ñ‡Ð°Ñ Ð¼Ð°Ð»Ð¾ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÑŽÑ‚ÑÑ Ð² multi-appliance, Ð½Ð¾ Ð¿Ñ€Ð¸Ð²Ð¾Ð´Ð¸Ð¼ Ðº UPPER Ð½Ð° Ð²ÑÑÐºÐ¸Ð¹ ÑÐ»ÑƒÑ‡Ð°Ð¹
    brand_hdr_raw = (f.get("brand") or "").strip().upper()
    model_hdr_raw = _clip(f.get("model"), 25).upper() if f.get("model") else ""
    serial_hdr_raw = _clip(f.get("serial"), 25).upper() if f.get("serial") else ""
    if brand_hdr_raw:
        wo.brand = brand_hdr_raw
    if model_hdr_raw:
        wo.model = model_hdr_raw
    if serial_hdr_raw:
        wo.serial = serial_hdr_raw

    # ---------- Ð’ÐÐ›Ð˜Ð”ÐÐ¦Ð˜Ð¯ Ð·Ð°Ð³Ð¾Ð»Ð¾Ð²ÐºÐ° ----------
    if not tech_name_val:
        if is_new:
            pass
        else:
            db.session.rollback()
            flash("Technician is required before saving Work Order.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

    if not wo.job_numbers:
        if is_new:
            pass
        else:
            db.session.rollback()
            flash("Job number is required.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

    # =========================
    # HARD LOCK CHECK (atomic)
    # =========================
    if is_new:
        now = datetime.utcnow()
        uid = getattr(current_user, "id", None)
        uname = (getattr(current_user, "username", None) or "").strip()

        tokens = _job_tokens(wo.job_numbers)

        if tokens:
            # WCCR SQLITE LOCK SAFETY V1
            # Expired reservations are reused below.
            # Avoid unnecessary DELETE before WO save.

            locked = (
                JobReservation.query
                .filter(
                    JobReservation.job_token.in_(tokens),
                    JobReservation.expires_at >= now,
                    JobReservation.holder_user_id != uid
                )
                .first()
            )
            if locked:
                return _rerender_same_screen(
                    f"Job {locked.job_token} is locked by {locked.holder_username or 'another user'}. Try again later.",
                    errors={"job_numbers": "This job is currently locked by another user."}
                )

            exp = now + timedelta(minutes=15)
            for t in tokens:
                row = JobReservation.query.filter_by(job_token=t).first()
                if not row:
                    row = JobReservation(job_token=t)
                row.holder_user_id = uid
                row.holder_username = uname or None
                row.expires_at = exp
                db.session.add(row)

            db.session.flush()

    # =========================
    # /HARD LOCK CHECK
    # =========================

    # === DUP GUARD ===
    input_jobs = _parse_jobs(wo.job_numbers)

    # âœ… Ð’ÐÐ–ÐÐž: ÐµÑÐ»Ð¸ job_numbers Ð¿ÑƒÑÑ‚Ð¾Ð¹ â€” ÐÐ• Ð´ÐµÐ»Ð°ÐµÐ¼ dup-guard ÑÐµÐ¹Ñ‡Ð°Ñ.
    # ÐŸÑƒÑÑ‚ÑŒ Ð´Ð°Ð»ÑŒÑˆÐµ ÑÐ¾Ð±ÐµÑ€Ñ‘Ñ‚ÑÑ units_payload Ð¸ ÑÑ€Ð°Ð±Ð¾Ñ‚Ð°ÐµÑ‚ _rerender_same_screen(),
    # Ñ‡Ñ‚Ð¾Ð±Ñ‹ ÐÐ• Ð¿Ð¾Ñ‚ÐµÑ€ÑÑ‚ÑŒ Ð²Ð²ÐµÐ´Ñ‘Ð½Ð½Ñ‹Ðµ Ð´Ð°Ð½Ð½Ñ‹Ðµ.
    if input_jobs:
        input_set = set(input_jobs)
        like_filters = [WorkOrder.job_numbers.ilike(f"%{j}%") for j in input_jobs]
        q = WorkOrder.query.filter(or_(*like_filters))
        if not is_new:
            q = q.filter(WorkOrder.id != wo.id)

        possibles = q.order_by(WorkOrder.created_at.desc()).limit(50).all()
        for existing in possibles:
            exist_set = _jobs_set_from_wo(existing)
            if exist_set & input_set:
                flash(
                    f"Work Order for job(s) {', '.join(sorted(exist_set & input_set))} "
                    f"already exists (#{existing.id}).",
                    "warning",
                )
                return _rerender_same_screen(
                    f"Duplicate: Work Order #{existing.id} already exists for job(s) ...",
                    errors={"job_numbers": "Duplicate job number(s)."}
                )

    # ---------- ÑÐ¾Ð±Ñ€Ð°Ñ‚ÑŒ units[...] Ð¸ Ð¸Ñ… rows[...] ----------
    re_unit = re.compile(r"^units\[(\d+)\]\[(brand|model|serial)\]$")
    re_row = re.compile(
        r"^units\[(\d+)\]\[rows\]\[(\d+)\]\[(id|item_type|part_number|part_name|quantity|"
        r"alt_numbers|alt_part_numbers|warehouse|unit_label|supplier|supplier_name|"
        r"invoice_number|eta_date|"
        r"backorder_flag|status|unit_cost|ordered_flag|is_insurance_supplied)\]$"
    )

    units_map = {}
    for key in f.keys():
        m = re_unit.match(key)
        if m:
            ui, name = int(m.group(1)), m.group(2)
            units_map.setdefault(ui, {"rows": {}})
            units_map[ui][name] = f.get(key)
            continue
        m = re_row.match(key)
        if m:
            ui, ri, name = int(m.group(1)), int(m.group(2)), m.group(3)
            units_map.setdefault(ui, {"rows": {}})
            units_map[ui]["rows"].setdefault(ri, {})
            if name in ("ordered_flag", "backorder_flag", "is_insurance_supplied"):
                vals = request.form.getlist(key)
                val = vals[-1] if vals else f.get(key)
            else:
                val = f.get(key)
            units_map[ui]["rows"][ri][name] = val

    # Ð¿Ñ€ÐµÐ²Ñ€Ð°Ñ‚Ð¸Ñ‚ÑŒ units_map -> units_payload
    units_payload = []
    new_rows_count = 0

    for ui in sorted(units_map.keys()):
        u_blk = units_map[ui]
        rows_payload = []

        for ri in sorted(u_blk.get("rows", {}).keys()):
            r = u_blk["rows"][ri]

            pn = (r.get("part_number") or "").strip().upper()
            qty = _i(r.get("quantity") or 0, 0)

            alt_raw = (r.get("alt_numbers") or r.get("alt_part_numbers") or "").strip()
            wh_raw = (r.get("warehouse") or r.get("unit_label") or "").strip()
            sup_raw = (r.get("supplier") or r.get("supplier_name") or "").strip()

            alt_raw = alt_raw.upper()
            wh_raw = wh_raw.upper()
            sup_raw = sup_raw.upper()

            inv_raw = (r.get("invoice_number") or "").strip().upper()
            inv_raw = inv_raw[:32] if inv_raw else ""
            eta_val = _date_or_none(r.get("eta_date"))

            ucost = _f(r.get("unit_cost"), None)
            bo_flag = _b(r.get("backorder_flag"))
            lstatus = (r.get("status") or "search_ordered").strip()
            ord_flag = _b(r.get("ordered_flag"))

            ins_flag = _b(r.get("is_insurance_supplied"))

            part_name_raw = (r.get("part_name") or "").strip().upper()
            part_name_clip = _clip(part_name_raw, 120)

            qty_eff = qty if qty else 1

            row_dict = {
                "id": _i(r.get("id"), 0) or None,
                "item_type": (
                    (r.get("item_type") or "part")
                    .strip()
                    .lower()
                ),
                "part_number": _clip(pn, 80),
                "part_name": part_name_clip,
                "quantity": qty_eff,
                "alt_numbers": _clip(alt_raw, 200),
                "warehouse": _clip(wh_raw, 120),
                "supplier": _clip(sup_raw, 80),
                "invoice_number": inv_raw,
                "eta_date": eta_val,
                "backorder_flag": bo_flag,
                "line_status": lstatus if lstatus in ("search_ordered", "ordered", "done") else "search_ordered",
                "unit_cost": (ucost if (ucost is not None) else 0.0),
                "ordered_flag": ord_flag,
                "is_insurance_supplied": ins_flag,
            }

            if (pn or part_name_clip) and qty_eff > 0:
                new_rows_count += 1
                rows_payload.append(row_dict)
                _debug_write(f"ROWS_PARSED: ui={ui} ri={ri} pn={pn!r} inv={inv_raw!r}\n")

        units_payload.append({
            "brand": (u_blk.get("brand") or "").strip().upper(),
            "model": _clip(u_blk.get("model"), 25).upper(),
            "serial": _clip(u_blk.get("serial"), 25).upper(),
            "rows": rows_payload,
        })

    current_app.logger.debug(
        "WO_SAVE parsed units=%s rows_total=%s",
        len(units_payload),
        sum(len(u.get('rows') or []) for u in units_payload)
    )

    # ---------- Ð’ÐÐ›Ð˜Ð”ÐÐ¦Ð˜Ð¯ (Ð¿Ñ€Ð¾Ð´Ð¾Ð»Ð¶ÐµÐ½Ð¸Ðµ) ----------
    if not tech_name_val:
        if is_new:
            return _rerender_same_screen("Technician is required before saving Work Order.")
        else:
            db.session.rollback()
            flash("Technician is required before saving Work Order.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

    if not wo.job_numbers:
        if is_new:
            return _rerender_same_screen(
                "Job number is required.",
                errors={"job_numbers": "Job number is required."}
            )
        else:
            db.session.rollback()
            flash("Job number is required.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

    if is_new:
        db.session.add(wo)

    # --- allow header-only save ---
    has_any_rows = any(u.get("rows") for u in units_payload)
    has_any_unit_header = any(
        (u.get("brand") or u.get("model") or u.get("serial"))
        for u in units_payload
    )
    if not has_any_rows and not has_any_unit_header:
        current_app.logger.debug(
            "WO_SAVE: no unit rows parsed; saving header only for WO #%s",
            getattr(wo, "id", None) or "(new)"
        )

    # ---------- ÑÐ¾Ñ…Ñ€Ð°Ð½Ð¸Ñ‚ÑŒ Ð¿Ñ€ÐµÐ¶Ð½Ð¸Ðµ ordered_flag / ordered_date ----------
    def _norm_supplier(s):
        s = (s or "").strip()
        return " ".join(s.split()).lower()

    def _unit_key(b, m, s):
        return (
            _clip(b, 80).lower(),
            _clip(m, 25).lower(),
            _clip(s, 25).lower()
        )

    old_index = {}

    if not is_new:
        for old_u in loaded_units:
            uk = _unit_key(
                old_u.brand or "",
                old_u.model or "",
                old_u.serial or "",
            )

            for old_p in list(old_u.parts or []):
                pn = (old_p.part_number or "").strip().upper()
                supn = _norm_supplier(old_p.supplier)

                was_ordered = (
                        bool(getattr(old_p, "ordered_flag", False))
                        or (
                                (getattr(old_p, "status", "") or "").lower()
                                == "ordered"
                        )
                        or (
                                (getattr(old_p, "line_status", "") or "").lower()
                                == "ordered"
                        )
                )

                old_index[(uk, pn, supn)] = (
                    was_ordered,
                    getattr(old_p, "ordered_date", None),
                )

    # =========================================================
    # AUDIT: snapshot parts BEFORE rebuild (for diff)
    # =========================================================
    def _part_key(unit_obj_or_tuple, pn: str, sup: str, row_id=None):
        if row_id:
            return ("id", int(row_id))

        if isinstance(unit_obj_or_tuple, tuple):
            uk = unit_obj_or_tuple
        else:
            uk = _unit_key(
                getattr(unit_obj_or_tuple, "brand", "") or "",
                getattr(unit_obj_or_tuple, "model", "") or "",
                getattr(unit_obj_or_tuple, "serial", "") or "",
            )

        return (uk, (pn or "").strip().upper())

    def _snap_from_existing_workorder(existing_units):
        snap = {}
        for u in existing_units:
            for p in (getattr(u, "parts", []) or []):
                k = _part_key(
                    u,
                    getattr(p, "part_number", ""),
                    getattr(p, "supplier", "") or "",
                    row_id=getattr(p, "id", None),
                )
                snap[k] = {
                    "pn": (getattr(p, "part_number", "") or "").strip().upper(),
                    "name": (getattr(p, "part_name", "") or "")[:120],
                    "qty": int(getattr(p, "quantity", 0) or 0),
                    "warehouse": (getattr(p, "warehouse", "") or getattr(p, "unit_label", "") or "")[:120],
                    "alt_numbers": (getattr(p, "alt_part_numbers", "") or getattr(p, "alt_numbers", "") or "")[:200],
                    "unit_cost": float(getattr(p, "unit_cost", 0.0) or 0.0),
                    "eta_date": str(getattr(p, "eta_date", "") or ""),
                    "supplier": (getattr(p, "supplier", "") or "")[:80],
                    "inv": (getattr(p, "invoice_number", None) or "")[:32],
                    "ordered_flag": bool(getattr(p, "ordered_flag", False)),
                    "ordered_date": (str(getattr(p, "ordered_date", "") or "") or ""),
                    "backorder_flag": bool(getattr(p, "backorder_flag", False)),
                    "is_insurance_supplied": bool(getattr(p, "is_insurance_supplied", False)),
                    "unit": {
                        "brand": (getattr(u, "brand", "") or "")[:80],
                        "model": (getattr(u, "model", "") or "")[:25],
                        "serial": (getattr(u, "serial", "") or "")[:25],
                    }
                }
        return snap

    def _snap_from_units_payload(payload_units):
        snap = {}
        for up in (payload_units or []):
            uk = _unit_key(up.get("brand") or "", up.get("model") or "", up.get("serial") or "")
            for r in (up.get("rows") or []):
                pn = (r.get("part_number") or "").strip().upper()
                sup = (r.get("supplier") or "")
                k = _part_key(uk, pn, sup, row_id=r.get("id"))
                snap[k] = {
                    "pn": pn,
                    "name": (r.get("part_name") or "")[:120],
                    "qty": int(r.get("quantity") or 0),
                    "warehouse": (r.get("warehouse") or "")[:120],
                    "alt_numbers": (r.get("alt_numbers") or "")[:200],
                    "unit_cost": float(r.get("unit_cost") or 0.0),
                    "eta_date": str(r.get("eta_date") or ""),
                    "supplier": (sup or "")[:80],
                    "inv": ((r.get("invoice_number") or "")[:32]).strip().upper(),
                    "ordered_flag": bool(r.get("ordered_flag")),
                    "ordered_date": "",
                    "backorder_flag": bool(r.get("backorder_flag")),
                    "is_insurance_supplied": bool(r.get("is_insurance_supplied")),
                    "unit": {
                        "brand": (up.get("brand") or "")[:80],
                        "model": (up.get("model") or "")[:25],
                        "serial": (up.get("serial") or "")[:25],
                    }
                }
        return snap

    def _diff_parts(before_snap: dict, after_snap: dict):
        before_keys = set(before_snap.keys())
        after_keys = set(after_snap.keys())

        added_keys = sorted(list(after_keys - before_keys))
        removed_keys = sorted(list(before_keys - after_keys))
        common_keys = sorted(list(before_keys & after_keys))

        added = [after_snap[k] for k in added_keys[:50]]
        removed = [before_snap[k] for k in removed_keys[:50]]

        changed = []

        for k in common_keys:
            b = before_snap[k]
            a = after_snap[k]

            delta = {}

            tracked_fields = (
                "qty",
                "unit_cost",
                "warehouse",
                "alt_numbers",
                "inv",
                "supplier",
                "eta_date",
                "ordered_flag",
                "backorder_flag",
                "is_insurance_supplied",
                "name",
            )

            for field_name in tracked_fields:
                if (b.get(field_name) or "") != (a.get(field_name) or ""):
                    delta[field_name] = {
                        "from": b.get(field_name),
                        "to": a.get(field_name)
                    }

            if delta:
                changed.append({
                    "pn": a.get("pn") or b.get("pn"),
                    "changes": delta
                })

        # =========================
        # HUMAN READABLE SUMMARY
        # =========================

        summary_lines = []

        if added:
            added_txt = ", ".join(
                f"{x.get('pn')} x{x.get('qty')} \u2014 {x.get('name')}"
                for x in added[:3]
            )

            if len(added) > 3:
                added_txt += f" +{len(added) - 3} more"

            summary_lines.append({
                "type": "added",
                "text": added_txt
            })

        if removed:
            removed_txt = ", ".join(
                f"{x.get('pn')} x{x.get('qty')} \u2014 {x.get('name')}"
                for x in removed[:3]
            )

            if len(removed) > 3:
                removed_txt += f" +{len(removed) - 3} more"

            summary_lines.append({
                "type": "removed",
                "text": removed_txt
            })

        if changed:
            changed_txt = []

            field_labels = {
                "qty": "Qty",
                "unit_cost": "Unit cost",
                "warehouse": "WH",
                "alt_numbers": "Alt PN#",
                "inv": "INV#",
                "supplier": "Supplier",
                "eta_date": "ETA",
                "ordered_flag": "Ordered",
                "backorder_flag": "B/O",
                "is_insurance_supplied": "INS",
                "name": "Name",
            }

            def fmt_val(v):
                if v is None or v == "":
                    return "\u2014"

                if v is True:
                    return "YES"

                if v is False:
                    return "NO"

                if isinstance(v, (date, datetime)):
                    try:
                        return v.strftime("%Y-%m-%d")
                    except Exception:
                        pass

                s = str(v)

                # prettier ISO datetime
                if "T" in s:
                    s = s.split("T")[0]

                return s

            for c in changed[:5]:
                pn = c.get("pn")
                changes = c.get("changes") or {}

                part_changes = []
                for field_name, diff in changes.items():
                    label = field_labels.get(field_name, field_name)
                    old = fmt_val(diff.get("from"))
                    new = fmt_val(diff.get("to"))
                    part_changes.append(f"{label}: {old} \u2192 {new}")

                changed_txt.append(f"{pn}: " + "; ".join(part_changes))

            txt = " | ".join(changed_txt)

            if len(changed) > 5:
                txt += f" | +{len(changed) - 5} more"

            summary_lines.append({
                "type": "changed",
                "text": txt
            })

        summary = summary_lines

        meta = {
            "parts": {
                "added_count": len(added),
                "removed_count": len(removed),
                "changed_count": len(changed),
                "added": added,
                "removed": removed,
                "changed": changed,
            }
        }

        return summary, meta


    parts_before_snap = (
        _snap_from_existing_workorder(loaded_units)
        if not is_new
        else {}
    )
    parts_after_snap = _snap_from_units_payload(units_payload or [])
    parts_summary, parts_meta = _diff_parts(parts_before_snap, parts_after_snap)


    # ---------- update existing units/parts instead of full delete/recreate ----------


    suppliers_seen = []
    suppliers_seen_lower = set()

    existing_units = loaded_units
    saved_parts = []

    # delete extra old units if user removed appliance from form
    if len(existing_units) > len(units_payload):
        for old_u in existing_units[len(units_payload):]:
            db.session.delete(old_u)

    for ui, up in enumerate(units_payload):
        # reuse existing unit by position, or create new one
        if ui < len(existing_units):
            unit = existing_units[ui]
        else:
            unit = WorkUnit(work_order=wo)
            db.session.add(unit)

        unit.brand = (up.get("brand") or "").strip().upper()
        unit.model = _clip(up.get("model"), 25).upper()
        unit.serial = _clip(up.get("serial"), 25).upper()

        # index existing parts by ID
        existing_parts = {
            int(p.id): p
            for p in list(getattr(unit, "parts", []) or [])
            if getattr(p, "id", None)
        }

        seen_part_ids = set()

        uk = _unit_key(unit.brand or "", unit.model or "", unit.serial or "")

        for r in (up.get("rows") or []):
            row_id = _i(r.get("id"), 0)

            if row_id and row_id in existing_parts:
                wop = existing_parts[row_id]
                seen_part_ids.add(row_id)
            else:
                wop = WorkOrderPart(work_order=wo, unit=unit)
                db.session.add(wop)

            sup = r.get("supplier") or ""

            if sup:
                norm = " ".join(sup.split())
                norm_lower = norm.lower()

                if norm and norm_lower not in suppliers_seen_lower:
                    suppliers_seen_lower.add(norm_lower)
                    suppliers_seen.append(norm)

            pn_upper = (r.get("part_number") or "").strip().upper()
            sup_norm = _norm_supplier(sup)

            ord_in = bool(r.get("ordered_flag"))
            ins_flag = bool(r.get("is_insurance_supplied"))

            prev_state = old_index.get((uk, pn_upper, sup_norm))
            prev_was_ordered, prev_date = (prev_state if prev_state else (False, None))

            if ord_in:
                ord_date = prev_date if (prev_was_ordered and prev_date) else date.today()
            else:
                ord_date = None
                ord_in = False

            inv = (r.get("invoice_number") or "").strip().upper()
            inv = inv[:32] if inv else None

            wop.work_order = wo
            wop.unit = unit
            item_type = (
                (r.get("item_type") or "part")
                .strip()
                .lower()
            )

            if item_type not in ("part", "tool"):
                item_type = "part"

            wop.item_type = item_type
            wop.part_number = pn_upper
            wop.part_name = (r.get("part_name") or None)
            wop.quantity = int(r.get("quantity") or 0)
            wop.alt_part_numbers = (r.get("alt_numbers") or None)
            wop.alt_numbers = (r.get("alt_numbers") or None)
            wop.supplier = (sup or None)
            wop.backorder_flag = bool(r.get("backorder_flag"))
            wop.status = "ordered" if ord_in else "search_ordered"
            wop.line_status = "ordered" if ord_in else "search_ordered"
            wop.ordered_flag = ord_in
            wop.ordered_date = ord_date
            wop.is_insurance_supplied = ins_flag
            wop.invoice_number = inv
            wop.eta_date = r.get("eta_date")

            if hasattr(wop, "warehouse"):
                wop.warehouse = (r.get("warehouse") or "")[:120]

            wop.unit_label = (r.get("warehouse") or "")[:120] or None

            if hasattr(wop, "unit_cost"):
                uc = r.get("unit_cost")
                if uc is not None and uc != "":
                    try:
                        wop.unit_cost = float(uc)
                    except Exception:
                        wop.unit_cost = None

            saved_parts.append(wop)

            _debug_write(
                f"UPDATE PART: wo={getattr(wo, 'id', None)} "
                f"wop_id={getattr(wop, 'id', None)} "
                f"pn={pn_upper} inv={inv!r}\n"
            )



        # delete only parts removed from this unit
        for old_id, old_part in existing_parts.items():
            if old_id not in seen_part_ids:
                db.session.delete(old_part)


    try:
        db.session.flush()

    except Exception as e:
        db.session.rollback()
        flash(f"Failed to save units on Work Order: {e}", "danger")
        return _safe_detail_redirect(wo)

    if units_payload:
        first_unit = units_payload[0]
        wo.brand = (first_unit.get("brand") or "").strip() or None
        wo.model = _clip(first_unit.get("model"), 25) or None
        wo.serial = _clip(first_unit.get("serial"), 25) or None

    # =========================
    # AUTO STATUS REEVALUATION
    # =========================
    all_parts = saved_parts

    has_ordered = False
    all_issued = bool(all_parts)

    for p in all_parts:
        is_ordered = (
                bool(getattr(p, "ordered_flag", False)) or
                ((getattr(p, "status", "") or "").lower() == "ordered") or
                ((getattr(p, "line_status", "") or "").lower() == "ordered")
        )

        issued_qty = int(getattr(p, "issued_qty", 0) or 0)
        qty = int(getattr(p, "quantity", 0) or 0)

        if is_ordered:
            has_ordered = True

        if issued_qty < qty:
            all_issued = False

    is_superadmin = ((getattr(current_user, "role", "") or "").strip().lower() == "superadmin")
    before_status = ((before or {}).get("status") or "").strip()
    submitted_status = (f.get("status") or "").strip()

    superadmin_changed_status = (
            is_superadmin
            and not is_new
            and submitted_status
            and submitted_status != before_status
    )

    # cancel_job is manual and must not be overwritten
    # superadmin manual change is respected only when status was actually changed
    if wo.status == "cancel_job" or superadmin_changed_status:
        pass
    else:
        if has_ordered and not all_issued:
            wo.status = "ordered"
        elif all_issued and all_parts:
            wo.status = "done"
        else:
            wo.status = "search_ordered"


    # ---------- FINAL AUDIT (MUST BE RIGHT BEFORE COMMIT) ----------
    actor_id = getattr(current_user, "id", None)
    now = datetime.utcnow()

    if is_new and not getattr(wo, "created_by_id", None):
        wo.created_by_id = actor_id
        if not getattr(wo, "created_at", None):
            wo.created_at = now

    wo.updated_by_id = actor_id
    wo.updated_at = now

    # ---------- audit snapshot (after) + enqueue activity log ----------
    after = {
        "technician_id": getattr(wo, "technician_id", None),
        "technician_name": (getattr(wo, "technician_name", "") or ""),
        "job_numbers": (getattr(wo, "job_numbers", "") or ""),
        "job_type": (getattr(wo, "job_type", "") or ""),
        "delivery_fee": float(getattr(wo, "delivery_fee", 0.0) or 0.0),
        "markup_percent": float(getattr(wo, "markup_percent", 0.0) or 0.0),
        "status": (getattr(wo, "status", "") or ""),
        "customer_po": (getattr(wo, "customer_po", None) or ""),
        "note": (getattr(wo, "note", None) or ""),
        "units_count": len(units_payload),
        "parts_count": len(saved_parts),
    }

    try:
        if is_new:
            db.session.flush()
            _wo_audit(getattr(wo, "id", None) or 0, "created", "Work order created", meta=after)
        else:
            header_changed = {}

            header_labels = {
                "technician_name": "Technician",
                "job_numbers": "Job(s)",
                "job_type": "Job type",
                "delivery_fee": "Delivery fee",
                "markup_percent": "Markup %",
                "status": "Status",
                "customer_po": "Customer PO #",
                "note": "Note",
            }

            def fmt_audit_val(v):
                if v is None or v == "":
                    return "\u2014"
                if v is True:
                    return "YES"
                if v is False:
                    return "NO"
                return str(v)

            for k in (
                    "technician_name", "job_numbers", "job_type",
                    "delivery_fee", "markup_percent", "status", "customer_po", "note"
            ):
                if (before or {}).get(k) != after.get(k):
                    header_changed[k] = {
                        "from": (before or {}).get(k),
                        "to": after.get(k),
                    }

            msg_bits = []

            if header_changed:
                header_text = []
                for k, diff in header_changed.items():
                    label = header_labels.get(k, k)
                    header_text.append(
                        f"{label}: {fmt_audit_val(diff.get('from'))} \u2192 {fmt_audit_val(diff.get('to'))}"
                    )

                msg_bits.append({
                    "type": "header_changed",
                    "text": " | ".join(header_text)
                })
            if parts_summary:
                msg_bits.extend(parts_summary)

            if msg_bits:
                msg = msg_bits
            else:
                msg = "Saved (no changes)"

            meta = {
                "header": header_changed,
                **(parts_meta or {}),
            }

            _wo_audit(wo.id, "updated", msg, meta=meta)

    except Exception:
        pass


    saved_wo_id = int(wo.id)
    saved_job_numbers = wo.job_numbers

    # Save primitive value BEFORE commit.
    # After commit SQLAlchemy may expire the WO object.
    saved_updated_at = (
        wo.updated_at.isoformat()
        if wo.updated_at
        else ""
    )

    # ---------- MAIN COMMIT ----------
    try:
        db.session.commit()



        if WO_SAVE_DEBUG:
            fresh = db.session.get(WorkOrder, saved_wo_id)
            _debug_write(
                "WO_AFTER_COMMIT: "
                f"wo_id={saved_wo_id} "
                f"tech_id={getattr(fresh, 'technician_id', None)!r} "
                f"created_by_id={getattr(fresh, 'created_by_id', None)!r} "
                f"updated_by_id={getattr(fresh, 'updated_by_id', None)!r}\n"
            )

            _debug_write("AFTER COMMIT WO AUDIT:\n")
            _debug_write(
                f"  current_user.id={getattr(current_user, 'id', None)} "
                f"username={getattr(current_user, 'username', None)!r}\n"
            )
            _debug_write(f"  wo.id={saved_wo_id}\n")
            _debug_write(
                f"  db.created_by_id={getattr(fresh, 'created_by_id', None)} "
                f"created_by_user={(fresh.created_by_user.username if fresh.created_by_user else None)!r}\n"
            )
            _debug_write(
                f"  db.updated_by_id={getattr(fresh, 'updated_by_id', None)} "
                f"updated_by_user={(fresh.updated_by_user.username if fresh.updated_by_user else None)!r}\n"
            )

            rows = (
                WorkOrderPart.query
                .filter_by(work_order_id=saved_wo_id)
                .with_entities(WorkOrderPart.part_number, WorkOrderPart.invoice_number, WorkOrderPart.eta_date)
                .all()
            )

            _debug_write("AFTER COMMIT DB:\n")
            for pn, inv, eta in rows:
                _debug_write(f"  pn={pn} inv={inv!r} eta={eta!r}\n")

        if not ajax_save:
            flash("Work Order saved.", "success")

    except Exception as e:
        db.session.rollback()
        current_app.logger.exception("WO_SAVE commit failed")
        flash(f"Failed to save Work Order: {e}", "danger")
        return _safe_detail_redirect(wo)

    # âœ… RELEASE reservation only after successful NEW WO save
    if is_new:
        try:
            tokens2 = _job_tokens(saved_job_numbers)
            if tokens2:
                JobReservation.query.filter(
                    JobReservation.job_token.in_(tokens2),
                    JobReservation.holder_user_id == actor_id
                ).delete(synchronize_session=False)
                db.session.commit()
        except Exception:
            db.session.rollback()
            current_app.logger.exception("WO_SAVE failed to release job reservation")

    # ---------- remember suppliers ----------
    if suppliers_seen:
        cur = session.get("recent_suppliers", [])
        merged, seen = [], set()
        for x in suppliers_seen + list(cur):
            xl = x.lower()
            if xl in seen:
                continue
            seen.add(xl)
            merged.append(x)
        session["recent_suppliers"] = merged[:20]
        session.modified = True
    # AJAX Save used by Issue Selected.
    # WO is already committed; do not reload the edit page.
    if ajax_save:
        return jsonify({
            "ok": True,
            "wo_id": saved_wo_id,
            "updated_at": saved_updated_at,
            "issue_url": url_for(
                "inventory.wo_issue_instock",
                wo_id=saved_wo_id,
            ),
        })

    after_save = (request.form.get("_after_save") or "").strip()
    save_clicked = (request.form.get("_save_clicked") or "").strip()

    # ÐµÑÐ»Ð¸ ÑÑ‚Ð¾ Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ð¹ Save â€” Ð¸Ð³Ð½Ð¾Ñ€Ð¸Ñ€ÑƒÐµÐ¼ auto_issue Ð¿Ð¾Ð»Ð½Ð¾ÑÑ‚ÑŒÑŽ
    if save_clicked:
        return redirect(
            url_for(
                "inventory.wo_detail",
                wo_id=saved_wo_id,
            )
        )

    # Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÐµÑÐ»Ð¸ ÑÑ‚Ð¾ Ñ€ÐµÐ°Ð»ÑŒÐ½Ð¾ Issue flow
    if after_save == "edit_auto_issue":
        return redirect(
            url_for(
                "inventory.wo_edit",
                wo_id=saved_wo_id,
                auto_issue=1,
            )
        )

    return redirect(
        url_for(
            "inventory.wo_detail",
            wo_id=saved_wo_id,
        )
    )

@inventory_bp.get("/work_orders")
@login_required
def wo_list():
    """
    Unified search for Work Orders.

    GET params:
      q       - free text (tech name, job#, brand, model, part#, alt part#, part name)
      from    - date (YYYY-MM-DD)
      to      - date (YYYY-MM-DD)
      tech_id - technician id (admin/superadmin only; technicians ignored)
      type    - BASE | INSURANCE
      status  - search_ordered | ordered | done | cancel_job
    """
    # ERP ACCESS PATCH 05 STEP 1A - WO LIST ACCESS
    # Technician workflow is intentionally preserved unchanged.
    # ERP Work Orders overrides currently apply only to non-technicians.
    role_low = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    if role_low != "technician":
        if not ErpAccessService.is_allowed(
            current_user,
            "erp.work_orders.access",
            default_allowed=True,
        ):
            flash(
                "Access denied: Work Orders access is disabled.",
                "danger",
            )
            return redirect(
                url_for("inventory.dashboard")
            )

    from datetime import datetime, timedelta
    from sqlalchemy import and_, or_, func, String
    from sqlalchemy.orm import joinedload
    from models import IssuedBatch, IssuedPartRecord
    import re

    # -----------------------------
    # helper: token-safe job match
    # -----------------------------
    def _job_token_match(col, tok: str):
        """
        SQLite-safe token match for WorkOrder.job_numbers.

        - digits: matches as standalone token, not as substring inside longer digits
          handles: '991472', '991472 991929', 'RETURN 991472 991929'
        - alnum: space/edge boundaries
        """
        tok = (tok or "").strip()
        if not tok:
            return False

        c = func.coalesce(func.trim(col), "")

        return or_(
            c == tok,
            c.like(f"{tok} %"),
            c.like(f"% {tok} %"),
            c.like(f"% {tok}"),
            c.like(f"{tok},%"),
            c.like(f"%,{tok},%"),
            c.like(f"%,{tok}"),
        )

    # ---- incoming params ----
    qtext = (request.args.get("q") or "").strip()
    dfrom = (request.args.get("from") or "").strip()
    dto   = (request.args.get("to")   or "").strip()

    tech_id_raw = (request.args.get("tech_id") or "").strip()
    type_raw    = (request.args.get("type")    or "").strip().upper()
    status_raw  = (request.args.get("status")  or "").strip()

    tech_id = int(tech_id_raw) if tech_id_raw.isdigit() else None
    job_type = type_raw if type_raw in ("BASE", "INSURANCE") else ""
    ALLOWED_STATUSES = ("search_ordered", "ordered", "done", "cancel_job")
    status = status_raw if status_raw in ALLOWED_STATUSES else ""

    # --- UI markers (so you can show: "Matched by Invoice #1005") ---
    matched_by_invoice = False
    matched_invoice_number = ""
    invoice_matched_wo_ids = set()

    # ---- base query ----
    q = (
        db.session.query(WorkOrder)
        .options(
            joinedload(WorkOrder.created_by_user),
            joinedload(WorkOrder.updated_by_user),
        )
    )
    filters = []
    joined_parts = False

    # ---- technician visibility restriction ----
    if is_technician():
        me_id   = getattr(current_user, "id", None)
        me_name = (getattr(current_user, "username", "") or "").strip()
        filters.append(or_(
            WorkOrder.technician_id == me_id,
            func.trim(WorkOrder.technician_name) == me_name,
        ))
        tech_id = None  # Ñ‚ÐµÑ…Ð½Ð¸ÐºÑƒ Ð½ÐµÐ»ÑŒÐ·Ñ Ð²Ñ‹Ð±Ð¸Ñ€Ð°Ñ‚ÑŒ Ñ‡ÑƒÐ¶Ð¾Ð³Ð¾ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ°

    # ---- explicit filters (Apply) ----
    if tech_id:
        filters.append(WorkOrder.technician_id == tech_id)

    if job_type:
        filters.append(WorkOrder.job_type == job_type)

    if status:
        filters.append(WorkOrder.status == status)

    # ---- free-text search ----
    if qtext:
        like = f"%{qtext}%"

        # join parts
        q = q.outerjoin(WorkOrderPart, WorkOrderPart.work_order_id == WorkOrder.id)
        joined_parts = True

        conds = [
            WorkOrder.technician_name.ilike(like),
            WorkOrder.job_numbers.ilike(like),
            WorkOrder.brand.ilike(like),
            WorkOrder.model.ilike(like),

            WorkOrderPart.part_number.ilike(like),
            WorkOrderPart.alt_part_numbers.ilike(like),
            WorkOrderPart.part_name.ilike(like),

            # Customer PO
            func.coalesce(WorkOrder.customer_po, "").ilike(like),

            # Supplier/Receiving INV# shown in WO detail table (usually stored on WorkOrderPart)
            func.coalesce(WorkOrderPart.invoice_number, "").ilike(like),
        ]

        qnorm = qtext.strip()

        # =====================================================
        # EXACT ISSUED INVOICE SEARCH
        # If q is an existing invoice number, invoice lookup
        # gets priority over the broad Search(any).
        # =====================================================
        if qnorm.isdigit():
            inv_raw = qnorm
            inv_trim = inv_raw.lstrip("0") or "0"
            inv_z6 = inv_trim.zfill(6)

            inv_variants = {inv_raw, inv_trim, inv_z6}
            inv_int = int(inv_trim)

            ref_jobs = set()

            # ---------------------------------------------
            # Search exact invoice in IssuedBatch
            # ---------------------------------------------
            qb = (
                db.session.query(IssuedBatch.reference_job)
                .filter(
                    or_(
                        func.trim(
                            func.cast(
                                IssuedBatch.invoice_number,
                                String
                            )
                        ).in_(list(inv_variants)),

                        IssuedBatch.invoice_number == inv_int,
                    )
                )
            )

            for (ref,) in qb.all():
                if ref:
                    ref_jobs.add(str(ref).strip())

            # ---------------------------------------------
            # Fallback for old IssuedPartRecord rows
            # ---------------------------------------------
            qr = (
                db.session.query(IssuedPartRecord.reference_job)
                .filter(
                    or_(
                        func.trim(
                            func.cast(
                                IssuedPartRecord.invoice_number,
                                String
                            )
                        ).in_(list(inv_variants)),

                        IssuedPartRecord.invoice_number == inv_int,
                    )
                )
            )

            for (ref,) in qr.all():
                if ref:
                    ref_jobs.add(str(ref).strip())

            # -------------------------------------------------
            # Exact invoice exists -> search WO only by jobs
            # belonging to that invoice.
            # -------------------------------------------------
            if ref_jobs:
                matched_by_invoice = True
                matched_invoice_number = qnorm

                invoice_job_tokens = []

                for ref in ref_jobs:
                    clean_ref = (ref or "").strip()

                    # RETURN 1015959 -> 1015959
                    if clean_ref.upper().startswith("RETURN"):
                        clean_ref = clean_ref[6:].strip()

                    for tok in re.findall(
                        r"[A-Za-z0-9]+",
                        clean_ref
                    ):
                        tok = (tok or "").strip()

                        if tok:
                            invoice_job_tokens.append(tok)

                # Remove duplicates, preserve order
                seen = set()
                invoice_job_tokens = [
                    tok
                    for tok in invoice_job_tokens
                    if not (tok in seen or seen.add(tok))
                ]

                if invoice_job_tokens:
                    invoice_wo_conditions = [
                        _job_token_match(
                            WorkOrder.job_numbers,
                            tok
                        )
                        for tok in invoice_job_tokens
                    ]

                    # IMPORTANT:
                    # Replace broad Search(any) conditions.
                    # Do NOT append to them.
                    conds = invoice_wo_conditions

                    # Existing UI marker support
                    id_q = (
                        db.session.query(WorkOrder.id)
                        .filter(
                            or_(*invoice_wo_conditions)
                        )
                    )

                    # Respect technician/access/explicit filters
                    if filters:
                        id_q = id_q.filter(
                            and_(*filters)
                        )

                    invoice_matched_wo_ids = {
                        int(row[0])
                        for row in id_q.all()
                    }


        filters.append(or_(*conds))

    # ---- created_at date range (inclusive) ----
    if dfrom:
        try:
            start_dt = datetime.strptime(dfrom, "%Y-%m-%d")
            filters.append(WorkOrder.created_at >= start_dt)
        except ValueError:
            pass

    if dto:
        try:
            end_dt = datetime.strptime(dto, "%Y-%m-%d") + timedelta(days=1) - timedelta(seconds=1)
            filters.append(WorkOrder.created_at <= end_dt)
        except ValueError:
            pass

    # ---- apply filters ----
    if filters:
        q = q.filter(and_(*filters))

    # ---- avoid duplicate WO rows if multiple parts match
    if joined_parts:
        q = q.distinct(WorkOrder.id)

    # WCCR_WO_SEARCH_MATCH_V2
    search_match_labels = {}

    # ---- fetch rows ----
    MAX_LIMIT = 200

    # -------------------------------------------------
    # Technician tablet view:
    # newest issued invoice first
    # Everyone else:
    # default WO created_at sorting
    # -------------------------------------------------
    if is_technician():

        last_issue_subq = (
            db.session.query(
                IssuedBatch.reference_job.label("ref_job"),
                func.max(IssuedBatch.issue_date).label("last_issued_at")
            )
            .group_by(IssuedBatch.reference_job)
            .subquery()
        )

        q = q.outerjoin(
            last_issue_subq,
            func.coalesce(WorkOrder.job_numbers, "").like(
                "%" + func.coalesce(last_issue_subq.c.ref_job, "") + "%"
            )
        )

        base_q = q.order_by(
            last_issue_subq.c.last_issued_at.desc().nullslast(),
            WorkOrder.created_at.desc()
        )

    else:
        base_q = q.order_by(WorkOrder.created_at.desc())

    has_filters = any([
        bool(qtext),
        bool(dfrom),
        bool(dto),
        bool(tech_id),
        bool(job_type),
        bool(status),
    ])

    # IMPORTANT: limit only when no filters
    if not has_filters:
        base_q = base_q.limit(MAX_LIMIT)

    items = base_q.all()

    # WCCR_WO_SEARCH_MATCH_V2: result explanations
    if qtext:
        needle = qtext.casefold()

        for wo in items:
            label = None

            jobs = re.findall(
                r"[A-Za-z0-9]+",
                str(wo.job_numbers or "")
            )

            if any(j.casefold() == needle for j in jobs):
                label = "Exact Job #" + qtext

            elif needle in str(wo.job_numbers or "").casefold():
                label = "Job #" + str(wo.job_numbers)

            if (
                matched_by_invoice
                and wo.id in invoice_matched_wo_ids
            ):
                label = "Invoice #" + matched_invoice_number

            if label is None:
                for part in wo.parts:
                    for title, value in (
                        ("Part #", part.part_number),
                        ("Alt Part #", part.alt_part_numbers),
                        ("Supplier Invoice #", part.invoice_number),
                        ("Part Name: ", part.part_name),
                    ):
                        value = str(value or "").strip()
                        if value and needle in value.casefold():
                            label = title + value
                            break

                    if label:
                        break

            if label is None:
                for title, value in (
                    ("Customer PO: ", wo.customer_po),
                    ("Technician: ", wo.technician_name),
                    ("Brand: ", wo.brand),
                    ("Model: ", wo.model),
                ):
                    value = str(value or "").strip()
                    if value and needle in value.casefold():
                        label = title + value
                        break

            if label:
                search_match_labels[wo.id] = label

    count_items = len(items)

    # ---- datalist hints ----
    tech_suggestions = (
        db.session.query(WorkOrder.technician_name)
        .distinct().order_by(WorkOrder.technician_name.asc()).limit(50).all()
    )
    brand_model_suggestions = (
        db.session.query(WorkOrder.brand, WorkOrder.model)
        .distinct().limit(100).all()
    )
    recent_parts = (
        db.session.query(WorkOrderPart.part_number, WorkOrderPart.part_name)
        .distinct().limit(100).all()
    )
    hint_values_set = set()
    for (t_name,) in tech_suggestions:
        if t_name: hint_values_set.add(t_name)
    for (b, m) in brand_model_suggestions:
        combo = ((b or '') + ' ' + (m or '')).strip()
        if combo: hint_values_set.add(combo)
    for (pn, pname) in recent_parts:
        if pn: hint_values_set.add(pn)
        if pname: hint_values_set.add(pname)
    hint_values = sorted(hint_values_set)

    # ---- technicians for dropdown ----
    try:
        technicians = (
            db.session.query(User.id, User.username)
            .filter(func.lower(User.role) == "technician")
            .order_by(User.username.asc())
            .all()
        )
    except Exception:
        technicians = []

    # ---- filters context for template ----
    filters_ctx = {
        "q": qtext,
        "from": dfrom,
        "to": dto,
        "tech_id": tech_id,
        "type": job_type,
        "status": status,
    }

    return render_template(
        "wo_list.html",
        search_match_labels=search_match_labels,
        items=items,
        count_items=count_items,
        hint_values=hint_values,
        technicians=technicians,
        filters=filters_ctx,

        # âœ… NEW: UI markers
        matched_by_invoice=matched_by_invoice,
        matched_invoice_number=matched_invoice_number,
        invoice_matched_wo_ids=invoice_matched_wo_ids,
    )


@inventory_bp.post("/work_orders/<int:wo_id>/issue_instock", endpoint="wo_issue_instock")
@login_required
def wo_issue_instock(wo_id):
    # Ð´Ð¾ÑÑ‚ÑƒÐ¿
    # ERP ACCESS PATCH 04A-v2 STEP 4 - WO INVENTORY ISSUE
    # This endpoint mutates Inventory from inside a Work Order.
    # Module DENY always wins.
    # DEFAULT for the action preserves the old admin/superadmin rule.
    legacy_admin_allowed = (
        (getattr(current_user, "role", "") or "").strip().lower()
        in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Inventory access is disabled.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_detail",
                wo_id=wo_id,
            )
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.issue",
        default_allowed=legacy_admin_allowed,
    ):
        flash(
            "Access denied: Issue Parts permission is disabled.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_detail",
                wo_id=wo_id,
            )
        )

    import re
    from urllib.parse import urlencode
    from markupsafe import Markup
    # from sqlalchemy import func
    from datetime import datetime
    from time import perf_counter
    from flask import current_app, request, session
    from extensions import db
    from models import (
        WorkOrder,
        WorkOrderPart,
        Part,
        IssuedPartRecord,
        IssuedBatch,
        WorkOrderAudit,
        WorkOrderEditSession,
    )
    import json
    from services.accounting_service import create_ledger_charges_for_records
    from services.asset_assignment_service import (
        AssetAssignmentError,
        assign_tool_from_work_order,
    )

    t_issue_total = perf_counter()
    t_issue_mark = t_issue_total
    issue_perf_rows = []

    def _issue_perf(name):
        nonlocal t_issue_mark

        now = perf_counter()

        issue_perf_rows.append(
            (
                name,
                now - t_issue_mark,
                now - t_issue_total,
            )
        )

        t_issue_mark = now

    def _issue_perf_log():
        total = perf_counter() - t_issue_total

        parts = [
            f"{name}={step:.3f}s"
            for name, step, _total in issue_perf_rows
        ]

        current_app.logger.warning(
            "WO_ISSUE PERF wo=%s total=%.3fs | %s",
            wo_id,
            total,
            " | ".join(parts),
        )

    wo = WorkOrder.query.get_or_404(wo_id)
    is_ins_job = ((wo.job_type or "").upper() == "INSURANCE")

    _issue_perf("load_wo")

    def _release_edit_lock_in_transaction():
        """
        Schedule deletion of this user's WO edit lock.

        IMPORTANT:
        No commit here.
        The lock is deleted together with the main Issue transaction.
        """
        uid = getattr(current_user, "id", None)

        if not uid:
            return

        (
            WorkOrderEditSession.query
            .filter(
                WorkOrderEditSession.work_order_id == wo_id,
                WorkOrderEditSession.user_id == uid,
                *([WorkOrderEditSession.opened_at == _wccr_issue_token] if _wccr_issue_fenced else []),
            )
            .delete(
                synchronize_session=False
            )
        )

    # --- clear flags ONLY when line is fully satisfied ---
    def _clear_bo_and_ord(line: WorkOrderPart):
        # B/O
        line.backorder_flag = False

        # ORD: clear flag + date
        line.ordered_flag = False
        line.ordered_date = None

        # ensure is_ordered() doesn't stay True via status/line_status == "ordered"
        if (line.status or "").strip().lower() == "ordered":
            line.status = "search_ordered"
        if (line.line_status or "").strip().lower() == "ordered":
            line.line_status = "search_ordered"

    # --- audit helper: who changed WO ---
    def _touch_wo():
        try:
            if hasattr(wo, "updated_by_id"):
                wo.updated_by_id = getattr(current_user, "id", None)
            elif hasattr(wo, "updated_by"):
                wo.updated_by = getattr(current_user, "username", None)
        except Exception:
            pass
        try:
            wo.updated_at = datetime.utcnow()
        except Exception:
            pass
        db.session.add(wo)


    # WCCR_WO_LOCK_V42_STEP5_V21
    # Validate the editor's tab token before issuing inventory.

    _wccr_issue_fenced = (
        (request.form.get("_operation") or "").strip()
        == "save_and_issue"
    )

    _wccr_issue_token = None

    if _wccr_issue_fenced:
        from datetime import timedelta as _wccr_issue_timedelta
        from sqlalchemy.exc import OperationalError as _wccr_issue_db_error

        _wccr_issue_raw = (
            request.form.get("edit_lock_token") or ""
        ).strip()

        try:
            _wccr_issue_token = datetime.fromisoformat(
                _wccr_issue_raw
            )

            if _wccr_issue_token.tzinfo is not None:
                raise ValueError("Timezone-aware token")

        except (ValueError, TypeError):
            db.session.rollback()

            flash(
                "Issue cancelled: invalid edit session. "
                "Reopen the Work Order.",
                "danger",
            )

            return redirect(
                url_for("inventory.wo_detail", wo_id=wo_id)
            )

        _wccr_issue_now = datetime.utcnow()

        _wccr_issue_cutoff = (
            _wccr_issue_now
            - _wccr_issue_timedelta(
                seconds=WORK_ORDER_EDIT_LOCK_TIMEOUT_SECONDS
            )
        )

        try:
            _wccr_issue_updated = (
                WorkOrderEditSession.query
                .filter(
                    WorkOrderEditSession.work_order_id == wo_id,
                    WorkOrderEditSession.user_id ==
                        getattr(current_user, "id", None),
                    WorkOrderEditSession.opened_at ==
                        _wccr_issue_token,
                    WorkOrderEditSession.last_seen_at >=
                        _wccr_issue_cutoff,
                )
                .update(
                    {
                        WorkOrderEditSession.last_seen_at:
                            _wccr_issue_now
                    },
                    synchronize_session=False,
                )
            )

        except _wccr_issue_db_error:
            db.session.rollback()

            current_app.logger.exception(
                "WO Save & Issue lock check failed: wo=%s",
                wo_id,
            )

            flash(
                "Issue cancelled: database temporarily busy.",
                "danger",
            )

            return redirect(
                url_for("inventory.wo_detail", wo_id=wo_id)
            )

        if _wccr_issue_updated != 1:
            db.session.rollback()

            flash(
                "Issue cancelled: this tab no longer owns "
                "the Work Order edit lock.",
                "danger",
            )

            return redirect(
                url_for("inventory.wo_detail", wo_id=wo_id)
            )

    set_status = (request.form.get("set_status") or "").strip().lower()

    # === availability (Ð´Ð»Ñ greedy) ===
    try:
        avail_rows = compute_availability(wo) or []
    except Exception:
        avail_rows = []

    _issue_perf("compute_availability")

    stock_map: dict[str, int] = {}
    hint_map: dict[str, str] = {}
    for r in avail_rows:
        pn = (r.get("part_number") or "").strip().upper()
        if not pn:
            continue
        on_hand = int(r.get("on_hand") or 0)
        stock_map[pn] = stock_map.get(pn, 0) + on_hand
        hint_map[pn] = (
            r.get("status_hint")
            or r.get("hint")
            or ("STOCK" if on_hand > 0 else "WAIT")
        )

    _issue_perf("build_stock_maps")

    def _add_wo_audit(action: str, message: str, meta: dict | None = None):
        db.session.add(WorkOrderAudit(
            work_order_id=wo.id,
            action=action,
            message=message[:255],
            meta_json=json.dumps(meta or {}, ensure_ascii=False),
            actor_user_id=getattr(current_user, "id", None),
            actor_username=getattr(current_user, "username", "system"),
        ))

    def can_issue(pn: str, qty: int) -> bool:
        pn = (pn or "").strip().upper()
        if not pn or qty <= 0:
            return False
        left = int(stock_map.get(pn, 0))
        if left >= qty:
            stock_map[pn] = left - qty
            return True
        return False

    # --- Ñ…ÐµÐ»Ð¿ÐµÑ€: ÑÐ»ÐµÐ´ÑƒÑŽÑ‰Ð¸Ð¹ Ð½Ð¾Ð¼ÐµÑ€ Ð¸Ð½Ð²Ð¾Ð¹ÑÐ° ---
    def _reserve_invoice_number() -> int:
        # WCCR INVOICE SEQUENCE V1C
        from services.wccr_invoice_sequence import reserve_invoice_number as _wccr_reserve
        return _wccr_reserve(db.session)

    # ===== INV from UI: inv_map (preferred) + fallback inv_<id> =====
    inv_by_id: dict[int, str] = {}
    inv_map_raw = (request.form.get("inv_map") or "").strip()

    # format: "123=ABC;124=ZX9"
    if inv_map_raw:
        for pair in inv_map_raw.split(";"):
            pair = pair.strip()
            if not pair or "=" not in pair:
                continue
            k, v = pair.split("=", 1)
            k = (k or "").strip()
            v = (v or "").strip().upper()
            if k.isdigit() and v:
                inv_by_id[int(k)] = v[:32]

    def _read_inv_for_line(line_id: int) -> str:
        lid = int(line_id)

        # 1) inv_map has priority (works even if inputs are outside the submitted form)
        v = (inv_by_id.get(lid) or "").strip().upper()
        if v:
            return v[:32]

        # 2) fallback: classic input names inside the SAME form
        candidates = [
            f"inv_{lid}",
            f"invoice_{lid}",
            f"invoice_number_{lid}",
            f"invoice_number[{lid}]",
            f"wop[{lid}][invoice_number]",
            f"rows_by_id[{lid}][invoice_number]",
            f"parts[{lid}][invoice_number]",
        ]
        for name in candidates:
            vv = (request.form.get(name) or "").strip().upper()
            if vv:
                return vv[:32]

        patt = re.compile(rf".*\[{lid}\].*\[invoice_number\]$", re.IGNORECASE)
        for k in request.form.keys():
            if patt.match(k):
                vv = (request.form.get(k) or "").strip().upper()
                if vv:
                    return vv[:32]
        return ""

    # === 2) Selected mode ===
    raw_ids = (request.form.get("part_ids") or "").strip()
    items_to_issue = []
    issued_row_ids: list[int] = []
    skipped_rows = []
    new_records: list[IssuedPartRecord] = []
    issue_date = datetime.utcnow()

    # IMPORTANT: track EXACT qty issued per WO line (prevents "auto-dowing" remainder)
    issued_delta_by_line_id: dict[int, int] = {}

    raw_ins_ids = (request.form.get("ins_ids") or "").strip()
    ins_ids: set[int] = set()
    if raw_ins_ids:
        for tok in raw_ins_ids.split(","):
            tok = tok.strip()
            if tok.isdigit():
                ins_ids.add(int(tok))

    if raw_ids:
        ids = [int(tok) for tok in raw_ids.split(",") if tok.strip().isdigit()]
        if not ids:
            flash("Nothing selected to issue.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

        wops: list[WorkOrderPart] = (
            WorkOrderPart.query
            .filter(
                WorkOrderPart.work_order_id == wo_id,
                WorkOrderPart.id.in_(ids)
            )
            .all()
        )

        _issue_perf("load_selected_wops")

        if not wops:
            flash("Selected parts not found.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

        part_has_location = hasattr(Part, "location")

        # precompute INV per selected line from UI snapshot
        inv_now_by_line_id: dict[int, str] = {}
        for line in wops:
            inv_now_by_line_id[int(line.id)] = _read_inv_for_line(int(line.id))

        # --- preload all candidate Part rows once (big speedup, same logic) ---
        selected_pns = sorted({
            (line.part_number or "").strip().upper()
            for line in wops
            if (line.part_number or "").strip()
        })

        part_rows = []
        if selected_pns:
            part_rows = (
                Part.query
                .filter(func.upper(Part.part_number).in_(selected_pns))
                .all()
            )

        _issue_perf("preload_parts")

        parts_by_pn: dict[str, list[Part]] = {}
        for p in part_rows:
            key = (getattr(p, "part_number", "") or "").strip().upper()
            if not key:
                continue
            parts_by_pn.setdefault(key, []).append(p)

        def _pick_part_for_line(pn: str, warehouse: str | None):
            candidates = parts_by_pn.get((pn or "").strip().upper(), []) or []
            if not candidates:
                return None

            wh_norm = (warehouse or "").strip().lower()
            if wh_norm and part_has_location:
                for p in candidates:
                    loc = (getattr(p, "location", "") or "").strip().lower()
                    if loc == wh_norm:
                        return p

            return candidates[0]

        for line in wops:
            pn = (line.part_number or "").strip().upper()
            qty_req = int(line.quantity or 0)

            if not pn or qty_req <= 0:
                continue

            item_type = (getattr(line, "item_type", "part") or "part").strip().lower()
            part = _pick_part_for_line(pn, getattr(line, "warehouse", None))

            issued_so_far = int(line.issued_qty or 0)

            if item_type == "tool":
                # ÐŸÐ¾Ð²Ñ‚Ð¾Ñ€Ð½Ð¾ ÑƒÐ¶Ðµ Ð½Ð°Ð·Ð½Ð°Ñ‡ÐµÐ½Ð½ÑƒÑŽ ÑÑ‚Ñ€Ð¾ÐºÑƒ Ð½Ðµ Ð¾Ð±Ñ€Ð°Ð±Ð°Ñ‚Ñ‹Ð²Ð°ÐµÐ¼.
                if (
                        issued_so_far >= qty_req
                        and getattr(line, "tool_asset_id", None)
                ):
                    continue

                try:
                    assign_tool_from_work_order(
                        work_order=wo,
                        line=line,
                        current_user=current_user,
                    )

                    issued_row_ids.append(line.id)
                    _touch_wo()

                except AssetAssignmentError as exc:
                    db.session.rollback()
                    flash(str(exc), "danger")
                    return redirect(
                        url_for(
                            "inventory.wo_detail",
                            wo_id=wo.id,
                        )
                    )

                except Exception as exc:
                    db.session.rollback()

                    current_app.logger.exception(
                        "Unexpected asset assignment error: "
                        "wo_id=%s line_id=%s asset=%s",
                        wo.id,
                        line.id,
                        pn,
                    )

                    flash(
                        f"Error assigning asset {pn}: {exc}",
                        "danger",
                    )

                    return redirect(
                        url_for(
                            "inventory.wo_detail",
                            wo_id=wo.id,
                        )
                    )

                continue

            if issued_so_far >= qty_req:
                continue

            # INV# snapshot from UI (even without Save)
            inv_now = (inv_now_by_line_id.get(int(line.id)) or "").strip().upper()[:32]

            # if user typed INV# but didn't Save â€” save it now
            if inv_now:
                try:
                    line.invoice_number = inv_now
                    db.session.add(line)
                except Exception:
                    pass

            is_ins_line = (
                (line.id in ins_ids)
                or bool(getattr(line, "is_insurance_supplied", False))
            )



            hint_norm = (hint_map.get(pn) or "STOCK").upper()
            try:
                line.stock_hint = hint_norm
            except Exception:
                pass

            # ========== A) INS ==========
            if is_ins_job and is_ins_line:
                if not part:
                    part = Part(part_number=pn)
                    if hasattr(part, "name"):
                        part.name = getattr(line, "part_name", "") or pn
                    if hasattr(Part, "location"):
                        setattr(part, "location", "0.00INS")
                    if hasattr(Part, "quantity"):
                        setattr(part, "quantity", 0)
                    if hasattr(Part, "unit_cost"):
                        setattr(part, "unit_cost", 0.0)
                    db.session.add(part)
                    db.session.flush()

                rec = IssuedPartRecord(
                    part_id=part.id,
                    quantity=qty_req,
                    issued_to=(wo.technician_name or "").strip(),
                    reference_job=(wo.canonical_job or "").strip(),
                    issued_by=getattr(current_user, "username", "system"),
                    issue_date=issue_date,
                    unit_cost_at_issue=0.0,
                    is_insurance_supplied=True,
                    location=getattr(part, "location", "INS"),
                )
                if hasattr(rec, "inv_ref"):
                    rec.inv_ref = inv_now or None
                if hasattr(rec, "part_number"):
                    rec.part_number = pn
                if hasattr(rec, "name_at_issue"):
                    rec.name_at_issue = getattr(line, "part_name", "") or "â€”"

                db.session.add(rec)
                new_records.append(rec)
                issued_row_ids.append(line.id)
                issued_delta_by_line_id[int(line.id)] = issued_delta_by_line_id.get(int(line.id), 0) + qty_req
                continue

            # ========== B) STOCK ==========
            if not part:
                skipped_rows.append({
                    "id": line.id,
                    "pn": pn,
                    "name": getattr(line, "part_name", "") or "â€”",
                    "qty": qty_req,
                    "hint": hint_norm,
                })
                continue

            has_inv = bool(inv_now)

            ok = can_issue(pn, qty_req)

            if not ok and part:
                # fallback to DB "real" quantity if stock_map was stale
                try:
                    real_left = int(getattr(part, "quantity", 0) or 0)
                except Exception:
                    real_left = 0
                if real_left >= qty_req:
                    stock_map[pn] = int(stock_map.get(pn, 0))
                    stock_map[pn] = max(0, stock_map[pn] - qty_req)
                    ok = True

            hint_norm = (hint_map.get(pn) or ("STOCK" if ok else "WAIT"))
            try:
                line.stock_hint = hint_norm
            except Exception:
                pass

            if not ok and not has_inv:
                skipped_rows.append({
                    "id": line.id,
                    "pn": pn,
                    "name": getattr(line, "part_name", "") or "â€”",
                    "qty": qty_req,
                    "hint": hint_norm,
                })
                continue

            try:
                real_cost = float(part.unit_cost or 0.0)
            except Exception:
                real_cost = 0.0

            items_to_issue.append({
                "part_id": part.id,
                "qty": qty_req,
                "unit_price": real_cost,
                "inv_ref": inv_now,  # goes into IssuedPartRecord.inv_ref via helper
            })
            issued_row_ids.append(line.id)
            issued_delta_by_line_id[int(line.id)] = issued_delta_by_line_id.get(int(line.id), 0) + qty_req

        _issue_perf("prepare_selected_items")

        if not issued_row_ids and not items_to_issue and not new_records:
            if skipped_rows:
                flash("Selected item(s) are not available in stock. Nothing was issued.", "warning")
            else:
                flash("Nothing was issued.", "warning")
            return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

        if issued_row_ids and not items_to_issue and not new_records:
            try:
                tool_wo_id = int(wo.id)

                _release_edit_lock_in_transaction()

                db.session.commit()

                flash(
                    "Tool(s) assigned to technician.",
                    "success",
                )

            except Exception as e:
                db.session.rollback()
                flash(f"Error assigning tool(s): {e}", "danger")

            return redirect(url_for("inventory.wo_detail", wo_id=wo.id))

        # --- issue stock items in bulk ---
        if items_to_issue:
            try:
                issue_date_stock, created_records = _issue_records_bulk(
                    issued_to=wo.technician_name,
                    reference_job=wo.canonical_job,
                    items=items_to_issue,
                )

                _issue_perf("issue_records_bulk")

                if issue_date_stock:
                    issue_date = issue_date_stock
                if created_records:
                    new_records.extend(created_records)
            except Exception as e:
                db.session.rollback()
                flash(f"Error issuing stock items: {e}", "danger")
                return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

        # --- apply issued deltas to WO lines (INS + STOCK) ---
        if issued_row_ids:
            now = datetime.utcnow()
            for line in WorkOrderPart.query.filter(WorkOrderPart.id.in_(issued_row_ids)).all():
                qty_needed = int(line.quantity or 0)
                issued_so_far = int(line.issued_qty or 0)
                issued_so_far = min(issued_so_far, qty_needed)
                delta = int(issued_delta_by_line_id.get(int(line.id), 0) or 0)
                if delta <= 0:
                    continue

                line.issued_qty = issued_so_far + delta
                line.last_issued_at = now

                # only when fully satisfied -> done + clear flags
                if line.issued_qty >= qty_needed:
                    line.status = "done"
                    line.line_status = "done"
                    _clear_bo_and_ord(line)

                db.session.add(line)

        _issue_perf("apply_issued_deltas")

        if issued_row_ids or new_records or items_to_issue:
            _touch_wo()

        # autostatus
        if set_status == "done":
            wo.status = "done"
            _touch_wo()

        # create invoice/batch if there are new records
        if new_records:
            try:
                inv_no = _reserve_invoice_number()
                batch = IssuedBatch(
                    invoice_number=inv_no,
                    issued_to=wo.technician_name,
                    issued_by=getattr(current_user, "username", "system"),
                    reference_job=wo.canonical_job,
                    issue_date=issue_date,
                    location=None,
                    work_order_id=wo.id,
                )
                db.session.add(batch)
                db.session.flush()

                for r in new_records:
                    r.batch_id = batch.id
                    r.invoice_number = inv_no

                create_ledger_charges_for_records(
                    records=new_records,
                    invoice_number=inv_no,
                    work_order_id=wo.id,
                    default_technician=wo.technician_name,
                    default_job=wo.canonical_job,
                    note_prefix="WO unit issue",
                )

                _issue_perf("ledger_charges")

                issued_summary = []
                for r in new_records:
                    pn = getattr(getattr(r, "part", None), "part_number", None) or getattr(r, "part_number",
                                                                                           None) or str(r.part_id)
                    name = getattr(getattr(r, "part", None), "name", None) or getattr(r, "name_at_issue", None) or ""
                    issued_summary.append(f"{pn} x{r.quantity}" + (f" \u2014 {name}" if name else ""))

                _add_wo_audit(
                    action="issued",
                    message=f"Created issue invoice #{inv_no}: " + "; ".join(issued_summary),
                    meta={
                        "invoice_number": inv_no,
                        "issued_row_ids": issued_row_ids,
                        "items": issued_summary,
                        "audit_reason": "issue_invoice",
                    },
                )

                _touch_wo()

                # Keep primitive values BEFORE commit.
                # SQLAlchemy may expire ORM objects after commit.
                saved_wo_id = int(wo.id)
                saved_job_ref = (wo.canonical_job or "").strip()

                # Release edit lock in the SAME transaction as Issue.
                _release_edit_lock_in_transaction()

                _issue_perf("release_lock_prepare")

                db.session.commit()

                _issue_perf("main_commit")

                params = urlencode({
                    "invoice_number": inv_no,
                    "ref_job": saved_job_ref,
                })

                session["last_invoice_url"] = f"/invoice/pdf?{params}"

                _issue_perf("before_redirect")
                _issue_perf_log()

                return redirect(
                    url_for(
                        "inventory.wo_detail",
                        wo_id=saved_wo_id,
                        issued_ids=",".join(map(str, issued_row_ids)),
                    )
                )
            except Exception:
                db.session.rollback()
                # fallback below

        fallback_wo_id = int(wo.id)
        fallback_tech_name = (wo.technician_name or "").strip()
        fallback_job_ref = (wo.canonical_job or "").strip()

        try:
            if issued_row_ids or new_records or items_to_issue:
                _release_edit_lock_in_transaction()

                _issue_perf("fallback_release_prepare")

                db.session.commit()

                _issue_perf("fallback_commit")


        except Exception as e:
            db.session.rollback()
            flash(f"Error saving issue result: {e}", "danger")
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

        # grouped fallback

        d = (issue_date or datetime.utcnow()).date().isoformat()
        params = urlencode({
            "start_date": d,
            "end_date": d,
            "recipient": fallback_tech_name,
            "reference_job": fallback_job_ref,
        })
        link = f"/reports_grouped?{params}"

        if skipped_rows:
            session["wo_skip_info"] = skipped_rows

        flash(Markup(
            f'Issued {len(issued_row_ids)} line(s). '
            f'<a href="{link}" target="_blank" rel="noopener">Open invoice group</a> to print.'
        ), "success")

        _issue_perf("before_fallback_redirect")
        _issue_perf_log()

        return redirect(url_for(
            "inventory.wo_detail",
            wo_id=fallback_wo_id,
            issued_ids=",".join(map(str, issued_row_ids))
        ))

    # === 3) Not selected mode (mass in-stock) ===
    pn_issue_map = {}
    items_to_issue = []

    for r in avail_rows:
        issue_now = int(r.get("issue_now") or 0)
        if issue_now <= 0:
            continue

        pn = (r.get("part_number") or "").strip().upper()
        if not pn:
            continue

        wop_check = (
            WorkOrderPart.query
            .filter(
                WorkOrderPart.work_order_id == wo.id,
                func.upper(WorkOrderPart.part_number) == pn
            )
            .order_by(WorkOrderPart.id.asc())
            .first()
        )

        if (
                wop_check and
                (getattr(wop_check, "item_type", "part") or "part").strip().lower() == "tool"
        ):
            continue

        part = Part.query.filter(func.upper(Part.part_number) == pn).first()
        if not part:
            continue

        pn_issue_map[pn] = pn_issue_map.get(pn, 0) + issue_now

        try:
            real_cost = float(part.unit_cost or 0.0)
        except Exception:
            real_cost = 0.0

        items_to_issue.append({
            "part_id": part.id,
            "qty": issue_now,
            "unit_price": real_cost,
        })

    if not items_to_issue:
        flash("Nothing available to issue (all WAIT).", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    issue_date, created_records = _issue_records_bulk(
        issued_to=wo.technician_name,
        reference_job=wo.canonical_job,
        items=items_to_issue,
    )

    now = datetime.utcnow()
    for pn, need_to_apply in pn_issue_map.items():
        if need_to_apply <= 0:
            continue

        rows = (
            WorkOrderPart.query
            .filter(
                WorkOrderPart.work_order_id == wo.id,
                func.upper(WorkOrderPart.part_number) == pn
            )
            .order_by(WorkOrderPart.id.asc())
            .all()
        )

        for line in rows:
            if need_to_apply <= 0:
                break

            qty_needed = int(line.quantity or 0)
            issued_so_far = int(line.issued_qty or 0)
            issued_so_far = min(issued_so_far, qty_needed)
            remaining = max(qty_needed - issued_so_far, 0)
            if remaining <= 0:
                continue

            delta = min(remaining, need_to_apply)
            line.issued_qty = issued_so_far + delta
            line.last_issued_at = now

            if line.issued_qty >= qty_needed:
                line.status = "done"
                line.line_status = "done"
                _clear_bo_and_ord(line)

            db.session.add(line)
            need_to_apply -= delta

    _touch_wo()
    inv_no = _reserve_invoice_number()

    _issue_perf("reserve_invoice_number")

    batch = IssuedBatch(
        invoice_number=inv_no,
        issued_to=wo.technician_name,
        issued_by=current_user.username,
        reference_job=wo.canonical_job,
        issue_date=issue_date,
        location=None,
        work_order_id=wo.id,
    )
    db.session.add(batch)
    db.session.flush()

    for r in created_records:
        r.batch_id = batch.id
        r.invoice_number = inv_no

    issued_summary = []
    for r in created_records:
        pn = getattr(getattr(r, "part", None), "part_number", None) or str(r.part_id)
        name = getattr(getattr(r, "part", None), "name", None) or ""
        issued_summary.append(f"{pn} x{r.quantity}" + (f" \u2014 {name}" if name else ""))

    _add_wo_audit(
        action="issued",
        message=f"Created issue invoice #{inv_no}: " + "; ".join(issued_summary),
        meta={
            "invoice_number": inv_no,
            "items": issued_summary,
            "audit_reason": "issue_invoice",
        },
    )

    # WCCR_WO_LOCK_V42_STEP5_5_V3
    # Release lock with mass issue commit.
    if (request.form.get("_after_save") or "").strip() != "edit_auto_issue":
        _release_edit_lock_in_transaction()

    db.session.commit()

    if set_status == "done":
        try:
            wo.status = "done"
            _touch_wo()
            db.session.commit()
        except Exception:
            db.session.rollback()
    else:
        try:
            still_wait = any(
                (row.get("on_hand", 0) < row.get("requested", 0))
                for row in (compute_availability(wo) or [])
            )
        except Exception:
            still_wait = True

        if not still_wait:
            try:
                wo.status = "done"
                _touch_wo()
                db.session.commit()
            except Exception:
                db.session.rollback()

    d = (issue_date or datetime.utcnow()).date().isoformat()
    params = urlencode({
        "start_date": d,
        "end_date": d,
        "recipient": wo.technician_name,
        "reference_job": wo.canonical_job,
    })
    link = f"/reports_grouped?{params}"

    flash(Markup(
        f'Issued in-stock items. '
        f'<a href="{link}" target="_blank" rel="noopener">Open invoice group</a> to print.'
    ), "success")

    after_save = (request.form.get("_after_save") or "").strip()

    if after_save == "edit_auto_issue":
        return redirect(
            url_for(
                "inventory.wo_edit",
                wo_id=wo.id,
                auto_issue=1,
            )
        )

    # WCCR_WO_LOCK_V42_STEP5_5_V3
    # Lock released in mass issue transaction above.

    return redirect(
        url_for(
            "inventory.wo_detail",
            wo_id=wo.id,
        )
    )

# ============================================================
# ERP ACCESS TOOLS STEP 2 - ACCESS TRANSFER
# ============================================================

def _erp_tools_access_allowed(user):
    return ErpAccessService.is_allowed(
        user,
        "erp.tools.access",
        default_allowed=True,
    )


def _erp_tools_transfer_allowed(user):
    if not _erp_tools_access_allowed(user):
        return False

    role = (
        getattr(user, "role", "") or ""
    ).strip().lower()

    legacy_allowed = role in (
        "admin",
        "superadmin",
    )

    return ErpAccessService.is_allowed(
        user,
        "erp.tools.transfer",
        default_allowed=legacy_allowed,
    )


@inventory_bp.post("/tools/<int:tool_id>/return", endpoint="tool_return")
@login_required
def tool_return(tool_id):
    from datetime import datetime
    from flask import flash, redirect, url_for
    from sqlalchemy import func
    from extensions import db
    from models import ToolAsset, ToolMovement

    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    if not _erp_tools_transfer_allowed(current_user):
        flash(
            "Access denied: Tool transfer permission is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.tools_list")
        )

    tool = ToolAsset.query.get_or_404(tool_id)

    assigned_qty = (
        db.session.query(func.coalesce(func.sum(ToolMovement.quantity), 0))
        .filter(ToolMovement.tool_id == tool.id, ToolMovement.action == "assigned")
        .scalar() or 0
    )

    returned_qty = (
        db.session.query(func.coalesce(func.sum(ToolMovement.quantity), 0))
        .filter(ToolMovement.tool_id == tool.id, ToolMovement.action == "returned")
        .scalar() or 0
    )

    open_qty = max(int(assigned_qty or 0) - int(returned_qty or 0), 0)

    if open_qty <= 0:
        flash(f"Tool {tool.tool_number} has nothing to return.", "warning")
        return redirect(url_for("inventory.tools_list"))

    last_assignment = (
        ToolMovement.query
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "assigned",
        )
        .order_by(ToolMovement.id.desc())
        .first()
    )

    now = datetime.utcnow()

    db.session.add(ToolMovement(
        tool_id=tool.id,
        work_order_id=getattr(last_assignment, "work_order_id", None),
        technician_id=getattr(last_assignment, "technician_id", None),
        technician_name=getattr(last_assignment, "technician_name", None),
        action="returned",
        quantity=1,
        from_status="assigned",
        to_status="available",
        note="Returned to TOOLS",
        actor_user_id=getattr(current_user, "id", None),
        actor_username=getattr(current_user, "username", "system"),
        created_at=now,
    ))

    new_open_qty = open_qty - 1

    if new_open_qty <= 0:
        tool.status = "available"
        tool.location = "TOOLS"
        tool.current_technician_id = None
        tool.current_technician_name = None
        tool.current_work_order_id = None

    tool.updated_at = now
    db.session.add(tool)

    try:
        db.session.commit()
        flash(f"Returned 1 x {tool.tool_number} to TOOLS.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"Return failed: {e}", "danger")

    return redirect(url_for("inventory.tools_list"))

@inventory_bp.get("/tools", endpoint="tools_list")
@login_required
def tools_list():
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from collections import defaultdict
    from time import perf_counter

    from flask import current_app, render_template, request
    from sqlalchemy import case, func, or_
    from sqlalchemy.orm import lazyload

    from extensions import db
    from models import ToolAsset, ToolMovement

    started_at = perf_counter()

    status = (request.args.get("status") or "").strip().lower()
    search_text = (request.args.get("q") or "").strip()

    # =========================================================
    # 1. ÐžÐ´Ð¸Ð½ Ð°Ð³Ñ€ÐµÐ³Ð°Ñ‚ Ð¿Ð¾ ÐºÐ°Ð¶Ð´Ð¾Ð¼Ñƒ asset
    # =========================================================

    net_assigned_expr = func.coalesce(
        func.sum(
            case(
                (
                    ToolMovement.action == "assigned",
                    ToolMovement.quantity,
                ),
                (
                    ToolMovement.action == "returned",
                    -ToolMovement.quantity,
                ),
                else_=0,
            )
        ),
        0,
    )

    tools_query = (
        db.session.query(
            ToolAsset,
            net_assigned_expr.label("assigned_qty"),
        )
        .options(
            # ÐžÑ‚ÐºÐ»ÑŽÑ‡Ð°ÐµÐ¼ Ð°Ð²Ñ‚Ð¾Ð¼Ð°Ñ‚Ð¸Ñ‡ÐµÑÐºÐ¸Ðµ joined relationships Ð¼Ð¾Ð´ÐµÐ»Ð¸.
            lazyload("*"),
        )
        .outerjoin(
            ToolMovement,
            ToolMovement.tool_id == ToolAsset.id,
        )
    )

    if search_text:
        like_value = f"%{search_text}%"

        # EXISTS-Ð¿Ð¾Ð´Ð·Ð°Ð¿Ñ€Ð¾Ñ Ð´Ð»Ñ Ð¿Ð¾Ð¸ÑÐºÐ° Ð¿Ð¾ holder.
        # ÐžÐ½ Ð½Ðµ Ð»Ð¾Ð¼Ð°ÐµÑ‚ GROUP BY Ð¾ÑÐ½Ð¾Ð²Ð½Ð¾Ð³Ð¾ Ð·Ð°Ð¿Ñ€Ð¾ÑÐ°.
        holder_match = (
            db.session.query(ToolMovement.id)
            .filter(
                ToolMovement.tool_id == ToolAsset.id,
                ToolMovement.technician_name.ilike(like_value),
            )
            .exists()
        )

        tools_query = tools_query.filter(
            or_(
                ToolAsset.tool_number.ilike(like_value),
                ToolAsset.name.ilike(like_value),
                ToolAsset.serial_number.ilike(like_value),
                ToolAsset.current_holder_name.ilike(like_value),
                ToolAsset.current_technician_name.ilike(like_value),
                holder_match,
            )
        )

    rows = (
        tools_query
        .group_by(ToolAsset.id)
        .order_by(ToolAsset.tool_number.asc())
        .all()
    )

    after_tools_query = perf_counter()

    # =========================================================
    # 2. Ð¤Ð¾Ñ€Ð¼Ð¸Ñ€ÑƒÐµÐ¼ ÑÐ¿Ð¸ÑÐ¾Ðº Ð¸ ÑÑ‚Ð°Ñ‚Ð¸ÑÑ‚Ð¸ÐºÑƒ
    # =========================================================

    tools = []

    stats = {
        "total": 0,
        "assigned": 0,
        "free": 0,
        "maintenance": 0,
        "lost": 0,
        "retired": 0,
    }

    visible_tool_ids = []

    for tool, assigned_qty_value in rows:
        total_qty = max(int(tool.quantity or 0), 0)
        assigned_qty = max(int(assigned_qty_value or 0), 0)
        free_qty = max(total_qty - assigned_qty, 0)

        raw_status = (tool.status or "").strip().lower()

        if raw_status in {"maintenance", "lost", "retired"}:
            computed_status = raw_status
        elif assigned_qty > 0:
            computed_status = "assigned"
        else:
            computed_status = "available"

        stats["total"] += total_qty
        stats["assigned"] += assigned_qty
        stats["free"] += free_qty

        if raw_status == "maintenance":
            stats["maintenance"] += 1
        elif raw_status == "lost":
            stats["lost"] += 1
        elif raw_status == "retired":
            stats["retired"] += 1

        show_row = True

        if status == "available":
            show_row = (
                free_qty > 0
                and raw_status not in {"maintenance", "lost", "retired"}
            )

        elif status == "assigned":
            show_row = (
                assigned_qty > 0
                and raw_status not in {"maintenance", "lost", "retired"}
            )

        elif status in {"maintenance", "lost", "retired"}:
            show_row = raw_status == status

        if not show_row:
            continue

        visible_tool_ids.append(tool.id)

        tools.append(
            {
                "id": tool.id,
                "tool_number": tool.tool_number,
                "name": tool.name,
                "asset_type": tool.asset_type,
                "serial_number": tool.serial_number,
                "condition": tool.condition,
                "quantity": total_qty,
                "assigned_qty": assigned_qty,
                "free_qty": free_qty,
                "status": computed_status,
                "location": tool.location or "TOOLS",
            }
        )

    after_python_prep = perf_counter()

    # =========================================================
    # 3. ÐžÐ´Ð¸Ð½ bulk-Ð·Ð°Ð¿Ñ€Ð¾Ñ Ð´Ð»Ñ holders Ð²ÑÐµÑ… Ð²Ð¸Ð´Ð¸Ð¼Ñ‹Ñ… assets
    # =========================================================

    assigned_by_tool = {
        int(tool_id): []
        for tool_id in visible_tool_ids
    }

    if visible_tool_ids:
        holder_net_expr = func.coalesce(
            func.sum(
                case(
                    (
                        ToolMovement.action == "assigned",
                        ToolMovement.quantity,
                    ),
                    (
                        ToolMovement.action == "returned",
                        -ToolMovement.quantity,
                    ),
                    else_=0,
                )
            ),
            0,
        )

        holder_rows = (
            db.session.query(
                ToolMovement.tool_id.label("tool_id"),
                ToolMovement.technician_name.label("holder_name"),
                holder_net_expr.label("holding_qty"),
            )
            .filter(
                ToolMovement.tool_id.in_(visible_tool_ids),
                ToolMovement.action.in_(("assigned", "returned")),
            )
            .group_by(
                ToolMovement.tool_id,
                ToolMovement.technician_name,
            )
            .having(holder_net_expr > 0)
            .order_by(
                ToolMovement.tool_id.asc(),
                ToolMovement.technician_name.asc(),
            )
            .all()
        )

        for row in holder_rows:
            tool_id = int(row.tool_id)
            holding_qty = max(int(row.holding_qty or 0), 0)

            if holding_qty <= 0:
                continue

            assigned_by_tool[tool_id].append(
                {
                    "tech": row.holder_name or "â€”",
                    "qty": holding_qty,
                }
            )

    finished_at = perf_counter()

    current_app.logger.debug(
       (
            "TOOLS_LIST PERF total=%.3fs "
            "tools_query=%.3fs "
            "prep=%.3fs "
            "holders_query=%.3fs "
            "rows=%s visible=%s"
        ),
        finished_at - started_at,
        after_tools_query - started_at,
        after_python_prep - after_tools_query,
        finished_at - after_python_prep,
        len(rows),
        len(tools),
    )

    return render_template(
        "tools.html",
        tools=tools,
        stats=stats,
        status=status,
        q=search_text,
        assigned_by_tool=assigned_by_tool,
    )
@inventory_bp.get("/tools/<int:tool_id>/transfer", endpoint="tool_transfer_form")
@login_required
def tool_transfer_form(tool_id):
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    if not _erp_tools_transfer_allowed(current_user):
        flash(
            "Access denied: Tool transfer permission is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.tools_list")
        )

    from models import ToolAsset, ToolMovement, User
    from sqlalchemy import func

    tool = ToolAsset.query.get_or_404(tool_id)

    assigned_rows = (
        db.session.query(
            ToolMovement.technician_name,
            func.coalesce(func.sum(ToolMovement.quantity), 0)
        )
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "assigned"
        )
        .group_by(ToolMovement.technician_name)
        .all()
    )

    returned_rows = (
        db.session.query(
            ToolMovement.technician_name,
            func.coalesce(func.sum(ToolMovement.quantity), 0)
        )
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "returned"
        )
        .group_by(ToolMovement.technician_name)
        .all()
    )

    ret_map = {
        name: int(qty or 0)
        for name, qty in returned_rows
    }

    holders = []

    for tech, qty in assigned_rows:
        qty = int(qty or 0) - ret_map.get(tech, 0)

        if qty > 0:
            holders.append({
                "name": tech,
                "qty": qty,
            })

    technicians = (
        User.query
        .filter(User.role == "technician")
        .order_by(User.username.asc())
        .all()
    )

    return render_template(
        "tool_transfer.html",
        tool=tool,
        holders=holders,
        technicians=technicians,
    )

@inventory_bp.post("/tools/<int:tool_id>/transfer", endpoint="tool_transfer")
@login_required
def tool_transfer(tool_id):
    from datetime import datetime
    from flask import request, flash, redirect, url_for
    from sqlalchemy import func
    from extensions import db
    from models import ToolAsset, ToolMovement, User

    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    if not _erp_tools_transfer_allowed(current_user):
        flash(
            "Access denied: Tool transfer permission is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.tools_list")
        )

    tool = ToolAsset.query.get_or_404(tool_id)

    from_tech = (request.form.get("from_tech") or "").strip()
    to_tech = (request.form.get("to_tech") or "").strip()

    try:
        qty = int(request.form.get("qty") or 1)
    except Exception:
        qty = 1

    if not from_tech or not to_tech:
        flash("From and To technician are required.", "danger")
        return redirect(url_for("inventory.tool_transfer_form", tool_id=tool.id))

    if from_tech == to_tech:
        flash("From and To technician cannot be the same.", "warning")
        return redirect(url_for("inventory.tool_transfer_form", tool_id=tool.id))

    if qty <= 0:
        flash("Qty must be greater than 0.", "danger")
        return redirect(url_for("inventory.tool_transfer_form", tool_id=tool.id))

    assigned_qty = (
        db.session.query(func.coalesce(func.sum(ToolMovement.quantity), 0))
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "assigned",
            ToolMovement.technician_name == from_tech,
        )
        .scalar()
        or 0
    )

    returned_qty = (
        db.session.query(func.coalesce(func.sum(ToolMovement.quantity), 0))
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "returned",
            ToolMovement.technician_name == from_tech,
        )
        .scalar()
        or 0
    )

    open_qty = max(int(assigned_qty or 0) - int(returned_qty or 0), 0)

    if qty > open_qty:
        flash(
            f"{from_tech} has only {open_qty} x {tool.tool_number} assigned.",
            "danger"
        )
        return redirect(url_for("inventory.tool_transfer_form", tool_id=tool.id))

    to_user = (
        User.query
        .filter(func.lower(User.username) == to_tech.lower())
        .first()
    )

    now = datetime.utcnow()
    actor_id = getattr(current_user, "id", None)
    actor_name = getattr(current_user, "username", "system")

    # 1) ÑÐ½Ð¸Ð¼Ð°ÐµÐ¼ qty Ñ Ð¿ÐµÑ€Ð²Ð¾Ð³Ð¾ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ°
    db.session.add(ToolMovement(
        tool_id=tool.id,
        work_order_id=None,
        technician_id=None,
        technician_name=from_tech,
        action="returned",
        quantity=qty,
        from_status="assigned",
        to_status="available",
        note=f"Transfer out to {to_tech}",
        actor_user_id=actor_id,
        actor_username=actor_name,
        created_at=now,
    ))

    # 2) Ð½Ð°Ð·Ð½Ð°Ñ‡Ð°ÐµÐ¼ qty Ð½Ð¾Ð²Ð¾Ð¼Ñƒ Ñ‚ÐµÑ…Ð½Ð¸ÐºÑƒ
    db.session.add(ToolMovement(
        tool_id=tool.id,
        work_order_id=None,
        technician_id=getattr(to_user, "id", None),
        technician_name=to_tech,
        action="assigned",
        quantity=qty,
        from_status="available",
        to_status="assigned",
        note=f"Transfer in from {from_tech}",
        actor_user_id=actor_id,
        actor_username=actor_name,
        created_at=now,
    ))

    db.session.add(ToolMovement(
        tool_id=tool.id,
        work_order_id=None,
        technician_id=getattr(to_user, "id", None),
        technician_name=f"{from_tech} â†’ {to_tech}",
        action="transferred",
        quantity=qty,
        from_status="assigned",
        to_status="assigned",
        note=f"{from_tech} -> {to_tech}",
        actor_user_id=actor_id,
        actor_username=actor_name,
        created_at=now,
    ))

    tool.status = "assigned"
    tool.location = "TECHNICIAN"
    tool.current_technician_id = getattr(to_user, "id", None)
    tool.current_technician_name = to_tech
    tool.current_work_order_id = None
    tool.updated_at = now
    db.session.add(tool)

    try:
        db.session.commit()
        flash(
            f"Transferred {qty} x {tool.tool_number} from {from_tech} to {to_tech}.",
            "success"
        )
    except Exception as e:
        db.session.rollback()
        flash(f"Transfer failed: {e}", "danger")
        return redirect(url_for("inventory.tool_transfer_form", tool_id=tool.id))

    return redirect(url_for("inventory.tools_list"))

@inventory_bp.get("/tools/history", endpoint="tools_history")
@login_required
def tools_history():
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from time import perf_counter

    from flask import current_app, render_template, request
    from sqlalchemy import case, func, or_
    from sqlalchemy.orm import joinedload, lazyload

    from extensions import db
    from models import ToolAsset, ToolMovement

    started_at = perf_counter()

    tech_filter = (
        request.args.get("tech") or ""
    ).strip()

    total_tools = (
        db.session.query(
            func.coalesce(
                func.sum(ToolAsset.quantity),
                0,
            )
        )
        .scalar()
        or 0
    )

    net_expr = func.coalesce(
        func.sum(
            case(
                (
                    ToolMovement.action == "assigned",
                    ToolMovement.quantity,
                ),
                (
                    ToolMovement.action == "returned",
                    -ToolMovement.quantity,
                ),
                else_=0,
            )
        ),
        0,
    )

    technician_rows = (
        db.session.query(
            ToolMovement.technician_name.label("technician_name"),
            net_expr.label("holding_qty"),
        )
        .filter(
            ToolMovement.action.in_(("assigned", "returned")),
        )
        .group_by(
            ToolMovement.technician_name
        )
        .having(
            net_expr > 0
        )
        .order_by(
            ToolMovement.technician_name.asc()
        )
        .all()
    )

    by_tech = [
        {
            "tech": row.technician_name or "â€”",
            "qty": max(
                int(row.holding_qty or 0),
                0,
            ),
        }
        for row in technician_rows
        if int(row.holding_qty or 0) > 0
    ]

    total_assigned = sum(
        item["qty"]
        for item in by_tech
    )

    total_tools = max(
        int(total_tools or 0),
        0,
    )

    total_free = max(
        total_tools - total_assigned,
        0,
    )

    movements_query = (
        db.session.query(ToolMovement)
        .options(
            lazyload("*"),
            joinedload(ToolMovement.tool),
        )
        .filter(
            ~ToolMovement.note.ilike("Transfer in%"),
            ~ToolMovement.note.ilike("Transfer out%"),
        )
    )

    if tech_filter:
        like_value = f"%{tech_filter}%"

        movements_query = movements_query.filter(
            or_(
                ToolMovement.technician_name.ilike(
                    like_value
                ),
                ToolMovement.note.ilike(
                    like_value
                ),
            )
        )

    movements = (
        movements_query
        .order_by(
            ToolMovement.created_at.desc(),
            ToolMovement.id.desc(),
        )
        .limit(300)
        .all()
    )

    finished_at = perf_counter()

    current_app.logger.debug(
        (
            "TOOLS_HISTORY PERF total=%.3fs "
            "movements=%s technicians=%s"
        ),
        finished_at - started_at,
        len(movements),
        len(by_tech),
    )

    render_started_at = perf_counter()

    response = render_template(
        "tools_history.html",
        total_tools=total_tools,
        total_assigned=total_assigned,
        total_free=total_free,
        by_tech=by_tech,
        movements=movements,
        tech_filter=tech_filter,
    )

    current_app.logger.debug(
        "TOOLS_HISTORY RENDER %.3fs",
        perf_counter() - render_started_at,
    )

    return response

@inventory_bp.get("/tools/<int:tool_id>", endpoint="tool_detail")
@login_required
def tool_detail(tool_id):
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from flask import render_template
    from sqlalchemy import func, case
    from models import ToolAsset, ToolMovement, WorkOrder

    tool = ToolAsset.query.get_or_404(tool_id)

    assigned_expr = func.coalesce(
        func.sum(
            case(
                (ToolMovement.action == "assigned", ToolMovement.quantity),
                (ToolMovement.action == "returned", -ToolMovement.quantity),
                else_=0,
            )
        ),
        0,
    )

    total_qty = int(tool.quantity or 0)

    assigned_qty = (
        db.session.query(assigned_expr)
        .filter(ToolMovement.tool_id == tool.id)
        .scalar()
        or 0
    )

    assigned_qty = max(int(assigned_qty or 0), 0)
    free_qty = max(total_qty - assigned_qty, 0)

    # Current holders
    holders_rows = (
        db.session.query(
            ToolMovement.technician_name,
            assigned_expr.label("qty"),
        )
        .filter(ToolMovement.tool_id == tool.id)
        .group_by(ToolMovement.technician_name)
        .all()
    )

    holders = [
        {"tech": tech or "â€”", "qty": int(qty or 0)}
        for tech, qty in holders_rows
        if int(qty or 0) > 0
    ]

    # Assignment Summary
    assigned_rows = (
        db.session.query(
            ToolMovement.technician_name,
            func.coalesce(func.sum(ToolMovement.quantity), 0)
        )
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "assigned",
        )
        .group_by(ToolMovement.technician_name)
        .all()
    )

    returned_rows = (
        db.session.query(
            ToolMovement.technician_name,
            func.coalesce(func.sum(ToolMovement.quantity), 0)
        )
        .filter(
            ToolMovement.tool_id == tool.id,
            ToolMovement.action == "returned",
        )
        .group_by(ToolMovement.technician_name)
        .all()
    )

    summary_map = {}

    for tech, qty in assigned_rows:
        tech = tech or "â€”"
        summary_map.setdefault(tech, {"tech": tech, "assigned": 0, "returned": 0, "holding": 0})
        summary_map[tech]["assigned"] = int(qty or 0)

    for tech, qty in returned_rows:
        tech = tech or "â€”"
        summary_map.setdefault(tech, {"tech": tech, "assigned": 0, "returned": 0, "holding": 0})
        summary_map[tech]["returned"] = int(qty or 0)

    for x in summary_map.values():
        x["holding"] = max(int(x["assigned"]) - int(x["returned"]), 0)

    assignment_summary = sorted(
        summary_map.values(),
        key=lambda x: (x["holding"] <= 0, x["tech"])
    )

    movements = (
        ToolMovement.query
        .filter(ToolMovement.tool_id == tool.id)
        .filter(~ToolMovement.note.ilike("Transfer in%"))
        .filter(~ToolMovement.note.ilike("Transfer out%"))
        .order_by(ToolMovement.created_at.desc(), ToolMovement.id.desc())
        .limit(300)
        .all()
    )

    wo_ids = sorted({
        int(m.work_order_id)
        for m in movements
        if m.work_order_id
    })

    related_wos = []
    if wo_ids:
        related_wos = (
            WorkOrder.query
            .filter(WorkOrder.id.in_(wo_ids))
            .order_by(WorkOrder.id.desc())
            .all()
        )

    return render_template(
        "tool_detail.html",
        tool=tool,
        total_qty=total_qty,
        assigned_qty=assigned_qty,
        free_qty=free_qty,
        holders=holders,
        assignment_summary=assignment_summary,
        movements=movements,
        related_wos=related_wos,
    )

@inventory_bp.get("/tools/stats", endpoint="tools_stats")
@login_required
def tools_stats():
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from collections import defaultdict
    from time import perf_counter

    from flask import current_app, render_template
    from sqlalchemy import case, func
    from sqlalchemy.orm import lazyload

    from extensions import db
    from models import ToolAsset, ToolMovement

    started_at = perf_counter()

    total_tools = (
        db.session.query(
            func.coalesce(func.sum(ToolAsset.quantity), 0)
        )
        .scalar()
        or 0
    )

    movement_net_expr = func.coalesce(
        func.sum(
            case(
                (
                    ToolMovement.action == "assigned",
                    ToolMovement.quantity,
                ),
                (
                    ToolMovement.action == "returned",
                    -ToolMovement.quantity,
                ),
                else_=0,
            )
        ),
        0,
    )

    technician_rows = (
        db.session.query(
            ToolMovement.technician_name.label("technician_name"),

            func.coalesce(
                func.sum(
                    case(
                        (
                            ToolMovement.action == "assigned",
                            ToolMovement.quantity,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("assigned_total"),

            func.coalesce(
                func.sum(
                    case(
                        (
                            ToolMovement.action == "returned",
                            ToolMovement.quantity,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("returned_total"),

            movement_net_expr.label("holding"),

            func.max(
                ToolMovement.created_at
            ).label("last_move"),
        )
        .filter(
            ToolMovement.action.in_(("assigned", "returned")),
            ToolMovement.technician_name.isnot(None),
        )
        .group_by(
            ToolMovement.technician_name
        )
        .all()
    )

    after_tech_query = perf_counter()

    technician_names = [
        row.technician_name
        for row in technician_rows
        if row.technician_name
    ]

    tools_by_technician = defaultdict(list)

    if technician_names:
        tool_holding_expr = func.coalesce(
            func.sum(
                case(
                    (
                        ToolMovement.action == "assigned",
                        ToolMovement.quantity,
                    ),
                    (
                        ToolMovement.action == "returned",
                        -ToolMovement.quantity,
                    ),
                    else_=0,
                )
            ),
            0,
        )

        tool_rows = (
            db.session.query(
                ToolMovement.technician_name.label("technician_name"),
                ToolAsset.tool_number.label("tool_number"),
                tool_holding_expr.label("holding_qty"),
            )
            .select_from(ToolMovement)
            .join(
                ToolAsset,
                ToolAsset.id == ToolMovement.tool_id,
            )
            .options(
                lazyload("*"),
            )
            .filter(
                ToolMovement.technician_name.in_(technician_names),
                ToolMovement.action.in_(("assigned", "returned")),
            )
            .group_by(
                ToolMovement.technician_name,
                ToolAsset.id,
                ToolAsset.tool_number,
            )
            .having(
                tool_holding_expr > 0
            )
            .order_by(
                ToolMovement.technician_name.asc(),
                ToolAsset.tool_number.asc(),
            )
            .all()
        )

        for row in tool_rows:
            holding_qty = max(int(row.holding_qty or 0), 0)

            if holding_qty <= 0:
                continue

            tools_by_technician[row.technician_name].append(
                f"{row.tool_number or 'â€”'} x{holding_qty}"
            )

    technicians = []

    total_assigned = 0

    for row in technician_rows:
        technician_name = row.technician_name or "â€”"

        assigned_total = max(
            int(row.assigned_total or 0),
            0,
        )

        returned_total = max(
            int(row.returned_total or 0),
            0,
        )

        holding = max(
            int(row.holding or 0),
            0,
        )

        total_assigned += holding

        technicians.append(
            {
                "tech": technician_name,
                "assigned": assigned_total,
                "returned": returned_total,
                "holding": holding,
                "tools": ", ".join(
                    tools_by_technician.get(
                        row.technician_name,
                        [],
                    )
                ),
                "last_move": row.last_move,
            }
        )

    technicians.sort(
        key=lambda item: (
            -item["holding"],
            item["tech"],
        )
    )

    total_tools = max(int(total_tools or 0), 0)
    total_assigned = max(int(total_assigned or 0), 0)
    total_free = max(total_tools - total_assigned, 0)

    finished_at = perf_counter()

    current_app.logger.debug(
        (
            "TOOLS_STATS PERF total=%.3fs "
            "tech_query=%.3fs "
            "tool_query_and_prep=%.3fs "
            "technicians=%s"
        ),
        finished_at - started_at,
        after_tech_query - started_at,
        finished_at - after_tech_query,
        len(technicians),
    )

    return render_template(
        "tools_stats.html",
        total_tools=total_tools,
        total_assigned=total_assigned,
        total_free=total_free,
        technicians=technicians,
    )

@inventory_bp.get("/tools/tech/<technician>", endpoint="tools_by_technician")
@login_required
def tools_by_technician(technician):
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from datetime import datetime
    from time import perf_counter

    from flask import current_app, render_template
    from sqlalchemy import case, func
    from sqlalchemy.orm import joinedload, lazyload

    from extensions import db
    from models import ToolAsset, ToolMovement

    started_at = perf_counter()

    tech = (technician or "").strip()

    if not tech:
        return render_template(
            "tools_by_technician.html",
            technician="",
            assigned_total=0,
            returned_total=0,
            holding=0,
            current_tools=[],
            long_held=[],
            at_risk_tools=[],
            return_rate=0,
            tool_summary=[],
            movements=[],
            wo_ids=[],
        )

    # =========================================================
    # 1. ÐžÐ´Ð¸Ð½ Ð·Ð°Ð¿Ñ€Ð¾Ñ: totals Ð¿Ð¾ technician
    # =========================================================

    totals_row = (
        db.session.query(
            func.coalesce(
                func.sum(
                    case(
                        (
                            ToolMovement.action == "assigned",
                            ToolMovement.quantity,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("assigned_total"),

            func.coalesce(
                func.sum(
                    case(
                        (
                            ToolMovement.action == "returned",
                            ToolMovement.quantity,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("returned_total"),
        )
        .filter(
            ToolMovement.technician_name == tech,
            ToolMovement.action.in_(("assigned", "returned")),
        )
        .one()
    )

    assigned_total = max(
        int(totals_row.assigned_total or 0),
        0,
    )

    returned_total = max(
        int(totals_row.returned_total or 0),
        0,
    )

    holding = max(
        assigned_total - returned_total,
        0,
    )

    return_rate = (
        round((returned_total * 100) / assigned_total)
        if assigned_total > 0
        else 0
    )

    after_totals = perf_counter()

    # =========================================================
    # 2. ÐžÐ´Ð¸Ð½ bulk-Ð·Ð°Ð¿Ñ€Ð¾Ñ: summary Ð¿Ð¾ ÐºÐ°Ð¶Ð´Ð¾Ð¼Ñƒ tool
    # =========================================================

    assigned_expr = func.coalesce(
        func.sum(
            case(
                (
                    ToolMovement.action == "assigned",
                    ToolMovement.quantity,
                ),
                else_=0,
            )
        ),
        0,
    )

    returned_expr = func.coalesce(
        func.sum(
            case(
                (
                    ToolMovement.action == "returned",
                    ToolMovement.quantity,
                ),
                else_=0,
            )
        ),
        0,
    )

    first_assigned_expr = func.min(
        case(
            (
                ToolMovement.action == "assigned",
                ToolMovement.created_at,
            ),
            else_=None,
        )
    )

    last_work_order_expr = func.max(
        case(
            (
                ToolMovement.work_order_id.isnot(None),
                ToolMovement.work_order_id,
            ),
            else_=None,
        )
    )

    tool_rows = (
        db.session.query(
            ToolAsset.id.label("tool_id"),
            ToolAsset.tool_number.label("tool_number"),
            ToolAsset.name.label("tool_name"),
            ToolAsset.asset_type.label("asset_type"),
            ToolAsset.serial_number.label("serial_number"),
            ToolAsset.condition.label("condition"),
            ToolAsset.status.label("status"),
            ToolAsset.location.label("location"),

            assigned_expr.label("assigned_qty"),
            returned_expr.label("returned_qty"),
            first_assigned_expr.label("first_assigned"),
            last_work_order_expr.label("last_work_order_id"),
        )
        .select_from(ToolMovement)
        .join(
            ToolAsset,
            ToolAsset.id == ToolMovement.tool_id,
        )
        .options(
            lazyload("*"),
        )
        .filter(
            ToolMovement.technician_name == tech,
            ToolMovement.action.in_(("assigned", "returned")),
        )
        .group_by(
            ToolAsset.id,
            ToolAsset.tool_number,
            ToolAsset.name,
            ToolAsset.asset_type,
            ToolAsset.serial_number,
            ToolAsset.condition,
            ToolAsset.status,
            ToolAsset.location,
        )
        .order_by(
            ToolAsset.tool_number.asc(),
        )
        .all()
    )

    after_tools = perf_counter()

    tool_summary = []
    current_tools = []
    long_held = []
    at_risk_tools = []

    now = datetime.utcnow()

    for row in tool_rows:
        assigned = max(int(row.assigned_qty or 0), 0)
        returned = max(int(row.returned_qty or 0), 0)
        qty = max(assigned - returned, 0)

        tool_data = {
            "id": int(row.tool_id),
            "tool_number": row.tool_number,
            "name": row.tool_name,
            "asset_type": row.asset_type,
            "serial_number": row.serial_number,
            "condition": row.condition,
            "status": row.status,
            "location": row.location,
        }

        tool_summary.append(
            {
                "tool": tool_data,
                "assigned": assigned,
                "returned": returned,
                "holding": qty,
            }
        )

        if qty <= 0:
            continue

        first_assigned = row.first_assigned

        days_held = 0

        if first_assigned:
            days_held = max(
                (now - first_assigned).days,
                0,
            )

        current_tools.append(
            {
                "tool": tool_data,
                "qty": qty,
                "since": first_assigned,
            }
        )

        long_held.append(
            {
                "tool": tool_data,
                "qty": qty,
                "days": days_held,
            }
        )

        if days_held >= 30:
            at_risk_tools.append(
                {
                    "tool": tool_data,
                    "qty": qty,
                    "days": days_held,
                    "wo_id": (
                        int(row.last_work_order_id)
                        if row.last_work_order_id
                        else None
                    ),
                }
            )

    long_held.sort(
        key=lambda item: (
            -item["days"],
            item["tool"]["tool_number"] or "",
        )
    )

    at_risk_tools.sort(
        key=lambda item: (
            -item["days"],
            item["tool"]["tool_number"] or "",
        )
    )

    # =========================================================
    # 3. ÐžÐ´Ð¸Ð½ Ð·Ð°Ð¿Ñ€Ð¾Ñ: movements
    # =========================================================

    movements = (
        db.session.query(ToolMovement)
        .options(
            lazyload("*"),
            joinedload(ToolMovement.tool),
        )
        .filter(
            ToolMovement.technician_name == tech,
            ~ToolMovement.note.ilike("Transfer in%"),
            ~ToolMovement.note.ilike("Transfer out%"),
        )
        .order_by(
            ToolMovement.created_at.desc(),
            ToolMovement.id.desc(),
        )
        .limit(300)
        .all()
    )

    # =========================================================
    # 4. Related WO ids ÑƒÐ¶Ðµ Ð±ÐµÑ€Ñ‘Ð¼ Ð¸Ð· movements
    # =========================================================

    wo_ids = sorted(
        {
            int(movement.work_order_id)
            for movement in movements
            if movement.work_order_id
        },
        reverse=True,
    )

    before_render = perf_counter()

    response = render_template(
        "tools_by_technician.html",
        technician=tech,
        assigned_total=assigned_total,
        returned_total=returned_total,
        holding=holding,
        current_tools=current_tools,
        long_held=long_held,
        at_risk_tools=at_risk_tools,
        return_rate=return_rate,
        tool_summary=tool_summary,
        movements=movements,
        wo_ids=wo_ids,
    )

    finished_at = perf_counter()

    current_app.logger.debug(
        (
            "TOOLS_BY_TECH PERF total=%.3fs "
            "totals=%.3fs "
            "tools=%.3fs "
            "prep_and_movements=%.3fs "
            "render=%.3fs "
            "tool_rows=%s movements=%s"
        ),
        finished_at - started_at,
        after_totals - started_at,
        after_tools - after_totals,
        before_render - after_tools,
        finished_at - before_render,
        len(tool_rows),
        len(movements),
    )

    return response

@inventory_bp.get("/tools/technician_report.pdf", endpoint="tools_tech_report_pdf")
@login_required
def tools_tech_report_pdf():
    if not _erp_tools_access_allowed(current_user):
        flash(
            "Access denied: Tools access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from datetime import datetime
    from io import BytesIO

    from flask import request, send_file
    from sqlalchemy import func

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch

    from models import ToolAsset, ToolMovement

    technician_filter = (request.args.get("technician") or "").strip()

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>WEST COAST CHIEF REPAIR</b>", styles["Title"]))
    story.append(Paragraph("Technician Tool Custody Report", styles["Heading2"]))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%m/%d/%Y %I:%M %p')}",
        styles["Normal"],
    ))

    if technician_filter:
        story.append(Paragraph(
            f"Technician: <b>{technician_filter}</b>",
            styles["Normal"],
        ))

    story.append(Spacer(1, 0.2 * inch))

    tech_rows = (
        db.session.query(ToolMovement.technician_name)
        .filter(ToolMovement.technician_name.isnot(None))
        .distinct()
        .order_by(ToolMovement.technician_name.asc())
        .all()
    )

    technicians = [
        r[0]
        for r in tech_rows
        if r[0] and "â†’" not in r[0] and "->" not in r[0]
    ]

    if technician_filter:
        technicians = [
            t for t in technicians
            if t.lower() == technician_filter.lower()
        ]

    grand_tool_types = 0
    grand_qty = 0
    technician_count = 0

    for tech in technicians:
        current_tools = []

        tool_ids = (
            db.session.query(ToolMovement.tool_id)
            .filter(ToolMovement.technician_name == tech)
            .distinct()
            .all()
        )

        for (tool_id,) in tool_ids:
            tool = ToolAsset.query.get(tool_id)
            if not tool:
                continue

            assigned = (
                db.session.query(func.coalesce(func.sum(ToolMovement.quantity), 0))
                .filter(
                    ToolMovement.tool_id == tool_id,
                    ToolMovement.technician_name == tech,
                    ToolMovement.action == "assigned",
                )
                .scalar()
                or 0
            )

            returned = (
                db.session.query(func.coalesce(func.sum(ToolMovement.quantity), 0))
                .filter(
                    ToolMovement.tool_id == tool_id,
                    ToolMovement.technician_name == tech,
                    ToolMovement.action == "returned",
                )
                .scalar()
                or 0
            )

            qty = max(int(assigned or 0) - int(returned or 0), 0)

            if qty <= 0:
                continue

            first_assigned = (
                db.session.query(func.min(ToolMovement.created_at))
                .filter(
                    ToolMovement.tool_id == tool_id,
                    ToolMovement.technician_name == tech,
                    ToolMovement.action == "assigned",
                )
                .scalar()
            )

            last_wo = (
                db.session.query(ToolMovement.work_order_id)
                .filter(
                    ToolMovement.tool_id == tool_id,
                    ToolMovement.technician_name == tech,
                    ToolMovement.work_order_id.isnot(None),
                )
                .order_by(ToolMovement.created_at.desc())
                .first()
            )

            days_held = 0
            if first_assigned:
                days_held = (datetime.utcnow() - first_assigned).days

            current_tools.append({
                "tool": tool,
                "qty": qty,
                "since": first_assigned,
                "days": days_held,
                "wo_id": last_wo[0] if last_wo else None,
            })

        if not current_tools:
            continue

        technician_count += 1
        grand_tool_types += len(current_tools)
        grand_qty += sum(x["qty"] for x in current_tools)

        story.append(Paragraph(f"<b>Technician: {tech}</b>", styles["Heading3"]))

        data = [[
            "Tool #",
            "Tool Name",
            "Qty",
            "Assigned Since",
            "Days Held",
            "WO",
        ]]

        for x in current_tools:
            since_text = (
                x["since"].strftime("%m/%d/%Y")
                if x["since"]
                else "â€”"
            )

            wo_text = f"#{x['wo_id']}" if x["wo_id"] else "â€”"

            data.append([
                x["tool"].tool_number or "â€”",
                x["tool"].name or "â€”",
                str(x["qty"]),
                since_text,
                str(x["days"]),
                wo_text,
            ])

        table = Table(
            data,
            colWidths=[
                1.25 * inch,
                2.3 * inch,
                0.45 * inch,
                1.1 * inch,
                0.8 * inch,
                0.8 * inch,
            ],
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9ecef")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (2, 1), (2, -1), "RIGHT"),
            ("ALIGN", (4, 1), (4, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))

        story.append(table)
        story.append(Spacer(1, 0.12 * inch))

        story.append(Paragraph(
            f"Summary: Tool Types: <b>{len(current_tools)}</b> | "
            f"Total Tools Assigned: <b>{sum(x['qty'] for x in current_tools)}</b>",
            styles["Normal"],
        ))

        story.append(Spacer(1, 0.3 * inch))

    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("<b>Final Totals</b>", styles["Heading3"]))
    story.append(Paragraph(
        f"Total Technicians: <b>{technician_count}</b><br/>"
        f"Total Tool Types Assigned: <b>{grand_tool_types}</b><br/>"
        f"Total Physical Tools Assigned: <b>{grand_qty}</b>",
        styles["Normal"],
    ))

    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph(
        "Technician Signature: ________________________________",
        styles["Normal"],
    ))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(
        "Printed Name: _______________________________________",
        styles["Normal"],
    ))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(
        "Date: ______________________________________________",
        styles["Normal"],
    ))

    doc.build(story)

    buffer.seek(0)

    filename = "technician_tool_custody_report.pdf"
    if technician_filter:
        filename = f"{technician_filter}_tool_custody_report.pdf"

    return send_file(
        buffer,
        as_attachment=False,
        download_name=filename,
        mimetype="application/pdf",
    )

WORK_ORDER_EDIT_LOCK_TIMEOUT_SECONDS = 1800


# WCCR_WO_LOCK_STABILITY_V2
class WCCRWorkOrderLockBusy(Exception):
    """Temporary SQLite write contention."""
    pass


def _acquire_work_order_edit_lock(work_order_id: int):
    import time
    import logging
    from datetime import datetime, timedelta, timezone

    from flask_login import current_user
    from sqlalchemy import or_, case
    from sqlalchemy.exc import OperationalError, IntegrityError
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    from extensions import db
    from models import WorkOrderEditSession

    user_id = getattr(current_user, "id", None)
    username = (
        getattr(current_user, "username", None) or ""
    ).strip() or "Unknown user"

    if not user_id:
        return False, None

    for attempt in range(3):
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        cutoff = now - timedelta(
            seconds=WORK_ORDER_EDIT_LOCK_TIMEOUT_SECONDS
        )

        table = WorkOrderEditSession.__table__

        stmt = sqlite_insert(table).values(
            work_order_id=work_order_id,
            user_id=user_id,
            username=username,
            opened_at=now,
            last_seen_at=now,
        )

        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c.work_order_id],
            set_={
                "user_id": user_id,
                "username": username,
                "opened_at": now,
                "last_seen_at": now,
            },
            where=or_(
                table.c.user_id == user_id,
                table.c.last_seen_at < cutoff,
            ),
        )

        try:
            result = db.session.execute(stmt)
            acquired = result.rowcount > 0
            db.session.commit()

            row = (
                WorkOrderEditSession.query
                .filter_by(work_order_id=work_order_id)
                .first()
            )

            if acquired and row and row.user_id == user_id:
                return True, row

            return False, row

        except IntegrityError:
            db.session.rollback()
            raise

        except OperationalError as exc:
            db.session.rollback()

            message = str(exc).lower()
            busy = (
                "database is locked" in message
                or "database is busy" in message
                or "sqlite_busy" in message
            )

            if not busy:
                raise

            logging.warning(
                "WCCR WO LOCK BUSY wo=%s attempt=%s",
                work_order_id,
                attempt + 1,
            )

            if attempt == 2:
                raise WCCRWorkOrderLockBusy(
                    "Work Order temporarily unavailable"
                ) from exc

            time.sleep(0.15 * (attempt + 1))

    raise WCCRWorkOrderLockBusy(
        "Work Order temporarily unavailable"
    )


@inventory_bp.get("/work_orders/<int:wo_id>/edit", endpoint="wo_edit")
@login_required
def wo_edit(wo_id: int):
    from flask import render_template, flash, redirect, url_for
    from flask_login import current_user
    from sqlalchemy import func, or_, and_
    from sqlalchemy.orm import selectinload
    from collections import defaultdict
    from extensions import db
    from models import (
        WorkOrder,
        WorkUnit,
        IssuedPartRecord,
        IssuedBatch,
        Part,
    )

    # ERP ACCESS PATCH 05 STEP 3A - WO EDIT
    role = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    readonly_param = (
        request.args.get("readonly", type=int) == 1
    )

    legacy_edit_allowed = (
        role in ("admin", "superadmin")
    )

    # Technician behavior is intentionally unchanged:
    # technician remains readonly even if an ERP override exists.
    if role == "technician":
        can_edit_wo = False
    else:
        module_allowed = ErpAccessService.is_allowed(
            current_user,
            "erp.work_orders.access",
            default_allowed=True,
        )

        can_edit_wo = (
            module_allowed
            and ErpAccessService.is_allowed(
                current_user,
                "erp.work_orders.edit",
                default_allowed=legacy_edit_allowed,
            )
        )

    readonly = (
        (not can_edit_wo)
        or readonly_param
    )

    # ERP ACCESS PATCH 05 STEP 3B - REMOVE LEGACY EDIT ROLE BLOCK
    # Authorization is handled by can_edit_wo / readonly above.
    # Technician remains forced readonly there.

    # ==================================================
    # WORK ORDER EDIT LOCK
    # IMPORTANT:
    # acquire lock BEFORE loading the full WorkOrder.
    # _acquire_work_order_edit_lock() performs COMMIT and
    # SQLAlchemy expires already-loaded ORM objects on commit.
    # ==================================================

    if not readonly:
        try:
            lock_ok, lock_row = _acquire_work_order_edit_lock(wo_id)
        except WCCRWorkOrderLockBusy:
            current_app.logger.warning(
                "WO edit temporarily busy: wo=%s", wo_id
            )
            return (
                "Work Order is temporarily busy. "
                "Please try again shortly.",
                503,
                {"Retry-After": "3"},
            )

        if not lock_ok:
            wo_locked = (
                WorkOrder.query
                .filter(WorkOrder.id == wo_id)
                .first_or_404()
            )

            return render_template(
                "wo_edit_locked.html",
                wo=wo_locked,
                lock_row=lock_row,
            )

    # ==================================================
    # NOW load WorkOrder AFTER lock transaction is finished
    # ==================================================

    wo = (
        WorkOrder.query
        .options(
            selectinload(WorkOrder.units)
            .selectinload(WorkUnit.parts)
        )
        .filter(WorkOrder.id == wo_id)
        .first_or_404()
    )

    # ==================================================
    # /WORK ORDER EDIT LOCK
    # ==================================================

    technicians = _query_technicians()

    tech_by_id = {
        int(tid): uname
        for tid, uname in technicians
        if tid is not None
    }

    tech_by_name = {
        (uname or "").strip().lower(): (int(tid), uname)
        for tid, uname in technicians
        if tid is not None and (uname or "").strip()
    }

    selected_tech_id = None
    selected_tech_username = None

    wo_technician_id = getattr(wo, "technician_id", None)

    if wo_technician_id is not None:
        try:
            selected_tech_id = int(wo_technician_id)
            selected_tech_username = tech_by_id.get(selected_tech_id)
        except (TypeError, ValueError):
            selected_tech_id = None

    if selected_tech_id is None:
        wo_name = (wo.technician_name or "").strip().lower()

        matched_tech = tech_by_name.get(wo_name)

        if matched_tech:
            selected_tech_id, selected_tech_username = matched_tech



    # ==================================================
    # 1) Ð¤Ð°ÐºÑ‚Ð¸Ñ‡ÐµÑÐºÐ°Ñ Ð²Ñ‹Ð´Ð°Ñ‡Ð° Ð¿Ð¾ ÑÑ‚Ð¾Ð¼Ñƒ WO
    # ==================================================
    canon = (wo.canonical_job or "").strip()
    issued_qty_by_pn = defaultdict(int)

    if canon:
        match_conditions = [
            IssuedPartRecord.reference_job == canon,
            IssuedBatch.reference_job == canon,
        ]

        if hasattr(IssuedBatch, "work_order_id"):
            match_conditions.insert(
                0,
                IssuedBatch.work_order_id == wo.id,
            )

        # Legacy reference_job Ð¼Ð¾Ð¶ÐµÑ‚ ÑÐ¾Ð´ÐµÑ€Ð¶Ð°Ñ‚ÑŒ Ð½ÐµÑÐºÐ¾Ð»ÑŒÐºÐ¾ jobs.
        # ÐžÐ³Ñ€Ð°Ð½Ð¸Ñ‡Ð¸Ð²Ð°ÐµÐ¼ LIKE ÑÑ‚Ð°Ñ€Ñ‹Ð¼Ð¸ Ð·Ð°Ð¿Ð¸ÑÑÐ¼Ð¸ Ð±ÐµÐ· Ð¿Ñ€ÑÐ¼Ð¾Ð¹ ÑÐ²ÑÐ·Ð¸ Ñ WO.
        legacy_conditions = [
            IssuedPartRecord.reference_job.like(f"%{canon}%"),
        ]

        if hasattr(IssuedBatch, "work_order_id"):
            legacy_conditions.append(
                IssuedBatch.work_order_id.is_(None)
            )

        match_conditions.append(
            and_(*legacy_conditions)
        )


        qty_rows = (
            db.session.query(
                func.upper(
                    func.trim(Part.part_number)
                ).label("pn"),
                func.coalesce(
                    func.sum(IssuedPartRecord.quantity),
                    0,
                ).label("qty"),
            )
            .select_from(IssuedPartRecord)
            .join(
                Part,
                Part.id == IssuedPartRecord.part_id,
            )
            .outerjoin(
                IssuedBatch,
                IssuedBatch.id == IssuedPartRecord.batch_id,
            )
            .filter(
                or_(*match_conditions)
            )
            .group_by(
                func.upper(
                    func.trim(Part.part_number)
                )
            )
            .all()
        )


        for row in qty_rows:
            pn = (row.pn or "").strip().upper()
            qty = int(row.qty or 0)

            if pn and qty:
                issued_qty_by_pn[pn] = qty


    remaining_issued = dict(issued_qty_by_pn)


    # ==================================================
    # 2) units payload c issued_qty + ALT PN + INS-Ñ„Ð»Ð°Ð³Ð¾Ð¼
    # ==================================================

    units = []
    for u in (getattr(wo, "units", []) or []):
        rows = []
        for p in (getattr(u, "parts", []) or []):
            alt_val = (
                getattr(p, "alt_numbers", "") or
                getattr(p, "alt_part_numbers", "") or
                ""
            )

            pn_upper = (getattr(p, "part_number", "") or "").strip().upper()
            qty_plan = int(getattr(p, "quantity", 0) or 0)

            issued_left = int(remaining_issued.get(pn_upper, 0) or 0)
            assigned_issued = 0
            if qty_plan > 0 and issued_left > 0:
                assigned_issued = min(qty_plan, issued_left)
                remaining_issued[pn_upper] = issued_left - assigned_issued

            is_ordered_flag = getattr(p, "ordered_flag", None)
            is_ordered = bool(
                is_ordered_flag
                or (str(getattr(p, "status", "")).strip().lower() == "ordered")
                or (str(getattr(p, "line_status", "")).strip().lower() == "ordered")
            )

            rows.append({
                "id": getattr(p, "id", None),
                "item_type": getattr(p, "item_type", "part"),
                "part_number": getattr(p, "part_number", "") or "",
                "part_name": getattr(p, "part_name", "") or "",
                "quantity": qty_plan,

                "alt_numbers": alt_val,

                "warehouse": getattr(p, "warehouse", "") or "",
                "supplier": getattr(p, "supplier", "") or "",
                "backorder_flag": bool(getattr(p, "backorder_flag", False)),
                "line_status": getattr(p, "line_status", "") or "search_ordered",
                "unit_cost": (
                    float(getattr(p, "unit_cost"))
                    if getattr(p, "unit_cost") is not None else None
                ),

                "issued_qty": assigned_issued,
                "is_ordered": is_ordered,

                "is_insurance_supplied": bool(
                    getattr(p, "is_insurance_supplied", False)
                ),
                "invoice_number": (getattr(p, "invoice_number", "") or ""),
                "eta_date": getattr(p, "eta_date", None),

                })

        if not rows:
            rows = [{
                "id": None,
                "item_type": "part",
                "part_number": "", "part_name": "", "quantity": 1,
                "alt_numbers": "",
                "warehouse": "", "supplier": "",
                "backorder_flag": False, "line_status": "search_ordered",
                "unit_cost": 0.0,
                "issued_qty": 0,
                "is_ordered": False,
                "is_insurance_supplied": False,
                "invoice_number": "",
                "eta_date": None,
            }]

        units.append({
            "id": getattr(u, "id", None),
            "brand": getattr(u, "brand", "") or "",
            "model": getattr(u, "model", "") or "",
            "serial": getattr(u, "serial", "") or "",
            "rows": rows,
        })

    if not units:
        units = [{
            "brand":  wo.brand or "",
            "model":  wo.model or "",
            "serial": wo.serial or "",
            "rows": [{
                "id": None,
                "part_number": "", "part_name": "", "quantity": 1,
                "alt_numbers": "",
                "warehouse": "", "supplier": "",
                "backorder_flag": False, "line_status": "search_ordered",
                "unit_cost": 0.0,
                "issued_qty": 0,
                "is_ordered": False,
                "is_insurance_supplied": False,
                "invoice_number": "",
                "eta_date": None,
            }],
        }]


    recent_suppliers = session.get("recent_suppliers", []) or []

    return render_template(
        "wo_form_units.html",
        edit_lock_token=(
            lock_row.opened_at.isoformat()
            if locals().get("lock_ok")
            and locals().get("lock_row")
            and lock_row.opened_at
            else ""
        ),
        wo=wo,
        units=units,
        recent_suppliers=recent_suppliers,
        readonly=readonly,
        technicians=technicians,
        selected_tech_id=selected_tech_id,
        selected_tech_username=selected_tech_username,
    )

@inventory_bp.post(
    "/work_orders/<int:wo_id>/edit-heartbeat",
    endpoint="wo_edit_heartbeat",
)
@login_required
def wo_edit_heartbeat(wo_id: int):
    # WCCR_WO_LOCK_V22B_HEARTBEAT
    import time
    from datetime import datetime, timezone, timedelta
    from flask import jsonify, current_app
    from flask_login import current_user
    from sqlalchemy.exc import OperationalError
    from extensions import db
    from models import WorkOrderEditSession

    user_id = getattr(current_user, "id", None)
    if not user_id:
        return jsonify({"ok": False, "lost_lock": True}), 401

    # WCCR_WO_LOCK_V4_2_STEP2_TOKEN: Heartbeat fencing
    from flask import request
    try:
        _wccr_token = datetime.fromisoformat(
            request.form.get("edit_lock_token", "")
        )
        if _wccr_token.tzinfo is not None:
            raise ValueError("Timezone not allowed")
    except (ValueError, TypeError):
        return jsonify({"ok": False, "lost_lock": True}), 409

    for attempt in range(3):
        _wo_now = datetime.now(timezone.utc).replace(tzinfo=None)
        _wo_cutoff = _wo_now - timedelta(
            seconds=WORK_ORDER_EDIT_LOCK_TIMEOUT_SECONDS
        )
        try:
            updated = (
                WorkOrderEditSession.query
                .filter(
                    WorkOrderEditSession.work_order_id == wo_id,
                    WorkOrderEditSession.user_id == user_id,
                    WorkOrderEditSession.opened_at == _wccr_token,
                    # WCCR_WO_LOCK_V24_HEARTBEAT_TTL
                    WorkOrderEditSession.last_seen_at >= _wo_cutoff,
                )
                .update(
                    {
                        WorkOrderEditSession.last_seen_at:
                            datetime.now(timezone.utc).replace(tzinfo=None),
                    },
                    synchronize_session=False,
                )
            )

            if not updated:
                db.session.rollback()
                return jsonify({
                    "ok": False,
                    "lost_lock": True,
                }), 409

            db.session.commit()
            return jsonify({"ok": True})

        except OperationalError as exc:
            db.session.rollback()
            message = str(exc).lower()
            busy = any(token in message for token in (
                "database is locked",
                "database is busy",
                "sqlite_busy",
                "sqlite_locked",
            ))

            if not busy:
                raise

            current_app.logger.warning(
                "WO heartbeat SQLite busy: wo=%s attempt=%s",
                wo_id, attempt + 1,
            )

            if attempt < 2:
                time.sleep(0.15 * (attempt + 1))

    return jsonify({
        "ok": False,
        "lost_lock": False,
        "temporary_error": True,
        "message": "Database temporarily busy. Retry heartbeat.",
    }), 503, {"Retry-After": "3"}

@inventory_bp.post(
    "/work_orders/<int:wo_id>/edit-release",
    endpoint="wo_edit_release",
)
@login_required
def wo_edit_release(wo_id: int):
    # WCCR_WO_LOCK_V22B_RELEASE
    import time
    from flask import jsonify, current_app
    from flask_login import current_user
    from sqlalchemy.exc import OperationalError
    from extensions import db
    from models import WorkOrderEditSession

    user_id = getattr(current_user, "id", None)
    if not user_id:
        return jsonify({"ok": False}), 401

    # WCCR_WO_LOCK_V4_2_STEP2_TOKEN: Release fencing
    from flask import request
    from datetime import datetime
    try:
        _wccr_token = datetime.fromisoformat(
            request.form.get("edit_lock_token", "")
        )
        if _wccr_token.tzinfo is not None:
            raise ValueError("Timezone not allowed")
    except (ValueError, TypeError):
        return jsonify({"ok": False, "released": False}), 409

    for attempt in range(3):
        try:
            deleted = (
                WorkOrderEditSession.query
                .filter(
                    WorkOrderEditSession.work_order_id == wo_id,
                    WorkOrderEditSession.user_id == user_id,
                    WorkOrderEditSession.opened_at == _wccr_token,
                )
                .delete(synchronize_session=False)
            )

            db.session.commit()

            return jsonify({
                "ok": True,
                "released": bool(deleted),
            })

        except OperationalError as exc:
            db.session.rollback()
            message = str(exc).lower()
            busy = any(token in message for token in (
                "database is locked",
                "database is busy",
                "sqlite_busy",
                "sqlite_locked",
            ))

            if not busy:
                raise

            current_app.logger.warning(
                "WO release SQLite busy: wo=%s attempt=%s",
                wo_id, attempt + 1,
            )

            if attempt < 2:
                time.sleep(0.15 * (attempt + 1))

    return jsonify({
        "ok": False,
        "temporary_error": True,
        "message": "Database temporarily busy. Release not confirmed.",
    }), 503, {"Retry-After": "3"}

@inventory_bp.post("/work_orders/<int:wo_id>/delete", endpoint="wo_delete")
@login_required
def wo_delete(wo_id: int):
    if getattr(current_user, "role", "") != "superadmin":
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    def table_exists(name: str) -> bool:
        try:
            row = db.session.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name=:n"),
                {"n": name}
            ).fetchone()
            return bool(row)
        except Exception:
            return False

    try:
        # 1) ÐŸÑ€Ð¾Ð±ÑƒÐµÐ¼ Ñ‡ÐµÑ€ÐµÐ· Ð¼Ð¾Ð´ÐµÐ»Ð¸ (ÐµÑÐ»Ð¸ Ñƒ Ñ‚ÐµÐ±Ñ Ð¾Ð½Ð¸ ÐµÑÑ‚ÑŒ)
        try:
            from models import WorkOrder  # Ð¿Ð¾Ð´ÑÑ‚Ñ€Ð¾Ð¹, ÐµÑÐ»Ð¸ Ð¼Ð¾Ð´ÑƒÐ»ÑŒ Ð´Ñ€ÑƒÐ³Ð¾Ð¹
            wo = WorkOrder.query.get_or_404(wo_id)
            db.session.delete(wo)
            db.session.commit()
        except Exception as model_err:
            current_app.logger.debug("Model delete failed, fallback to SQL: %s", model_err)

            # 2) Ð¤Ð¾Ð»Ð»Ð±ÑÐº Ð½Ð° SQL â€” ÑƒÐ´Ð°Ð»ÑÐµÐ¼ Ð´Ð¾Ñ‡ÐµÑ€Ð½Ð¸Ðµ Ð·Ð°Ð¿Ð¸ÑÐ¸, Ð½Ð¾ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÐµÑÐ»Ð¸ Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ñ‹ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÑŽÑ‚
            for t in ("issued_part_records", "work_order_parts", "issued_batches", "job_index"):
                if table_exists(t):
                    db.session.execute(text(f"DELETE FROM {t} WHERE work_order_id=:id"), {"id": wo_id})

            if table_exists("work_orders"):
                db.session.execute(text("DELETE FROM work_orders WHERE id=:id"), {"id": wo_id})

            db.session.commit()

        flash(f"Work Order #{wo_id} deleted.", "success")
        return redirect(url_for("inventory.wo_list"))

    except Exception as e:
        db.session.rollback()
        current_app.logger.exception("Failed to delete work order %s", wo_id)
        flash("Failed to delete work order.", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

def _parse_units_form(form):
    """
    ÐžÐ¶Ð¸Ð´Ð°ÐµÐ¼ ÑÑ…ÐµÐ¼Ñƒ Ð¸Ð¼Ñ‘Ð½:
      units[U][brand], units[U][model], units[U][serial]
      units[U][rows][I][part_number], ... quantity, alt_numbers, supplier, backorder_flag, line_status
    """
    import re
    units = {}
    for k, v in form.items():
        m = re.match(r"^units\[(\d+)\]\[(brand|model|serial)\]$", k)
        if m:
            ui = int(m.group(1))
            units.setdefault(ui, {"rows": []})
            units[ui][m.group(2)] = v.strip()
            continue

        m = re.match(r"^units\[(\d+)\]\[rows\]\[(\d+)\]\[(\w+)\]$", k)
        if m:
            ui = int(m.group(1)); ri = int(m.group(2)); field = m.group(3)
            while len(units.setdefault(ui, {"rows": []})["rows"]) <= ri:
                units[ui]["rows"].append({})
            units[ui]["rows"][ri][field] = v.strip()
            continue

    # Ñ‡ÐµÐºÐ±Ð¾ÐºÑÑ‹ backorder_flag Ð¼Ð¾Ð³ÑƒÑ‚ Ð½Ðµ Ð¿Ñ€Ð¸Ð¹Ñ‚Ð¸ â€” Ð½Ð¾Ñ€Ð¼Ð°Ð»Ð¸Ð·ÑƒÐµÐ¼
    for u in units.values():
        for row in u["rows"]:
            row["quantity"] = int(row.get("quantity") or 0)
            row["backorder_flag"] = bool(row.get("backorder_flag") in ("on", "true", "1"))
            row["line_status"] = (row.get("line_status") or "search_ordered")
    # Ð¿Ñ€ÐµÐ²Ñ€Ð°Ñ‰Ð°ÐµÐ¼ Ð² ÑƒÐ¿Ð¾Ñ€ÑÐ´Ð¾Ñ‡ÐµÐ½Ð½Ñ‹Ð¹ ÑÐ¿Ð¸ÑÐ¾Ðº
    out = [units[i] for i in sorted(units.keys())]
    return out
@inventory_bp.get("/api/part_lookup")
@login_required
def api_part_lookup():
    from flask import request, jsonify
    from sqlalchemy import func
    from extensions import db
    from models import Part
    # ERP ACCESS PATCH 04A-V2 STEP 1 - INVENTORY MODULE ACCESS
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        return jsonify(
            {
                "found": False,
                "error": "Access denied: Inventory access is disabled.",
            }
        ), 403


    pn = (request.args.get("pn") or "").strip().upper()
    if not pn:
        return jsonify({"found": False})

    part = Part.query.filter(func.upper(Part.part_number) == pn).first()
    if not part:
        return jsonify({"found": False, "stock_hint": "â€”"})

    # --- stock ---
    on_hand = int(getattr(part, "on_hand", 0) or getattr(part, "quantity", 0) or 0)
    stock_hint = "STOCK" if on_hand > 0 else "WAIT"
    wh = getattr(part, "location", None) or getattr(part, "wh", None) or ""

    # ============================================================
    # NEW: latest POSTED receipt invoice (safe / optional)
    # ============================================================
    latest_inv = None
    latest_posted_at = None
    latest_line_id = None

    try:
        from models import GoodsReceipt, GoodsReceiptLine

        q = (
            db.session.query(GoodsReceiptLine, GoodsReceipt)
            .join(GoodsReceipt, GoodsReceiptLine.goods_receipt_id == GoodsReceipt.id)
            .filter(func.upper(GoodsReceiptLine.part_number) == pn)
            .filter(func.lower(func.coalesce(GoodsReceipt.status, "")) == "posted")
            .order_by(
                GoodsReceipt.posted_at.desc().nullslast(),
                GoodsReceipt.id.desc(),
                GoodsReceiptLine.id.desc(),
            )
        )
        row = q.first()
        if row:
            line, gr = row
            latest_inv = getattr(gr, "invoice_number", None)
            latest_posted_at = getattr(gr, "posted_at", None)
            latest_line_id = getattr(line, "id", None)
    except Exception:
        # safe fallback â€” Ð½Ð¸Ñ‡ÐµÐ³Ð¾ Ð½Ðµ Ð»Ð¾Ð¼Ð°ÐµÐ¼
        pass

    # ============================================================
    # RESPONSE (backward compatible + new fields)
    # ============================================================
    return jsonify({
        # OLD fields (ÐÐ• Ð›ÐžÐœÐÐ•Ðœ)
        "found": True,
        "name": getattr(part, "name", "") or "",
        "wh": wh,
        "stock_hint": stock_hint,

        # NEW fields (Ð´Ð»Ñ Ð½Ð¾Ð²Ð¾Ð³Ð¾ UI)
        "id": part.id,
        "part_number": part.part_number,
        "quantity": on_hand,
        "location": wh,
        "latest_receipt_invoice_number": latest_inv,
        "latest_receipt_posted_at": (
            latest_posted_at.isoformat() if latest_posted_at else None
        ),
        "latest_receipt_line_id": (
            int(latest_line_id) if latest_line_id is not None else None
        ),
    })

@inventory_bp.post("/work_orders/<int:wo_id>/units/<int:unit_id>/issue_instock")
@login_required
def wo_issue_instock_unit(wo_id, unit_id):
    # ERP ACCESS PATCH 04A-v2 STEP 4 - WO UNIT INVENTORY ISSUE
    # This endpoint mutates Inventory from inside a Work Order unit.
    # Module DENY always wins.
    # DEFAULT for the action preserves the old admin/superadmin rule.
    legacy_admin_allowed = (
        (getattr(current_user, "role", "") or "").strip().lower()
        in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Inventory access is disabled.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_detail",
                wo_id=wo_id,
            )
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.issue",
        default_allowed=legacy_admin_allowed,
    ):
        flash(
            "Access denied: Issue Parts permission is disabled.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_detail",
                wo_id=wo_id,
            )
        )

    from datetime import datetime, timedelta
    from sqlalchemy import and_, func
    from urllib.parse import urlencode
    from flask import request, session
    from extensions import db
    from models import WorkOrder, Part, IssuedPartRecord, IssuedBatch, WorkOrderPart, WorkOrderAudit, ToolAsset, ToolMovement
    import json

    from services.accounting_service import create_ledger_charges_for_records
    from services.asset_assignment_service import (
        assign_tool_from_work_order,
        AssetAssignmentError,
    )

    wo = WorkOrder.query.get_or_404(wo_id)
    unit = next((u for u in (wo.units or []) if u.id == unit_id), None)
    if not unit:
        flash("Unit not found", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    # Ñ„Ð»Ð°Ð³ Ð°Ð²Ñ‚Ð¾ÑÐ¼ÐµÐ½Ñ‹ ÑÑ‚Ð°Ñ‚ÑƒÑÐ°
    set_status = (request.form.get("set_status") or "").strip().lower()

    # clear flags ONLY when line is fully satisfied
    def _clear_bo_and_ord(line: WorkOrderPart):
        line.backorder_flag = False
        line.ordered_flag = False
        line.ordered_date = None
        if (line.status or "").strip().lower() == "ordered":
            line.status = "search_ordered"
        if (line.line_status or "").strip().lower() == "ordered":
            line.line_status = "search_ordered"

    rows = compute_availability_unit(unit, wo.status)

    selected_ids = []
    for x in request.form.getlist("issue_ids"):
        try:
            selected_ids.append(int(x))
        except Exception:
            pass

    if not selected_ids:
        flash("Select at least one item to issue.", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    selected_lines = (
        WorkOrderPart.query
        .filter(
            WorkOrderPart.work_order_id == wo.id,
            WorkOrderPart.unit_id == unit_id,
            WorkOrderPart.id.in_(selected_ids),
        )
        .order_by(WorkOrderPart.id.asc())
        .all()
    )

    if not selected_lines:
        flash("No matching selected lines found.", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    availability_by_pn = {}
    for r in rows:
        pn_key = (r.get("part_number") or "").strip().upper()
        if pn_key:
            availability_by_pn[pn_key] = r

    items = []
    tool_assignments = []

    for wop in selected_lines:
        if int(wop.issued_qty or 0) >= int(wop.quantity or 0):
            continue

        pn = (wop.part_number or "").strip().upper()
        if not pn:
            continue

        item_type = (getattr(wop, "item_type", "part") or "part").strip().lower()
        qty_left = max(int(wop.quantity or 0) - int(wop.issued_qty or 0), 0)

        avail_row = availability_by_pn.get(pn) or {}
        issue_now = int(avail_row.get("issue_now", 0) or 0)

        if item_type == "tool":
            if qty_left != 1:
                flash("Tool rows must have quantity 1. Each tool must be a separate asset.", "danger")
                return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

            tool_assignments.append({
                "wop": wop,
                "tool_number": pn,
                "tool_name": (wop.part_name or pn).strip(),
                "qty": 1,
            })
            continue

        if issue_now <= 0:
            flash(f"{pn} is not available in stock. Cannot issue.", "danger")
            return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    # ============================================================
    # REUSABLE ASSET ASSIGNMENT
    # Single source of truth:
    # services.asset_assignment_service.assign_tool_from_work_order
    # ============================================================

    assigned_receipts = []
    if tool_assignments:
        if (
                not getattr(wo, "technician_id", None)
                or not (getattr(wo, "technician_name", "") or "").strip()
        ):
            flash(
                "Select a valid employee before assigning tools.",
                "danger",
            )
            return redirect(
                url_for("inventory.wo_detail", wo_id=wo.id)
            )

        try:

            for t in tool_assignments:
                line = t["wop"]

                result = assign_tool_from_work_order(
                    work_order=wo,
                    line=line,
                    current_user=current_user,
                )

                assigned_receipts.append(
                    result.receipt.receipt_number
                )

            # One transaction for all selected assets.
            db.session.commit()

        except AssetAssignmentError as e:
            db.session.rollback()

            flash(
                str(e),
                "danger",
            )

            return redirect(
                url_for("inventory.wo_detail", wo_id=wo.id)
            )

        except Exception as e:
            db.session.rollback()

            current_app.logger.exception(
                "WO asset assignment failed "
                "wo_id=%s unit_id=%s",
                wo.id,
                unit_id,
            )

            flash(
                f"Tool assignment error: {e}",
                "danger",
            )

            return redirect(
                url_for("inventory.wo_detail", wo_id=wo.id)
            )

    if not items:
        receipt_text = ", ".join(assigned_receipts)

        flash(
            f"Tool(s) assigned successfully. Receipt: {receipt_text}",
            "success",
        )

        return redirect(
            url_for("inventory.wo_detail", wo_id=wo.id)
        )
    # --- ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð²Ñ‹Ð´Ð°Ñ‡Ð¸ ---
    issue_date, maybe_records = _issue_records_bulk(
        issued_to=wo.technician_name,
        reference_job=wo.canonical_job,
        items=items
    )

    # Ð¿Ð¾Ð´Ð´ÐµÑ€Ð¶ÐºÐ° Ð¾Ð±Ð¾Ð¸Ñ… Ð²Ð°Ñ€Ð¸Ð°Ð½Ñ‚Ð¾Ð² Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ð° (_issue_records_bulk Ð¼Ð¾Ð¶ÐµÑ‚ Ð²ÐµÑ€Ð½ÑƒÑ‚ÑŒ count)
    if isinstance(maybe_records, (list, tuple)) and maybe_records and hasattr(maybe_records[0], "id"):
        new_records = list(maybe_records)
    else:
        # fallback: ÑÐ¾Ð±Ñ€Ð°Ñ‚ÑŒ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ñ‡Ñ‚Ð¾ ÑÐ¾Ð·Ð´Ð°Ð½Ð½Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¿Ð¾ Ð¾ÐºÐ½Ñƒ +/-2 Ð¼Ð¸Ð½ÑƒÑ‚Ñ‹
        t0 = issue_date - timedelta(minutes=2)
        t1 = issue_date + timedelta(minutes=2)
        new_records = IssuedPartRecord.query.filter(
            and_(
                IssuedPartRecord.issued_to == wo.technician_name,
                IssuedPartRecord.reference_job == wo.canonical_job,
                IssuedPartRecord.invoice_number.is_(None),
                IssuedPartRecord.issue_date >= t0,
                IssuedPartRecord.issue_date <= t1,
            )
        ).all()

    if not new_records:
        if set_status == "done":
            try:
                wo.status = "done"
                db.session.commit()
            except Exception:
                db.session.rollback()
        flash("Issued items saved, but could not collect records for invoice.", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    # --- Ñ„Ð¾Ñ€Ð¼Ð¸Ñ€ÑƒÐµÐ¼ Ð¸Ð½Ð²Ð¾Ð¹Ñ/Ð±Ð°Ñ‚Ñ‡ ---
    try:
        inv_no = _reserve_invoice_number()

        batch = IssuedBatch(
            invoice_number=inv_no,
            issued_to=wo.technician_name,
            issued_by=getattr(current_user, "username", "system"),
            reference_job=wo.canonical_job,
            issue_date=issue_date,
            location=None,
        )
        db.session.add(batch)
        db.session.flush()  # Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð¿Ð¾ÑÐ²Ð¸Ð»ÑÑ batch.id


        for r in new_records:
            r.batch_id = batch.id
            r.invoice_number = inv_no

        create_ledger_charges_for_records(
            records=new_records,
            invoice_number=inv_no,
            work_order_id=wo.id,
            default_technician=wo.technician_name,
            default_job=wo.canonical_job,
            note_prefix="WO unit issue",
        )

        issued_summary = []
        for r in new_records:
            pn = getattr(getattr(r, "part", None), "part_number", None) or str(r.part_id)
            name = getattr(getattr(r, "part", None), "name", None) or ""
            issued_summary.append(f"{pn} x{r.quantity}" + (f" \u2014 {name}" if name else ""))

        db.session.add(WorkOrderAudit(
            work_order_id=wo.id,
            action="issued",
            message=(f"Created issue invoice #{inv_no}: " + "; ".join(issued_summary))[:255],
            meta_json=json.dumps({
                "invoice_number": inv_no,
                "items": issued_summary,
                "audit_reason": "issue_invoice",
            }, ensure_ascii=False),
            actor_user_id=getattr(current_user, "id", None),
            actor_username=getattr(current_user, "username", "system"),
        ))

        # âœ… apply issued_qty to WorkOrderPart rows of this unit; clear bo/ord only when fully satisfied
        now = datetime.utcnow()

        pn_need_to_apply: dict[str, int] = {}
        for rr in rows:
            delta = int(rr.get("issue_now", 0) or 0)
            if delta <= 0:
                continue

            ppn = (rr.get("part_number") or "").strip().upper()
            if not ppn:
                continue

            wop_check = next(
                (
                    p for p in (wo.parts or [])
                    if p.unit_id == unit_id
                    and (p.part_number or "").strip().upper() == ppn
                    and int(p.issued_qty or 0) < int(p.quantity or 0)
                ),
                None
            )

            item_type_check = (
                getattr(wop_check, "item_type", "part") or "part"
            ).strip().lower()

            if item_type_check == "tool":
                continue

            pn_need_to_apply[ppn] = pn_need_to_apply.get(ppn, 0) + delta

        for pn, need_to_apply in pn_need_to_apply.items():
            if need_to_apply <= 0:
                continue

            wop_rows = (
                WorkOrderPart.query
                .filter(
                    WorkOrderPart.work_order_id == wo.id,
                    WorkOrderPart.unit_id == unit_id,
                    func.upper(WorkOrderPart.part_number) == pn
                )
                .order_by(WorkOrderPart.id.asc())
                .all()
            )

            for line in wop_rows:
                if need_to_apply <= 0:
                    break

                qty_needed = int(line.quantity or 0)
                issued_so_far = int(line.issued_qty or 0)
                remaining = max(qty_needed - issued_so_far, 0)
                if remaining <= 0:
                    continue

                delta = min(remaining, need_to_apply)
                line.issued_qty = min(qty_needed, issued_so_far + delta)
                line.last_issued_at = now

                if line.issued_qty >= qty_needed:
                    line.status = "done"
                    line.line_status = "done"
                    _clear_bo_and_ord(line)

                db.session.add(line)
                need_to_apply -= delta

        db.session.commit()

    except Exception as e:
        db.session.rollback()
        if set_status == "done":
            try:
                wo.status = "done"
                db.session.commit()
            except Exception:
                db.session.rollback()
        flash(f"Error creating invoice batch: {e}", "danger")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

    # --- Ð¾Ð±Ð½Ð¾Ð²Ð»ÑÐµÐ¼ ÑÑ‚Ð°Ñ‚ÑƒÑ WO ---
    if set_status == "done":
        try:
            wo.status = "done"
            db.session.commit()
        except Exception:
            db.session.rollback()
    else:
        try:
            avail_all = compute_availability_multi(wo)
            still_wait = any(
                int(x.get("on_hand", 0)) < int(x.get("requested", 0))
                for x in avail_all
            )
            if not still_wait:
                wo.status = "done"
                db.session.commit()
        except Exception:
            db.session.rollback()

    # --- ÑÐ¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ URL Ð¸Ð½Ð²Ð¾Ð¹ÑÐ° Ð¸ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÐ¼ÑÑ Ð½Ð° ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñƒ WO ---
    params = urlencode({
        "invoice_number": batch.invoice_number,
        "ref_job": (wo.canonical_job or "").strip(),
    })
    session["last_invoice_url"] = f"/invoice/pdf?{params}"

    return redirect(url_for("inventory.wo_detail", wo_id=wo_id))

@inventory_bp.post("/work_orders/<int:wo_id>/status")
@login_required
def wo_set_status(wo_id):
    # ERP ACCESS PATCH 05 STEP 4A-v2 - WO SET STATUS
    role_low = (
        getattr(current_user, "role", "") or ""
    ).strip().lower()

    # Technician did not have this action before.
    if role_low == "technician":
        flash("Access denied", "danger")
        return redirect(
            url_for("inventory.wo_detail", wo_id=wo_id)
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Work Orders access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.wo_detail", wo_id=wo_id)
        )

    legacy_status_allowed = (
        role_low in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.work_orders.edit",
        default_allowed=legacy_status_allowed,
    ):
        flash(
            "Access denied: Edit Work Order permission is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.wo_detail", wo_id=wo_id)
        )

    new_status = (request.form.get("status") or "").strip()
    if new_status not in ("search_ordered","ordered","done"):
        flash("Invalid status", "warning")
        return redirect(url_for("inventory.wo_detail", wo_id=wo_id))
    wo = WorkOrder.query.get_or_404(wo_id)
    wo.status = new_status
    db.session.commit()
    flash(f"Status set to {new_status}.", "success")
    return redirect(url_for("inventory.wo_detail", wo_id=wo_id))



@inventory_bp.post("/issue/batch")
@login_required
def issue_batch():
    # ðŸ” Ñ‚Ð¾Ð»ÑŒÐºÐ¾ admin/superadmin
    # ERP ACCESS PATCH 04A-V2 STEP 3 - INVENTORY ISSUE
    role_low = (
        getattr(current_user, "role", "")
        or ""
    ).lower()

    legacy_admin_allowed = (
        role_low in ("admin", "superadmin")
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        return jsonify(
            {
                "ok": False,
                "error": "Access denied: Inventory access is disabled.",
            }
        ), 403

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.issue",
        default_allowed=legacy_admin_allowed,
    ):
        return jsonify(
            {
                "ok": False,
                "error": "Access denied: Issue Parts permission is disabled.",
            }
        ), 403

    try:
        payload = request.get_json(force=True, silent=False) or {}
        issued_to = (payload.get("issued_to") or "").strip()
        reference_job = (payload.get("reference_job") or "").strip()
        items = payload.get("items") or []

        if not issued_to:
            return jsonify({"ok": False, "error": "issued_to is required"}), 400
        if not reference_job:
            return jsonify({"ok": False, "error": "reference_job is required"}), 400

        # ðŸ§¾ Ð»Ð¾Ð³Ð¸Ñ€ÑƒÐµÐ¼ ÑÐ¾ÑÑ‚Ð°Ð² Ð²Ñ‹Ð´Ð°Ñ‡Ð¸ (Ð±ÐµÐ· Ð¿ÐµÑ€ÑÐ¾Ð½Ð°Ð»ÑŒÐ½Ñ‹Ñ… Ð´Ð°Ð½Ð½Ñ‹Ñ…)
        try:
            safe_items = [
                {"part_id": int(i.get("part_id", 0)), "qty": int(i.get("qty", 0)),
                 "unit_price": None if i.get("unit_price") in (None, "") else float(i.get("unit_price"))}
                for i in items
            ]
            current_app.logger.info("ISSUE_BATCH by=%s job=%s items=%s",
                                    getattr(current_user, "username", "?"),
                                    reference_job, safe_items)
        except Exception:
            pass

        issue_date, created = _issue_records_bulk(issued_to, reference_job, items)
        today = issue_date.date().isoformat()
        params = urlencode({
            "start_date": today, "end_date": today,
            "recipient": issued_to, "reference_job": reference_job
        })
        return jsonify({
            "ok": True,
            "created": created,   # â† Ð´Ð»Ñ Ñ‚Ð¾ÑÑ‚Ð°
            "redirect": f"/reports_grouped?{params}"
        }), 200

    except ValueError as ve:
        db.session.rollback()
        return jsonify({"ok": False, "error": str(ve)}), 400
    except SQLAlchemyError:
        db.session.rollback()
        return jsonify({"ok": False, "error": "DB error"}), 500
    except Exception as e:
        db.session.rollback()
        return jsonify({"ok": False, "error": str(e)}), 500


@inventory_bp.post("/issue/line/<int:part_id>")
@login_required
def issue_line(part_id):
    """
    Ð’Ñ‹Ð´Ð°Ñ‚ÑŒ Ð¾Ð´Ð½Ñƒ Ð¿Ð¾Ð·Ð¸Ñ†Ð¸ÑŽ (ÐºÐ¾Ð³Ð´Ð° Ð½ÑƒÐ¶Ð½Ð¾ Ð²Ñ‹Ð´Ð°Ñ‚ÑŒ ÐºÐ¾Ð½ÐºÑ€ÐµÑ‚Ð½Ñ‹Ð¹ Part ÑÐµÐ¹Ñ‡Ð°Ñ).
    ÐŸÑ€Ð¸Ð½Ð¸Ð¼Ð°ÐµÑ‚ JSON Ð¸Ð»Ð¸ form-data Ñ Ð¿Ð¾Ð»ÑÐ¼Ð¸:
      - qty (int) â€” Ð¾Ð±ÑÐ·Ð°Ñ‚ÐµÐ»ÑŒÐ½Ð¾Ðµ, > 0
      - issued_to (str) â€” Ð¾Ð±ÑÐ·Ð°Ñ‚ÐµÐ»ÑŒÐ½Ð¾Ðµ
      - reference_job (str) â€” Ð¾Ð±ÑÐ·Ð°Ñ‚ÐµÐ»ÑŒÐ½Ð¾Ðµ
      - unit_price (float) â€” Ð¾Ð¿Ñ†Ð¸Ð¾Ð½Ð°Ð»ÑŒÐ½Ð¾ (ÐµÑÐ»Ð¸ ÑƒÐ¶Ðµ ÑƒÑ‡Ñ‚ÐµÐ½Ñ‹ Ð´Ð¾ÑÑ‚Ð°Ð²ÐºÐ°/Ð½Ð°Ñ†ÐµÐ½ÐºÐ°)
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚:
      - JSON {"ok": True, "created": 1, "redirect": "..."} Ð´Ð»Ñ JSON-Ð·Ð°Ð¿Ñ€Ð¾ÑÐ¾Ð²
      - redirect Ð½Ð° /reports_grouped Ð´Ð»Ñ Ñ„Ð¾Ñ€Ð¼
    """
    # ðŸ” Ð Ð°Ð·Ñ€ÐµÑˆÐ°ÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ admin / superadmin
    # ERP ACCESS PATCH 04A-V2 STEP 3 - INVENTORY ISSUE
    role_low = (
        getattr(current_user, "role", "")
        or ""
    ).lower()

    legacy_admin_allowed = (
        role_low in ("admin", "superadmin")
    )

    inventory_access_allowed = (
        ErpAccessService.is_allowed(
            current_user,
            "erp.inventory.access",
            default_allowed=True,
        )
    )

    issue_allowed = (
        ErpAccessService.is_allowed(
            current_user,
            "erp.inventory.issue",
            default_allowed=legacy_admin_allowed,
        )
    )

    if not inventory_access_allowed or not issue_allowed:

        if not inventory_access_allowed:
            error_message = (
                "Access denied: Inventory access is disabled."
            )
        else:
            error_message = (
                "Access denied: Issue Parts permission is disabled."
            )

        if request.is_json:
            return jsonify(
                {
                    "ok": False,
                    "error": error_message,
                }
            ), 403

        flash(
            error_message,
            "danger",
        )

        return redirect(
            url_for("inventory.dashboard")
        )


    try:
        # Ð£Ð½Ð¸Ð²ÐµÑ€ÑÐ°Ð»ÑŒÐ½Ð¾ Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼ Ð´Ð°Ð½Ð½Ñ‹Ðµ (JSON Ð¸Ð»Ð¸ Ñ„Ð¾Ñ€Ð¼Ð°)
        data = (request.get_json(silent=True) or {}) if request.is_json else (request.form or {})
        qty = int(data.get("qty") or 0)
        issued_to = (data.get("issued_to") or "").strip()
        reference_job = (data.get("reference_job") or "").strip()

        # unit_price â€” Ð¾Ð¿Ñ†Ð¸Ð¾Ð½Ð°Ð»ÑŒÐ½Ð¾
        unit_price_raw = data.get("unit_price")
        unit_price = None
        if unit_price_raw not in (None, ""):
            unit_price = float(unit_price_raw)

        # Ð’Ð°Ð»Ð¸Ð´Ð°Ñ†Ð¸Ñ
        if qty <= 0:
            raise ValueError("qty must be > 0")
        if not issued_to or not reference_job:
            raise ValueError("issued_to and reference_job are required")

        # ðŸ§¾ Ð›Ð¾Ð³ Ð²Ñ‹Ð´Ð°Ñ‡Ð¸ Ð¾Ð´Ð½Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¸ (Ð±ÐµÐ· Ñ‡ÑƒÐ²ÑÑ‚Ð²Ð¸Ñ‚ÐµÐ»ÑŒÐ½Ñ‹Ñ… Ð´Ð°Ð½Ð½Ñ‹Ñ…)
        try:
            current_app.logger.info(
                "ISSUE_LINE by=%s job=%s part_id=%s qty=%s price=%s",
                getattr(current_user, "username", "?"),
                reference_job, part_id, qty, unit_price
            )
        except Exception:
            pass

        # Ð’Ñ‹Ð´Ð°Ñ‘Ð¼ Ñ€Ð¾Ð²Ð½Ð¾ Ð¾Ð´Ð½Ñƒ Ð¿Ð¾Ð·Ð¸Ñ†Ð¸ÑŽ
        items = [{"part_id": int(part_id), "qty": qty, "unit_price": unit_price}]
        issue_date, _created = _issue_records_bulk(issued_to, reference_job, items)  # min(qty, on_hand) Ð²Ð½ÑƒÑ‚Ñ€Ð¸

        # Ð“Ð¾Ñ‚Ð¾Ð²Ð¸Ð¼ Ñ€ÐµÐ´Ð¸Ñ€ÐµÐºÑ‚ Ð½Ð° ÑÐ³Ñ€ÑƒÐ¿Ð¿Ð¸Ñ€Ð¾Ð²Ð°Ð½Ð½Ñ‹Ð¹ Ð¾Ñ‚Ñ‡Ñ‘Ñ‚ Ð·Ð° ÑÐµÐ³Ð¾Ð´Ð½Ñ
        today = issue_date.date().isoformat()
        params = urlencode({
            "start_date": today,
            "end_date": today,
            "recipient": issued_to,
            "reference_job": reference_job
        })
        target = f"/reports_grouped?{params}"

        if request.is_json:
            return jsonify({"ok": True, "created": 1, "redirect": target}), 200
        else:
            return redirect(target, code=303)

    except ValueError as ve:
        db.session.rollback()
        if request.is_json:
            return jsonify({"ok": False, "error": str(ve)}), 400
        flash(f"Issue failed: {ve}", "danger")
        return redirect(url_for("inventory.dashboard"))

    except Exception as e:
        db.session.rollback()
        if request.is_json:
            return jsonify({"ok": False, "error": "Internal error"}), 500
        current_app.logger.exception("ISSUE_LINE failed: %s", e)
        flash("Issue failed: internal error", "danger")
        return redirect(url_for("inventory.dashboard"))

# ----------------- Dashboard -----------------

@inventory_bp.route('/api/part/<part_number>', methods=['GET'])
@login_required
def get_part_by_number(part_number):
    """
    Ð’ÐµÑ€Ð½Ñ‘Ñ‚ Ð¸Ð½Ñ„Ð¾Ñ€Ð¼Ð°Ñ†Ð¸ÑŽ Ð¾ Ð´ÐµÑ‚Ð°Ð»Ð¸ Ð¿Ð¾ Part #.
    ÐžÑ‚Ð²ÐµÑ‚ (200):
      {
        "id": int,
        "name": str,
        "location": str | null,
        "unit_cost": float,
        "quantity": int
      }
    Ð˜Ð»Ð¸ (404): {"error": "Not found"}
    """
    try:
        pn = (part_number or "").strip().upper()
        if not pn:
            return jsonify({"error": "Part number is required"}), 400

        part = Part.query.filter_by(part_number=pn).first()
        if not part:
            return jsonify({"error": "Not found"}), 404

        # ÐÐ¾Ñ€Ð¼Ð°Ð»Ð¸Ð·ÑƒÐµÐ¼ Ñ‚Ð¸Ð¿Ñ‹ Ð² Ð¾Ñ‚Ð²ÐµÑ‚Ðµ
        return jsonify({
            "id": int(part.id),
            "name": part.name or "",
            "location": part.location,
            "unit_cost": float(part.unit_cost or 0.0),
            "quantity": int(part.quantity or 0),
        }), 200

    except Exception as e:
        current_app.logger.exception("api/part failed for %r: %s", part_number, e)
        return jsonify({"error": "Internal error"}), 500




@inventory_bp.route('/api/part_lookup')
@login_required
def part_lookup():
    part_number = request.args.get('part_number', '').strip().upper()
    part = Part.query.filter_by(part_number=part_number).first()
    if part:
        return {
            'found': True,
            'id': part.id,
            'name': part.name,
            'quantity': part.quantity
        }
    return { 'found': False }

@inventory_bp.route('/')
@login_required
def dashboard():
    search_query = request.args.get('search', '').strip()
    parts = Part.query

    if search_query:
        parts = parts.filter(
            or_(
                Part.part_number.ilike(f"%{search_query}%"),
                Part.name.ilike(f"%{search_query}%")
            )
        )

    parts = parts.all()
    return render_template('index.html', parts=parts, search_query=search_query)

# @inventory_bp.route('/inventory_summary')
# @login_required
# def inventory_summary():
#     parts = Part.query.filter(Part.quantity > 0).all()
#
#     locations = defaultdict(lambda: {
#         'total_quantity': 0,
#         'total_value': 0.0,
#     })
#
#     for part in parts:
#         loc = part.location or 'Unknown'
#         locations[loc]['total_quantity'] += part.quantity
#         locations[loc]['total_value'] += part.quantity * part.unit_cost
#
#     grand_total_quantity = sum(data['total_quantity'] for data in locations.values())
#     grand_total_value = sum(data['total_value'] for data in locations.values())
#
#     return render_template('inventory_summary.html',
#                            locations=locations,
#                            grand_total_quantity=grand_total_quantity,
#                            grand_total_value=grand_total_value)

@inventory_bp.route('/dashboard/location_report', methods=['GET'], endpoint='location_report')
@login_required
def location_report():
    # ERP ACCESS PATCH 04A-V2 STEP 1 - INVENTORY MODULE ACCESS
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    current_location_raw = (request.args.get('loc') or '').strip()
    norm = current_location_raw.lower()

    base_q = Part.query.filter(Part.quantity > 0)

    # ---- datalist Ð²ÑÐµÑ… Ð»Ð¾ÐºÐ°Ñ†Ð¸Ð¹ (ÑƒÐ½Ð¸ÐºÐ°Ð»ÑŒÐ½Ñ‹Ðµ, Ñ ÐºÑ€Ð°ÑÐ¸Ð²Ñ‹Ð¼Ð¸ Ð½Ð°Ð·Ð²Ð°Ð½Ð¸ÑÐ¼Ð¸) ----
    loc_rows = (Part.query.with_entities(Part.location)
                .filter(Part.quantity > 0)
                .distinct().all())
    seen = set()
    all_locations = []
    for (loc,) in loc_rows:
        label = (loc or 'Unknown')
        key = (label.strip().lower() or 'unknown')
        if key not in seen:
            seen.add(key)
            all_locations.append(label)
    all_locations.sort()

    # ---- Ð²Ñ‹Ð±Ð¾Ñ€ÐºÐ° Ð¿Ð¾ Ð»Ð¾ÐºÐ°Ñ†Ð¸Ð¸ ----
    if norm:
        # Unknown-Ð³Ñ€ÑƒÐ¿Ð¿Ð°
        if norm in ('unknown', 'â€”', '-', 'none', 'null', ''):
            parts = base_q.filter(or_(Part.location == None, Part.location == '')).all()
        else:
            # 1) Ñ‚Ð¾Ñ‡Ð½Ð¾Ðµ ÑÐ¾Ð²Ð¿Ð°Ð´ÐµÐ½Ð¸Ðµ Ð±ÐµÐ· Ñ€ÐµÐ³Ð¸ÑÑ‚Ñ€Ð°
            exact = (base_q.filter(
                func.lower(func.coalesce(Part.location, '')) == norm
            ).all())

            if exact:
                parts = exact
            else:
                # 2) ÐµÑÐ»Ð¸ Ð¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÐµÐ»ÑŒ ÑÐ²Ð½Ð¾ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ð» wildcard (*), Ð´ÐµÐ»Ð°ÐµÐ¼ LIKE Ð¿Ð¾ ÑˆÐ°Ð±Ð»Ð¾Ð½Ñƒ
                if '*' in current_location_raw:
                    like_pat = norm.replace('*', '%')
                    parts = (base_q.filter(
                        func.lower(func.coalesce(Part.location, '')).like(like_pat)
                    ).all())
                else:
                    # 3) Ð¿Ñ€ÐµÑ„Ð¸ÐºÑÐ½Ñ‹Ð¹ Ð¿Ð¾Ð¸ÑÐº (Ð±ÐµÐ· Ñ€ÐµÐ³Ð¸ÑÑ‚Ñ€Ð°): norm%
                    #   (Ñ‡Ñ‚Ð¾Ð±Ñ‹ 'rel' Ð½Ðµ Ð»Ð¾Ð²Ð¸Ð» Ð²ÑÑ‘ Ð¿Ð¾Ð´Ñ€ÑÐ´ ÐºÐ°Ðº contains)
                    parts = (base_q.filter(
                        func.lower(func.coalesce(Part.location, '')).like(f"{norm}%")
                    ).all())
    else:
        parts = base_q.all()

    # ---- Ð³Ñ€ÑƒÐ¿Ð¿Ð¸Ñ€Ð¾Ð²ÐºÐ° Ð¸ Ð¸Ñ‚Ð¾Ð³Ð¸ ----
    locations = defaultdict(lambda: {'parts': [], 'total_quantity': 0, 'total_value': 0.0})
    for part in parts:
        loc = (part.location or 'Unknown').strip() or 'Unknown'
        qty = int(part.quantity or 0)
        cost = float(part.unit_cost or 0.0)
        locations[loc]['parts'].append(part)
        locations[loc]['total_quantity'] += qty
        locations[loc]['total_value']    += qty * cost

    grand_total_quantity = sum(x['total_quantity'] for x in locations.values()) if locations else 0
    grand_total_value    = sum(x['total_value'] for x in locations.values()) if locations else 0.0

    return render_template(
        'location_report.html',
        locations=locations,
        all_locations=all_locations,
        current_location=current_location_raw,
        grand_total_quantity=grand_total_quantity,
        grand_total_value=grand_total_value
    )
# --- ÐŸÐµÑ‡Ð°Ñ‚ÑŒ Ð´ÐµÑ‚Ð°Ð»ÑŒÐ½Ð¾Ð³Ð¾ Ð¾Ñ‚Ñ‡Ñ‘Ñ‚Ð° Ð¿Ð¾ Ð»Ð¾ÐºÐ°Ñ†Ð¸ÑÐ¼ (Ð²ÐµÑÑŒ ÑÐ¿Ð¸ÑÐ¾Ðº Ñ‚Ð¾Ð²Ð°Ñ€Ð¾Ð²) ---
@inventory_bp.route('/dashboard/location_report/print')
@login_required
def print_location_report():
    # ERP ACCESS PATCH 04A-V2 STEP 1 - INVENTORY MODULE ACCESS
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    parts = Part.query.filter(Part.quantity > 0).all()

    locations = defaultdict(lambda: {
        'parts': [],
        'total_quantity': 0,
        'total_value': 0.0,
    })

    for part in parts:
        loc = part.location or 'Unknown'
        locations[loc]['parts'].append(part)
        locations[loc]['total_quantity'] += part.quantity
        locations[loc]['total_value'] += part.quantity * part.unit_cost

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(letter))
    elements = []

    styles = getSampleStyleSheet()
    title_style = styles['Heading2']

    for loc, data in locations.items():
        elements.append(Paragraph(f"Location: {loc}", title_style))
        elements.append(Paragraph(f"Total Quantity: {data['total_quantity']}", styles['Normal']))
        elements.append(Paragraph(f"Total Value: ${data['total_value']:.2f}", styles['Normal']))
        elements.append(Spacer(1, 12))

        table_data = [["Part Number", "Name", "Quantity", "Unit Cost", "Total Cost"]]
        for part in data['parts']:
            table_data.append([
                part.part_number,
                part.name,
                str(part.quantity),
                f"${part.unit_cost:.2f}",
                f"${part.quantity * part.unit_cost:.2f}"
            ])
        # Ð˜Ñ‚Ð¾Ð³ Ð¿Ð¾ Ð»Ð¾ÐºÐ°Ñ†Ð¸Ð¸
        table_data.append([
            "Location Total", "",
            str(data['total_quantity']), "", f"${data['total_value']:.2f}"
        ])

        table = Table(table_data, hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (2, 1), (-1, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('BACKGROUND', (0, -1), (-1, -1), colors.lightblue),
            ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 20))

    doc.build(elements)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="location_report.pdf", mimetype='application/pdf')

# --- ÐŸÐµÑ‡Ð°Ñ‚ÑŒ ÑÐ²Ð¾Ð´Ð½Ð¾Ð³Ð¾ Ð¾Ñ‚Ñ‡Ñ‘Ñ‚Ð° (Ð¸Ñ‚Ð¾Ð³ Ð¿Ð¾ Ð»Ð¾ÐºÐ°Ñ†Ð¸ÑÐ¼ Ð±ÐµÐ· Ð´ÐµÑ‚Ð°Ð»ÐµÐ¹) ---
@inventory_bp.route('/dashboard/inventory_summary/print')
@login_required
def print_inventory_summary():
    parts = Part.query.filter(Part.quantity > 0).all()

    locations = defaultdict(lambda: {
        'total_quantity': 0,
        'total_value': 0.0,
    })

    for part in parts:
        loc = part.location or 'Unknown'
        locations[loc]['total_quantity'] += part.quantity
        locations[loc]['total_value'] += part.quantity * part.unit_cost

    grand_total_quantity = sum(data['total_quantity'] for data in locations.values())
    grand_total_value = sum(data['total_value'] for data in locations.values())

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    elements = []

    styles = getSampleStyleSheet()
    elements.append(Paragraph("Inventory Summary Report by Location", styles['Heading2']))
    elements.append(Spacer(1, 12))

    table_data = [["Location", "Total Quantity", "Total Value"]]
    for loc, data in locations.items():
        table_data.append([
            loc,
            str(data['total_quantity']),
            f"${data['total_value']:.2f}"
        ])
    # Ð˜Ñ‚Ð¾Ð³
    table_data.append([
        "Grand Total",
        str(grand_total_quantity),
        f"${grand_total_value:.2f}"
    ])

    table = Table(table_data, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (1, 1), (-1, -1), 'RIGHT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('BACKGROUND', (0, -1), (-1, -1), colors.lightgrey),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
    ]))

    elements.append(table)
    doc.build(elements)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="inventory_summary.pdf", mimetype='application/pdf')



@inventory_bp.route('/add', methods=['GET', 'POST'])
@login_required
def add_part():
    # ERP ACCESS PATCH 04A-V2 STEP 2 - INVENTORY ACTION
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.part_create",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Add Part permission is disabled.",
        )

    if request.method == 'POST':
        part_number = request.form['part_number'].strip().upper()
        name = request.form['name'].strip().upper()
        quantity = int(request.form['quantity'])
        unit_cost = float(request.form['unit_cost'])
        location = request.form['location'].strip().upper()

        existing = Part.query.filter_by(part_number=part_number).first()
        if existing:
            existing.quantity += quantity
            existing.unit_cost = unit_cost
            existing.name = name
            existing.location = location
        else:
            new_part = Part(
                name=name,
                part_number=part_number,
                quantity=quantity,
                unit_cost=unit_cost,
                location=location
            )
            db.session.add(new_part)

        db.session.commit()
        flash('Part saved successfully.', 'success')
        return redirect(url_for('inventory.dashboard'))

    return render_template('add_part.html')


# ----------------- Issue Part -----------------
@inventory_bp.route('/issue', methods=['GET', 'POST'])
@login_required
def issue_part():
    from datetime import datetime
    from flask import request, render_template, redirect, url_for, flash
    from flask_login import current_user
    from urllib.parse import urlencode

    from extensions import db
    from models import Part, IssuedPartRecord, TechnicianLedgerEntry, ToolAsset

    # âœ… lot costing helpers
    from services.lot_costing import pick_receipt_line_for_issue, receipt_line_cost
    # ERP ACCESS PATCH 04A-V2 STEP 3 - INVENTORY ISSUE
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.issue",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Issue Parts permission is disabled.",
        )


    # ---------- helper: touch Work Order updated_by/updated_at ----------
    def _invoice_available_qty_for_part(pn: str, inv_ref: str) -> tuple[int, int, int]:
        """
        Returns: received_qty, already_issued_qty, available_qty
        Strict limit for issuing by supplier invoice.
        """
        pn = (pn or "").strip().upper()
        inv = (inv_ref or "").strip().upper()

        if not pn or not inv:
            return 0, 0, 0

        from sqlalchemy import func
        from models import GoodsReceipt, GoodsReceiptLine, IssuedPartRecord, Part

        received_qty = (
                db.session.query(func.coalesce(func.sum(GoodsReceiptLine.quantity), 0))
                .join(GoodsReceipt, GoodsReceiptLine.goods_receipt_id == GoodsReceipt.id)
                .filter(func.upper(GoodsReceiptLine.part_number) == pn)
                .filter(func.upper(GoodsReceipt.status) == "POSTED")
                .filter(func.ltrim(func.coalesce(GoodsReceipt.invoice_number, ""), "0") == inv)
                .scalar()
                or 0
        )

        already_issued_qty = (
                db.session.query(func.coalesce(func.sum(IssuedPartRecord.quantity), 0))
                .join(Part, Part.id == IssuedPartRecord.part_id)
                .filter(func.upper(Part.part_number) == pn)
                .filter(func.upper(func.coalesce(IssuedPartRecord.inv_ref, "")) == inv)
                .scalar()
                or 0
        )

        received_qty = int(received_qty or 0)
        already_issued_qty = int(already_issued_qty or 0)
        available_qty = max(received_qty - already_issued_qty, 0)

        return received_qty, already_issued_qty, available_qty

    def _touch_work_order_from_ref(ref_job: str, ts: datetime, user_id: int) -> None:
        ref = (ref_job or "").strip()
        if not ref:
            return

        # 1) via JobIndex
        try:
            from models import JobIndex
            ji = JobIndex.query.filter_by(job_number=ref).first()
            if ji and getattr(ji, "work_order_id", None):
                db.session.execute(
                    db.text("""
                        UPDATE work_orders
                        SET updated_at = :ts,
                            updated_by_id = :uid
                        WHERE id = :wo_id
                    """),
                    {"ts": ts, "uid": user_id, "wo_id": ji.work_order_id}
                )
                return
        except Exception:
            pass

        # 2) fallback via canonical_ref / job_num_a / job_num_b
        try:
            db.session.execute(
                db.text("""
                    UPDATE work_orders
                    SET updated_at = :ts,
                        updated_by_id = :uid
                    WHERE canonical_ref = :ref
                       OR job_num_a = :ref
                       OR job_num_b = :ref
                """),
                {"ts": ts, "uid": user_id, "ref": ref}
            )
        except Exception:
            return

    # page data
    parts = Part.query.filter(Part.quantity > 0).all()

    if request.method == 'POST':
        import json
        try:
            all_parts = json.loads(request.form.get('all_parts_json', '[]'))
        except json.JSONDecodeError:
            flash('Invalid part data.', 'danger')
            return redirect(url_for('.issue_part'))

        if not all_parts:
            flash('No parts to issue.', 'warning')
            return redirect(url_for('.issue_part'))

        new_records: list[IssuedPartRecord] = []

        first = all_parts[0]
        issued_to = (first.get('recipient') or '').strip()
        reference_job = (first.get('reference_job') or '').strip() or None
        issued_by = current_user.username
        issue_dt = datetime.utcnow()

        # âœ… server-side guard (UI required, Ð½Ð¾ Ð»ÑƒÑ‡ÑˆÐµ Ð·Ð°Ñ‰Ð¸Ñ‚Ð¸Ñ‚ÑŒ)
        if not issued_to:
            flash("Company / Technician is required.", "danger")
            return redirect(url_for(".issue_part"))
        if not reference_job:
            flash("Reference Job is required.", "danger")
            return redirect(url_for(".issue_part"))

        batch_location = None

        # âœ… IMPORTANT: if ANY line fails â†’ rollback â†’ issue NOTHING
        try:
            for idx, item in enumerate(all_parts):
                part_id = item.get('part_id')
                part = Part.query.get(part_id) if part_id else None
                qty = int(item.get('quantity') or 0)

                # inv_ref from UI (optional)
                inv_ref_raw = (item.get("inv_ref") or "").strip()
                inv_ref_up = inv_ref_raw.upper()
                inv_ref = None if (not inv_ref_raw or inv_ref_up == "STOCK") else inv_ref_up[:32]

                job_type = (item.get('job_type') or '').strip().upper()
                is_ins_flag = bool(
                    item.get('is_ins')
                    or item.get('is_insurance_supplied')
                    or item.get('ins_flag')
                )
                is_insurance_case = (job_type == 'INSURANCE') and is_ins_flag

                if not part or qty <= 0:
                    raise ValueError(f"Invalid part or quantity for item #{idx + 1}.")

                # snapshot location from Part
                loc_snapshot = (getattr(part, "location", "") or "").strip()

                # --- INS supplied line ---
                if is_insurance_case:
                    rec = IssuedPartRecord(
                        part_id=part.id,
                        quantity=qty,
                        issued_to=issued_to,
                        reference_job=reference_job,
                        issued_by=issued_by,
                        issue_date=issue_dt,
                        unit_cost_at_issue=0.0,
                        location="INS",
                    )
                    if hasattr(rec, "inv_ref"):
                        rec.inv_ref = inv_ref

                    db.session.add(rec)
                    new_records.append(rec)

                    # batch_location: ÐµÑÐ»Ð¸ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ INS ÑÑ‚Ñ€Ð¾ÐºÐ¸ â€” Ð½Ð¸Ð¶Ðµ Ð¿Ð¾ÑÑ‚Ð°Ð²Ð¸Ð¼ "INS"
                    if batch_location is None and loc_snapshot:
                        batch_location = loc_snapshot
                    continue

                # --- normal stock line ---
                if int(part.quantity or 0) < qty:
                    raise ValueError(
                        f"Not enough stock for {getattr(part, 'part_number', 'UNKNOWN')}: "
                        f"need {qty}, have {int(part.quantity or 0)}."
                    )

                # âœ… LOT COSTING (strict when inv_ref is provided)
                pn = (getattr(part, "part_number", "") or "").strip()
                line, src = pick_receipt_line_for_issue(part_number=pn, inv_ref=inv_ref)

                # ðŸ”¥ STRICT RULE:
                # if inv_ref is set (and not STOCK) â†’ MUST match a posted receipt invoice AND return a line
                if inv_ref and line is None:
                    received_qty, already_issued_qty, available_qty = _invoice_available_qty_for_part(
                        pn=pn,
                        inv_ref=inv_ref,
                    )

                    if received_qty > 0 and available_qty <= 0:
                        raise ValueError(
                            f"INV# '{inv_ref}' was found for part '{pn}', "
                            f"but no quantity remains available. "
                            f"Received: {received_qty}; "
                            f"already issued: {already_issued_qty}; "
                            f"available: {available_qty}. "
                            f"Nothing was issued."
                        )

                    raise ValueError(
                        f"INV# '{inv_ref}' not found in POSTED receipts for part '{pn}'. "
                        f"Nothing was issued."
                    )

                if inv_ref:
                    received_qty, already_issued_qty, available_qty = _invoice_available_qty_for_part(
                        pn=pn,
                        inv_ref=inv_ref,
                    )

                    if qty > available_qty:
                        raise ValueError(
                            f"Cannot issue {qty} pcs of '{pn}' from supplier invoice '{inv_ref}'. "
                            f"Received on this invoice: {received_qty}. "
                            f"Already issued from this invoice: {already_issued_qty}. "
                            f"Available: {available_qty}."
                        )

                if line is not None:
                    chosen_receipt_line_id = int(line.id)
                else:
                    chosen_receipt_line_id = None

                if inv_ref and line is not None:
                    # Real supplier invoice selected:
                    # price comes from that exact receiving invoice line.
                    unit_cost = float(receipt_line_cost(line))
                    chosen_cost_source = src
                else:
                    # STOCK or no invoice selected:
                    # price comes from current Inventory Dashboard price.
                    unit_cost = float(getattr(part, "unit_cost", 0) or 0.0)

                    if unit_cost <= 0 and line is not None:
                        unit_cost = float(receipt_line_cost(line))
                        chosen_cost_source = src
                    else:
                        chosen_cost_source = "part_unit_cost_stock"

                # decrement stock (still not committed)
                part.quantity = int(part.quantity or 0) - qty

                rec = IssuedPartRecord(
                    part_id=part.id,
                    quantity=qty,
                    issued_to=issued_to,
                    reference_job=reference_job,
                    issued_by=issued_by,
                    issue_date=issue_dt,
                    unit_cost_at_issue=unit_cost,
                    location=loc_snapshot,
                )

                if hasattr(rec, "inv_ref"):
                    rec.inv_ref = inv_ref
                if hasattr(rec, "source_receipt_line_id"):
                    rec.source_receipt_line_id = chosen_receipt_line_id
                if hasattr(rec, "cost_source"):
                    rec.cost_source = (chosen_cost_source or "")[:32] or None

                db.session.add(rec)
                new_records.append(rec)

                if batch_location is None and loc_snapshot:
                    batch_location = loc_snapshot

            if not new_records:
                raise ValueError("No valid lines to issue.")

            # ÐµÑÐ»Ð¸ batch_location Ð²ÑÑ‘ ÐµÑ‰Ñ‘ None â†’ Ð·Ð½Ð°Ñ‡Ð¸Ñ‚ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ INS (Ð¸Ð»Ð¸ Ð»Ð¾ÐºÐ°Ñ†Ð¸Ñ Ð¿ÑƒÑÑ‚Ð°Ñ)
            if batch_location is None:
                batch_location = "INS"

            batch = _create_batch_for_records(
                records=new_records,
                issued_to=issued_to,
                issued_by=issued_by,
                reference_job=reference_job,
                issue_date=issue_dt,
                location=batch_location,
            )


            # âœ… Accounting ledger: create CHARGE entries for technician debt
            for r in new_records:
                qty = int(r.quantity or 0)
                unit_cost = float(r.unit_cost_at_issue or 0.0)
                amount = round(qty * unit_cost, 2)

                if qty <= 0 or amount <= 0:
                    continue

                already_exists = TechnicianLedgerEntry.query.filter_by(
                    issued_part_record_id=r.id,
                    entry_type="CHARGE",
                ).first()

                if already_exists:
                    continue

                ledger = TechnicianLedgerEntry(
                    technician_name=(r.issued_to or issued_to or "UNKNOWN").strip(),
                    entry_date=batch.issue_date.date() if batch.issue_date else issue_dt.date(),
                    entry_type="CHARGE",
                    status="open",
                    amount=amount,
                    paid_amount=0.0,
                    remaining_amount=amount,

                    supplier_name=None,
                    supplier_invoice=(r.inv_ref or None),
                    job_number=(r.reference_job or reference_job or None),

                    issued_part_record_id=r.id,
                    reference_type="issued_part_record",
                    reference_id=r.id,

                    note=f"Issued invoice #{batch.invoice_number}",
                )
                db.session.add(ledger)

            # âœ… touch WO
            _touch_work_order_from_ref(reference_job, issue_dt, current_user.id)

            db.session.commit()

        except Exception as e:
            db.session.rollback()
            flash(str(e) if str(e) else "Issue failed.", "danger")
            return redirect(url_for('.issue_part'))

        flash('All parts issued successfully.', 'success')

        today = issue_dt.date().isoformat()
        params = {'start_date': today, 'end_date': today}
        if issued_to:
            params['recipient'] = issued_to
        if reference_job:
            params['reference_job'] = reference_job

        return redirect('/reports_grouped?' + urlencode(params), code=303)

    return render_template('issue_part.html', parts=parts)

@inventory_bp.get("/issue_ui")
@login_required
def issue_ui():
    from flask_login import current_user
    from models import Part
    # ERP ACCESS PATCH 04A-V2 STEP 3 - INVENTORY ISSUE
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.issue",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Issue Parts permission is disabled.",
        )


    parts = Part.query.order_by(Part.part_number).limit(50).all()
    technician_name = getattr(current_user, "username", "TECH")
    canonical_ref = "TESTJOB123"  # Ð¿Ð¾Ð´ÑÑ‚Ð°Ð²Ð¸ÑˆÑŒ ÑÐ²Ð¾Ð¹ JOB

    return render_template(
        "issue_ui.html",
        parts=parts,
        technician_name=technician_name,
        canonical_ref=canonical_ref
    )

@inventory_bp.route('/reports', methods=['GET', 'POST'])
@login_required
def reports():
    # ERP ACCESS REPORTS STEP 1A
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    query = IssuedPartRecord.query.join(Part)
    start_date = request.form.get('start_date')
    end_date = request.form.get('end_date')
    recipient = request.form.get('recipient')
    reference_job = request.form.get('reference_job')

    if start_date:
        query = query.filter(IssuedPartRecord.issue_date >= start_date)
    if end_date:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, second=59)
        query = query.filter(IssuedPartRecord.issue_date <= end_dt)
    if recipient:
        query = query.filter(IssuedPartRecord.issued_to.ilike(f'%{recipient}%'))
    if reference_job:
        query = query.filter(IssuedPartRecord.reference_job.ilike(f'%{reference_job}%'))

    records = query.order_by(IssuedPartRecord.issue_date.desc()).all()

    # Ð“Ñ€ÑƒÐ¿Ð¿Ð¸Ñ€ÑƒÐµÐ¼ Ð·Ð°Ð¿Ð¸ÑÐ¸ Ð¿Ð¾ ÐºÐ»ÑŽÑ‡Ñƒ
    invoices_map = defaultdict(lambda: {
        'issued_to': '',
        'reference_job': '',
        'issued_by': '',
        'issue_date': None,
        'items': [],
        'total_value': 0.0,
    })

    grand_total = 0.0

    for r in records:
        key = (r.issued_to, r.reference_job or '', r.issued_by, r.issue_date.date())
        inv = invoices_map[key]
        inv['issued_to'] = r.issued_to
        inv['reference_job'] = r.reference_job
        inv['issued_by'] = r.issued_by
        inv['issue_date'] = r.issue_date
        inv['items'].append(r)
        line_total = r.quantity * r.unit_cost_at_issue
        inv['total_value'] += line_total
        grand_total += line_total

    invoices = list(invoices_map.values())

    return render_template(
        'reports_grouped.html',
        invoices=invoices,
        total=grand_total,
        start_date=start_date,
        end_date=end_date,
        recipient=recipient,
        reference_job=reference_job
    )
# inventory/routes.py


# === PARTS SALES REPORT 2026 ===
@inventory_bp.route("/reports/parts-sales", methods=["GET"])
@login_required
def parts_sales_report():
    """
    Net Parts Sales Report.

    Reporting period:
        2026-01-01 and later.

    Positive quantity = ISSUE
    Negative quantity = RETURN

    Source:
        INVOICE / STOCK

    Returns are linked back to the original issue whenever
    possible so a return reduces the original source category.
    """

    from datetime import datetime, date, timedelta
    import re

    from flask import (
        render_template,
        request,
        flash,
        redirect,
        url_for,
    )
    from flask_login import current_user
    from sqlalchemy.orm import selectinload

    from extensions import db
    from models import IssuedPartRecord, Part

    # --------------------------------------------------------
    # ACCESS
    # --------------------------------------------------------

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    CAN_VIEW_COSTS = ErpAccessService.is_allowed(
        current_user,
        "erp.reports.view_costs",
        default_allowed=True,
    )

    MIN_DATE = date(2026, 1, 1)

    # --------------------------------------------------------
    # DATE FILTER
    # --------------------------------------------------------

    today = date.today()

    start_s = (
        request.args.get("start_date")
        or "2026-01-01"
    ).strip()

    end_s = (
        request.args.get("end_date")
        or today.strftime("%Y-%m-%d")
    ).strip()

    try:
        start_date = datetime.strptime(
            start_s,
            "%Y-%m-%d",
        ).date()
    except Exception:
        start_date = MIN_DATE
        start_s = "2026-01-01"

    try:
        end_date = datetime.strptime(
            end_s,
            "%Y-%m-%d",
        ).date()
    except Exception:
        end_date = today
        end_s = today.strftime("%Y-%m-%d")

    if start_date < MIN_DATE:
        start_date = MIN_DATE
        start_s = "2026-01-01"

    if end_date < MIN_DATE:
        end_date = MIN_DATE
        end_s = "2026-01-01"

    if end_date < start_date:
        flash(
            "End Date cannot be earlier than Start Date.",
            "warning",
        )
        end_date = start_date
        end_s = start_s

    start_dt = datetime.combine(
        start_date,
        datetime.min.time(),
    )

    end_dt = datetime.combine(
        end_date + timedelta(days=1),
        datetime.min.time(),
    )

    # --------------------------------------------------------
    # HELPERS
    # --------------------------------------------------------

    def txt(v):
        return (str(v or "")).strip()

    def up(v):
        return txt(v).upper()

    def positive_source(r):
        """
        Conservative classification of original positive issue.
        """

        inv_ref = up(getattr(r, "inv_ref", None))
        cost_source = up(
            getattr(r, "cost_source", None)
        )

        source_line = getattr(
            r,
            "source_receipt_line_id",
            None,
        )

        if inv_ref == "STOCK":
            return "STOCK"

        if cost_source == "PART_UNIT_COST_STOCK":
            return "STOCK"

        if source_line:
            return "INVOICE"

        if cost_source == "RECEIPT_INV_MATCH":
            return "INVOICE"

        if inv_ref and inv_ref != "STOCK":
            return "INVOICE"

        return "UNKNOWN"

    def job_tokens(value):
        """
        RETURN 1025331 -> {'1025331'}
        RETURN # 979320 -> {'979320'}
        """
        s = up(value)

        if not s:
            return set()

        return set(
            re.findall(r"\d+[A-Z]?", s)
        )

    # --------------------------------------------------------
    # LOAD POSITIVE ISSUES
    #
    # We intentionally load positives before the report
    # start date too, because a part can be issued earlier
    # and returned inside the selected period.
    # --------------------------------------------------------

    positives = (
        db.session.query(IssuedPartRecord)
        .options(selectinload(IssuedPartRecord.part))
        .filter(
            IssuedPartRecord.quantity > 0,
            IssuedPartRecord.issue_date < end_dt,
        )
        .order_by(
            IssuedPartRecord.issue_date.asc(),
            IssuedPartRecord.id.asc(),
        )
        .all()
    )

    # indexes

    by_internal_invoice = {}
    by_receipt_line = {}
    by_supplier_inv = {}
    by_part = {}

    for p in positives:

        pn_id = getattr(p, "part_id", None)

        by_part.setdefault(
            pn_id,
            [],
        ).append(p)

        internal_inv = txt(
            getattr(p, "invoice_number", None)
        )

        if internal_inv:
            by_internal_invoice.setdefault(
                internal_inv,
                [],
            ).append(p)

            # also normalized numeric form
            try:
                normalized = str(int(internal_inv))
                by_internal_invoice.setdefault(
                    normalized,
                    [],
                ).append(p)
            except Exception:
                pass

        receipt_line = getattr(
            p,
            "source_receipt_line_id",
            None,
        )

        if receipt_line:
            by_receipt_line.setdefault(
                receipt_line,
                [],
            ).append(p)

        supplier_inv = up(
            getattr(p, "inv_ref", None)
        )

        if supplier_inv and supplier_inv != "STOCK":
            by_supplier_inv.setdefault(
                supplier_inv,
                [],
            ).append(p)

    def before_return(candidates, ret):
        rd = getattr(ret, "issue_date", None)

        out = []

        for p in candidates or []:

            if getattr(p, "part_id", None) != getattr(
                ret,
                "part_id",
                None,
            ):
                continue

            pd = getattr(p, "issue_date", None)

            if rd and pd and pd > rd:
                continue

            out.append(p)

        return out

    def choose_candidates(candidates):
        """
        Returns:
            source,
            exact original record or None

        If several candidate rows exist but ALL have the
        same source, source classification is still safe.
        """

        unique = {}

        for p in candidates or []:
            unique[p.id] = p

        candidates = list(unique.values())

        if not candidates:
            return None, None

        sources = {
            positive_source(p)
            for p in candidates
        }

        sources.discard("UNKNOWN")

        if len(candidates) == 1:
            src = positive_source(candidates[0])

            if src != "UNKNOWN":
                return src, candidates[0]

        if len(sources) == 1:
            return next(iter(sources)), None

        return None, None

    def resolve_return(ret):
        """
        Resolve RETURN to the source of the original ISSUE.

        Priority:
          1. literal STOCK
          2. source_receipt_line_id
          3. original internal invoice number
          4. supplier invoice reference
          5. same part + same job
        """

        inv_ref = up(
            getattr(ret, "inv_ref", None)
        )

        if inv_ref == "STOCK":
            return "STOCK", None, "return_inv_ref_stock"

        # 1. receipt line

        receipt_line = getattr(
            ret,
            "source_receipt_line_id",
            None,
        )

        if receipt_line:
            c = before_return(
                by_receipt_line.get(
                    receipt_line,
                    [],
                ),
                ret,
            )

            src, original = choose_candidates(c)

            if src:
                return src, original, "receipt_line"

        # 2. newer returns:
        # return.inv_ref = original internal issue invoice

        if inv_ref:
            lookup_keys = [inv_ref]

            try:
                lookup_keys.append(
                    str(int(inv_ref))
                )
            except Exception:
                pass

            c = []

            for key in lookup_keys:
                c.extend(
                    by_internal_invoice.get(
                        key,
                        [],
                    )
                )

            c = before_return(c, ret)

            src, original = choose_candidates(c)

            if src:
                return src, original, "internal_invoice"

        # 3. older returns:
        # inv_ref may contain supplier invoice

        if inv_ref and inv_ref != "STOCK":

            c = before_return(
                by_supplier_inv.get(
                    inv_ref,
                    [],
                ),
                ret,
            )

            src, original = choose_candidates(c)

            if src:
                return src, original, "supplier_invoice"

        # 4. legacy fallback:
        # same part + matching job token

        ret_jobs = job_tokens(
            getattr(ret, "reference_job", None)
        )

        if ret_jobs:

            candidates = []

            for p in by_part.get(
                getattr(ret, "part_id", None),
                [],
            ):

                pd = getattr(p, "issue_date", None)
                rd = getattr(ret, "issue_date", None)

                if rd and pd and pd > rd:
                    continue

                p_jobs = job_tokens(
                    getattr(p, "reference_job", None)
                )

                if ret_jobs.intersection(p_jobs):
                    candidates.append(p)

            src, original = choose_candidates(
                candidates
            )

            if src:
                return src, original, "job_part"

        return "UNCLASSIFIED", None, "unresolved"

    # --------------------------------------------------------
    # PERIOD MOVEMENTS
    # --------------------------------------------------------

    movements = (
        db.session.query(IssuedPartRecord)
        .options(selectinload(IssuedPartRecord.part))
        .filter(
            IssuedPartRecord.issue_date >= start_dt,
            IssuedPartRecord.issue_date < end_dt,
            IssuedPartRecord.quantity != 0,
        )
        .order_by(
            IssuedPartRecord.issue_date.asc(),
            IssuedPartRecord.id.asc(),
        )
        .all()
    )

    def blank_totals():
        return {
            "issued_qty": 0,
            "issued_value": 0.0,
            "returned_qty": 0,
            "returned_value": 0.0,
            "net_qty": 0,
            "net_value": 0.0,
        }

    summary = {
        "INVOICE": blank_totals(),
        "STOCK": blank_totals(),
        "UNCLASSIFIED": blank_totals(),
    }

    detail = {}

    unresolved_count = 0

    # --------------------------------------------------------
    # AGGREGATE
    # --------------------------------------------------------

    for r in movements:

        qty = int(getattr(r, "quantity", 0) or 0)

        if not qty:
            continue

        part = getattr(r, "part", None)

        pn = (
            getattr(part, "part_number", None)
            or str(getattr(r, "part_id", "") or "")
        )

        name = (
            getattr(part, "name", None)
            or ""
        )

        stored_unit = float(
            getattr(r, "unit_cost_at_issue", 0)
            or 0
        )

        original = None
        method = ""

        if qty > 0:
            source = positive_source(r)
            method = "issue"

            if source == "UNKNOWN":
                source = "UNCLASSIFIED"

        else:
            source, original, method = resolve_return(r)

        if source == "UNCLASSIFIED":
            unresolved_count += 1

        # For a return, when the exact original issue is known,
        # reverse ORIGINAL issue cost.
        #
        # This avoids a later/current return cost changing
        # historical sold cost.

        if qty < 0 and original is not None:
            unit_cost = float(
                getattr(
                    original,
                    "unit_cost_at_issue",
                    stored_unit,
                )
                or 0
            )
        else:
            unit_cost = stored_unit

        key = (
            source,
            str(pn or ""),
            str(name or ""),
        )

        if key not in detail:
            detail[key] = {
                "source": source,
                "part_number": pn,
                "part_name": name,
                **blank_totals(),
            }

        s = summary[source]
        d = detail[key]

        if qty > 0:

            value = qty * unit_cost

            s["issued_qty"] += qty
            s["issued_value"] += value

            d["issued_qty"] += qty
            d["issued_value"] += value

        else:

            returned_qty = abs(qty)
            value = returned_qty * unit_cost

            s["returned_qty"] += returned_qty
            s["returned_value"] += value

            d["returned_qty"] += returned_qty
            d["returned_value"] += value

    # --------------------------------------------------------
    # NET
    # --------------------------------------------------------

    for data in summary.values():

        data["net_qty"] = (
            data["issued_qty"]
            - data["returned_qty"]
        )

        data["net_value"] = (
            data["issued_value"]
            - data["returned_value"]
        )

    for data in detail.values():

        data["net_qty"] = (
            data["issued_qty"]
            - data["returned_qty"]
        )

        data["net_value"] = (
            data["issued_value"]
            - data["returned_value"]
        )

    total = blank_totals()

    for src in (
        "INVOICE",
        "STOCK",
        "UNCLASSIFIED",
    ):
        for k in total:
            total[k] += summary[src][k]

    detail_rows = sorted(
        detail.values(),
        key=lambda x: (
            x["source"],
            str(x["part_number"] or ""),
        ),
    )

    generated_at = datetime.now()

    return render_template(
        "parts_sales_report.html",
        start_date=start_s,
        end_date=end_s,
        min_date="2026-01-01",
        summary=summary,
        total=total,
        detail_rows=detail_rows,
        unresolved_count=unresolved_count,
        CAN_VIEW_COSTS=CAN_VIEW_COSTS,
        generated_at=generated_at,
    )


@inventory_bp.route('/reports_grouped', methods=['GET', 'POST'])
@login_required
def reports_grouped():
    from collections import defaultdict
    from flask_login import current_user

    # ERP ACCESS REPORTS STEP 1A FIX 01
    # current_user must be imported before the ERP access guard.
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))
    from datetime import datetime, time, timedelta, timezone
    from zoneinfo import ZoneInfo

    from sqlalchemy.orm import selectinload
    from sqlalchemy import func, or_, case

    from flask import render_template, request, flash, redirect, url_for

    from extensions import db
    from models import IssuedPartRecord, IssuedBatch, Part, utc_to_local, IssuedConsumptionLog


    # âœ… SAFE import: ÐµÑÐ»Ð¸ Ð¼Ð¾Ð´ÐµÐ»ÑŒ/Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ð° ÐµÑ‰Ñ‘ Ð½Ðµ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÐµÑ‚ â€” Ð¾Ñ‚Ñ‡Ñ‘Ñ‚ Ð½Ðµ Ð¿Ð°Ð´Ð°ÐµÑ‚
    try:
        from models import ReturnDestination
    except Exception:
        ReturnDestination = None

    DEFAULT_LIMIT = 50
    LA_TZ = ZoneInfo("America/Los_Angeles")

    def _parse_date_ymd(s: str | None):
        if not s:
            return None
        try:
            return datetime.strptime(s, "%Y-%m-%d")
        except Exception:
            return None

    # âœ… Vendor companies (id->name) for dropdown + stable display
    return_destinations = []
    dest_map = {}
    if ReturnDestination is not None:
        try:
            return_destinations = (
                db.session.query(ReturnDestination)
                .order_by(func.lower(ReturnDestination.name).asc())
                .all()
            )
            dest_map = {int(d.id): (d.name or "") for d in return_destinations}
        except Exception:
            # ÐÐ¸ÐºÐ°ÐºÐ¸Ñ… Ð¿Ð°Ð´ÐµÐ½Ð¸Ð¹: Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð±ÐµÐ· ÑÐ¿Ð¸ÑÐºÐ° ÐºÐ¾Ð¼Ð¿Ð°Ð½Ð¸Ð¹
            return_destinations = []
            dest_map = {}

    # ---------- ÐŸÐ°Ñ€Ð°Ð¼ÐµÑ‚Ñ€Ñ‹ (GET/POST) ----------
    params         = request.values
    q_s = (params.get('q') or '').strip()
    q_search = q_s or None
    start_date_s   = (params.get('start_date') or '').strip()
    end_date_s     = (params.get('end_date') or '').strip()
    recipient_raw  = (params.get('recipient') or '').strip() or None
    reference_job  = (params.get('reference_job') or '').strip() or None
    invoice_s      = (params.get('invoice_number') or params.get('invoice') or params.get('invoice_no') or '').strip()
    invoice_search = invoice_s or None  # Ð¾Ð±Ñ‰Ð¸Ð¹ Ð¿Ð¾Ð¸ÑÐº (Ð¸ invoice_number, Ð¸ inv_ref)
    location       = (params.get('location') or '').strip() or None
    status         = (params.get('status') or '').strip().upper()

    # ==================================================
    # PERF: WO SAVE
    # ==================================================


    # Ñ€Ð¾Ð»ÑŒ/Ñ‚ÐµÐºÑƒÑ‰Ð¸Ð¹ Ð¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÐµÐ»ÑŒ
    role_low = (getattr(current_user, "role", "") or "").strip().lower()
    me_user  = (getattr(current_user, "username", "") or "").strip()

    # Ð¢Ð•Ð¥ÐÐ˜Ðš: Ð¿Ñ€Ð¸Ð½ÑƒÐ´Ð¸Ñ‚ÐµÐ»ÑŒÐ½Ð¾ Ñ„Ð¸Ð»ÑŒÑ‚Ñ€ÑƒÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿Ð¾ ÑÐµÐ±Ðµ
    recipient_effective = me_user if role_low == "technician" else recipient_raw

    # ---------- Ð”Ð°Ñ‚Ñ‹: Ñ€Ð°Ð±Ð¾Ñ‚Ð°ÐµÐ¼ Ð¿Ð¾ ÐºÐ°Ð»ÐµÐ½Ð´Ð°Ñ€Ð½Ñ‹Ð¼ Ð´Ð½ÑÐ¼ ----------
    start_dt_raw = _parse_date_ymd(start_date_s)
    end_dt_raw   = _parse_date_ymd(end_date_s)
    start_day = start_dt_raw.date() if start_dt_raw else None
    end_day   = end_dt_raw.date()   if end_dt_raw   else None

    # ---------- Ð—Ð°Ð¿Ñ€Ð¾Ñ Ñ Ð¿Ð¾Ð´Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¾Ð¹ ÑÐ²ÑÐ·ÐµÐ¹ ----------
    q = (
        db.session.query(IssuedPartRecord)
        .join(Part, IssuedPartRecord.part_id == Part.id)
        .outerjoin(IssuedBatch, IssuedBatch.id == IssuedPartRecord.batch_id)
        .options(
            selectinload(IssuedPartRecord.part),
            selectinload(IssuedPartRecord.batch),
            selectinload(IssuedPartRecord.consumption_logs),
        )
    )

    if role_low in ["technician", "tech"]:
        flash("Access denied.", "danger")
        return redirect(url_for("inventory.wo_list"))

    # ----- ÐšÐ›Ð®Ð§Ð•Ð’ÐžÐ•: Ð¿Ñ€Ð°Ð²Ð¸Ð»ÑŒÐ½Ð°Ñ Â«Ð¾Ñ‚Ñ‡Ñ‘Ñ‚Ð½Ð°Ñ Ð´Ð°Ñ‚Ð°Â» ÑÑ‚Ñ€Ð¾ÐºÐ¸ -----
    is_return = or_(
        IssuedPartRecord.quantity < 0,
        func.upper(func.coalesce(IssuedPartRecord.reference_job, '')).like('RETURN%')
    )
    date_expr = case(
        (is_return, IssuedBatch.issue_date),
        else_=func.coalesce(IssuedPartRecord.issue_date, IssuedBatch.issue_date)
    )

    # âœ… Default mode: ÐµÑÐ»Ð¸ Ð¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÐµÐ»ÑŒ ÐÐ• Ð·Ð°Ð´Ð°Ð» Ð½Ð¸ÐºÐ°ÐºÐ¸Ñ… Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ð¾Ð² â€” Ð¿Ð¾ÐºÐ°Ð·Ñ‹Ð²Ð°ÐµÐ¼ Ð¿Ð¾ÑÐ»ÐµÐ´Ð½Ð¸Ðµ 50 Ð¸Ð½Ð²Ð¾Ð¹ÑÐ¾Ð²
    has_any_filter = any([
        start_day,
        end_day,
        q_search,
        location,
        status
    ])

    default_mode = (not has_any_filter)

    # Ð¤Ð¸Ð»ÑŒÑ‚Ñ€ Ð¿Ð¾ "ÐºÐ¾Ð¼Ñƒ Ð²Ñ‹Ð´Ð°Ð½Ð¾"
    # if recipient_effective:
    #     if role_low == "technician":
    #         q = q.filter(
    #             or_(
    #                 func.trim(IssuedPartRecord.issued_to) == recipient_effective,
    #                 func.trim(IssuedBatch.issued_to)     == recipient_effective,
    #             )
    #         )
    #     else:
    #         like = f"%{recipient_effective}%"
    #         q = q.filter(
    #             or_(
    #                 IssuedPartRecord.issued_to.ilike(like),
    #                 IssuedBatch.issued_to.ilike(like),
    #             )
    #         )
    #
    # if reference_job:
    #     q = q.filter(IssuedPartRecord.reference_job.ilike(f'%{reference_job}%'))

    # ---------- Date filter (LA day boundaries -> UTC naive) ----------
    def _la_day_start_utc(d):
        return (
            datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=LA_TZ)
            .astimezone(timezone.utc)
            .replace(tzinfo=None)
        )

    def _la_next_day_start_utc(d):
        nd = d + timedelta(days=1)
        return (
            datetime(nd.year, nd.month, nd.day, 0, 0, 0, tzinfo=LA_TZ)
            .astimezone(timezone.utc)
            .replace(tzinfo=None)
        )

    if start_day:
        q = q.filter(date_expr >= _la_day_start_utc(start_day))
    if end_day:
        q = q.filter(date_expr < _la_next_day_start_utc(end_day))

    # ---------- Invoice#/INV# unified search ----------
    # invoice_no = None
    # if invoice_search:
    #     try:
    #         invoice_no = int(invoice_search)
    #     except ValueError:
    #         invoice_no = None
    #
    #     like = f"%{invoice_search}%"
    #     if invoice_no is not None:
    #         q = q.filter(
    #             or_(
    #                 IssuedPartRecord.invoice_number == invoice_no,
    #                 func.coalesce(IssuedPartRecord.inv_ref, "").ilike(like),
    #             )
    #         )
    #     else:
    #         q = q.filter(IssuedPartRecord.inv_ref.ilike(like))
    #
    # if location:
    #     q = q.filter(IssuedPartRecord.location == location)
    # âœ… ONE common search (q): invoice#, inv_ref, issued_to, job ref, part#, part name, location, issued_by
    if q_search:
        like = f"%{q_search}%"

        q_int = None
        try:
            q_int = int(q_search)
        except Exception:
            q_int = None

        ors = [
            IssuedPartRecord.issued_to.ilike(like),
            func.coalesce(IssuedBatch.issued_to, "").ilike(like),

            func.coalesce(IssuedPartRecord.reference_job, "").ilike(like),
            func.coalesce(IssuedBatch.reference_job, "").ilike(like),

            func.coalesce(IssuedPartRecord.inv_ref, "").ilike(like),
            func.coalesce(IssuedPartRecord.location, "").ilike(like),
            func.coalesce(IssuedBatch.location, "").ilike(like),

            func.coalesce(IssuedPartRecord.issued_by, "").ilike(like),
            func.coalesce(IssuedBatch.issued_by, "").ilike(like),

            Part.part_number.ilike(like),
            Part.name.ilike(like),
        ]
        if q_int is not None:
            # If q is an exact existing invoice number,
            # treat it as an invoice lookup, not broad text search.
            exact_invoice_exists = (
                db.session.query(IssuedPartRecord.id)
                .outerjoin(
                    IssuedBatch,
                    IssuedBatch.id == IssuedPartRecord.batch_id
                )
                .filter(
                    or_(
                        IssuedPartRecord.invoice_number == q_int,
                        IssuedBatch.invoice_number == q_int,
                    )
                )
                .first()
                is not None
            )

            if exact_invoice_exists:
                q = q.filter(
                    or_(
                        IssuedPartRecord.invoice_number == q_int,
                        IssuedBatch.invoice_number == q_int,
                    )
                )
            else:
                # Number may be job/ref/etc. â€” keep normal broad search.
                q = q.filter(or_(*ors))
        else:
            q = q.filter(or_(*ors))

    # ---------- Ð¤Ð¸Ð»ÑŒÑ‚Ñ€ Ð¿Ð¾ ÑÑ‚Ð°Ñ‚ÑƒÑÑƒ ÑÑ‚Ñ€Ð¾ÐºÐ¸ ----------
    if status == "OPEN":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) == 0
        )
    elif status == "PARTIAL":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) < IssuedPartRecord.quantity
        )
    elif status == "CONSUMED":
        q = q.filter(
            IssuedPartRecord.quantity > 0,
            func.coalesce(IssuedPartRecord.consumed_qty, 0) >= IssuedPartRecord.quantity
        )

    # ---------- DEFAULT: last 50 invoices (when no filters) ----------
    rows = None
    if default_mode:
        recent_inv = (
            q.with_entities(IssuedPartRecord.invoice_number)
             .filter(IssuedPartRecord.invoice_number.isnot(None))
             .order_by(date_expr.desc(), IssuedPartRecord.id.desc())
             .distinct()
             .limit(DEFAULT_LIMIT)
             .all()
        )
        recent_inv_numbers = [x[0] for x in recent_inv if x and x[0] is not None]

        if not recent_inv_numbers:
            rows = []
        else:
            q2 = (
                db.session.query(IssuedPartRecord)
                .join(Part, IssuedPartRecord.part_id == Part.id)
                .outerjoin(IssuedBatch, IssuedBatch.id == IssuedPartRecord.batch_id)
                .options(
                    selectinload(IssuedPartRecord.part),
                    selectinload(IssuedPartRecord.batch),
                    selectinload(IssuedPartRecord.consumption_logs),
                )
                .filter(IssuedPartRecord.invoice_number.in_(recent_inv_numbers))
            )
            rows = q2.order_by(
                func.date(date_expr).desc(),
                IssuedPartRecord.id.desc()
            ).all()

            # âœ… Ð½Ðµ Ð¿Ð¾ÐºÐ°Ð·Ñ‹Ð²Ð°ÐµÐ¼ Ð´ÐµÑ„Ð¾Ð»Ñ‚Ð½Ñ‹Ðµ Ð´Ð°Ñ‚Ñ‹ Ð² Ñ„Ð¾Ñ€Ð¼Ðµ
            start_date_s = ""
            end_date_s = ""

    if rows is None:
        rows = q.order_by(
            func.date(date_expr).desc(),
            IssuedPartRecord.id.desc()
        ).all()

    # ---------- Ð“Ñ€ÑƒÐ¿Ð¿Ð¸Ñ€Ð¾Ð²ÐºÐ°: batch/legacy ----------
    grouped = defaultdict(list)
    for r in rows:
        if getattr(r, 'batch_id', None):
            key = ('BATCH', r.batch_id)
        else:
            is_ret = ((r.quantity or 0) < 0) or ((r.reference_job or '').upper().startswith('RETURN'))
            safe_dt = (
                r.batch.issue_date if (is_ret and getattr(r, "batch", None)) else
                (r.issue_date or (r.batch.issue_date if getattr(r, "batch", None) else None))
            )
            day = (safe_dt.date() if safe_dt else datetime.min.date())
            inv_num = getattr(r, 'invoice_number', None)
            key = ('LEGACY', r.issued_to, r.reference_job, r.issued_by, day, inv_num)
        grouped[key].append(r)

    invoices = []
    grand_total = 0.0

    def _is_return_records(items: list[IssuedPartRecord]) -> bool:
        if not items:
            return False
        if any((it.quantity or 0) < 0 for it in items):
            return True
        ref = (items[0].reference_job or '').strip().upper()
        return ref.startswith('RETURN')

    for gkey, items in grouped.items():
        items_sorted = sorted(items, key=lambda it: it.id)
        total_value = sum((it.quantity or 0) * (it.unit_cost_at_issue or 0.0) for it in items_sorted)
        grand_total += total_value

        if gkey[0] == 'BATCH':
            batch = items_sorted[0].batch
            batch_inv_number = batch.invoice_number or next(
                (it.invoice_number for it in reversed(items_sorted) if (it.invoice_number or 0) > 0),
                None
            )
            inv = {
                'id': f'B{batch.id}',
                'issued_to': batch.issued_to,
                'reference_job': batch.reference_job,
                'issued_by': batch.issued_by,
                'issue_date': batch.issue_date,
                'issue_date_local': utc_to_local(batch.issue_date),
                'invoice_number': batch_inv_number,
                'location': batch.location,
                'items': items_sorted,
                'total_value': total_value,
                'is_return': _is_return_records(items_sorted),
                '_sort_dt': max((it.issue_date for it in items_sorted if it.issue_date), default=batch.issue_date),
                '_sort_id': max((it.id for it in items_sorted), default=0),
            }
        else:
            _, issued_to, ref_job, issued_by, day, inv_num = gkey
            issue_dt = datetime.combine(day, time.min)
            first = items_sorted[0]
            inv_num_from_items = next(
                (it.invoice_number for it in reversed(items_sorted) if (it.invoice_number or 0) > 0),
                None
            )
            resolved_inv_num = inv_num or inv_num_from_items
            if not resolved_inv_num:
                batch_guess = (
                    db.session.query(IssuedBatch)
                    .filter(
                        func.trim(IssuedBatch.issued_to) == (issued_to or ''),
                        func.trim(IssuedBatch.reference_job) == (ref_job or ''),
                        func.trim(IssuedBatch.issued_by) == (issued_by or ''),
                        func.date(IssuedBatch.issue_date) == day
                    )
                    .order_by(IssuedBatch.id.desc())
                    .first()
                )
                if batch_guess and (batch_guess.invoice_number or 0) > 0:
                    resolved_inv_num = batch_guess.invoice_number

            inv = {
                'id': f'K{issued_to}|{issued_by}|{ref_job or ""}|{day.isoformat()}|{resolved_inv_num or ""}',
                'issued_to': issued_to,
                'reference_job': ref_job,
                'issued_by': issued_by,
                'issue_date': issue_dt,
                'invoice_number': resolved_inv_num,
                'issue_date_local': utc_to_local(issue_dt),
                'location': first.location,
                'items': items_sorted,
                'total_value': total_value,
                'is_return': _is_return_records(items_sorted),
                '_sort_dt': max((it.issue_date for it in items_sorted if it.issue_date), default=issue_dt),
                '_sort_id': max((it.id for it in items_sorted), default=0),
            }

        invoices.append(inv)

    # ---------- Ð¡Ð¾Ñ€Ñ‚Ð¸Ñ€Ð¾Ð²ÐºÐ° ÐºÐ°Ñ€Ñ‚Ð¾Ñ‡ÐµÐº ----------
    invoices.sort(
        key=lambda g: (
            (g.get('_sort_dt') or datetime.min),
            (g.get('invoice_number') or 0),
            (g.get('_sort_id') or 0),
        ),
        reverse=True
    )

    # ==========================================================
    # RELATED INVOICES â€” same job as the currently opened invoice
    # ==========================================================
    related_invoices = []

    # Always initialize job totals.
    # In normal Reports mode there may be no selected invoice.
    job_issued_total = 0.0
    job_returned_total = 0.0
    job_net_total = 0.0

    current_invoice_no = None

    # ÐžÑÐ½Ð¾Ð²Ð½Ð¾Ð¹ ÑÑ†ÐµÐ½Ð°Ñ€Ð¸Ð¹ ÑÐµÐ¹Ñ‡Ð°Ñ: /reports_grouped?q=24957
    if q_s:
        try:
            current_invoice_no = int(q_s)
        except (TypeError, ValueError):
            current_invoice_no = None

    # ÐŸÐ¾Ð´Ð´ÐµÑ€Ð¶Ð¸Ð²Ð°ÐµÐ¼ Ñ‚Ð°ÐºÐ¶Ðµ ÑÑ‚Ð°Ñ€Ñ‹Ðµ ÑÑÑ‹Ð»ÐºÐ¸ ?invoice_number=24957
    if current_invoice_no is None and invoice_search:
        try:
            current_invoice_no = int(invoice_search)
        except (TypeError, ValueError):
            current_invoice_no = None

    if current_invoice_no is not None:

        # ÐÐ°Ñ…Ð¾Ð´Ð¸Ð¼ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¸Ð¼ÐµÐ½Ð½Ð¾ Ð¾Ñ‚ÐºÑ€Ñ‹Ñ‚Ð¾Ð³Ð¾ invoice.
        current_rows = (
            db.session.query(IssuedPartRecord)
            .outerjoin(
                IssuedBatch,
                IssuedBatch.id == IssuedPartRecord.batch_id
            )
            .filter(
                or_(
                    IssuedPartRecord.invoice_number == current_invoice_no,
                    IssuedBatch.invoice_number == current_invoice_no,
                )
            )
            .all()
        )

        # ------------------------------------------------------
        # ÐÐ¾Ñ€Ð¼Ð°Ð»Ð¸Ð·Ð°Ñ†Ð¸Ñ:
        #   1015546        -> 1015546
        #   RETURN 1015546 -> 1015546
        # ------------------------------------------------------
        def _canonical_job_ref(value):
            value = (value or "").strip()
            if not value:
                return ""

            value_up = value.upper()

            if value_up.startswith("RETURN"):
                value = value[6:].strip()

            return value.strip()

        job_refs = set()

        for row in current_rows:
            row_ref = _canonical_job_ref(
                row.reference_job
                or (
                    row.batch.reference_job
                    if getattr(row, "batch", None)
                    else None
                )
            )

            if row_ref:
                job_refs.add(row_ref)

        if job_refs:
            # Build SQL conditions only for the current job(s).
            #
            # We support both:
            #   1015546
            #   RETURN 1015546
            #
            # and check both record.reference_job and batch.reference_job.
            related_job_conditions = []

            for job_ref in job_refs:
                clean_ref = (job_ref or "").strip()

                if not clean_ref:
                    continue

                related_job_conditions.extend([
                    func.trim(
                        func.coalesce(
                            IssuedPartRecord.reference_job,
                            ""
                        )
                    ) == clean_ref,

                    func.upper(
                        func.trim(
                            func.coalesce(
                                IssuedPartRecord.reference_job,
                                ""
                            )
                        )
                    ) == f"RETURN {clean_ref}".upper(),

                    func.trim(
                        func.coalesce(
                            IssuedBatch.reference_job,
                            ""
                        )
                    ) == clean_ref,

                    func.upper(
                        func.trim(
                            func.coalesce(
                                IssuedBatch.reference_job,
                                ""
                            )
                        )
                    ) == f"RETURN {clean_ref}".upper(),
                ])

            if related_job_conditions:
                candidate_rows = (
                    db.session.query(IssuedPartRecord)
                    .outerjoin(
                        IssuedBatch,
                        IssuedBatch.id == IssuedPartRecord.batch_id
                    )
                    .options(
                        selectinload(IssuedPartRecord.batch),
                    )
                    .filter(
                        IssuedPartRecord.invoice_number.isnot(None),
                        or_(*related_job_conditions),
                    )
                    .order_by(
                        IssuedPartRecord.id.desc()
                    )
                    .all()
                )
            else:
                candidate_rows = []


            related_map = {}

            for row in candidate_rows:
                inv_no = row.invoice_number

                if not inv_no:
                    continue

                # Ð¡Ð°Ð¼ Ñ‚ÐµÐºÑƒÑ‰Ð¸Ð¹ invoice Ð² Related Ð½Ðµ Ð¿Ð¾ÐºÐ°Ð·Ñ‹Ð²Ð°ÐµÐ¼.
                if int(inv_no) == int(current_invoice_no):
                    continue

                row_ref = _canonical_job_ref(
                    row.reference_job
                    or (
                        row.batch.reference_job
                        if getattr(row, "batch", None)
                        else None
                    )
                )

                if row_ref not in job_refs:
                    continue

                entry = related_map.setdefault(
                    int(inv_no),
                    {
                        "invoice_number": int(inv_no),
                        "reference_job": row.reference_job or "",
                        "issue_date": (
                            row.issue_date
                            or (
                                row.batch.issue_date
                                if getattr(row, "batch", None)
                                else None
                            )
                        ),
                        "total_value": 0.0,
                        "is_return": False,
                    }
                )

                entry["total_value"] += (
                    (row.quantity or 0)
                    * (row.unit_cost_at_issue or 0.0)
                )

                if (
                    (row.quantity or 0) < 0
                    or (row.reference_job or "").strip().upper().startswith("RETURN")
                ):
                    entry["is_return"] = True

                row_date = (
                    row.issue_date
                    or (
                        row.batch.issue_date
                        if getattr(row, "batch", None)
                        else None
                    )
                )

                if row_date and (
                    entry["issue_date"] is None
                    or row_date > entry["issue_date"]
                ):
                    entry["issue_date"] = row_date

            related_invoices = sorted(
                related_map.values(),
                key=lambda x: (
                    x.get("issue_date") or datetime.min,
                    x.get("invoice_number") or 0,
                ),
                reverse=True,
            )

            # ==========================================================
            # JOB TOTALS â€” current invoice + related invoices
            # ==========================================================
            job_issued_total = 0.0
            job_returned_total = 0.0

            if current_invoice_no is not None:

                all_job_invoices = []

                # Current invoice currently shown at the top
                for inv in invoices:
                    if (
                            inv.get("invoice_number")
                            and int(inv.get("invoice_number")) == int(current_invoice_no)
                    ):
                        all_job_invoices.append(inv)

                # Other invoices for the same job
                all_job_invoices.extend(related_invoices)

                for inv in all_job_invoices:
                    value = float(inv.get("total_value") or 0.0)

                    if inv.get("is_return"):
                        job_returned_total += abs(value)
                    else:
                        job_issued_total += value

            job_net_total = job_issued_total - job_returned_total

    return render_template(
        'reports_grouped.html',
        invoices=invoices,
        total=grand_total,
        start_date=start_date_s,
        end_date=end_date_s,
        q=q_s,
        location=location or '',
        status=status or '',

        # âœ… For dropdown + stable display in template
        return_destinations=return_destinations,
        dest_map=dest_map,

        # Related ISSUE / RETURN invoices for the same job
        related_invoices=related_invoices,
        current_invoice_no=current_invoice_no,
        job_issued_total=job_issued_total,
        job_returned_total=job_returned_total,
        job_net_total=job_net_total,
    )


@inventory_bp.route("/invoice/printdirect")
@login_required
def invoice_printdirect():
    """
    Ð‘Ð¾Ð»ÑŒÑˆÐµ Ð½Ðµ Ñ€ÐµÐ½Ð´ÐµÑ€Ð¸Ð¼ Ð¿Ñ€Ð¾Ð¼ÐµÐ¶ÑƒÑ‚Ð¾Ñ‡Ð½ÑƒÑŽ HTML-ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñƒ Ð¸ Ð½Ðµ Ð²Ñ‹Ð·Ñ‹Ð²Ð°ÐµÐ¼ window.print().
    ÐŸÑ€Ð¾ÑÑ‚Ð¾ Ð¾Ñ‚Ð¿Ñ€Ð°Ð²Ð»ÑÐµÐ¼ Ð¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÐµÐ»Ñ Ð² Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ð¹ PDF viewer (/invoice/pdf),
    Ð¿ÐµÑ€ÐµÐ´Ð°Ð²Ð°Ñ Ð¿Ð¾Ð»ÑƒÑ‡ÐµÐ½Ð½Ñ‹Ðµ query-Ð¿Ð°Ñ€Ð°Ð¼ÐµÑ‚Ñ€Ñ‹ ÐºÐ°Ðº ÐµÑÑ‚ÑŒ.
    """
    from flask import request, redirect, url_for

    inv_s         = (request.args.get("invoice_number") or "").strip()
    issued_to_in  = (request.args.get("issued_to") or "").strip()
    reference_job = (request.args.get("reference_job") or "").strip() or None
    issued_by     = (request.args.get("issued_by") or "").strip()
    issue_date_s  = (request.args.get("issue_date") or "").strip()

    return redirect(url_for(
        'inventory.view_invoice_pdf',
        invoice_number=inv_s,
        issued_to=issued_to_in,
        reference_job=reference_job,
        issued_by=issued_by,
        issue_date=issue_date_s
    ), code=302)



@inventory_bp.route("/invoice/pdf")
@login_required
def view_invoice_pdf():
    """
    ÐŸÐµÑ‡Ð°Ñ‚ÑŒ Ð¸Ð½Ð²Ð¾Ð¹ÑÐ°.

    Ð¢ÐµÑ…Ð½Ð¸Ðº/tech:
      - Ð²Ð¸Ð´Ð¸Ñ‚ Ð¢ÐžÐ›Ð¬ÐšÐž ÑÐ²Ð¾Ð¸ ÑÑ‚Ñ€Ð¾ÐºÐ¸ (issued_to == ÐµÐ³Ð¾ Ð¸Ð¼Ñ).
        Ð§ÑƒÐ¶Ð¸Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ñ‚Ð¸Ñ…Ð¾ Ð²Ñ‹Ñ€ÐµÐ·Ð°ÑŽÑ‚ÑÑ.
        Ð•ÑÐ»Ð¸ Ð¿Ð¾ÑÐ»Ðµ Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ð°Ñ†Ð¸Ð¸ Ð½Ð¸Ñ‡ÐµÐ³Ð¾ Ð½Ðµ Ð¾ÑÑ‚Ð°Ð»Ð¾ÑÑŒ â€” Ñ€ÐµÐ´Ð¸Ñ€ÐµÐºÑ‚Ð¸Ð¼ ÐµÐ³Ð¾ Ð½Ð°Ð·Ð°Ð´ Ð² grouped.
    Admin/superadmin:
      - Ð¿Ð¾Ð»Ð½Ñ‹Ð¹ Ð´Ð¾ÑÑ‚ÑƒÐ¿.

    Legacy-ÐºÐµÐ¹Ñ:
      Ð•ÑÐ»Ð¸ Ñƒ Ð³Ñ€ÑƒÐ¿Ð¿Ñ‹ ÐµÑ‰Ñ‘ ÐÐ•Ð¢ invoice_number Ð¸ ÑÑ‚Ð¾ ÑÑ‚Ð°Ñ€Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð±ÐµÐ· batch,
      Ð°ÐºÐºÑƒÑ€Ð°Ñ‚Ð½Ð¾ ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ batch / Ñ€ÐµÐ·ÐµÑ€Ð²Ð¸Ñ€ÑƒÐµÐ¼ Ð½Ð¾Ð¼ÐµÑ€, ÐºÐ¾Ð¼Ð¼Ð¸Ñ‚Ð¸Ð¼,
      Ð¸ Ð¿ÐµÑ‡Ð°Ñ‚Ð°ÐµÐ¼ ÑƒÐ¶Ðµ Ñ Ð¿Ñ€Ð¸ÑÐ²Ð¾ÐµÐ½Ð½Ñ‹Ð¼ Ð½Ð¾Ð¼ÐµÑ€Ð¾Ð¼.

    ÐŸÐ°Ñ€Ð°Ð¼ÐµÑ‚Ñ€ ?print=1 Ð¿Ð¾ÐºÐ° Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð¸Ð³Ð½Ð¾Ñ€Ð¸Ñ€ÑƒÐµÑ‚ÑÑ Ð½Ð° ÑƒÑ€Ð¾Ð²Ð½Ðµ Ð¾Ñ‚Ð²ÐµÑ‚Ð° (PDF Ð²ÑÑ‘ Ñ€Ð°Ð²Ð½Ð¾ inline).
    Ð’ Ð±ÑƒÐ´ÑƒÑ‰ÐµÐ¼ Ð¼Ð¾Ð¶Ð½Ð¾ Ð±ÑƒÐ´ÐµÑ‚ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÑŒ ÐµÐ³Ð¾ Ð²Ð½ÑƒÑ‚Ñ€Ð¸ generate_invoice_pdf,
    ÐµÑÐ»Ð¸ Ñ‚Ñ‹ ÑÐ´ÐµÐ»Ð°ÐµÑˆÑŒ HTML+window.print().
    """

    from extensions import db
    from models import IssuedPartRecord, IssuedBatch
    from datetime import datetime, time as _time
    from sqlalchemy import func, or_
    from flask import request, make_response, flash, redirect, url_for
    from flask_login import current_user

    # ---- Ñ€Ð¾Ð»ÑŒ Ñ‚ÐµÐºÑƒÑ‰ÐµÐ³Ð¾ Ð¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÐµÐ»Ñ ----
    role_raw = (getattr(current_user, "role", "") or "").strip().lower()
    is_admin_like = role_raw in ("admin", "superadmin")
    is_technician = role_raw in ("technician", "tech")

    # Ð½Ð¾Ñ€Ð¼Ð°Ð»Ð¸Ð·Ð¾Ð²Ð°Ð½Ð½Ð¾Ðµ Ð¸Ð¼Ñ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ° (Ð´Ð»Ñ ÑÑ€Ð°Ð²Ð½ÐµÐ½Ð¸Ñ Ñ issued_to Ð² ÑÑ‚Ñ€Ð¾ÐºÐ°Ñ…)
    my_name_norm = (getattr(current_user, "username", "") or "").strip().lower()

    # ---- Ð²ÑÐ¿Ð¾Ð¼Ð¾Ð³Ð°Ð»ÐºÐ¸ --------------------------------------------------------
    def _next_invoice_number():
        # WCCR INVOICE SEQUENCE V1C
        from services.wccr_invoice_sequence import reserve_invoice_number as _wccr_reserve
        return _wccr_reserve(db.session)

    def _ensure_invoice_number_for_records(
        records,
        issued_to,
        issued_by,
        reference_job,
        issue_date,
        location,
    ):
        """
        Ð“Ð°Ñ€Ð°Ð½Ñ‚Ð¸Ñ€ÑƒÐµÑ‚, Ñ‡Ñ‚Ð¾ Ñƒ Ð½Ð°Ð±Ð¾Ñ€Ð° records Ð¿Ð¾ÑÐ²Ð¸Ñ‚ÑÑ invoice_number:
        1) ÐŸÑ‹Ñ‚Ð°ÐµÐ¼ÑÑ Ñ‡ÐµÑ€ÐµÐ· Ñ‚Ð²Ð¾Ð¹ Ð½Ð¾Ñ€Ð¼Ð°Ð»ÑŒÐ½Ñ‹Ð¹ Ñ…ÐµÐ»Ð¿ÐµÑ€ _create_batch_for_records,
           Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð²ÑÑ‘ Ð±Ñ‹Ð»Ð¾ ÐºÑ€Ð°ÑÐ¸Ð²Ð¾.
        2) Ð•ÑÐ»Ð¸ Ð½Ðµ Ð²Ñ‹ÑˆÐ»Ð¾ â€” Ð´ÐµÐ»Ð°ÐµÐ¼ fallback: ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ IssuedBatch Ð²Ñ€ÑƒÑ‡Ð½ÑƒÑŽ,
           Ð¿Ñ€Ð¸ÑÐ²Ð°Ð¸Ð²Ð°ÐµÐ¼ Ð½Ð¾Ð¼ÐµÑ€ Ð²ÑÐµÐ¼ ÑÑ‚Ñ€Ð¾ÐºÐ°Ð¼.
        Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ invoice_number (int) Ð¸Ð»Ð¸ None.
        """

        # Ð•ÑÐ»Ð¸ Ð² ÑÐ¿Ð¸ÑÐºÐµ ÑƒÐ¶Ðµ ÐµÑÑ‚ÑŒ Ð½Ð¾Ð¼ÐµÑ€ Ñ…Ð¾Ñ‚ÑŒ Ñƒ Ð¾Ð´Ð½Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¸ â€” Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð²ÐµÑ€Ð½Ñ‘Ð¼ ÐµÐ³Ð¾.
        if any(getattr(r, "invoice_number", None) for r in records):
            return getattr(records[0], "invoice_number", None)

        # ÐŸÐ¾Ð¿Ñ€Ð¾Ð±ÑƒÐµÐ¼ Ñ‡ÐµÑ€ÐµÐ· Ñ‚Ð²Ð¾Ð¹ ÑˆÑ‚Ð°Ñ‚Ð½Ñ‹Ð¹ Ñ…ÐµÐ»Ð¿ÐµÑ€.
        try:
            batch = _create_batch_for_records(
                records=records,
                issued_to=issued_to,
                issued_by=issued_by,
                reference_job=reference_job,
                issue_date=issue_date,
                location=location,
            )
            return getattr(batch, "invoice_number", None)
        except Exception:
            db.session.rollback()

        # Fallback: Ð²Ñ€ÑƒÑ‡Ð½ÑƒÑŽ Ñ€ÐµÐ·ÐµÑ€Ð²Ð¸Ñ€ÑƒÐµÐ¼ Ð½Ð¾Ð²Ñ‹Ð¹ Ð½Ð¾Ð¼ÐµÑ€ Ð¸ ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ IssuedBatch
        for _ in range(5):
            inv_no_try = _next_invoice_number()
            try:
                with db.session.begin_nested():
                    batch = IssuedBatch(
                        invoice_number=inv_no_try,
                        issued_to=issued_to,
                        issued_by=issued_by or "system",
                        reference_job=reference_job,
                        issue_date=issue_date,
                        location=(location or None),
                    )
                    db.session.add(batch)
                    db.session.flush()

                    for r in records:
                        r.batch_id = batch.id
                        r.invoice_number = inv_no_try

                    db.session.flush()

                return inv_no_try
            except Exception:
                db.session.rollback()
                continue

        raise RuntimeError("Failed to reserve invoice number")

    def _parse_dt_flex(s: str | None):
        if not s:
            return None
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y"):
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                pass
        return None

    # ---- Ð²Ñ…Ð¾Ð´Ð½Ñ‹Ðµ Ð¿Ð°Ñ€Ð°Ð¼ÐµÑ‚Ñ€Ñ‹ (query string) -----------------------------------
    inv_s         = (request.args.get("invoice_number") or "").strip()
    issued_to_in  = (request.args.get("issued_to") or "").strip()
    reference_job = (request.args.get("reference_job") or "").strip() or None
    issued_by     = (request.args.get("issued_by") or "").strip()
    issue_date_s  = (request.args.get("issue_date") or "").strip()
    # Ñ…Ð¾Ñ‚Ð¸Ð¼ Ð°Ð²Ñ‚Ð¾Ð¿ÐµÑ‡Ð°Ñ‚ÑŒ? Ð¿Ð¾ÐºÐ° Ð½Ðµ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÐ¼, Ð½Ð¾ future-proof Ð¾ÑÑ‚Ð°Ð²Ð¸Ð¼ Ð¿Ñ€Ð¾Ñ‡Ð¸Ñ‚Ð°Ð½Ð½Ñ‹Ð¼
    want_auto     = (request.args.get("print") or "").strip() == "1"

    inv_no = int(inv_s) if inv_s.isdigit() else None

    # ---- Ð·Ð°Ð³Ñ€ÑƒÐ¶Ð°ÐµÐ¼ ÑÑ‚Ñ€Ð¾ÐºÐ¸ recs Ð¸ ÑÐ¾Ð±Ð¸Ñ€Ð°ÐµÐ¼ hdr -------------------------------
    recs = []
    hdr  = None

    if inv_no is not None:
        # 1) ÐÐ°Ð¹Ð´Ñ‘Ð¼ batch_ids Ñ Ñ‚Ð°ÐºÐ¸Ð¼ invoice_number
        batch_ids = [
            bid
            for (bid,) in db.session.query(IssuedBatch.id)
            .filter(IssuedBatch.invoice_number == inv_no)
            .all()
        ]

        # 2) Ð‘ÐµÑ€Ñ‘Ð¼ IssuedPartRecord Ñ ÑÑ‚Ð¸Ð¼ Ð½Ð¾Ð¼ÐµÑ€Ð¾Ð¼ Ð¸Ð»Ð¸ batch_id
        q = IssuedPartRecord.query
        if batch_ids:
            recs = (
                q.filter(
                    or_(
                        IssuedPartRecord.invoice_number == inv_no,
                        IssuedPartRecord.batch_id.in_(batch_ids),
                    )
                )
                .order_by(IssuedPartRecord.id.asc())
                .all()
            )
        else:
            recs = (
                q.filter_by(invoice_number=inv_no)
                .order_by(IssuedPartRecord.id.asc())
                .all()
            )

        if not recs:
            flash(f"Invoice #{inv_no} not found.", "warning")
            return redirect(url_for("inventory.reports_grouped"))

        # 3) ÐŸÐ¾ÑÑ‚Ñ€Ð¾Ð¸Ð¼ hdr Ð½Ð° Ð¾ÑÐ½Ð¾Ð²Ðµ Ð±Ð°Ñ‚Ñ‡Ð° Ð¸Ð»Ð¸ Ð¿ÐµÑ€Ð²Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¸
        if batch_ids:
            b = db.session.get(IssuedBatch, batch_ids[0])
            hdr = {
                "issued_to": b.issued_to,
                "reference_job": b.reference_job,
                "issued_by": b.issued_by,
                "issue_date": b.issue_date,
                "invoice_number": inv_no,
                "location": getattr(b, "location", None),
            }
        else:
            first = recs[0]
            hdr = {
                "issued_to": first.issued_to,
                "reference_job": first.reference_job,
                "issued_by": first.issued_by,
                "issue_date": first.issue_date,
                "invoice_number": inv_no,
                "location": first.location,
            }

        # 4) Ð”Ð¾Ð±Ð°Ð²Ð¸Ð¼ legacy-ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ñ‚Ð¾Ð³Ð¾ Ð¶Ðµ Ð´Ð½Ñ Ð±ÐµÐ· Ð½Ð¾Ð¼ÐµÑ€Ð° (ÑÑ‚Ð°Ñ€Ñ‹Ðµ "Ð²Ð¸ÑÑÑ‡Ð¸Ðµ" ÑÑ‚Ñ€Ð¾ÐºÐ¸)
        day = hdr["issue_date"].date() if hdr.get("issue_date") else None
        if day:
            extra = (
                IssuedPartRecord.query.filter(
                    func.trim(IssuedPartRecord.issued_to)
                    == (hdr["issued_to"] or ""),
                    func.trim(IssuedPartRecord.issued_by)
                    == (hdr["issued_by"] or ""),
                    func.trim(IssuedPartRecord.reference_job)
                    == (hdr["reference_job"] or ""),
                    func.date(IssuedPartRecord.issue_date) == day,
                    or_(
                        IssuedPartRecord.invoice_number.is_(None),
                        IssuedPartRecord.invoice_number == 0,
                    ),
                    IssuedPartRecord.batch_id.is_(None),
                )
                .order_by(IssuedPartRecord.id.asc())
                .all()
            )

            if extra:
                have_ids = {r.id for r in recs}
                for r in extra:
                    if r.id not in have_ids:
                        recs.append(r)

        # 5) Ð¸Ñ‚Ð¾Ð³ ÑÐ¾Ñ€Ñ‚Ð¸Ñ€ÑƒÐµÐ¼ Ð¿Ð¾ id
        recs.sort(key=lambda r: r.id)

    else:
        # legacy Ñ€ÐµÐ¶Ð¸Ð¼: Ð¸Ð½Ð²Ð¾Ð¹Ñ Ð±ÐµÐ· Ð½Ð¾Ð¼ÐµÑ€Ð°, Ð¸Ñ‰ÐµÐ¼ Ð¿Ð¾ issued_to / issued_by / reference_job / Ð´Ð°Ñ‚Ðµ
        if issued_to_in and issued_by and issue_date_s:
            dt = _parse_dt_flex(issue_date_s) or datetime.utcnow()

            start = datetime.combine(dt.date(), _time.min)
            end   = datetime.combine(dt.date(), _time.max)

            recs = (
                IssuedPartRecord.query.filter(
                    IssuedPartRecord.issued_to == issued_to_in,
                    IssuedPartRecord.issued_by == issued_by,
                    IssuedPartRecord.reference_job == reference_job,
                    IssuedPartRecord.issue_date.between(start, end),
                )
                .order_by(IssuedPartRecord.id.asc())
                .all()
            )

    # ÐÐ¸Ñ‡ÐµÐ³Ð¾ Ð½Ðµ Ð½Ð°ÑˆÐ»Ð¸ â†’ Ð½Ð°Ð·Ð°Ð´
    if not recs:
        flash("Invoice lines not found.", "warning")
        return redirect(url_for("inventory.reports_grouped"))

    # ---- ÐžÐ³Ñ€Ð°Ð½Ð¸Ñ‡ÐµÐ½Ð¸Ðµ Ð´Ð¾ÑÑ‚ÑƒÐ¿Ð° Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ° ---------------------------------------
    # Ð¢ÐµÑ…Ð½Ð¸Ðº Ð²Ð¸Ð´Ð¸Ñ‚ Ð¢ÐžÐ›Ð¬ÐšÐž ÑÑ‚Ñ€Ð¾ÐºÐ¸, Ð³Ð´Ðµ issued_to == ÐµÐ³Ð¾ Ð¸Ð¼Ñ.
    if is_technician and (not is_admin_like):
        allowed_name = my_name_norm

        safe_recs = []
        for r in recs:
            rec_issued_to_norm = (getattr(r, "issued_to", "") or "").strip().lower()
            if rec_issued_to_norm == allowed_name:
                safe_recs.append(r)

        recs = safe_recs

        # ÐŸÐ¾ÑÐ»Ðµ Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ð°Ñ†Ð¸Ð¸ Ð¿ÑƒÑÑ‚Ð¾? Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÐ¼ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ° Ð² ÐµÐ³Ð¾ Ð¾Ñ‚Ñ‡Ñ‘Ñ‚.
        if not recs:
            flash("Access denied for this invoice.", "warning")
            return redirect(url_for("inventory.reports_grouped"))

    # ---- ÐŸÑ€Ð¸ÑÐ²Ð¾ÐµÐ½Ð¸Ðµ invoice_number Ð´Ð»Ñ legacy Ð¸Ð½Ð²Ð¾Ð¹ÑÐ¾Ð² ---------------------
    if inv_no is None and all(getattr(r, "invoice_number", None) is None for r in recs):
        base = recs[0]
        try:
            new_no = _ensure_invoice_number_for_records(
                records=recs,
                issued_to=getattr(base, "issued_to", issued_to_in),
                issued_by=getattr(base, "issued_by", issued_by),
                reference_job=getattr(base, "reference_job", reference_job),
                issue_date=getattr(base, "issue_date", _parse_dt_flex(issue_date_s) or datetime.utcnow()),
                location=getattr(base, "location", None),
            )
            db.session.commit()
            inv_no = new_no
        except Exception:
            db.session.rollback()
            inv_no = None

    # ---- Ð“ÐµÐ½ÐµÑ€Ð°Ñ†Ð¸Ñ PDF (ÐºÐ°Ðº Ñ€Ð°Ð½ÑŒÑˆÐµ, Ð±ÐµÐ· Ð°Ð²Ñ‚Ð¾_print Ð°Ñ€Ð³ÑƒÐ¼ÐµÐ½Ñ‚Ð°) ---------------
    pdf_bytes = generate_invoice_pdf(
        recs,
        invoice_number=inv_no
    )

    # ÐžÑ‚Ð²ÐµÑ‚
    resp = make_response(pdf_bytes)

    fname_base = inv_no or getattr(recs[0], "id", "NO_NUM")
    if isinstance(fname_base, int):
        fname = f"INVOICE_{int(fname_base):06d}.pdf"
    else:
        fname = "INVOICE.pdf"

    # PDF inline (Ð±Ñ€Ð°ÑƒÐ·ÐµÑ€Ð½Ñ‹Ð¹ viewer)
    resp.headers["Content-Type"] = "application/pdf"
    resp.headers["Content-Disposition"] = f'inline; filename="{fname}"'

    return resp


@inventory_bp.route('/reports/update_record/<int:record_id>', methods=['POST'])
@login_required
def update_report_record(record_id):
    if current_user.role not in ['superadmin', 'admin']:
        flash("Access denied", "danger")
        return redirect(url_for('inventory.reports'))

    r = IssuedPartRecord.query.get_or_404(record_id)

    # Ð¾Ð±Ð½Ð¾Ð²Ð»ÑÐµÐ¼ Ñ€Ð°Ð·Ñ€ÐµÑˆÑ‘Ð½Ð½Ñ‹Ðµ Ð¿Ð¾Ð»Ñ
    if 'issued_to' in request.form:
        v = (request.form.get('issued_to') or '').strip()
        if v: r.issued_to = v

    if 'reference_job' in request.form:
        v = (request.form.get('reference_job') or '').strip() or None
        r.reference_job = v

    if 'unit_cost' in request.form:
        raw = (request.form.get('unit_cost') or '').strip()
        try:
            r.unit_cost_at_issue = float(raw)
        except Exception:
            pass

    if current_user.role == 'superadmin' and 'issue_date' in request.form:
        s = (request.form.get('issue_date') or '').strip()
        if s:
            try:
                # ÑÐ¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ Ð¢Ð£ Ð–Ð• Ð´Ð°Ñ‚Ñƒ Ñ Ð¿Ð¾Ð»Ð½Ð¾Ñ‡ÑŒÑŽ, Ð²Ñ€ÐµÐ¼Ñ Ð½Ðµ Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ Ð¿Ñ€Ñ‹Ð³Ð°Ð» Ð¿Ð¾Ñ€ÑÐ´Ð¾Ðº
                from datetime import datetime
                d = datetime.strptime(s, '%Y-%m-%d').date()
                r.issue_date = datetime.combine(d, r.issue_date.time())
            except Exception:
                pass

    db.session.commit()

    # ÐšÐ›Ð®Ð§Ð•Ð’ÐžÐ•: Ð¿Ð¾ÑÐ»Ðµ Ð¸Ð·Ð¼ÐµÐ½ÐµÐ½Ð¸Ñ Reference Job/Issued To
    # Ð½ÑƒÐ¶Ð½Ð¾ Ð¿ÐµÑ€ÐµÑ€Ð¸ÑÐ¾Ð²Ð°Ñ‚ÑŒ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñ‹, Ñ‡Ñ‚Ð¾Ð±Ñ‹ ÐºÐ½Ð¾Ð¿ÐºÐ¸ ÐºÐ°Ñ€Ñ‚Ð¾Ñ‡ÐºÐ¸ Ð¿Ð¾Ð»ÑƒÑ‡Ð¸Ð»Ð¸ ÐÐžÐ’Ð«Ð• record_ids[]
    flash("Line saved.", "success")
    return redirect(url_for('inventory.reports'))

# ÐžÑ‚Ð¼ÐµÐ½Ð° Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½Ð¾Ð¹ Ð¿Ð¾Ð·Ð¸Ñ†Ð¸Ð¸
@inventory_bp.route('/reports/cancel/<int:record_id>', methods=['POST'])
@login_required
def cancel_issued_record(record_id):
    # WCCR ISSUE SAFETY V2.1 - legacy destructive action blocked
    current_app.logger.warning(
        "WCCR blocked legacy issue deletion: cancel_issued_record; user_id=%s",
        getattr(current_user, "id", None),
    )
    flash("Invoice deletion is temporarily disabled while safe cancellation is being implemented.", "warning")
    return redirect(url_for("inventory.reports"))

@inventory_bp.route('/reports/update_invoice', methods=['POST'])
@login_required
def update_invoice():
    """
    Save / Return / Delete from the grouped report.

    Additions in this version:
    - `apply_scope`: 'all' (default) or 'selected'.
    - Invoice number is assigned only for scope='all' and only if ALL rows in the group have no number yet.
    - When scope='all' and there's no number, records are resolved by the group's legacy keys.
    - **Hard cap for Delete Return**: you cannot return more than has been issued for that line.
      The backend calculates already-returned quantity and trims the requested amount accordingly.
    """
    from extensions import db
    from models import IssuedPartRecord, IssuedBatch, Part
    from datetime import datetime, time as _time
    from sqlalchemy import func
    from models import SupplierReturnBatch, SupplierReturnItem
    from services.supplier_returns_services import post_batch
    from services.supplier_returns_services import unpost_batch

    # ---------- helpers ----------
    def _is_return_row(r):
        """
        Persistent RETURN detection.

        A RETURN remains a RETURN even when its quantity was edited
        from a negative value to 0.  Quantity alone therefore cannot
        be used to identify the record.
        """
        qty = int(getattr(r, "quantity", 0) or 0)

        ref = str(
            getattr(r, "reference_job", "") or ""
        ).strip().upper()

        cost_source = str(
            getattr(r, "cost_source", "") or ""
        ).strip().upper()

        return (
            qty < 0
            or ref.startswith("RETURN")
            or cost_source == "BASE_RETURN"
        )

    def _next_invoice_number():
        # WCCR INVOICE SEQUENCE V1C
        from services.wccr_invoice_sequence import reserve_invoice_number as _wccr_reserve
        return _wccr_reserve(db.session)

    def _ensure_invoice_number_for_records(
        records,
        issued_to,
        issued_by,
        reference_job,
        issue_date,
        location,
        force_new=False
    ):
        """
        Safe version: when force_new=True â€” always creates a new batch with a unique invoice_number.
        Used for repeated returns / extra issues.
        """
        from extensions import db
        from models import IssuedBatch

        if not records:
            return None

        # If not forced and at least one record already has a number â€” do nothing
        if not force_new and any(getattr(r, "invoice_number", None) for r in records):
            return None

        # Primary path â€” your helper
        try:
            batch = _create_batch_for_records(
                records=records,
                issued_to=issued_to,
                issued_by=issued_by,
                reference_job=reference_job,
                issue_date=issue_date,
                location=location,
            )
            return batch
        except Exception:
            db.session.rollback()

        # Fallback â€” reserve manually
        for _ in range(5):
            inv_no = _next_invoice_number()
            try:
                with db.session.begin_nested():
                    batch = IssuedBatch(
                        invoice_number=inv_no,
                        issued_to=issued_to,
                        issued_by=issued_by or "system",
                        reference_job=reference_job,
                        issue_date=issue_date,
                        location=(location or None),
                    )
                    db.session.add(batch)
                    db.session.flush()

                    for r in records:
                        r.batch_id = batch.id
                        r.invoice_number = inv_no
                    db.session.flush()
                return batch
            except Exception:
                db.session.rollback()
        raise RuntimeError("Failed to reserve invoice number")

    def _already_returned_qty_for(r) -> int:
        """
        How many units have already been returned against the same *issued* row r.
        """
        if r is None or (r.quantity or 0) <= 0 or not getattr(r, "part_id", None):
            return 0

        part_id = r.part_id
        issued_to = (r.issued_to or '')
        ref_orig = (r.reference_job or '').strip()

        base = (db.session.query(func.coalesce(func.sum(IssuedPartRecord.quantity), 0))
                .filter(IssuedPartRecord.part_id == part_id,
                        IssuedPartRecord.issued_to == issued_to,
                        IssuedPartRecord.quantity < 0))
        if ref_orig:
            base = base.filter(IssuedPartRecord.reference_job == f"RETURN {ref_orig}")
        else:
            base = base.filter(IssuedPartRecord.reference_job.ilike("RETURN%"))

        total_neg = base.scalar() or 0
        return abs(int(total_neg))

    def _available_to_return_for(r) -> int:
        """Remaining quantity that can still be returned for this issued row."""
        issued_qty = int(r.quantity or 0)
        already_ret = _already_returned_qty_for(r)
        return max(0, issued_qty - already_ret)

    # ---------- access ----------
    if current_user.role not in ['superadmin', 'admin']:
        flash("Access denied", "danger")
        return redirect(url_for('inventory.reports_grouped'))

    # ---------- flags / scope ----------
    do_return        = (request.form.get('do_return') or '') == '1'
    do_delete_ret    = (request.form.get('delete_return') or '') == '1'
    delete_invoice_s = (request.form.get('delete_invoice') or '').strip()
    delete_invoice_no = int(delete_invoice_s) if delete_invoice_s.isdigit() else None
    apply_scope = (request.form.get('apply_scope') or 'all').lower()  # 'all' | 'selected'

    # ---------- header values ----------
    location  = (request.form.get('location') or '').strip() or None
    issued_by = (request.form.get('issued_by') or getattr(current_user, 'username', '') or '').strip()

    s_date = (request.form.get('issue_date') or request.form.get('issue_date_old') or '').strip()
    issue_date = _parse_dt_flex(s_date) if s_date else datetime.utcnow()

    invoice_s = (request.form.get('invoice_number') or '').strip()
    form_invoice_no = int(invoice_s) if invoice_s.isdigit() else None

    # Group keys for scope='all' when invoice number is missing
    g_issued_to = (request.form.get('group_issued_to') or '').strip()
    g_ref_job   = (request.form.get('group_reference_job') or '').strip() or None
    g_issued_by = (request.form.get('group_issued_by') or '').strip()
    g_issue_s   = (request.form.get('group_issue_date') or '').strip()

    # ---------- collect selected ids ----------
    raw_ids = request.form.getlist('record_ids[]') or request.form.getlist('record_ids')
    sel_ids = [int(x) for x in raw_ids if str(x).strip().isdigit()]

    # ---------- load records ----------
    recs = []
    if apply_scope == 'selected' and sel_ids:
        recs = IssuedPartRecord.query.filter(IssuedPartRecord.id.in_(sel_ids)).all()

    if not recs and form_invoice_no is not None:
        recs = IssuedPartRecord.query.filter_by(invoice_number=form_invoice_no).all()

    if not recs and apply_scope == 'all':
        # When invoice has no number yet â€” resolve by legacy keys within the day
        if g_issued_to and g_issued_by and g_issue_s:
            dt = _parse_dt_flex(g_issue_s) or issue_date
            start = datetime.combine(dt.date(), _time.min)
            end   = datetime.combine(dt.date(), _time.max)
            recs = (IssuedPartRecord.query
                    .filter(IssuedPartRecord.issued_to == g_issued_to,
                            IssuedPartRecord.issued_by == g_issued_by,
                            IssuedPartRecord.reference_job == g_ref_job,
                            IssuedPartRecord.issue_date.between(start, end))
                    .order_by(IssuedPartRecord.id.asc()).all())

    if not recs and delete_invoice_no is None:
        flash("Invoice lines not found.", "warning")
        return redirect(url_for('inventory.reports_grouped'))

    # ---------- DELETE INVOICE ----------
    if delete_invoice_no is not None:
        if current_user.role != 'superadmin':
            flash("Only superadmin may delete invoices.", "danger")
            return redirect(url_for('inventory.reports_grouped'))

        from services.issue_safe_delete import safe_delete_invoice
        success, message = safe_delete_invoice(
            delete_invoice_no,
            getattr(current_user, 'username', 'system')
        )
        flash(message, "success" if success else "warning")
        return redirect(url_for('inventory.reports_grouped'))

    if delete_invoice_no is not None:
        if current_user.role != 'superadmin':
            flash("Only superadmin may delete invoice.", "danger")
            return redirect(url_for('inventory.reports_grouped'))

        touched = set()

        try:
            recs = IssuedPartRecord.query.filter_by(invoice_number=delete_invoice_no).all()

            if not recs:
                flash(f"Invoice #{delete_invoice_no:06d} already deleted or not found.", "warning")
                return redirect(url_for('inventory.reports_grouped'))

            for r in list(recs):
                qty = int(r.quantity or 0)

                if r.part:
                    # Revert stock impact.
                    # Positive issued qty returns to stock.
                    # Negative return row subtracts from stock.
                    r.part.quantity = int(r.part.quantity or 0) + qty

                # Roll back WO part issued state
                if qty > 0 and r.part:
                    from models import WorkOrderPart, WorkOrder

                    pn = (r.part.part_number or "").strip()
                    ref = (r.reference_job or "").strip()

                    wo_id = getattr(r, "work_order_id", None)

                    # fallback: find WO by job_numbers
                    if not wo_id and ref:
                        wo = (
                            WorkOrder.query
                            .filter(
                                WorkOrder.job_numbers.ilike(f"%{ref}%")
                            )
                            .order_by(WorkOrder.id.desc())
                            .first()
                        )
                        if wo:
                            wo_id = wo.id

                    if wo_id and pn:
                        # IMPORTANT:
                        # A WO may contain the same PN more than once,
                        # each row tied to a different supplier invoice.
                        #
                        # When deleting an issued invoice, roll back
                        # issued_qty on the exact WO row that was used
                        # for that issue. Matching only by PN and using
                        # .first() can reset the wrong duplicate row.
                        #
                        # Prefer exact supplier invoice (r.inv_ref).
                        # Fall back to legacy PN-only matching only when
                        # an exact invoice match cannot be resolved.
                        inv_ref_norm = (
                            str(getattr(r, "inv_ref", "") or "")
                            .strip()
                            .upper()
                            .lstrip("0")
                            or "0"
                        )

                        candidate_lines = (
                            WorkOrderPart.query
                            .filter(
                                WorkOrderPart.work_order_id == wo_id,
                                WorkOrderPart.part_number == pn,
                            )
                            .order_by(WorkOrderPart.id.asc())
                            .all()
                        )

                        line = None

                        if inv_ref_norm and inv_ref_norm != "0":
                            for candidate in candidate_lines:
                                candidate_inv_norm = (
                                    str(
                                        getattr(
                                            candidate,
                                            "invoice_number",
                                            "",
                                        )
                                        or ""
                                    )
                                    .strip()
                                    .upper()
                                    .lstrip("0")
                                    or "0"
                                )

                                if candidate_inv_norm == inv_ref_norm:
                                    line = candidate
                                    break

                        # Legacy fallback:
                        # Prefer a row that actually has issued qty.
                        if line is None:
                            for candidate in candidate_lines:
                                if int(
                                    getattr(
                                        candidate,
                                        "issued_qty",
                                        0,
                                    )
                                    or 0
                                ) > 0:
                                    line = candidate
                                    break

                        # Last-resort compatibility fallback.
                        if line is None and candidate_lines:
                            line = candidate_lines[0]

                        if line:
                            old_issued = int(getattr(line, "issued_qty", 0) or 0)

                            qty_to_rollback = min(max(int(qty or 0), 0), old_issued)
                            new_issued = max(old_issued - qty_to_rollback, 0)

                            line.issued_qty = new_issued

                            if new_issued <= 0:
                                line.last_issued_at = None
                                line.stock_hint = None

                                if hasattr(line, "status"):
                                    line.status = "search_ordered"

                                if hasattr(line, "line_status"):
                                    line.line_status = "search_ordered"

                            db.session.add(line)

                if r.batch_id:
                    touched.add(r.batch_id)

                db.session.delete(r)

            # Remove empty batches
            for bid in touched:
                still = db.session.query(IssuedPartRecord.id).filter_by(batch_id=bid).first()
                if not still:
                    b = db.session.get(IssuedBatch, bid)
                    if b:
                        db.session.delete(b)

            db.session.commit()
            flash(f"Invoice #{delete_invoice_no:06d} deleted.", "success")

        except Exception as e:
            db.session.rollback()
            flash(f"Failed to delete invoice: {e}", "danger")

        return redirect(url_for('inventory.reports_grouped'))
    # ---------- DELETE RETURN ----------
    if do_delete_ret:
        if current_user.role != "superadmin":
            flash("Only superadmin may delete return invoices.", "danger")
            return redirect(url_for("inventory.reports_grouped"))

        from services.issue_safe_return_delete import safe_delete_vendor_return

        target_invoice = form_invoice_no
        if target_invoice is None:
            flash("Return invoice number is required.", "warning")
            return redirect(url_for("inventory.reports_grouped"))

        # WCCR RETURN DELETE V2.5
        # Dispatch by persisted return type; never guess.
        from services.issue_safe_stock_return_delete import (
            safe_delete_stock_return
        )

        delete_records = IssuedPartRecord.query.filter_by(
            invoice_number=target_invoice
        ).all()

        # WCCR SAFE MULTI-LINE VENDOR RETURN DELETE V3
        if len(delete_records) > 1:
            from services.issue_safe_multi_vendor_return_delete import (
                safe_delete_multi_vendor_return
            )
            success, message = safe_delete_multi_vendor_return(
                target_invoice,
                getattr(current_user, "username", "system")
            )
            flash(message, "success" if success else "warning")
            return redirect(url_for("inventory.reports_grouped"))

        if len(delete_records) != 1:
            flash(
                "Safe deletion requires exactly one return line.",
                "warning"
            )
            return redirect(url_for("inventory.reports_grouped"))

        return_type = (
            delete_records[0].return_to or ""
        ).strip().upper()

        if return_type == "STOCK":
            success, message = safe_delete_stock_return(
                target_invoice,
                getattr(current_user, "username", "system")
            )
        elif return_type == "VENDOR":
            success, message = safe_delete_vendor_return(
                target_invoice,
                getattr(current_user, "username", "system")
            )
        else:
            db.session.rollback()
            success, message = (
                False,
                "Return type is missing or unsupported. "
                "Deletion blocked."
            )
        flash(message, "success" if success else "warning")
        return redirect(url_for("inventory.reports_grouped"))

    if do_delete_ret:
        if current_user.role != 'superadmin':
            flash("Only superadmin may delete return invoices.", "danger")
            return redirect(url_for('inventory.reports_grouped'))
        touched = set()
        try:
            for r in recs:
                if not _is_return_row(r):
                    continue
                sr = (
                    db.session.query(SupplierReturnBatch)
                    .filter(
                        SupplierReturnBatch.source_kind == "reports_return",
                        SupplierReturnBatch.source_return_record_id == r.id
                    )
                    .first()
                )

                if sr:
                    try:
                        if (sr.status or "draft") == "posted":
                            unpost_batch(batch_id=sr.id, actor=current_user.username)

                        db.session.delete(sr)
                    except Exception as e:
                        print("AUTO DELETE SUPPLIER RETURN ERROR:", e)
                if r.part and (r.quantity or 0) < 0:
                    # Deleting a return (negative) reduces stock back
                    r.part.quantity = int(r.part.quantity or 0) - abs(int(r.quantity or 0))
                if r.batch_id:
                    touched.add(r.batch_id)
                db.session.delete(r)
            for bid in list(touched):
                still = db.session.query(IssuedPartRecord.id).filter_by(batch_id=bid).first()
                if not still:
                    b = db.session.get(IssuedBatch, bid)
                    if b:
                        db.session.delete(b)
            db.session.commit()
            flash("Return lines deleted.", "success")
        except Exception as e:
            db.session.rollback()
            flash(f"Failed to delete return invoice: {e}", "danger")
        return redirect(url_for('inventory.reports_grouped'))

    # ---------- RETURN SELECTED (with hard cap) ----------
    if do_return:
        try:
            created = 0
            trimmed_any = False
            return_qty_warnings = []
            created_returns = []

            for r in recs:
                # Only process against a positive "issued" row
                if (r.quantity or 0) <= 0:
                    continue

                available = _available_to_return_for(r)
                if available <= 0:
                    continue

                raw = (request.form.get(f"qty_{r.id}") or "1").strip()
                try:
                    qty_req = int(raw)
                except Exception:
                    qty_req = 1

                if qty_req < 0:
                    qty_req = 0

                if qty_req > available:
                    requested_qty = qty_req
                    qty_req = available
                    trimmed_any = True

                    part_number = (
                        (getattr(r.part, "part_number", None) or "").strip()
                        if getattr(r, "part", None)
                        else ""
                    )

                    return_qty_warnings.append({
                        "part_number": part_number or f"record #{r.id}",
                        "requested": requested_qty,
                        "allowed": available,
                    })

                if qty_req <= 0:
                    continue

                # Create a negative "return" row
                ret = IssuedPartRecord(
                    part_id=r.part_id,
                    issued_to=r.issued_to,
                    issued_by=issued_by or r.issued_by,
                    quantity=-qty_req,
                    unit_cost_at_issue=(
                        r.unit_cost_at_issue
                        if r.unit_cost_at_issue is not None
                        else (r.part.unit_cost if r.part else 0.0)
                    ),
                    reference_job=(
                        f"RETURN {r.reference_job}"
                        if (r.reference_job and not str(r.reference_job).upper().startswith("RETURN"))
                        else (r.reference_job or "RETURN")
                    ),
                    issue_date=issue_date,
                    location=(location or r.location),
                    invoice_number=None,
                    batch_id=None
                )

                # Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼ destination Ð¼Ð°ÐºÑÐ¸Ð¼Ð°Ð»ÑŒÐ½Ð¾ Ñ‚ÐµÑ€Ð¿Ð¸Ð¼Ð¾
                ret.return_to = (
                        request.form.get(f"return_to_{r.id}")
                        or request.form.get("return_to")
                        or "STOCK"
                ).upper()

                dest_id_raw = (
                        request.form.get(f"return_destination_id_{r.id}")
                        or request.form.get("return_destination_id")
                        or ""
                ).strip()
                if dest_id_raw.isdigit():
                    ret.return_destination_id = int(dest_id_raw)

                db.session.add(ret)
                db.session.flush()  # Ð²Ð°Ð¶Ð½Ð¾: ÑÑ€Ð°Ð·Ñƒ Ð¿Ð¾Ð»ÑƒÑ‡Ð¸Ñ‚ÑŒ ret.id

                created_returns.append(ret)

                if r.part:
                    r.part.quantity = int(r.part.quantity or 0) + qty_req

                created += 1

            # assign a fresh invoice number for the newly created return rows
            if created_returns:
                for ret in created_returns:
                    if (ret.return_to or "").upper() != "VENDOR":
                        continue

                    part = ret.part
                    if not part:
                        continue

                    batch = SupplierReturnBatch(
                        supplier_name=(ret.return_destination.name if ret.return_destination else "VENDOR"),
                        status="draft",
                        created_by=current_user.username,
                        source_kind="reports_return",
                        source_return_record_id=ret.id
                    )
                    db.session.add(batch)
                    db.session.flush()

                    item = SupplierReturnItem(
                        batch_id=batch.id,
                        part_number=part.part_number,
                        part_name=part.name,
                        qty_returned=abs(int(ret.quantity or 0)),
                        unit_cost=float(ret.unit_cost_at_issue or 0.0),
                        location=ret.location,
                        tech_note=ret.reference_job,
                    )
                    db.session.add(item)
                    db.session.flush()

                    try:
                        post_batch(batch_id=batch.id, actor=current_user.username)
                    except Exception as e:
                        raise RuntimeError(f"AUTO SUPPLIER RETURN ERROR: {e}")

                return_ref = getattr(created_returns[0], "reference_job", None) or "RETURN"
                _ensure_invoice_number_for_records(
                    records=created_returns,
                    issued_to=getattr(created_returns[0], "issued_to", None),
                    issued_by=issued_by,
                    reference_job=return_ref,
                    issue_date=datetime.utcnow(),
                    location=getattr(created_returns[0], "location", None) or location,
                    force_new=True
                )
            db.session.commit()

            if created:
                flash(f"Created {created} return line(s).", "success")

                for item in return_qty_warnings:
                    flash(
                        f"Return quantity adjusted for {item['part_number']}: "
                        f"requested {item['requested']}, "
                        f"allowed {item['allowed']}. "
                        f"Only {item['allowed']} was returned.",
                        "warning",
                    )
            else:
                flash("No lines were eligible for return.", "warning")

        except Exception as e:
            db.session.rollback()
            flash(f"Failed to create return: {e}", "danger")

        return redirect(url_for('inventory.reports_grouped'))

    # ---------- SAVE (edit + assign invoice number for scope='all') ----------

    # ---------- SAVE (edit + assign invoice number for scope='all') ----------
    try:
        role = (getattr(current_user, "role", "") or "").strip().lower()
        can_edit_refjob = role in ("superadmin", "admin")
        is_super = role == "superadmin"
        qty_edit_warnings = []

        # 1) SUPERADMIN: full edit (qty/ucost/issued_to/refjob)
        if is_super:
            for r in recs:
                # Qty edit
                new_qty_s = request.form.get(f"edit_qty_{r.id}")
                if new_qty_s not in (None, ""):
                    try:
                        new_qty = int(new_qty_s)
                        old_qty = int(r.quantity or 0)

                        # Determine transaction type from persistent metadata,
                        # not only from current quantity.
                        #
                        # Important: a RETURN may temporarily have qty=0 after
                        # an admin correction. It must still remain a RETURN
                        # record so 0 -> -1 can be restored later.
                        ref_upper = (
                            (getattr(r, "reference_job", None) or "")
                            .strip()
                            .upper()
                        )
                        cost_source_upper = (
                            (getattr(r, "cost_source", None) or "")
                            .strip()
                            .upper()
                        )

                        is_return_row = (
                            old_qty < 0
                            or ref_upper.startswith("RETURN")
                            or cost_source_upper == "BASE_RETURN"
                        )

                        if is_return_row:
                            # RETURN edit is technician-debt/accounting only.
                            # Physical stock MUST NOT move here.
                            #
                            # Resolve the ORIGINAL positive issue/source and
                            # calculate how much this RETURN row may represent.

                            return_ref = (
                                (getattr(r, "reference_job", None) or "")
                                .strip()
                            )

                            original_ref = return_ref
                            if return_ref.upper().startswith("RETURN"):
                                original_ref = return_ref[6:].strip()

                            source_inv_raw = (
                                (getattr(r, "inv_ref", None) or "")
                                .strip()
                            )

                            source_invoice_no = None
                            if source_inv_raw:
                                try:
                                    source_invoice_no = int(source_inv_raw)
                                except Exception:
                                    source_invoice_no = None

                            source_receipt_line_id = getattr(
                                r,
                                "source_receipt_line_id",
                                None
                            )

                            # -------------------------------------------------
                            # Find positive source issue(s)
                            # -------------------------------------------------
                            src_q = IssuedPartRecord.query.filter(
                                IssuedPartRecord.part_id == r.part_id,
                                IssuedPartRecord.issued_to == r.issued_to,
                                IssuedPartRecord.quantity > 0,
                            )

                            if original_ref:
                                src_q = src_q.filter(
                                    IssuedPartRecord.reference_job
                                    == original_ref
                                )

                            if source_invoice_no is not None:
                                src_q = src_q.filter(
                                    IssuedPartRecord.invoice_number
                                    == source_invoice_no
                                )

                            if source_receipt_line_id is not None:
                                src_q = src_q.filter(
                                    IssuedPartRecord.source_receipt_line_id
                                    == source_receipt_line_id
                                )

                            # Legacy fallback: old RETURN rows may not have
                            # inv_ref/source_receipt_line_id.
                            if (
                                source_invoice_no is None
                                and source_receipt_line_id is None
                            ):
                                try:
                                    src_cost = round(
                                        float(
                                            getattr(
                                                r,
                                                "unit_cost_at_issue",
                                                0.0
                                            ) or 0.0
                                        ),
                                        2
                                    )

                                    src_q = src_q.filter(
                                        func.round(
                                            func.coalesce(
                                                IssuedPartRecord.unit_cost_at_issue,
                                                0.0
                                            ),
                                            2
                                        ) == src_cost
                                    )
                                except Exception:
                                    pass

                            source_rows = src_q.all()

                            issued_total = sum(
                                max(0, int(x.quantity or 0))
                                for x in source_rows
                            )

                            # -------------------------------------------------
                            # Count OTHER returns against same source.
                            # Current row is excluded because we are editing it.
                            # -------------------------------------------------
                            ret_q = IssuedPartRecord.query.filter(
                                IssuedPartRecord.id != r.id,
                                IssuedPartRecord.part_id == r.part_id,
                                IssuedPartRecord.issued_to == r.issued_to,
                                IssuedPartRecord.quantity < 0,
                            )

                            if original_ref:
                                wanted_return_ref = (
                                    f"RETURN {original_ref}".upper()
                                )

                                ret_q = ret_q.filter(
                                    func.upper(
                                        func.coalesce(
                                            IssuedPartRecord.reference_job,
                                            ""
                                        )
                                    ) == wanted_return_ref
                                )

                            if source_invoice_no is not None:
                                ret_q = ret_q.filter(
                                    func.trim(
                                        func.coalesce(
                                            IssuedPartRecord.inv_ref,
                                            ""
                                        )
                                    ) == str(source_invoice_no)
                                )

                            if source_receipt_line_id is not None:
                                ret_q = ret_q.filter(
                                    IssuedPartRecord.source_receipt_line_id
                                    == source_receipt_line_id
                                )

                            if (
                                source_invoice_no is None
                                and source_receipt_line_id is None
                            ):
                                try:
                                    src_cost = round(
                                        float(
                                            getattr(
                                                r,
                                                "unit_cost_at_issue",
                                                0.0
                                            ) or 0.0
                                        ),
                                        2
                                    )

                                    ret_q = ret_q.filter(
                                        func.round(
                                            func.coalesce(
                                                IssuedPartRecord.unit_cost_at_issue,
                                                0.0
                                            ),
                                            2
                                        ) == src_cost
                                    )
                                except Exception:
                                    pass

                            other_negative_total = (
                                db.session.query(
                                    func.coalesce(
                                        func.sum(
                                            IssuedPartRecord.quantity
                                        ),
                                        0
                                    )
                                )
                                .filter(
                                    IssuedPartRecord.id.in_(
                                        [x.id for x in ret_q.all()]
                                    )
                                )
                                .scalar()
                                or 0
                            )

                            other_returned = abs(
                                int(other_negative_total)
                            )

                            max_return_qty = max(
                                0,
                                issued_total - other_returned
                            )

                            min_allowed = -max_return_qty

                            part_number = (
                                getattr(
                                    getattr(r, "part", None),
                                    "part_number",
                                    None
                                )
                                or f"record #{r.id}"
                            )

                            # Never allow positive qty on RETURN.
                            if new_qty > 0:
                                qty_edit_warnings.append(
                                    f"{part_number}: RETURN quantity must be "
                                    f"between {min_allowed} and 0. "
                                    f"Positive quantity {new_qty} is not allowed."
                                )

                            # Never allow more returned than source allows.
                            elif new_qty < min_allowed:
                                qty_edit_warnings.append(
                                    f"{part_number}: maximum return quantity is "
                                    f"{max_return_qty}. "
                                    f"Allowed range is {min_allowed} to 0. "
                                    f"Requested {new_qty} was NOT saved."
                                )

                            else:
                                # WCCR RETURN STOCK EDIT V2.1
                                # Return quantity is signed: -3 means 3 returned.
                                # Only STOCK changes physical inventory.
                                return_type = str(
                                    getattr(r, "return_to", None) or ""
                                ).strip().upper()

                                if new_qty != old_qty:
                                    if return_type == "STOCK":
                                        part = getattr(r, "part", None)
                                        if part is None:
                                            raise ValueError(
                                                "Cannot edit STOCK return: part missing."
                                            )

                                        stock_before = int(part.quantity or 0)
                                        stock_delta = old_qty - new_qty
                                        stock_after = stock_before + stock_delta

                                        if stock_after < 0:
                                            raise ValueError(
                                                "Insufficient stock to reduce return: "
                                                f"available={stock_before}, "
                                                f"required={-stock_delta}."
                                            )

                                        part.quantity = stock_after

                                        current_app.logger.info(
                                            "WCCR RETURN STOCK EDIT V2.1 "
                                            "record=%s invoice=%s part=%s "
                                            "old=%s new=%s stock=%s->%s",
                                            r.id, r.invoice_number, r.part_id,
                                            old_qty, new_qty,
                                            stock_before, stock_after,
                                        )

                                    elif return_type == "VENDOR":
                                        # No direct stock movement.
                                        # Existing Supplier Return AUTO-SYNC follows.
                                        pass

                                    else:
                                        raise ValueError(
                                            "Return destination is missing or invalid."
                                        )

                                r.quantity = new_qty

                        else:
                            # Normal ISSUE row.
                            # ISSUE cannot be converted into RETURN here.
                            if new_qty < 0:
                                raise ValueError(
                                    "ISSUE quantity cannot be changed to a negative RETURN quantity."
                                )

                            if r.part:
                                # Preserve existing ISSUE inventory behavior.
                                r.part.quantity = (
                                    int(r.part.quantity or 0)
                                    + (old_qty - new_qty)
                                )

                            r.quantity = new_qty
                    except Exception:
                        pass

                # Unit cost edit
                new_ucost_s = request.form.get(f"edit_ucost_{r.id}")
                if new_ucost_s not in (None, ""):
                    try:
                        r.unit_cost_at_issue = float(new_ucost_s)
                    except Exception:
                        pass

                # Issued To edit
                new_it = request.form.get(f"edit_issued_to_{r.id}")
                if new_it is not None:
                    r.issued_to = new_it.strip()

                # Reference Job edit
                new_rj = request.form.get(f"edit_refjob_{r.id}")
                if new_rj is not None:
                    r.reference_job = (new_rj.strip() or None)

        # 2) ADMIN: only Reference Job edit
        elif can_edit_refjob:
            changed_ref = None
            for r in recs:
                new_rj = request.form.get(f"edit_refjob_{r.id}")
                if new_rj is None:
                    continue
                new_val = (new_rj.strip() or None)
                if new_val != r.reference_job:
                    r.reference_job = new_val
                    changed_ref = new_val

            # If we changed ref job â€” also update batch header(s) so the card "Ref:" updates
            if changed_ref is not None:
                batch_ids = {getattr(r, "batch_id", None) for r in recs if getattr(r, "batch_id", None)}
                if batch_ids:
                    for bid in batch_ids:
                        b = db.session.get(IssuedBatch, bid)
                        if b:
                            b.reference_job = changed_ref

        # 3) Common header fields (keep as-is)
        for r in recs:
            r.issued_by = issued_by or r.issued_by
            r.issue_date = issue_date or r.issue_date
            if location:
                r.location = location

        # 4) Assign invoice number only when saving the whole card and only if none of the rows has a number
        if apply_scope == 'all' and all(getattr(r, "invoice_number", None) is None for r in recs):
            base = recs[0]
            _ensure_invoice_number_for_records(
                records=recs,
                issued_to=getattr(base, "issued_to", ""),
                issued_by=getattr(base, "issued_by", ""),
                reference_job=getattr(base, "reference_job", None),
                issue_date=getattr(base, "issue_date", issue_date),
                location=getattr(base, "location", location),
            )


        # WCCR RETURN AUTO-SYNC V1
        # Synchronize vendor return accounting before the SAME commit.
        # No physical inventory movement is performed here.
        from decimal import Decimal, ROUND_HALF_UP

        def _money(value):
            return Decimal(str(value or 0)).quantize(
                Decimal("0.01"),
                rounding=ROUND_HALF_UP
            )

        for _return_record in recs:
            if not _is_return_row(_return_record):
                continue

            if (
                str(
                    getattr(_return_record, "return_to", "") or ""
                ).strip().upper() != "VENDOR"
            ):
                continue

            _linked_batches = SupplierReturnBatch.query.filter_by(
                source_return_record_id=_return_record.id
            ).all()

            if len(_linked_batches) != 1:
                raise ValueError(
                    "Vendor Return invoice #{} cannot be saved: "
                    "expected exactly one linked Supplier Return, "
                    "found {}.".format(
                        _return_record.invoice_number,
                        len(_linked_batches)
                    )
                )

            _supplier_batch = _linked_batches[0]

            if (
                str(_supplier_batch.status or "").lower()
                != "posted"
            ):
                raise ValueError(
                    "Supplier Return #{} is not posted. "
                    "Automatic synchronization was stopped.".format(
                        _supplier_batch.id
                    )
                )

            _supplier_items = SupplierReturnItem.query.filter_by(
                batch_id=_supplier_batch.id
            ).all()

            if len(_supplier_items) != 1:
                raise ValueError(
                    "Supplier Return #{} has {} lines. "
                    "Automatic synchronization requires one line."
                    .format(
                        _supplier_batch.id,
                        len(_supplier_items)
                    )
                )

            _supplier_item = _supplier_items[0]

            _part = _return_record.part
            if _part is None:
                raise ValueError(
                    "Vendor Return has no linked inventory part."
                )

            if (
                str(_supplier_item.part_number or "").strip().upper()
                != str(_part.part_number or "").strip().upper()
            ):
                raise ValueError(
                    "Supplier Return part number mismatch. "
                    "Save stopped."
                )

            _qty = int(_return_record.quantity or 0)
            if _qty >= 0:
                raise ValueError(
                    "Posted Vendor Return quantity must be negative. "
                    "Use the dedicated cancellation workflow "
                    "instead of setting it to zero."
                )

            _new_qty = abs(_qty)
            _new_cost = _money(
                _return_record.unit_cost_at_issue
            )
            _new_total = _money(
                Decimal(_new_qty) * _new_cost
            )

            if _new_cost < 0:
                raise ValueError(
                    "Negative Vendor Return unit cost is not allowed."
                )

            _changed = (
                int(_supplier_item.qty_returned or 0) != _new_qty
                or _money(_supplier_item.unit_cost) != _new_cost
                or _money(_supplier_item.total_cost) != _new_total
                or _money(_supplier_batch.total_value) != _new_total
            )

            if not _changed:
                continue

            if (
                _supplier_batch.reconciled_at is not None
                or _supplier_batch.supplier_credit_document
                or _supplier_batch.supplier_credit_date is not None
            ):
                raise ValueError(
                    "Supplier Return #{} already has supplier credit "
                    "or reconciliation. Editing its quantity/cost "
                    "requires a separate controlled correction."
                    .format(_supplier_batch.id)
                )

            _supplier_item.qty_returned = _new_qty
            _supplier_item.unit_cost = float(_new_cost)
            _supplier_item.total_cost = float(_new_total)
            _supplier_batch.total_value = float(_new_total)

            current_app.logger.info(
                "WCCR RETURN AUTO-SYNC V1 | "
                "invoice=%s record=%s supplier_batch=%s "
                "qty=%s cost=%s total=%s actor=%s",
                _return_record.invoice_number,
                _return_record.id,
                _supplier_batch.id,
                _new_qty,
                _new_cost,
                _new_total,
                getattr(current_user, "username", "unknown"),
            )

        db.session.commit()

        if qty_edit_warnings:
            for msg in qty_edit_warnings:
                flash(msg, "warning")
        else:
            flash("Invoice saved.", "success")

    except Exception as e:
        db.session.rollback()
        flash(f"Failed to save invoice: {e}", "danger")

    return redirect(url_for('inventory.reports_grouped'))

@inventory_bp.route('/reports/cancel_invoice', methods=['POST'])
@login_required
def cancel_invoice():
    # WCCR ISSUE SAFETY V2.1 - legacy destructive action blocked
    current_app.logger.warning(
        "WCCR blocked legacy issue deletion: cancel_invoice; user_id=%s",
        getattr(current_user, "id", None),
    )
    flash("Invoice deletion is temporarily disabled while safe cancellation is being implemented.", "warning")
    return redirect(url_for("inventory.reports"))

# ----------------- Download Invoice -----------------
@inventory_bp.route("/import", methods=["GET", "POST"])
@login_required
def import_parts():
    """
    Ð—Ð°Ð³Ñ€ÑƒÐ·ÐºÐ° PDF â†’ Ð¿Ð°Ñ€ÑÐ¸Ð½Ð³ â†’ Ð¿Ñ€ÐµÐ²ÑŒÑŽ.
    Ð‘ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ð¾ Ñ…Ñ€Ð°Ð½Ð¸Ñ‚ Ð¿ÑƒÑ‚ÑŒ Ðº Ñ„Ð°Ð¹Ð»Ñƒ Ð² meta['attachment_path'].
    """
    import os
    from datetime import datetime
    from flask import current_app, request, redirect, url_for, render_template, flash
    from werkzeug.utils import secure_filename

    if request.method == "GET":
        return render_template("receiving_import_upload.html")

    # ---------- POST ----------
    file = request.files.get("file")
    if not file or not file.filename.strip():
        flash("Select a PDF file.", "warning")
        return redirect(url_for("inventory.import_parts"))

    src_name = secure_filename(file.filename)               # Ð¸ÑÑ…Ð¾Ð´Ð½Ð¾Ðµ Ð¸Ð¼Ñ Ñ„Ð°Ð¹Ð»Ð°
    ext = os.path.splitext(src_name)[1].lower()
    if ext != ".pdf":
        flash("Only PDF is supported.", "warning")
        return redirect(url_for("inventory.import_parts"))

    # ÐšÑƒÐ´Ð° ÑÐ¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼
    upload_dir = os.path.join(current_app.instance_path, "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    # WCCR AUTO PDF V1.3C
    import uuid
    pdf_path = os.path.join(
        upload_dir,
        f"{uuid.uuid4().hex}_{src_name}"
    )

    # Ð¡Ð¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ Ñ„Ð°Ð¹Ð»
    file.stream.seek(0)
    pdf_bytes = file.stream.read(10 * 1024 * 1024 + 1)

    if (
        len(pdf_bytes) > 10 * 1024 * 1024
        or not pdf_bytes.startswith(b"%PDF-")
        or b"%%EOF" not in pdf_bytes[-2048:]
    ):
        flash("Invalid PDF or PDF exceeds 10 MB.", "danger")
        return redirect(url_for("inventory.import_parts"))

    with open(pdf_path, "wb") as output:
        output.write(pdf_bytes)

    # ÐŸÐ°Ñ€ÑÐ¸Ð¼ PDF â†’ DataFrame â†’ Ð½Ð¾Ñ€Ð¼Ð°Ð»Ð¸Ð·Ð°Ñ†Ð¸Ñ ÑÑ‚Ñ€Ð¾Ðº
    try_ocr = bool(request.form.get("try_ocr"))
    df = dataframe_from_pdf(pdf_path, try_ocr=try_ocr)      # Ñ‚Ð²Ð¾Ð¹ Ñ…ÐµÐ»Ð¿ÐµÑ€
    rows = _norm_cols(df) if not df.empty else []
    if not rows:
        flash("Nothing parsed from PDF. Try OCR option.", "warning")
        return redirect(url_for("inventory.import_parts"))

    # --- Ñ…ÐµÐ»Ð¿ÐµÑ€ Ñ€Ð°Ð·Ð±Ð¾Ñ€Ð° Ð´Ð°Ñ‚Ñ‹ + Ð²Ð°Ð»Ð¸Ð´Ð°Ñ†Ð¸Ñ ---
    def _parse_invoice_date(raw: str | None):
        raw = (raw or "").strip()
        if not raw:
            return None
        for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
            try:
                return datetime.strptime(raw, fmt).date()
            except Exception:
                continue
        return None

    # ---------- PDF HEADER HELPERS ----------
    def _pdf_text(path):
        text = ""
        try:
            import fitz
            with fitz.open(path) as d:
                for i in range(min(3, d.page_count)):
                    text += d[i].get_text() + "\n"
        except Exception:
            try:
                from pdfminer.high_level import extract_text
                text = extract_text(path) or ""
            except Exception:
                text = ""
        return text or ""

    def _extract_invoice_number_from_text(text):
        import re

        if not text:
            return ""

        patterns = [
            # Marcone: Invoice: 73744988
            r"\bInvoice\s*[:#]\s*(\d{6,})\b",

            # Invoice No: 73744988 / Invoice No. 73744988
            r"\bInvoice\s+No\.?\s*[:#]?\s*(\d{6,})\b",

            # Invoice Number: 73744988
            r"\bInvoice\s+Number\s*[:#]?\s*(\d{6,})\b",

            # Inv #73744988 / Inv. # 73744988
            r"\bInv\.?\s*#\s*(\d{6,})\b",
        ]

        for p in patterns:
            m = re.search(p, text, flags=re.I)
            if m:
                return m.group(1).strip()

        return ""

    pdf_text = _pdf_text(pdf_path)

    # ÐœÐµÑ‚Ð°Ð´Ð°Ð½Ð½Ñ‹Ðµ Ð·Ð°Ð³Ð¾Ð»Ð¾Ð²ÐºÐ° (Ð¼Ð¾Ð¶Ð½Ð¾ Ð¿Ñ€Ð°Ð²Ð¸Ñ‚ÑŒ Ð½Ð° Ð¿Ñ€ÐµÐ²ÑŒÑŽ)
    supplier = (request.form.get("supplier") or rows[0].get("supplier") or "").strip()

    invoice = (
            request.form.get("invoice_number")
            or _extract_invoice_number_from_text(pdf_text)
            or rows[0].get("invoice")
            or rows[0].get("invoice_number")
            or ""
    ).strip()

    date_s = (request.form.get("invoice_date") or "").strip()
    notes = (request.form.get("notes") or f"Imported from {src_name}").strip()

    # ---- ÐÐ• Ð”ÐÐÐœ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÑŒ Ð´Ð°Ñ‚Ñƒ Ð¸Ð· Ð±ÑƒÐ´ÑƒÑ‰ÐµÐ³Ð¾ ----
    today = datetime.utcnow().date()
    inv_date_val = _parse_invoice_date(date_s)
    if inv_date_val and inv_date_val > today:
        # ÑƒÐ´Ð°Ð»ÑÐµÐ¼ ÑÐ¾Ñ…Ñ€Ð°Ð½Ñ‘Ð½Ð½Ñ‹Ð¹ pdf, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ ÐºÐ¾Ð¿Ð¸Ñ‚ÑŒ Ð¼ÑƒÑÐ¾Ñ€
        try:
            os.remove(pdf_path)
        except OSError:
            pass

        flash("Invoice date cannot be in the future. Please correct it and try again.", "danger")
        return redirect(url_for("inventory.import_parts"))

    # Ð ÐµÐ½Ð´ÐµÑ€ Ð¿Ñ€ÐµÐ²ÑŒÑŽ, ÐŸÐ•Ð Ð•Ð”ÐÐÐœ Ð¿ÑƒÑ‚ÑŒ ÑÐºÑ€Ñ‹Ñ‚Ñ‹Ð¼ Ð¿Ð¾Ð»ÐµÐ¼
    import hashlib
    import secrets
    from flask import session
    from flask_login import current_user

    token = secrets.token_hex(32)

    session["wccr_v13c_import"] = {
        "token": token,
        "stored_name": os.path.basename(pdf_path),
        "original_name": src_name,
        "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "user_id": str(getattr(current_user, "id", "")),
    }

    return render_template(
        "receiving_import_preview.html",
        rows=rows,
        meta=dict(
            supplier=supplier,
            invoice=invoice,
            date=date_s,          # Ð¿Ð¾ÐºÐ°Ð¶ÐµÐ¼ ÐºÐ°Ðº Ð²Ð²Ñ‘Ð», Ð¼Ð¾Ð¶Ð½Ð¾ Ð¸ÑÐ¿Ñ€Ð°Ð²Ð¸Ñ‚ÑŒ Ð½Ð° Ð¿Ñ€ÐµÐ²ÑŒÑŽ
            notes=notes,
            currency="USD",
            attachment_path=pdf_path,        # â† Ñ‚ÑƒÑ‚ Ð¿ÑƒÑ‚ÑŒ Ð´Ð»Ñ hidden
        ),
        src_file=src_name,
        pdf_import_token=token
    )


@inventory_bp.route('/invoice/<int:record_id>')
@login_required
def invoice(record_id):
    record = IssuedPartRecord.query.get(record_id)
    if not record:
        return "Record not found", 404

    pdf_data = generate_invoice_pdf(record)
    return send_file(BytesIO(pdf_data), as_attachment=True, download_name='invoice.pdf')


ALLOWED_EXTS = {".xlsx", ".xls", ".csv", ".pdf"}

def allowed_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTS


@inventory_bp.route('/reports/download')
@login_required
def download_report_pdf():

    # ERP ACCESS REPORTS STEP 1B - VIEW COSTS EXPORT
    # Current report exports contain financial cost data.
    from flask import flash as _erp_cost_flash
    from flask import redirect as _erp_cost_redirect
    from flask import url_for as _erp_cost_url_for
    from flask_login import current_user as _erp_cost_current_user

    if not ErpAccessService.is_allowed(
        _erp_cost_current_user,
        "erp.reports.view_costs",
        default_allowed=True,
    ):
        _erp_cost_flash(
            "Access denied: report cost data is disabled.",
            "danger",
        )
        return _erp_cost_redirect(
            _erp_cost_url_for("inventory.reports_grouped")
        )

    # ERP ACCESS REPORTS STEP 1A
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Reports access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.reports.export",
        default_allowed=True,
    ):
        flash(
            "Access denied: Report export is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.reports_grouped"))

    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from datetime import datetime
    from io import BytesIO

    start = request.args.get('start_date')
    end = request.args.get('end_date')
    recipient = request.args.get('recipient')
    reference_job = request.args.get('reference_job')

    query = IssuedPartRecord.query.join(Part)
    if start:
        query = query.filter(IssuedPartRecord.issue_date >= start)
    if end:
        end_dt = datetime.strptime(end, "%Y-%m-%d").replace(hour=23, minute=59, second=59)
        query = query.filter(IssuedPartRecord.issue_date <= end_dt)
    if recipient:
        query = query.filter(IssuedPartRecord.issued_to.ilike(f"%{recipient}%"))
    if reference_job:
        query = query.filter(IssuedPartRecord.reference_job.ilike(f"%{reference_job}%"))

    records = query.order_by(IssuedPartRecord.issue_date.desc()).all()

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(letter), leftMargin=30, rightMargin=30, topMargin=30, bottomMargin=20)
    elements = []
    styles = getSampleStyleSheet()

    title = Paragraph("Issued Parts Report", styles["Heading1"])
    elements.append(title)
    elements.append(Spacer(1, 12))

    filter_text = ""
    if start and end:
        filter_text = f"Filters: from {datetime.strptime(start, '%Y-%m-%d').strftime('%m/%d/%Y')} to {datetime.strptime(end, '%Y-%m-%d').strftime('%m/%d/%Y')}"
    elif start:
        filter_text = f"Filters: from {datetime.strptime(start, '%Y-%m-%d').strftime('%m/%d/%Y')}"
    elif end:
        filter_text = f"Filters: up to {datetime.strptime(end, '%Y-%m-%d').strftime('%m/%d/%Y')}"

    if filter_text:
        elements.append(Paragraph(filter_text, styles["Normal"]))
        elements.append(Spacer(1, 12))

    data = [["Date", "Part #", "Name", "Qty", "Unit Cost", "Total", "Issued To", "Job Ref."]]

    total_sum = 0
    for r in records:
        total = r.quantity * r.part.unit_cost
        total_sum += total
        row = [
            r.issue_date.strftime('%m/%d/%Y'),
            Paragraph(r.part.part_number, styles['Normal']),
            Paragraph(r.part.name, styles['Normal']),
            str(r.quantity),
            f"${r.unit_cost_at_issue:.2f}",
            f"${total:.2f}",
            Paragraph(r.issued_to, styles['Normal']),
            Paragraph(r.reference_job or 'â€”', styles['Normal'])
        ]
        data.append(row)

    # Ð˜Ñ‚Ð¾Ð³Ð¾Ð²Ð°Ñ ÑÑ‚Ñ€Ð¾ÐºÐ°
    data.append([
        "", "", "", "", "TOTAL:",
        f"${total_sum:.2f}", "", ""
    ])

    col_widths = [65, 130, 150, 35, 65, 65, 90, 110]

    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#d3d3d3")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
        ('ALIGN', (3, 1), (5, -2), 'RIGHT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),

        # Ð—Ð´ÐµÑÑŒ Ñ€Ð¸ÑÑƒÐµÐ¼ ÑÐµÑ‚ÐºÑƒ Ð¿Ð¾ Ð²ÑÐµÐ¹ Ñ‚Ð°Ð±Ð»Ð¸Ñ†Ðµ
        ('GRID', (0, 0), (-1, -1), 0.25, colors.grey),

        # Ð’ÐµÑ€Ñ‚Ð¸ÐºÐ°Ð»ÑŒÐ½Ð°Ñ Ð»Ð¸Ð½Ð¸Ñ ÑÐ»ÐµÐ²Ð° Ð¾Ñ‚ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ¸ "Unit Cost"
        ('LINEBEFORE', (5, 0), (5, -2), 0.25, colors.grey),

        # Ð›Ð¸Ð½Ð¸Ñ Ð½Ð°Ð´ Ð¸Ñ‚Ð¾Ð³Ð¾Ð²Ð¾Ð¹ ÑÑ‚Ñ€Ð¾ÐºÐ¾Ð¹
        ('LINEABOVE', (4, -1), (5, -1), 0.25, colors.grey),
        # Ð˜Ñ‚Ð¾Ð³Ð¾Ð²Ð°Ñ ÑÑ‚Ñ€Ð¾ÐºÐ° - ÑÐ²ÐµÑ‚Ð»Ñ‹Ð¹ Ñ„Ð¾Ð½, Ð¾Ñ‚ÑÑ‚ÑƒÐ¿Ñ‹, Ð²Ñ‹Ñ€Ð°Ð²Ð½Ð¸Ð²Ð°Ð½Ð¸Ðµ
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor("#f0f0f0")),  # ÑÐ²ÐµÑ‚Ð»Ð¾-ÑÐµÑ€Ñ‹Ð¹ Ñ„Ð¾Ð½
        ('TOPPADDING', (0, -1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, -1), (-1, -1), 8),

        # Ð˜Ñ‚Ð¾Ð³Ð¾Ð²Ñ‹Ðµ ÑˆÑ€Ð¸Ñ„Ñ‚Ñ‹
        ('FONTNAME', (4, -1), (4, -1), 'Helvetica-Bold'),
        ('FONTNAME', (5, -1), (5, -1), 'Helvetica-Bold'),

        # Ð’Ñ‹Ñ€Ð°Ð²Ð½Ð¸Ð²Ð°Ð½Ð¸Ðµ Ð¸Ñ‚Ð¾Ð³Ð° Ð¿Ð¾ Ð¿Ñ€Ð°Ð²Ð¾Ð¼Ñƒ ÐºÑ€Ð°ÑŽ
        ('ALIGN', (5, -1), (5, -1), 'RIGHT'),


    ]))

    elements.append(table)
    doc.build(elements)

    buffer.seek(0)
    return send_file(buffer,
                     as_attachment=True,
                     download_name=f"report_{start or 'all'}_{end or 'all'}.pdf",
                     mimetype='application/pdf')




# WCCR_EMPLOYEE_SETTINGS_V1
@inventory_bp.route(
    "/attendance-payroll/employee-settings/manage",
    methods=["GET"]
)
@login_required
def attendance_employee_settings_v1():
    from flask import abort, render_template
    from sqlalchemy.orm import lazyload, load_only
    from services.attendance_permissions import (
        can_manage_attendance_users,
    )
    from services.employee_time_settings import make_csrf_token

    if not can_manage_attendance_users(current_user):
        abort(403)

    # WCCR_EMPLOYEE_SETTINGS_ORM_V1
    employees = (
        User.query
        .options(
            lazyload("*"),
            load_only(
                User.id,
                User.username,
                User.role,
                User.employee_time_tracking_enabled,
                User.employee_time_tracking_mode,
                User.employee_auto_lunch_enabled,
            ),
        )
        .order_by(User.username)
        .all()
    )

    return render_template(
        "attendance_employee_settings.html",
        employees=employees,
        employee_time_csrf=lambda uid: make_csrf_token(
            current_user.id, uid
        ),
    )


@inventory_bp.route(
    "/attendance-payroll/employee-settings/<int:user_id>/auto-lunch",
    methods=["POST"]
)
@login_required
def attendance_auto_lunch_setting_v1(user_id):
    from flask import abort, current_app
    from services.attendance_permissions import (
        can_manage_attendance_users,
    )
    from services.employee_time_settings import verify_csrf_token

    if not can_manage_attendance_users(current_user):
        abort(403)

    if not verify_csrf_token(
        request.form.get("employee_time_csrf", ""),
        current_user.id,
        user_id,
    ):
        abort(400)

    values = request.form.getlist("enabled")

    if values not in (["0"], ["1"]):
        abort(400)

    target = db.session.get(User, user_id)

    if target is None:
        abort(404)

    if (target.role or "").strip().lower() == "technician":
        abort(403)

    old = bool(target.employee_auto_lunch_enabled)
    new = values[0] == "1"

    if old != new:
        try:
            target.employee_auto_lunch_enabled = new
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise

        current_app.logger.info(
            "ATTENDANCE_AUTO_LUNCH actor=%s target=%s old=%s new=%s",
            current_user.id, user_id, old, new
        )

    flash("Auto Lunch setting updated.", "success")

    return redirect(
        url_for("inventory.attendance_employee_settings_v1")
    )

# WCCR_EMPLOYEE_SETTINGS_V1_END

# WCCR_EMPLOYEE_TIME_5B3_BEGIN
@inventory_bp.route(
    "/users/<int:user_id>/employee-time-tracking",
    methods=["POST"],
)
@login_required
def employee_time_tracking_setting(user_id):
    from flask import abort
    from services.employee_time_settings import (
        verify_csrf_token,
        set_tracking_enabled,
        EmployeeTimeSettingsError,
    )

    from services.attendance_permissions import (
        can_manage_attendance_users,
    )

    if not can_manage_attendance_users(current_user):
        abort(403)

    token = request.form.get("employee_time_csrf", "")

    if not verify_csrf_token(token, current_user.id, user_id):
        abort(400)

    enabled_value = request.form.get("enabled")

    if enabled_value not in ("0", "1"):
        abort(400)

    try:
        set_tracking_enabled(
            current_user,
            user_id,
            enabled_value == "1",
        )
    except EmployeeTimeSettingsError as exc:
        flash(str(exc), "danger")
    else:
        flash("Employee Time Tracking updated.", "success")

    return redirect(url_for("inventory.attendance_employee_settings_v1" if request.form.get("return_to") == "employee-settings" else "inventory.users"))
# WCCR_EMPLOYEE_TIME_5B3_END

# WCCR_CLOCK_V66C_V2
@inventory_bp.route(
    "/users/<int:user_id>/employee-time-mode",
    methods=["POST"],
)
@login_required
def employee_time_mode_setting(user_id):
    from flask import abort
    from sqlalchemy import text
    from datetime import datetime, timezone
    from services.attendance_permissions import (
        can_manage_attendance_users,
    )
    from services.employee_time_settings import (
        verify_csrf_token,
    )

    if not can_manage_attendance_users(current_user):
        abort(403)

    token = request.form.get("employee_time_csrf", "")
    if not verify_csrf_token(
        token, current_user.id, user_id
    ):
        abort(400)

    mode = request.form.get("mode", "")
    if mode not in ("automatic", "manual"):
        abort(400)

    target = db.session.get(User, user_id)
    if target is None:
        abort(404)

    if (target.role or "").strip().lower() == "technician":
        abort(403)

    old_mode = target.employee_time_tracking_mode

    if old_mode == mode:
        return redirect(url_for("inventory.attendance_employee_settings_v1" if request.form.get("return_to") == "employee-settings" else "inventory.users"))

    try:
        target.employee_time_tracking_mode = mode

        db.session.execute(
            text(
                "INSERT INTO employee_time_mode_audit "
                "(user_id, changed_by_user_id, old_mode, "
                "new_mode, changed_at_utc) "
                "VALUES (:uid, :actor, :old, :new, :stamp)"
            ),
            {
                "uid": target.id,
                "actor": current_user.id,
                "old": old_mode,
                "new": mode,
                "stamp": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        )

        db.session.commit()

    except Exception:
        db.session.rollback()
        raise

    flash("Employee Clock Mode updated.", "success")
    return redirect(url_for("inventory.attendance_employee_settings_v1" if request.form.get("return_to") == "employee-settings" else "inventory.users"))




@inventory_bp.route("/users", methods=["GET", "POST"])
@login_required
def users():
    # ERP ACCESS USERS STEP 1 FINAL FIX02 - BACKEND
    actor_role = (current_user.role or "").strip().lower()

    # ERP overrides customize ADMIN STAFF only.
    # They do not promote operational roles into administrators.
    if actor_role not in {ROLE_ADMIN, ROLE_SUPERADMIN}:
        flash("Access denied", "danger")
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.users.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Manage Users access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if request.method == "POST":
        if not ErpAccessService.is_allowed(
            current_user,
            "erp.users.create",
            default_allowed=(
                actor_role == ROLE_SUPERADMIN
            ),
        ):
            flash(
                "Access denied: Create Users is disabled.",
                "danger",
            )
            return redirect(url_for("inventory.users"))

        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        role = (request.form.get("role") or "").strip().lower()
        # WCCR_PRIMARY_ACCOUNT_GUARD_V1
        from flask import abort as _guard_abort
        from services.primary_account_guard_v1 import creation_allowed
        if not creation_allowed(current_user, role):
            _guard_abort(403)

        if not username or not password:
            flash(
                "Username and password are required.",
                "warning",
            )
            return redirect(url_for("inventory.users"))

        if actor_role == ROLE_SUPERADMIN:
            allowed_roles = {
                ROLE_TECHNICIAN,
                ROLE_USER,
                "delivery",
                ROLE_VIEWER,
                ROLE_ACCOUNTING,
                "manager",
                ROLE_ADMIN,
                ROLE_SUPERADMIN,
            }
        else:
            # ERP ACCESS USERS STEP 2 FIX02V2 - ADMIN ROLE ONLY
            #
            # Create Users allows normal operational/business roles.
            # ADMIN additionally requires explicit Change User Roles = ALLOW.
            # SUPERADMIN is never assignable by an ADMIN.
            allowed_roles = {
                ROLE_TECHNICIAN,
                ROLE_USER,
                "delivery",
                ROLE_VIEWER,
                ROLE_ACCOUNTING,
                "manager",
            }

            change_role_override = ErpAccessService.get_override(
                current_user,
                "erp.users.change_role",
            )

            if change_role_override == "ALLOW":
                allowed_roles.add(ROLE_ADMIN)

        if role not in allowed_roles:
            flash("Invalid user role.", "danger")
            return redirect(url_for("inventory.users"))

        exists = (
            db.session.query(User.id)
            .filter(
                func.lower(User.username) == username.lower()
            )
            .first()
        )

        if exists:
            flash("User already exists.", "warning")
            return redirect(url_for("inventory.users"))

        # WCCR_ATOMIC_CREATION_ROUTE_V1
        from services.user_atomic_creation_v1 import create_user as _atomic_create_user
        from flask import abort as _creation_abort
        from flask import current_app as _creation_app
        try:
            _atomic_create_user(
                actor_id=int(current_user.id),
                username=username,
                password=password,
                role=role,
            )
        except PermissionError:
            _creation_abort(403)
        except ValueError as exc:
            flash(str(exc), 'warning')
            return redirect(url_for('inventory.users'))
        except Exception as exc:
            _creation_app.logger.error(
                'Atomic user creation failed: %s',
                type(exc).__name__,
            )
            flash('Unable to create user. No changes were saved.', 'danger')
            return redirect(url_for('inventory.users'))

        flash("User created.", "success")
        return redirect(url_for("inventory.users"))


    users = (
        db.session.query(
            User.id,
            User.username,
            User.role,
            User.employee_time_tracking_enabled,
            User.employee_time_tracking_mode,
        )
        .order_by(User.username.asc())
        .all()
    )

    if actor_role == ROLE_SUPERADMIN:
        role_options = [
            (ROLE_TECHNICIAN, "Technician"),
            (ROLE_USER, "User"),
            ("delivery", "Delivery"),
            (ROLE_VIEWER, "Viewer"),
            (ROLE_ACCOUNTING, "Accounting"),
            ("manager", "Manager"),
            (ROLE_ADMIN, "Admin"),
            (ROLE_SUPERADMIN, "Superadmin"),
        ]
    else:
        change_role_override = ErpAccessService.get_override(
            current_user,
            "erp.users.change_role",
        )

        role_options = [
            (ROLE_TECHNICIAN, "Technician"),
            (ROLE_USER, "User"),
            ("delivery", "Delivery"),
            (ROLE_VIEWER, "Viewer"),
            (ROLE_ACCOUNTING, "Accounting"),
            ("manager", "Manager"),
        ]

        if change_role_override == "ALLOW":
            role_options.append(
                (ROLE_ADMIN, "Admin")
            )

    users_create_allowed = ErpAccessService.is_allowed(
        current_user,
        "erp.users.create",
        default_allowed=(
            actor_role == ROLE_SUPERADMIN
        ),
    )

    users_edit_allowed = ErpAccessService.is_allowed(
        current_user,
        "erp.users.edit",
        default_allowed=True,
    )

    users_change_role_allowed = ErpAccessService.is_allowed(
        current_user,
        "erp.users.change_role",
        default_allowed=True,
    )

    users_delete_allowed = ErpAccessService.is_allowed(
        current_user,
        "erp.users.delete",
        default_allowed=(
            actor_role == ROLE_SUPERADMIN
        ),
    )

    from services.attendance_permissions import (
        can_manage_attendance_users,
    )

    attendance_manage_users_allowed = (
        can_manage_attendance_users(current_user)
    )

    response = render_template(
        "users.html",
        attendance_manage_users_allowed=attendance_manage_users_allowed,
        employee_time_csrf=lambda target_id: __import__(
            "services.employee_time_settings",
            fromlist=["make_csrf_token"],
        ).make_csrf_token(current_user.id, target_id),
        users=users,
        role_options=role_options,
        users_create_allowed=users_create_allowed,
        users_edit_allowed=users_edit_allowed,
        users_change_role_allowed=users_change_role_allowed,
        users_delete_allowed=users_delete_allowed,
    )

    return response

@inventory_bp.route(
    "/users/<int:user_id>/access",
    methods=["GET", "POST"],
)
@login_required
def user_access(user_id):
    """
    Appliance / warehouse access management.

    This permission layer currently applies only to the new
    Appliance Inventory module. Existing ERP role checks remain unchanged.
    """
    from models import (
        Permission,
        UserPermission,
        UserPermissionAudit,
        UserWarehouseAccess,
        Warehouse,
    )
    from services.access_control_service import AccessControlService
    from services.access_management_service import AccessManagementService
    from services.erp_access_service import ErpAccessService
    from services.erp_permission_registry import ERP_PERMISSION_GROUPS

    # ---------------------------------------------------------
    # Only superadmin may configure access at this stage.
    # ---------------------------------------------------------
    if (current_user.role or "").strip().lower() != ROLE_SUPERADMIN:
        flash("Access denied.", "danger")
        return redirect(url_for("inventory.users"))

    user = User.query.get_or_404(user_id)
    # WCCR_PRIMARY_ACCOUNT_GUARD_V1
    from flask import abort as _guard_abort
    from services.primary_account_guard_v1 import account_allowed
    if not account_allowed(current_user, user, 'access'):
        _guard_abort(403)

    is_target_superadmin = (
        (user.role or "").strip().lower() == ROLE_SUPERADMIN
    )

    # ---------------------------------------------------------
    # Active warehouses
    # ---------------------------------------------------------
    warehouses = (
        Warehouse.query
        .filter(Warehouse.is_active.is_(True))
        .order_by(Warehouse.name.asc())
        .all()
    )

    # ---------------------------------------------------------
    # Active permissions
    # ---------------------------------------------------------
    permissions = (
        Permission.query
        .filter(Permission.is_active.is_(True))
        .order_by(
            Permission.group_name.asc(),
            Permission.sort_order.asc(),
            Permission.name.asc(),
        )
        .all()
    )

    # =========================================================
    # SAVE ACCESS
    # =========================================================
    if request.method == "POST":
        # WCCR_ATTENDANCE_SECURITY_V32: dedicated Superadmin permission update
        # WCCR_ACCESS_UI_V15
        # Superadmin permissions are unconditional.
        if is_target_superadmin:
            flash(
                "Superadmin already has full access.",
                "info",
            )
            return redirect(url_for(
                "inventory.user_access", user_id=user.id
            ))


        # Superadmin always has global bypass.
        if is_target_superadmin:
            flash(
                "Superadmin has global access and cannot be restricted here.",
                "warning",
            )
            return redirect(
                url_for(
                    "inventory.user_access",
                    user_id=user.id,
                )
            )

        # -----------------------------------------------------
        # Requested warehouses
        # -----------------------------------------------------
        requested_warehouse_ids = set()

        for raw in request.form.getlist("warehouse_ids"):
            try:
                requested_warehouse_ids.add(int(raw))
            except (TypeError, ValueError):
                continue

        valid_warehouse_ids = {
            int(warehouse.id)
            for warehouse in warehouses
        }

        requested_warehouse_ids &= valid_warehouse_ids

        # -----------------------------------------------------
        # Requested default warehouse
        # -----------------------------------------------------
        default_warehouse_id = None

        raw_default = (
            request.form.get("default_warehouse_id")
            or ""
        ).strip()

        if raw_default:
            try:
                candidate = int(raw_default)
            except (TypeError, ValueError):
                candidate = None

            if candidate in requested_warehouse_ids:
                default_warehouse_id = candidate

        # -----------------------------------------------------
        # Current warehouse access
        # -----------------------------------------------------
        current_accesses = {
            int(row.warehouse_id): row
            for row in (
                UserWarehouseAccess.query
                .filter_by(user_id=user.id)
                .all()
            )
        }

        # -----------------------------------------------------
        # Synchronize warehouse scope
        # -----------------------------------------------------
        for warehouse in warehouses:
            warehouse_id = int(warehouse.id)

            if warehouse_id in requested_warehouse_ids:

                AccessManagementService.grant_warehouse_access(
                    user=user,
                    warehouse=warehouse,
                    actor=current_user,
                    is_default=(
                        warehouse_id == default_warehouse_id
                    ),
                    commit=False,
                )

            else:
                existing = current_accesses.get(warehouse_id)

                if (
                    existing is not None
                    and existing.is_active
                ):
                    AccessManagementService.revoke_warehouse_access(
                        user=user,
                        warehouse=warehouse,
                        actor=current_user,
                        commit=False,
                    )

        # If warehouses are selected but user did not explicitly
        # choose a default, use the first selected warehouse.
        if (
            requested_warehouse_ids
            and default_warehouse_id is None
        ):
            first_id = sorted(requested_warehouse_ids)[0]

            first_warehouse = db.session.get(
                Warehouse,
                first_id,
            )

            if first_warehouse is not None:
                AccessManagementService.grant_warehouse_access(
                    user=user,
                    warehouse=first_warehouse,
                    actor=current_user,
                    is_default=True,
                    commit=False,
                )

        # -----------------------------------------------------
        # Requested permissions
        # -----------------------------------------------------
        requested_codes = {
            (code or "").strip()
            for code in request.form.getlist(
                "permission_codes"
            )
            if (code or "").strip()
        }

        valid_codes = {
            permission.code
            for permission in permissions
        }

        requested_codes &= valid_codes

        # -----------------------------------------------------
        # Current permissions
        # -----------------------------------------------------
        current_codes = {
            code
            for (code,) in (
                UserPermission.query
                .join(
                    Permission,
                    UserPermission.permission_id
                    == Permission.id,
                )
                .with_entities(Permission.code)
                .filter(
                    UserPermission.user_id == user.id
                )
                .all()
            )
        }

        # -----------------------------------------------------
        # Grant new permissions
        # -----------------------------------------------------
        for code in sorted(
            requested_codes - current_codes
        ):
            AccessManagementService.grant_permission(
                user=user,
                permission_code=code,
                actor=current_user,
                commit=False,
            )

        # -----------------------------------------------------
        # Revoke removed permissions
        # -----------------------------------------------------
        for code in sorted(
            current_codes - requested_codes
        ):
            AccessManagementService.revoke_permission(
                user=user,
                permission_code=code,
                actor=current_user,
                commit=False,
            )

        # =====================================================
        # ERP ACCESS OVERRIDES - SAVE
        # =====================================================
        #
        # DEFAULT = no override row
        # ALLOW   = explicit permission
        # DENY    = explicit restriction
        #
        # Existing ERP role checks remain the default.
        # ERP changes use the same transaction as Warehouse
        # and Appliance access changes.
        # =====================================================

        for erp_group in ERP_PERMISSION_GROUPS:
            for erp_permission in erp_group["permissions"]:

                erp_code = erp_permission["code"]

                # WCCR_AUTO_LUNCH_DELEGATION_ROUTE_V3
                from services.attendance_lunch_access_v3 import (
                    PERMISSIONS as _lunch_permissions,
                    can_delegate as _can_delegate_lunch,
                )

                if (
                    erp_code in _lunch_permissions
                    and not _can_delegate_lunch(
                        current_user, erp_code
                    )
                ):
                    continue


                requested_effect = (
                    request.form.get(
                        f"erp_override__{erp_code}",
                        "DEFAULT",
                    )
                    or "DEFAULT"
                ).strip().upper()

                if requested_effect not in {
                    "DEFAULT",
                    "ALLOW",
                    "DENY",
                }:
                    requested_effect = "DEFAULT"

                ErpAccessService.set_override(
                    user=user,
                    permission_code=erp_code,
                    effect=requested_effect,
                    actor=current_user,
                    commit=False,
                )

        # One atomic commit for the complete access update.
        try:
            db.session.commit()
        except Exception as exc:
            db.session.rollback()

            flash(
                f"Failed to update access: {exc}",
                "danger",
            )

            return redirect(
                url_for(
                    "inventory.user_access",
                    user_id=user.id,
                )
            )

        flash(
            f"Access updated for {user.username}.",
            "success",
        )

        return redirect(
            url_for(
                "inventory.user_access",
                user_id=user.id,
            )
        )

    # =========================================================
    # LOAD CURRENT ACCESS FOR UI
    # =========================================================

    active_accesses = (
        UserWarehouseAccess.query
        .filter(
            UserWarehouseAccess.user_id == user.id,
            UserWarehouseAccess.is_active.is_(True),
        )
        .all()
    )

    selected_warehouse_ids = {
        int(row.warehouse_id)
        for row in active_accesses
    }

    default_warehouse_id = next(
        (
            int(row.warehouse_id)
            for row in active_accesses
            if row.is_default
        ),
        None,
    )

    # ---------------------------------------------------------
    # Permission selection
    # ---------------------------------------------------------
    if is_target_superadmin:
        selected_permission_codes = {
            permission.code
            for permission in permissions
        }
    else:
        selected_permission_codes = (
            AccessControlService.permission_codes(user)
        )

    # ---------------------------------------------------------
    # Group permissions for UI
    # ---------------------------------------------------------
    permission_groups = {}

    for permission in permissions:
        permission_groups.setdefault(
            permission.group_name or "General",
            [],
        ).append(permission)

    # =========================================================
    # ERP ACCESS OVERRIDES - LOAD FOR UI
    # =========================================================

    # ERP ACCESS USERS UI - HIDE MANAGE ACCESS
    # Keep erp.users.manage_access registered for possible future use,
    # but do not expose it in Access / Permissions UI.

    # WCCR_AUTO_LUNCH_DELEGATION_UI_V3
    from services.attendance_lunch_access_v3 import (
        PERMISSIONS as _lunch_ui_permissions,
    )
    from services.primary_superadmin_v1 import (
        is_primary_superadmin as _lunch_is_primary,
    )

    _lunch_ui_primary = _lunch_is_primary(current_user)

    erp_permission_groups = []

    for group in ERP_PERMISSION_GROUPS:
        ui_group = dict(group)

        # WCCR ERP ACCESS UI - ENABLE ISSUED PARTS / INVOICES DENY
        # ERP ACCESS UI
        # Keep only Manage Access hidden.
        # Invoice permissions remain visible so administrators
        # can explicitly set DEFAULT / ALLOW / DENY.
        hidden_erp_permissions = {
            "erp.users.manage_access",
        }

        ui_group["permissions"] = [
            dict(permission)
            for permission in group.get("permissions", [])
            if permission.get("code") not in hidden_erp_permissions
            and (
                permission.get("code")
                not in _lunch_ui_permissions
                or _lunch_ui_primary
            )
        ]

        erp_permission_groups.append(ui_group)

    erp_override_map = ErpAccessService.override_map(user)

    # ---------------------------------------------------------
    # Recent access audit
    # ---------------------------------------------------------
    recent_audit_rows = (
        UserPermissionAudit.query
        .filter(
            UserPermissionAudit.target_user_id == user.id
        )
        .order_by(
            UserPermissionAudit.created_at.desc(),
            UserPermissionAudit.id.desc(),
        )
        .limit(100)
        .all()
    )

    # ---------------------------------------------------------
    # Group noisy permission audit rows for UI.
    #
    # Detailed rows remain untouched in DB.
    # UI groups changes made by the same actor within the same
    # minute into one readable access-update event.
    # ---------------------------------------------------------
    audit_groups_map = {}

    for row in recent_audit_rows:
        created_at = row.created_at

        minute_key = (
            created_at.replace(
                second=0,
                microsecond=0,
            )
            if created_at is not None
            else None
        )

        key = (
            minute_key,
            row.actor_username or "",
        )

        group = audit_groups_map.get(key)

        if group is None:
            group = {
                "created_at": created_at,
                "created_at_local": row.created_at_local,
                "actor_username": row.actor_username,
                "permission_granted": [],
                "permission_revoked": [],
                "warehouse_granted": [],
                "warehouse_revoked": [],
                "warehouse_updated": [],
                "other": [],
            }

            audit_groups_map[key] = group

        action = (row.action or "").strip().upper()

        if action == "PERMISSION_GRANTED":
            if row.permission_code:
                group["permission_granted"].append(
                    row.permission_code
                )

        elif action == "PERMISSION_REVOKED":
            if row.permission_code:
                group["permission_revoked"].append(
                    row.permission_code
                )

        elif action == "WAREHOUSE_ACCESS_GRANTED":
            warehouse_code = (
                row.warehouse.code
                if row.warehouse is not None
                else str(row.warehouse_id or "")
            )

            if warehouse_code:
                group["warehouse_granted"].append(
                    warehouse_code
                )

        elif action == "WAREHOUSE_ACCESS_REVOKED":
            warehouse_code = (
                row.warehouse.code
                if row.warehouse is not None
                else str(row.warehouse_id or "")
            )

            if warehouse_code:
                group["warehouse_revoked"].append(
                    warehouse_code
                )

        elif action == "WAREHOUSE_ACCESS_UPDATED":
            warehouse_code = (
                row.warehouse.code
                if row.warehouse is not None
                else str(row.warehouse_id or "")
            )

            if warehouse_code:
                group["warehouse_updated"].append(
                    warehouse_code
                )

        else:
            group["other"].append(
                {
                    "action": row.action,
                    "permission_code": row.permission_code,
                    "warehouse": (
                        row.warehouse.code
                        if row.warehouse is not None
                        else None
                    ),
                }
            )

    recent_audit_groups = list(
        audit_groups_map.values()
    )[:30]

    return render_template(
        "user_access.html",
        user=user,
        warehouses=warehouses,
        permissions=permissions,
        permission_groups=permission_groups,
        selected_warehouse_ids=selected_warehouse_ids,
        default_warehouse_id=default_warehouse_id,
        selected_permission_codes=selected_permission_codes,
        erp_permission_groups=erp_permission_groups,
        attendance_review_csrf=__import__(
            'services.attendance_review_csrf',
            fromlist=['make_csrf_token']
        ).make_csrf_token(current_user.id, user.id)
        if is_target_superadmin else None,
        attendance_review_rights=frozenset(
            __import__(
                'services.attendance_review_permissions',
                fromlist=['REVIEW_PERMISSIONS']
            ).REVIEW_PERMISSIONS.values()
        ),
        erp_override_map=erp_override_map,
        recent_audit_groups=recent_audit_groups,
        is_target_superadmin=is_target_superadmin,
    )

@inventory_bp.route('/users/add', methods=['GET', 'POST'])
@login_required
def add_user():
    actor_role = (current_user.role or "").strip().lower()

    if actor_role not in {ROLE_ADMIN, ROLE_SUPERADMIN}:
        flash("Access denied", "danger")
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.users.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Manage Users access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.users.create",
        default_allowed=True,
    ):
        flash(
            "Access denied: Create Users is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.users"))

    if request.method == 'POST':
        username = request.form['username'].strip()
        role = request.form['role']
        # WCCR_PRIMARY_ACCOUNT_GUARD_V1
        from flask import abort as _guard_abort
        from services.primary_account_guard_v1 import creation_allowed
        if not creation_allowed(current_user, role):
            _guard_abort(403)
        password = request.form['password']

        # ÐÐ´Ð¼Ð¸Ð½ Ð¼Ð¾Ð¶ÐµÑ‚ ÑÐ¾Ð·Ð´Ð°Ð²Ð°Ñ‚ÑŒ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ user
        if actor_role == ROLE_ADMIN:
            allowed_create_roles = {
                ROLE_TECHNICIAN,
                ROLE_USER,
                "delivery",
                ROLE_VIEWER,
                ROLE_ACCOUNTING,
                "manager",
            }

            if ErpAccessService.get_override(
                current_user,
                "erp.users.change_role",
            ) == "ALLOW":
                allowed_create_roles.add(ROLE_ADMIN)

            if role not in allowed_create_roles:
                flash(
                    "Access denied: this role cannot be created.",
                    "danger",
                )
                return redirect(
                    url_for("inventory.add_user")
                )

        if User.query.filter_by(username=username).first():
            flash("Username already exists", "danger")
            return redirect(url_for('inventory.add_user'))

        # WCCR_ATOMIC_CREATION_ROUTE_V1
        from services.user_atomic_creation_v1 import create_user as _atomic_create_user
        from flask import abort as _creation_abort
        from flask import current_app as _creation_app
        try:
            _atomic_create_user(
                actor_id=int(current_user.id),
                username=username,
                password=password,
                role=role,
            )
        except PermissionError:
            _creation_abort(403)
        except ValueError as exc:
            flash(str(exc), 'warning')
            return redirect(url_for('inventory.add_user'))
        except Exception as exc:
            _creation_app.logger.error(
                'Atomic user creation failed: %s',
                type(exc).__name__,
            )
            flash('Unable to create user. No changes were saved.', 'danger')
            return redirect(url_for('inventory.add_user'))
        flash("User added successfully", "success")
        return redirect(url_for('inventory.users'))

    if actor_role == ROLE_SUPERADMIN:
        allowed_roles = [
            ROLE_USER,
            "delivery",
            ROLE_ADMIN,
            ROLE_SUPERADMIN,
        ]
    else:
        change_role_override = ErpAccessService.get_override(
            current_user,
            "erp.users.change_role",
        )

        allowed_roles = [
            ROLE_TECHNICIAN,
            ROLE_USER,
            "delivery",
            ROLE_VIEWER,
            ROLE_ACCOUNTING,
            "manager",
        ]

        if change_role_override == "ALLOW":
            allowed_roles.append(
                ROLE_ADMIN
            )
    return render_template('add_user.html', allowed_roles=allowed_roles)


@inventory_bp.route('/users/edit/<int:user_id>', methods=['GET', 'POST'])
@login_required
def edit_user(user_id):
    # WCCR_PAYROLL_EMPLOYEE_SETTINGS_V10C2
    from datetime import date, timedelta
    from decimal import Decimal, InvalidOperation
    from sqlalchemy import func
    from models import EmployeePayRate, EmployeePayrollStatus
    # WCCR_CA_RULES_V1B3
    from models import EmployeeCaliforniaPayrollRule
    # WCCR_CA_RULES_V1B3_1
    from services.california_payroll_rules_v1a import (
        validate_rules,
        CaliforniaRulesError,
    )

    user = User.query.get_or_404(user_id)
    # WCCR_PRIMARY_ACCOUNT_GUARD_V1
    from flask import abort as _guard_abort
    from services.primary_account_guard_v1 import account_allowed
    if not account_allowed(current_user, user, 'edit'):
        _guard_abort(403)
    me_role = (current_user.role or "").lower()
    target_role = (user.role or "").lower()

    pay_allowed = ErpAccessService.is_allowed(
        current_user, "erp.payroll.manage_rates",
        default_allowed=False,
    )

    can_edit_user_settings = (
        me_role in {ROLE_ADMIN, ROLE_SUPERADMIN}
        and ErpAccessService.is_allowed(
            current_user, "erp.users.access",
            default_allowed=True,
        )
        and ErpAccessService.is_allowed(
            current_user, "erp.users.edit",
            default_allowed=True,
        )
        and (
            me_role == ROLE_SUPERADMIN
            or user.id == current_user.id
            or target_role in {"user", "viewer", "technician", "delivery"}
        )
    )

    if not can_edit_user_settings and not pay_allowed:
        abort(403)

    change_role_allowed = (
        can_edit_user_settings
        and ErpAccessService.is_allowed(
            current_user, "erp.users.change_role",
            default_allowed=True,
        )
    )

    role_options = []
    if can_edit_user_settings:
        if me_role == ROLE_SUPERADMIN:
            role_options = [
                (ROLE_TECHNICIAN, "Technician"),
                (ROLE_USER, "User"),
                ("delivery", "Delivery"),
                (ROLE_VIEWER, "Viewer"),
                (ROLE_ACCOUNTING, "Accounting"),
                ("manager", "Manager"),
                (ROLE_ADMIN, "Admin"),
                (ROLE_SUPERADMIN, "Superadmin"),
            ]
        else:
            role_options = [
                (ROLE_TECHNICIAN, "Technician"),
                (ROLE_USER, "User"),
                ("delivery", "Delivery"),
                (ROLE_VIEWER, "Viewer"),
                (ROLE_ACCOUNTING, "Accounting"),
                ("manager", "Manager"),
            ]
            override = ErpAccessService.get_override(
                current_user, "erp.users.change_role"
            )
            if override == "ALLOW" or user.id == current_user.id:
                role_options.append((ROLE_ADMIN, "Admin"))

    pay_history = (
        EmployeePayRate.query
        .filter_by(user_id=user.id)
        .order_by(
            EmployeePayRate.effective_date.desc(),
            EmployeePayRate.id.desc(),
        )
        .all()
    ) if pay_allowed else []

    status_history = (
        EmployeePayrollStatus.query
        .filter_by(user_id=user.id)
        .order_by(
            EmployeePayrollStatus.effective_date.desc(),
            EmployeePayrollStatus.id.desc(),
        )
        .all()
    ) if pay_allowed else []

    # WCCR_CA_RULES_V1B3: employee-specific history
    ca_history = (
        EmployeeCaliforniaPayrollRule.query
        .filter_by(user_id=user.id)
        .order_by(
            EmployeeCaliforniaPayrollRule.effective_date.desc(),
            EmployeeCaliforniaPayrollRule.id.desc(),
        )
        .all()
    ) if pay_allowed else []

    active_ca_history = [
        item for item in ca_history
        if item.cancelled_at is None
    ]
    latest_ca = (
        active_ca_history[0] if active_ca_history else None
    )

    # WCCR_PAYROLL_CORRECT_V10C8C3
    active_pay_history = [
        item for item in pay_history
        if item.cancelled_at is None
    ]
    active_status_history = [
        item for item in status_history
        if item.cancelled_at is None
    ]
    latest_pay = (
        active_pay_history[0] if active_pay_history else None
    )
    latest_status = (
        active_status_history[0]
        if active_status_history else None
    )
    payroll_enabled = (
        bool(latest_status.enabled) if latest_status else False
    )


    # WCCR_PAYROLL_EDIT_CSRF_V2
    import secrets as _pay_csrf_secrets
    from flask import session as _pay_csrf_session

    _pay_csrf_key = "wccr_payroll_edit_user_csrf"
    _pay_csrf_token = _pay_csrf_session.get(_pay_csrf_key)

    if not _pay_csrf_token:
        _pay_csrf_token = _pay_csrf_secrets.token_urlsafe(32)
        _pay_csrf_session[_pay_csrf_key] = _pay_csrf_token

    if request.method == "POST":

        _submitted_csrf = request.form.get(
            "wccr_payroll_csrf", ""
        )
        if (
            not _submitted_csrf
            or not _pay_csrf_secrets.compare_digest(
                _pay_csrf_token,
                _submitted_csrf
            )
        ):
            abort(400)


        # WCCR_PAYROLL_CORRECT_V10C8C3
        action = request.form.get("form_action")
        # WCCR_CA_CORRECTIONS_V1B5
        if action == "ca_rules_correct":
            if not pay_allowed:
                abort(403)

            from datetime import datetime
            from sqlalchemy.exc import IntegrityError

            try:
                record_id = int(
                    request.form.get("ca_record_id") or "0"
                )
                reason = (
                    request.form.get("ca_correction_reason") or ""
                ).strip()

                if not 5 <= len(reason) <= 1000:
                    raise ValueError(
                        "Correction reason must contain "
                        "5 to 1000 characters"
                    )

                record = (
                    EmployeeCaliforniaPayrollRule.query
                    .filter_by(id=record_id, user_id=user.id)
                    .first()
                )

                if record is None:
                    raise ValueError("California Rules record not found")

                if record.cancelled_at is not None:
                    raise ValueError(
                        "This record was already corrected or cancelled"
                    )

                wage = (
                    request.form.get("ca_corrected_wage_order") or ""
                ).strip()
                first = (
                    request.form.get("ca_corrected_first") or ""
                ).strip()
                second = (
                    request.form.get("ca_corrected_second") or ""
                ).strip()
                notes = (
                    request.form.get("ca_corrected_notes") or ""
                ).strip()

                values = validate_rules({
                    "effective_date": record.effective_date.isoformat(),
                    "wage_order": wage,
                    "first_meal_waiver": first,
                    "second_meal_waiver": second,
                    "notes": notes,
                })

                if not isinstance(values, dict):
                    raise ValueError(
                        "California Rules validation failed"
                    )

                if (
                    record.wage_order == wage
                    and record.first_meal_waiver == first
                    and record.second_meal_waiver == second
                    and (record.notes or "") == notes
                ):
                    raise ValueError(
                        "No California Rules changes to correct"
                    )

                conflict = (
                    EmployeeCaliforniaPayrollRule.query
                    .filter(
                        EmployeeCaliforniaPayrollRule.user_id
                        == user.id,
                        EmployeeCaliforniaPayrollRule.effective_date
                        == record.effective_date,
                        EmployeeCaliforniaPayrollRule.id
                        != record.id,
                        EmployeeCaliforniaPayrollRule.cancelled_at
                        .is_(None),
                    )
                    .first()
                )
                if conflict is not None:
                    raise ValueError(
                        "Another active California Rules record "
                        "already exists on this date"
                    )

                record.cancelled_at = datetime.utcnow()
                record.cancelled_by_id = current_user.id
                record.cancellation_reason = (
                    "Superseded by correction: " + reason
                )

                # Release active-date uniqueness before replacement.
                db.session.flush()

                db.session.add(
                    EmployeeCaliforniaPayrollRule(
                        user_id=user.id,
                        effective_date=record.effective_date,
                        wage_order=wage,
                        first_meal_waiver=first,
                        second_meal_waiver=second,
                        notes=notes,
                        created_by_id=current_user.id,
                    )
                )

                db.session.commit()
                flash(
                    "California Rules correction saved. "
                    "Review affected approved Payroll periods "
                    "separately.",
                    "success",
                )

            except (
                ValueError,
                InvalidOperation,
                CaliforniaRulesError,
                IntegrityError,
            ) as exc:
                db.session.rollback()
                flash(str(exc), "danger")
            except Exception:
                db.session.rollback()
                current_app.logger.exception(
                    "California Rules correction failed: user_id=%s",
                    user.id,
                )
                flash(
                    "Unable to save California Rules correction.",
                    "danger",
                )

            return redirect(url_for(
                "inventory.edit_user", user_id=user.id
            ))

        if action in {"payroll_correct", "payroll_cancel"}:
            if not pay_allowed:
                abort(403)

            from datetime import datetime
            from sqlalchemy.exc import IntegrityError

            try:
                kind = request.form.get("record_type")
                if kind not in {"rate", "status"}:
                    raise ValueError("Invalid record type")

                model = (
                    EmployeePayRate if kind == "rate"
                    else EmployeePayrollStatus
                )
                record_id = int(
                    request.form.get("record_id") or "0"
                )
                reason = (
                    request.form.get("reason") or ""
                ).strip()

                if not 5 <= len(reason) <= 1000:
                    raise ValueError(
                        "Correction reason must contain "
                        "5 to 1000 characters"
                    )

                # Serialize corrections for this employee on SQLite.
                # The row is re-read before the write.
                record = model.query.filter_by(
                    id=record_id,
                    user_id=user.id,
                ).first()

                if record is None:
                    raise ValueError("Record not found")
                if record.cancelled_at is not None:
                    raise ValueError(
                        "Record was already corrected or cancelled"
                    )

                # WCCR_PAYROLL_SAFETY_V10C8C4
                # Optimistic check; database active-date index
                # remains the final uniqueness guarantee.
                if model.query.filter(
                    model.id == record.id,
                    model.user_id == user.id,
                    model.cancelled_at.is_(None),
                ).first() is None:
                    raise ValueError("Record is no longer active")

                today = date.today()
                now = datetime.utcnow()

                if action == "payroll_cancel":
                    if record.effective_date <= today:
                        raise ValueError(
                            "Only future records can be cancelled"
                        )

                    # Do not cancel a rate needed by a scheduled
                    # Payroll ON entry without a replacement.
                    if kind == "rate":
                        other_rates = [
                            r for r in pay_history
                            if r.cancelled_at is None
                            and r.id != record.id
                        ]
                        future_on = [
                            s for s in status_history
                            if s.cancelled_at is None
                            and s.enabled
                            and s.effective_date >= today
                        ]
                        for status in future_on:
                            if (
                                status.effective_date
                                >= record.effective_date
                                and not any(
                                    r.effective_date
                                    <= status.effective_date
                                    for r in other_rates
                                )
                            ):
                                raise ValueError(
                                    "This rate is needed by a "
                                    "scheduled Payroll ON status. "
                                    "Correct the rate instead."
                                )

                    record.cancelled_at = now
                    record.cancelled_by_id = current_user.id
                    record.cancellation_reason = reason
                    message = "Scheduled change cancelled."

                else:
                    effective = date.fromisoformat(
                        request.form.get("corrected_date") or ""
                    )

                    # One active value per effective date.
                    conflict = model.query.filter(
                        model.user_id == user.id,
                        model.effective_date == effective,
                        model.id != record.id,
                        model.cancelled_at.is_(None),
                    ).first()
                    if conflict:
                        raise ValueError(
                            "Another active entry already uses "
                            "this Effective Date"
                        )

                    if kind == "status":
                        raw = request.form.get(
                            "corrected_enabled"
                        )
                        if raw not in {"0", "1"}:
                            raise ValueError(
                                "Choose Payroll ON or OFF"
                            )
                        enabled_value = raw == "1"

                        if enabled_value:
                            rates = [
                                r for r in pay_history
                                if r.cancelled_at is None
                                and r.effective_date <= effective
                            ]
                            if not rates:
                                raise ValueError(
                                    "Cannot enable Payroll without "
                                    "an effective pay rate"
                                )

                        new_record = EmployeePayrollStatus(
                            user_id=user.id,
                            enabled=enabled_value,
                            effective_date=effective,
                            created_by_id=current_user.id,
                            corrects_id=record.id,
                            correction_reason=reason,
                        )
                    else:
                        from decimal import Decimal
                        pay_type = request.form.get(
                            "corrected_pay_type"
                        )
                        classification = request.form.get(
                            "corrected_classification"
                        )
                        frequency = request.form.get(
                            "corrected_frequency"
                        ) or None
                        amount = Decimal(
                            request.form.get(
                                "corrected_amount"
                            ) or ""
                        )

                        if pay_type not in {"hourly", "salary"}:
                            raise ValueError("Invalid Pay Type")
                        if classification not in {
                            "exempt", "non_exempt"
                        }:
                            raise ValueError(
                                "Invalid classification"
                            )
                        if pay_type == "hourly":
                            frequency = None
                        elif frequency not in {
                            "weekly", "biweekly",
                            "semimonthly", "monthly", "annual"
                        }:
                            raise ValueError(
                                "Invalid Salary Frequency"
                            )

                        if (
                            not amount.is_finite()
                            or amount <= 0
                            or amount > Decimal("9999999999.99")
                            or amount != amount.quantize(
                                Decimal("0.01")
                            )
                        ):
                            raise ValueError(
                                "Invalid pay amount"
                            )

                        new_record = EmployeePayRate(
                            user_id=user.id,
                            pay_type=pay_type,
                            classification=classification,
                            amount=amount,
                            salary_frequency=frequency,
                            effective_date=effective,
                            created_by_id=current_user.id,
                            corrects_id=record.id,
                            correction_reason=reason,
                        )

                    record.cancelled_at = now
                    record.cancelled_by_id = current_user.id
                    record.cancellation_reason = (
                        "Superseded by correction: " + reason
                    )
                    # WCCR_PAYROLL_SAFETY_V10C8C4
                    # Release the active-date unique slot first.
                    db.session.flush()
                    db.session.add(new_record)
                    message = (
                        "Correction saved. Review any affected "
                        "previously approved payroll periods."
                    )

                db.session.commit()
                flash(message, "success")

            except (
                ValueError, ArithmeticError,
                InvalidOperation, IntegrityError
            ) as exc:
                db.session.rollback()
                flash(str(exc), "danger")
            except Exception:
                db.session.rollback()
                current_app.logger.exception(
                    "Payroll correction failed: user_id=%s",
                    user.id,
                )
                flash(
                    "Unable to save Payroll correction.",
                    "danger",
                )

            return redirect(url_for(
                "inventory.edit_user", user_id=user.id
            ))

        if request.form.get("form_action") != "employee_settings":
            abort(400)

        # Every editable field is independently permission-checked.
        # Payroll-only delegation cannot modify username or role.
        try:
            changed = False

            if can_edit_user_settings:
                new_username = (
                    request.form.get("username") or ""
                ).strip()
                new_role = (
                    request.form.get("role") or ""
                ).strip().lower()

                if not new_username:
                    raise ValueError("Username is required")

                duplicate = (
                    db.session.query(User.id)
                    .filter(
                        func.lower(User.username)
                        == new_username.lower(),
                        User.id != user.id,
                    )
                    .first()
                )
                if duplicate:
                    raise ValueError("Username already exists")

                allowed_roles = {
                    value for value, caption in role_options
                }
                if new_role not in allowed_roles:
                    raise ValueError("Invalid role")

                if new_role != target_role and not change_role_allowed:
                    raise ValueError(
                        "Change User Roles permission is required"
                    )

                if user.username != new_username:
                    user.username = new_username
                    changed = True

                # WCCR_LEGACY_ROLE_WRITE_BLOCK_V1
                if new_role != target_role:
                    raise ValueError(
                        "Use the dedicated role assignment control."
                    )

            # WCCR_AUTO_LUNCH_SETTING_V1
            # Auto Lunch is independently permission-checked.
            # Missing field does not silently turn the setting OFF.
            if pay_allowed and "employee_auto_lunch_enabled" in request.form:
                values = request.form.getlist(
                    "employee_auto_lunch_enabled"
                )
                if values not in (["0"], ["0", "1"]):
                    raise ValueError("Invalid Auto Lunch setting")

                new_auto_lunch = values[-1] == "1"

                if bool(user.employee_auto_lunch_enabled) != new_auto_lunch:
                    user.employee_auto_lunch_enabled = new_auto_lunch
                    changed = True

            if pay_allowed:
                enabled = (
                    request.form.get("payroll_enabled") == "1"
                )
                classification = (
                    "exempt"
                    if request.form.get("classification") == "exempt"
                    else "non_exempt"
                )

                raw_class = request.form.get("classification")
                if raw_class not in {"exempt", "non_exempt"}:
                    raise ValueError("Invalid classification")

                effective_text = (
                    request.form.get("effective_date") or ""
                ).strip()
                effective = date.fromisoformat(effective_text)

                if effective < date.today():
                    raise ValueError(
                        "Effective Date cannot be in the past"
                    )

                pay_type = (
                    request.form.get("pay_type") or ""
                ).strip()
                amount_text = (
                    request.form.get("pay_amount") or ""
                ).strip()
                frequency = (
                    request.form.get("salary_frequency") or ""
                ).strip()

                if pay_type not in {"hourly", "salary"}:
                    raise ValueError("Invalid Pay Type")

                if pay_type == "hourly":
                    frequency = None
                elif frequency not in {
                    "weekly", "biweekly", "semimonthly",
                    "monthly", "annual"
                }:
                    raise ValueError("Invalid Salary Frequency")

                amount = None
                if amount_text:
                    amount = Decimal(amount_text)
                    if (
                        not amount.is_finite()
                        or amount <= 0
                        or amount > Decimal("9999999999.99")
                        or amount != amount.quantize(
                            Decimal("0.01")
                        )
                    ):
                        raise ValueError(
                            "Pay amount must be positive "
                            "with at most two decimals"
                        )

                # WCCR_PAYROLL_RULES_V10C6
                # Payroll status is independent of pay-rate history.
                # A disabled employee may have no rate.
                rate_changed = False

                if latest_pay:
                    if amount is None:
                        if enabled:
                            raise ValueError(
                                "Pay amount is required while "
                                "enabling Payroll"
                            )
                        # No amount submitted while disabled:
                        # preserve the existing rate unchanged.
                        rate_changed = False
                    else:
                        rate_changed = any((
                            latest_pay.pay_type != pay_type,
                            latest_pay.classification != classification,
                            Decimal(latest_pay.amount) != amount,
                            latest_pay.salary_frequency != frequency,
                        ))
                elif amount is not None:
                    rate_changed = True

                status_changed = (
                    latest_status is None and enabled
                ) or (
                    latest_status is not None
                    and bool(latest_status.enabled) != enabled
                )

                if enabled and not latest_pay and not rate_changed:
                    raise ValueError(
                        "Set a pay rate before enabling Payroll"
                    )

                if rate_changed:
                    if (
                        latest_pay
                        and effective <= latest_pay.effective_date
                    ):
                        raise ValueError(
                            "Rate Effective Date must be later "
                            "than the latest saved rate"
                        )
                    db.session.add(EmployeePayRate(
                        user_id=user.id,
                        pay_type=pay_type,
                        classification=classification,
                        amount=amount,
                        salary_frequency=frequency,
                        effective_date=effective,
                        created_by_id=current_user.id,
                    ))
                    changed = True

                if status_changed:
                    # WCCR_PAYROLL_V10C7B
                    # A future scheduled status cannot be silently
                    # contradicted by another status entry.
                    if (
                        latest_status is not None
                        and latest_status.effective_date > date.today()
                        and bool(latest_status.enabled) != enabled
                        and request.form.get(
                            "confirm_future_status"
                        ) != "1"
                    ):
                        raise ValueError(
                            "A future Payroll status is already "
                            "scheduled. Confirm the new status "
                            "change before saving."
                        )

                    if (
                        latest_status
                        and effective <= latest_status.effective_date
                    ):
                        raise ValueError(
                            "Payroll Status Effective Date must "
                            "be later than the latest status change"
                        )

                    # A future enable date requires a rate effective
                    # on or before that date.
                    if enabled:
                        valid_rate = (
                            rate_changed
                            or (
                                latest_pay is not None
                                and latest_pay.effective_date
                                <= effective
                            )
                        )
                        if not valid_rate:
                            raise ValueError(
                                "No pay rate is effective "
                                "on the Payroll enable date"
                            )

                    db.session.add(EmployeePayrollStatus(
                        user_id=user.id,
                        enabled=enabled,
                        effective_date=effective,
                        created_by_id=current_user.id,
                    ))
                    changed = True

            # WCCR_CA_RULES_V1B3: same transaction as Payroll
            if pay_allowed:
                # WCCR_CA_RULES_V1B3_1:
                # Do not interpret missing CA form fields as changes.
                ca_fields = (
                    "ca_wage_order",
                    "ca_first_meal_waiver",
                    "ca_second_meal_waiver",
                    "ca_notes",
                )
                present = [
                    key in request.form for key in ca_fields
                ]
                if any(present) and not all(present):
                    raise ValueError(
                        "California Rules form is incomplete. "
                        "Reload the page and try again."
                    )

                if not any(present):
                    ca_wage = ""
                    ca_first = "none"
                    ca_second = "none"
                    ca_notes = ""
                else:
                    ca_wage = (
                        request.form.get("ca_wage_order") or ""
                    ).strip()
                    ca_first = (
                        request.form.get("ca_first_meal_waiver") or ""
                    ).strip()
                    ca_second = (
                        request.form.get("ca_second_meal_waiver") or ""
                    ).strip()
                    ca_notes = (
                        request.form.get("ca_notes") or ""
                    ).strip()

                allowed_waivers = {
                    "none",
                    "documented_pending_review",
                    "verified_by_authorized_reviewer",
                }

                if ca_wage and ca_wage not in {
                    str(n) for n in range(1, 18)
                }:
                    raise ValueError("Invalid California Wage Order")

                if (
                    ca_first not in allowed_waivers
                    or ca_second not in allowed_waivers
                ):
                    raise ValueError("Invalid meal waiver status")

                if len(ca_notes) > 1000:
                    raise ValueError(
                        "California Rules notes exceed 1000 characters"
                    )

                if not ca_wage and (
                    ca_first != "none"
                    or ca_second != "none"
                    or ca_notes
                ):
                    raise ValueError(
                        "Select a Wage Order before configuring "
                        "California meal waiver records"
                    )

                # WCCR_CA_RULES_V1B4_SAFE_CLEAR
                # Never silently ignore clearing an existing rule.
                if (
                    all(present)
                    and not ca_wage
                    and latest_ca is not None
                ):
                    raise ValueError(
                        "California Wage Order is already saved. "
                        "To remove or correct it, use an authorized "
                        "history correction. Existing history is "
                        "preserved."
                    )

                if all(present) and ca_wage:
                    ca_values = {
                        "effective_date": effective.isoformat(),
                        "wage_order": ca_wage,
                        "first_meal_waiver": ca_first,
                        "second_meal_waiver": ca_second,
                        "notes": ca_notes,
                    }
                    # Existing V1A validator: fail closed on error.
                    ca_validation = validate_rules(ca_values)
                    if ca_validation is False:
                        raise ValueError(
                            "California Rules validation failed"
                        )

                    ca_changed = (
                        latest_ca is None
                        or latest_ca.wage_order != ca_wage
                        or latest_ca.first_meal_waiver != ca_first
                        or latest_ca.second_meal_waiver != ca_second
                        or (latest_ca.notes or "") != ca_notes
                    )

                    if ca_changed:
                        if (
                            latest_ca is not None
                            and effective <= latest_ca.effective_date
                        ):
                            raise ValueError(
                                "California Rules Effective Date "
                                "must be later than the latest rule"
                            )

                        conflict = (
                            EmployeeCaliforniaPayrollRule.query
                            .filter_by(
                                user_id=user.id,
                                effective_date=effective,
                                cancelled_at=None,
                            )
                            .first()
                        )
                        if conflict:
                            raise ValueError(
                                "California Rules already exist "
                                "for this Effective Date"
                            )

                        db.session.add(
                            EmployeeCaliforniaPayrollRule(
                                user_id=user.id,
                                effective_date=effective,
                                wage_order=ca_wage,
                                first_meal_waiver=ca_first,
                                second_meal_waiver=ca_second,
                                notes=ca_notes,
                                created_by_id=current_user.id,
                            )
                        )
                        changed = True

            if changed:
                db.session.commit()
                flash("Employee Settings saved.", "success")
            else:
                flash("No changes to save.", "info")

        except (
            ValueError,
            InvalidOperation,
            CaliforniaRulesError,
        ) as exc:
            db.session.rollback()
            flash(str(exc), "danger")
        except Exception:
            db.session.rollback()
            current_app.logger.exception(
                "Employee Settings save failed: user_id=%s",
                user.id,
            )
            flash("Unable to save Employee Settings.", "danger")

        return redirect(url_for(
            "inventory.edit_user", user_id=user.id
        ))

    suggested_date = date.today()
    if latest_pay and latest_pay.effective_date >= suggested_date:
        suggested_date = (
            latest_pay.effective_date + timedelta(days=1)
        )
    if (
        latest_status
        and latest_status.effective_date >= suggested_date
    ):
        suggested_date = (
            latest_status.effective_date + timedelta(days=1)
        )

    author_ids = {
        uid
        for item in pay_history + status_history + ca_history
        for uid in (item.created_by_id, item.cancelled_by_id)
        if uid is not None
    }
    authors = {}
    if author_ids:
        authors = {
            item.id: item.username
            for item in User.query.filter(
                User.id.in_(author_ids)
            ).all()
        }


    # WCCR_PAYROLL_UX_V10C5
    current_status = next(
        (
            entry for entry in active_status_history
            if entry.effective_date <= date.today()
        ),
        None,
    )
    current_payroll_enabled = (
        bool(current_status.enabled)
        if current_status else False
    )

    return render_template(
        "edit_user.html",
        wccr_payroll_csrf=_pay_csrf_token,
        user=user,
        role_options=role_options,
        change_role_allowed=change_role_allowed,
        can_edit_user_settings=can_edit_user_settings,
        pay_allowed=pay_allowed,
        pay_history=pay_history,
        status_history=status_history,
        latest_pay=latest_pay,
        latest_status=latest_status,
        payroll_enabled=payroll_enabled,
        current_payroll_enabled=current_payroll_enabled,
        payroll_today_date=date.today(),
        payroll_effective_date=suggested_date.isoformat(),
        payroll_authors=authors,
        ca_history=ca_history,
        latest_ca=latest_ca,
    )

@inventory_bp.route('/users/change_password/<int:user_id>', methods=['GET', 'POST'])
@login_required
def change_password(user_id):
    from flask import request, flash, redirect, url_for, render_template, jsonify
    from flask_login import current_user
    from werkzeug.security import generate_password_hash
    from extensions import db
    from models import User

    user = User.query.get_or_404(user_id)
    # WCCR_PRIMARY_ACCOUNT_GUARD_V1
    from flask import abort as _guard_abort
    from services.primary_account_guard_v1 import account_allowed
    if not account_allowed(current_user, user, 'password'):
        _guard_abort(403)

    role = (current_user.role or '').lower()
    is_self = current_user.id == user_id

    # superadmin â†’ Ð»ÑŽÐ±Ð¾Ð¹
    # admin â†’ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ user Ð¸ ÑÐµÐ±Ñ
    # Ð¾ÑÑ‚Ð°Ð»ÑŒÐ½Ñ‹Ðµ â†’ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÑÐµÐ±Ñ
    if role == 'admin':
        if (user.role or '').lower() not in ('user', 'delivery') and not is_self:
            # not allowed
            if request.headers.get('X-Requested-With') == 'fetch':
                return jsonify({"ok": False, "error": "Access denied"}), 403
            flash("Admins can only change passwords for User or Delivery accounts, or themselves.", "danger")
            return redirect(url_for('inventory.dashboard'))

    elif role != 'superadmin' and not is_self:
        if request.headers.get('X-Requested-With') == 'fetch':
            return jsonify({"ok": False, "error": "Access denied"}), 403
        flash("Access denied", "danger")
        return redirect(url_for('inventory.dashboard'))

    if request.method == 'POST':
        # security check for self-change (non-superadmin must enter current password)
        if is_self and role != 'superadmin':
            current_password = (request.form.get('current_password') or '').strip()
            if not current_password or not user.check_password(current_password):
                if request.headers.get('X-Requested-With') == 'fetch':
                    return jsonify({"ok": False, "error": "Current password is incorrect."}), 400
                flash("Current password is incorrect.", "danger")
                return redirect(url_for('inventory.change_password', user_id=user_id))

        new_password = (request.form.get('password') or '').strip()
        confirm_password = (request.form.get('confirm_password') or '').strip()

        if not new_password:
            if request.headers.get('X-Requested-With') == 'fetch':
                return jsonify({"ok": False, "error": "New password cannot be empty."}), 400
            flash("New password cannot be empty.", "danger")
            return redirect(url_for('inventory.change_password', user_id=user_id))

        if new_password != confirm_password:
            if request.headers.get('X-Requested-With') == 'fetch':
                return jsonify({"ok": False, "error": "Passwords do not match."}), 400
            flash("Passwords do not match.", "danger")
            return redirect(url_for('inventory.change_password', user_id=user_id))

        user.password_hash = generate_password_hash(new_password)
        db.session.commit()

        # ÐµÑÐ»Ð¸ ÑÑ‚Ð¾ fetch-Ð·Ð°Ð¿Ñ€Ð¾Ñ Ð¸Ð· Ð¼Ð¾Ð´Ð°Ð»ÐºÐ¸ -> Ð²ÐµÑ€Ð½Ñ‘Ð¼ json (Ð±ÐµÐ· redirect)
        if request.headers.get('X-Requested-With') == 'fetch':
            return jsonify({"ok": True})

        # Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ð¹ ÑÑ†ÐµÐ½Ð°Ñ€Ð¸Ð¹ (ÑŽÐ·ÐµÑ€ ÑÐ°Ð¼ Ð·Ð°ÑˆÑ‘Ð» Ð½Ð° ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñƒ ÑÐ¼ÐµÐ½Ñ‹ Ð¿Ð°Ñ€Ð¾Ð»Ñ)
        flash("Password changed successfully", "success")
        if role == 'superadmin':
            return redirect(url_for('inventory.users'))
        else:
            return redirect(url_for('inventory.dashboard'))

    # GET (Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ð¹ Ñ€ÐµÐ¶Ð¸Ð¼, Ð½Ðµ Ñ‡ÐµÑ€ÐµÐ· Ð¼Ð¾Ð´Ð°Ð»ÐºÑƒ)
    need_current = is_self and role != 'superadmin'
    return render_template('change_password.html', user=user, need_current=need_current)

@inventory_bp.route('/users/delete/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    user = User.query.get_or_404(user_id)
    # WCCR_PRIMARY_ACCOUNT_GUARD_V1
    from flask import abort as _guard_abort
    from services.primary_account_guard_v1 import account_allowed
    if not account_allowed(current_user, user, 'delete'):
        _guard_abort(403)

    actor_role = (current_user.role or "").strip().lower()

    # Only ADMIN / SUPERADMIN may enter user administration.
    if actor_role not in {ROLE_ADMIN, ROLE_SUPERADMIN}:
        flash("Access denied", "danger")
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.users.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Manage Users access is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.dashboard"))

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.users.delete",
        default_allowed=(
            actor_role == ROLE_SUPERADMIN
        ),
    ):
        flash(
            "Access denied: Delete Users is disabled.",
            "danger",
        )
        return redirect(url_for("inventory.users"))

    # Nobody may delete their own account.
    if user.id == current_user.id:
        flash("You cannot delete yourself!", "danger")
        return redirect(url_for("inventory.users"))

    target_role = (user.role or "").strip().lower()

    # ADMIN with explicit DELETE may delete operational users only.
    # ADMIN cannot delete ADMIN, MANAGER, ACCOUNTING or SUPERADMIN.
    if (
        actor_role != ROLE_SUPERADMIN
        and target_role not in {
            ROLE_TECHNICIAN,
            ROLE_USER, "delivery",
            ROLE_VIEWER,
        }
    ):
        flash(
            "Access denied: Admin cannot delete this user role.",
            "danger",
        )
        return redirect(url_for("inventory.users"))

    db.session.delete(user)
    db.session.commit()
    flash("User deleted successfully", "success")
    return redirect(url_for("inventory.users"))


@inventory_bp.route('/clear_issued_records')
@login_required
def clear_issued_records():
    # WCCR ISSUE SAFETY V1: destructive legacy endpoint disabled.
    current_app.logger.warning(
        "WCCR blocked destructive issue-history endpoint: clear_issued_records user_id=%s",
        getattr(current_user, "id", None),
    )
    flash("This legacy deletion action is disabled to protect inventory history.", "warning")
    return redirect(url_for("inventory.dashboard"))

@inventory_bp.route('/update_part/<int:part_id>', methods=['POST'])
@login_required
def update_part_field(part_id):
    # ERP ACCESS PATCH 04A-V2 STEP 2 - INVENTORY ACTION
    legacy_superadmin_allowed = (
        (getattr(current_user, "role", "") or "").lower()
        == "superadmin"
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.part_edit",
        default_allowed=legacy_superadmin_allowed,
    ):
        abort(
            403,
            description="Access denied: Edit Part permission is disabled.",
        )

    part = Part.query.get_or_404(part_id)

    quantity = request.form.get('quantity')
    unit_cost = request.form.get('unit_cost')

    if quantity is not None:
        try:
            part.quantity = int(quantity)
        except ValueError:
            flash("Invalid quantity value", "danger")
            return redirect(url_for('inventory.dashboard'))

    if unit_cost is not None:
        try:
            part.unit_cost = float(unit_cost)
        except ValueError:
            flash("Invalid unit cost value", "danger")
            return redirect(url_for('inventory.dashboard'))

    db.session.commit()
    flash("Part updated successfully.", "success")
    return redirect(url_for('inventory.dashboard'))

@inventory_bp.route('/delete/<int:part_id>', methods=['POST'])
@login_required
def delete_part(part_id):
    # ERP ACCESS PATCH 04A-V2 STEP 2 - INVENTORY ACTION
    legacy_superadmin_allowed = (
        (getattr(current_user, "role", "") or "").lower()
        == "superadmin"
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.part_delete",
        default_allowed=legacy_superadmin_allowed,
    ):
        abort(
            403,
            description="Access denied: Delete Part permission is disabled.",
        )

    part = Part.query.get_or_404(part_id)

    # 1) ÐŸÑ€Ð¾Ð²ÐµÑ€ÑÐµÐ¼, Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ð»Ð°ÑÑŒ Ð»Ð¸ Ð´ÐµÑ‚Ð°Ð»ÑŒ Ð² Ð²Ñ‹Ð´Ð°Ñ‡Ð°Ñ…
    issued_count = IssuedPartRecord.query.filter_by(part_id=part.id).count()
    if issued_count:
        flash(
            f'Cannot delete part {part.part_number}: '
            f'it is referenced in {issued_count} issued record(s). '
            f'Set quantity to 0 or mark it as inactive instead.',
            'danger'
        )
        # Ð’ÐµÑ€Ð½Ñ‘Ð¼ÑÑ Ð½Ð° Ð´Ð°ÑˆÐ±Ð¾Ñ€Ð´ Ñ Ð¿Ð¾Ð¸ÑÐºÐ¾Ð¼ Ð¿Ð¾ ÑÑ‚Ð¾Ð¹ Ð´ÐµÑ‚Ð°Ð»Ð¸
        return redirect(url_for('inventory.dashboard', search=part.part_number))

    # 2) ÐŸÑ‹Ñ‚Ð°ÐµÐ¼ÑÑ ÑƒÐ´Ð°Ð»Ð¸Ñ‚ÑŒ (Ð½Ð° ÑÐ»ÑƒÑ‡Ð°Ð¹ Ð´Ñ€ÑƒÐ³Ð¸Ñ… ÑÐ²ÑÐ·ÐµÐ¹ â€“ Ð¿Ð¾Ð´ÑÑ‚Ñ€Ð°Ñ…ÑƒÐµÐ¼ÑÑ try/except)
    try:
        db.session.delete(part)
        db.session.commit()
        flash(f'Part {part.part_number} deleted.', 'success')
    except IntegrityError as e:
        db.session.rollback()
        flash(
            'Cannot delete this part because it is still referenced in other '
            'receiving / stock / return records. '
            'Please clear those references first.',
            'danger'
        )

    return redirect(url_for('inventory.dashboard'))

@inventory_bp.route('/edit/<int:part_id>', methods=['GET', 'POST'])
@login_required
def edit_part(part_id):
    # ERP ACCESS PATCH 04A-V2 STEP 2 - INVENTORY ACTION
    legacy_superadmin_allowed = (
        (getattr(current_user, "role", "") or "").lower()
        == "superadmin"
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.part_edit",
        default_allowed=legacy_superadmin_allowed,
    ):
        abort(
            403,
            description="Access denied: Edit Part permission is disabled.",
        )

    part = Part.query.get_or_404(part_id)

    if request.method == 'POST':
        part.name = request.form['name'].strip().upper()
        part.part_number = request.form['part_number'].strip().upper()
        try:
            part.quantity = int(request.form['quantity'])
            part.unit_cost = float(request.form['unit_cost'])
        except ValueError:
            flash("Invalid quantity or unit cost", "danger")
            return redirect(url_for('inventory.edit_part', part_id=part_id))

        part.location = request.form['location'].strip().upper()

        db.session.commit()
        flash("Part updated successfully.", "success")
        return redirect(url_for('inventory.dashboard'))

    return render_template('edit_part.html', part=part)


@inventory_bp.route('/reports/delete/<int:record_id>', methods=['POST'])
@login_required
def delete_report_record(record_id):
    # WCCR ISSUE SAFETY V1: destructive legacy endpoint disabled.
    current_app.logger.warning(
        "WCCR blocked destructive issue-history endpoint: delete_report_record user_id=%s",
        getattr(current_user, "id", None),
    )
    flash("This legacy deletion action is disabled to protect inventory history.", "warning")
    return redirect(url_for("inventory.reports"))

@inventory_bp.route('/clear_parts')
@login_required
def clear_parts():
    if current_user.role != 'superadmin':
        flash('Only superadmin can clear parts.', 'danger')
        return redirect(url_for('inventory.dashboard'))

    from models import Part
    from extensions import db

    Part.query.delete()
    db.session.commit()
    flash('All parts cleared.', 'success')
    return redirect(url_for('inventory.dashboard'))

@inventory_bp.route('/compare_cart')
def compare_cart():
    try:
        flash("ðŸ” Collecting Marcone cart...", "info")
        items = get_marcone_items()

        flash("ðŸ“¦ Comparing with inventory...", "info")
        result = check_cart_items(items)

        filepath = os.path.join(UPLOAD_DIR, "marcone_inventory_report.docx")
        export_to_docx(result, filename=filepath)

        flash("âœ… Marcone report generated! Click below to download.", "success")
        return redirect(url_for("inventory.dashboard"))

    except Exception as e:
        flash(f"âŒ Error (Marcone): {str(e)}", "danger")
        return redirect(url_for("inventory.dashboard"))

# @inventory_bp.route('/download_marcone_report')
# def download_marcone_report():
#     filepath = os.path.join(UPLOAD_DIR, "marcone_inventory_report.docx")
#     if os.path.exists(filepath):
#         return send_file(filepath, as_attachment=True)
#     flash("âŒ Marcone report not found!", "danger")
#     return redirect(url_for("inventory.dashboard"))


@inventory_bp.route('/compare_reliable')
def compare_reliable():
    try:
        flash("ðŸ” Collecting Reliable cart...", "info")
        items = get_reliable_items()

        flash("ðŸ“¦ Comparing with inventory...", "info")
        result = check_cart_items(items)

        filepath = os.path.join(UPLOAD_DIR, "reliable_inventory_report.docx")
        export_to_docx(result, filename=filepath)

        flash("âœ… Reliable report generated! Click below to download.", "success")
        return redirect(url_for("inventory.dashboard"))

    except Exception as e:
        flash(f"âŒ Error (Reliable): {str(e)}", "danger")
        return redirect(url_for("inventory.dashboard"))

# @inventory_bp.route('/download_reliable_report')
# def download_reliable_report():
#     filepath = os.path.join(UPLOAD_DIR, "reliable_inventory_report.docx")
#     if os.path.exists(filepath):
#         return send_file(filepath, as_attachment=True)
#     flash("âŒ Reliable report not found!", "danger")
#     return redirect(url_for("inventory.dashboard"))

@inventory_bp.route('/download_marcone_report')
@login_required
def download_marcone_report():
    from compare_cart.run_compare import get_marcone_items, check_cart_items, export_to_docx

    filepath = os.path.join(UPLOAD_DIR, "marcone_inventory_report.docx")

    # 1. ÐŸÐ¾Ð»ÑƒÑ‡Ð°ÐµÐ¼ Ð´Ð°Ð½Ð½Ñ‹Ðµ Ð¸Ð· ÐºÐ¾Ñ€Ð·Ð¸Ð½Ñ‹ Marcone
    items = get_marcone_items()

    # 2. Ð¡Ñ€Ð°Ð²Ð½Ð¸Ð²Ð°ÐµÐ¼ Ñ Ð±Ð°Ð·Ð¾Ð¹ Ð´Ð°Ð½Ð½Ñ‹Ñ…
    result = check_cart_items(items)

    # 3. Ð“ÐµÐ½ÐµÑ€Ð¸Ñ€ÑƒÐµÐ¼ Ð½Ð¾Ð²Ñ‹Ð¹ Ð¾Ñ‚Ñ‡ÐµÑ‚
    export_to_docx(result, filename=filepath)

    # 4. ÐžÑ‚Ð´Ð°ÐµÐ¼ Ñ„Ð°Ð¹Ð» Ð¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÐµÐ»ÑŽ
    if os.path.exists(filepath):
        @after_this_request
        def remove_file(response):
            try:
                os.remove(filepath)
            except Exception as e:
                print(f"Failed to delete file: {e}")
            return response

        return send_file(filepath, as_attachment=True)

    flash("âŒ Marcone report generation failed!", "danger")
    return redirect(url_for("inventory.dashboard"))


@inventory_bp.route('/download_reliable_report')
@login_required
def download_reliable_report():
    from compare_cart.run_compare_reliable import get_reliable_items, check_cart_items, export_to_docx

    filepath = os.path.join(UPLOAD_DIR, "reliable_inventory_report.docx")

    items = get_reliable_items()
    result = check_cart_items(items)
    export_to_docx(result, filename=filepath)

    if os.path.exists(filepath):
        @after_this_request
        def remove_file(response):
            try:
                os.remove(filepath)
            except Exception as e:
                print(f"Failed to delete file: {e}")
            return response

        return send_file(filepath, as_attachment=True)

    flash("âŒ Reliable report generation failed!", "danger")
    return redirect(url_for("inventory.dashboard"))

from collections import defaultdict
import re

from collections import defaultdict
import re

# units[0][rows][12][field]
_rows_re = re.compile(r"^units\[(\d+)\]\[rows\]\[(\d+)\]\[([^\]]+)\]$")
# rows[12][field]
_rows_flat_re = re.compile(r"^rows\[(\d+)\]\[([^\]]+)\]$")


def parse_preview_rows_relaxed(form):
    """
    Ð¡Ð¾Ð±Ð¸Ñ€Ð°ÐµÑ‚ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¿Ñ€ÐµÐ²ÑŒÑŽ Ð¸Ð· request.form.
    Ð£Ð¼ÐµÐµÑ‚ Ñ€Ð°Ð·Ð½Ñ‹Ðµ Ð½Ð°Ð·Ð²Ð°Ð½Ð¸Ñ Ð¿Ð¾Ð»ÐµÐ¹ (base/adj/qty), Ñ‡Ñ‚Ð¾Ð±Ñ‹ BASE Ð½Ðµ Ñ‚ÐµÑ€ÑÐ»ÑÑ.

    Output:
      [{"part_number","part_name","quantity","unit_cost_base","unit_cost","location","supplier"}]
    """
    buckets = defaultdict(dict)

    # 1) units[0][rows][i][field]
    for key, val in form.items():
        m = _rows_re.match(key)
        if m:
            _unit_idx, row_idx, field = m.groups()
            buckets[int(row_idx)][field] = (val or "").strip()

    # 2) rows[i][field] fallback (Ð½Ðµ Ð·Ð°Ñ‚Ð¸Ñ€Ð°ÐµÐ¼ Ñ‚Ð¾ Ñ‡Ñ‚Ð¾ Ð¿Ñ€Ð¸ÑˆÐ»Ð¾ Ð¸Ð· units[])
    for key, val in form.items():
        m = _rows_flat_re.match(key)
        if m:
            row_idx, field = m.groups()
            if field not in buckets[int(row_idx)] or str(buckets[int(row_idx)][field]).strip() == "":
                buckets[int(row_idx)][field] = (val or "").strip()

    def _first_present(d: dict, keys: list[str]) -> str:
        for k in keys:
            if k in d and str(d.get(k) or "").strip() != "":
                return str(d.get(k) or "").strip()
        return ""

    def _to_int(s: str, default=0) -> int:
        try:
            s = (s or "").replace(",", "").strip()
            if s == "":
                return int(default)
            return int(float(s))
        except Exception:
            return int(default)

    def _to_float(s: str, default=0.0) -> float:
        try:
            s = (s or "").replace("$", "").replace(",", "").strip()
            if s == "":
                return float(default)
            return float(s)
        except Exception:
            return float(default)

    out = []
    for i in sorted(buckets.keys()):
        r = buckets[i]

        pn = _first_present(r, ["part_number", "pn", "part", "sku", "code"]).strip()
        name = _first_present(r, ["part_name", "name", "descr", "description", "title"]).strip()

        qty_raw = _first_present(r, ["quantity", "qty", "count", "on_hand"])
        qty = _to_int(qty_raw, 0)

        base_raw = _first_present(r, ["unit_cost_base", "base_unit_cost", "base_cost", "cost_base", "base"])
        base = _to_float(base_raw, 0.0)

        adj_raw = _first_present(r, ["unit_cost", "adj_cost", "adjusted_cost", "actual_unit_cost", "actual_cost", "cost", "price"])
        adj = _to_float(adj_raw, 0.0)

        # IMPORTANT: ÑÑ€Ð°Ð²Ð½Ð¸Ð²Ð°ÐµÐ¼ Ð¸Ð¼ÐµÐ½Ð½Ð¾ raw-Ð¿ÑƒÑÑ‚Ð¾Ñ‚Ñƒ, Ð° Ð½Ðµ <=0
        if (adj_raw.strip() == "") and (base_raw.strip() != ""):
            adj = base
        if (base_raw.strip() == "") and (adj_raw.strip() != ""):
            base = adj

        # drop only truly empty rows
        if not pn and not name and qty <= 0 and (base_raw.strip() == "") and (adj_raw.strip() == ""):
            continue

        loc_raw = _first_present(r, ["location", "loc", "bin", "shelf", "place"])
        loc = (loc_raw or "").strip().upper() or "MAIN"

        supplier = _first_present(r, ["supplier", "vendor", "provider"]).strip()

        out.append({
            "part_number": pn,
            "part_name": name,
            "quantity": qty,
            "unit_cost_base": float(base),
            "unit_cost": float(adj),
            "location": loc,
            "supplier": supplier,
        })

    return out

from datetime import datetime, date
import os, logging
from sqlalchemy.exc import IntegrityError

@inventory_bp.route("/import-parts", methods=["GET", "POST"], endpoint="import_parts_upload")
def import_parts_upload():
    # ERP ACCESS IMPORT PARTS STEP 1 - BACKEND
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.import_parts",
        default_allowed=True,
    ):
        flash(
            "Access denied: Import Parts is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    import os
    import re
    import logging
    from datetime import datetime, date
    from sqlalchemy.exc import IntegrityError
    # from flask import flash as _flash, request as _request, redirect as _redirect, url_for as _url_for

    # ===== helpers ============================================================
    def _supplier_to_default_location(supplier_hint: str | None) -> str:
        s = (supplier_hint or "").lower()
        # WCCR_KIMBALL_PARSER_V1_INTEGRATION
        if "kimball" in s:
            return "KIMBALL"
        for key, loc in SUPPLIER_LOC_DEFAULTS.items():
            if key in s:
                return loc
        return "MAIN"

    def _pick_field(model, candidates):
        for f in candidates:
            if hasattr(model, f):
                return f
        return None

    def _coerce_norm_df(df):
        import pandas as pd
        if df is None:
            return None
        if isinstance(df, pd.DataFrame):
            return df
        try:
            return pd.DataFrame(df)
        except Exception:
            return None

    def _infer_invoice_number(norm_df, source_file: str, supplier_hint: str | None) -> str:
        import os
        import re

        base = os.path.basename(source_file or "")
        supplier_l = (supplier_hint or "").lower()

        # ---------- 1) ENCOMPASS FROM FILE NAME ----------
        # Examples:
        # I1-257939-0426.pdf  -> 1-257939-0426
        # I12-581599-0426.pdf -> 12-581599-0426
        m_enc_file = re.search(r"I?(\d{1,2}-\d{6}-\d{4})", base, flags=re.I)
        if m_enc_file:
            return m_enc_file.group(1)

        # ---------- 2) AMAZON FROM FILE NAME / GENERIC ----------
        m_amz_file = re.search(r"([0-9]{3}-[0-9]{7}-[0-9]{7})", base)
        if m_amz_file:
            return m_amz_file.group(1)

        # ---------- 3) PDF TEXT ----------
        if str(source_file).lower().endswith(".pdf"):
            text = ""

            try:
                import fitz
                with fitz.open(source_file) as d:
                    for i in range(min(3, d.page_count)):
                        text += d[i].get_text() + "\n"
            except Exception:
                try:
                    from pdfminer.high_level import extract_text
                    text = extract_text(source_file) or ""
                except Exception:
                    text = ""

            if text:
                tl = text.lower()

                # ---------- ENCOMPASS FROM PDF TEXT ----------
                if "encompass" in tl or "encompass" in supplier_l:
                    mm_enc = re.search(r"I?(\d{1,2}-\d{6}-\d{4})", text, flags=re.I)
                    if mm_enc:
                        return mm_enc.group(1)

                # ---------- AMAZON FROM PDF TEXT ----------
                mm_amz = re.search(
                    r"Amazon\.com\s+order\s+number:\s*([0-9]{3}-[0-9]{7}-[0-9]{7})",
                    text,
                    flags=re.I,
                )
                if mm_amz:
                    return mm_amz.group(1)

                mm_final = re.search(
                    r"Final\s+Details\s+for\s+Order\s+#\s*([0-9]{3}-[0-9]{7}-[0-9]{7})",
                    text,
                    flags=re.I,
                )
                if mm_final:
                    return mm_final.group(1)

                # ---------- MARCONE / STANDARD INVOICE (FIXED) ----------
                patterns = [
                    r"(?im)^[^\n\r]*\bInvoice\s*[:#]\s*(\d{6,})\b[^\n\r]*$",
                    r"(?im)^[^\n\r]*\bInvoice\s+No\.?\s*[:#]?\s*(\d{6,})\b[^\n\r]*$",
                    r"(?im)^[^\n\r]*\bInvoice\s+Number\s*[:#]?\s*(\d{6,})\b[^\n\r]*$",
                    r"(?im)^[^\n\r]*\bInv\.?\s*#\s*(\d{6,})\b[^\n\r]*$",
                ]

                for p in patterns:
                    m = re.search(p, text)
                    if m:
                        return m.group(1)

        # ---------- 4) DATAFRAME FALLBACK ----------
        if norm_df is not None:
            for col in ("invoice_no", "invoice", "order_no", "ref", "reference"):
                if col in norm_df.columns:
                    vals = [str(x).strip() for x in norm_df[col].dropna().astype(str).tolist()]
                    vals = [v for v in vals if v and v.lower() not in ("nan", "none", "null")]
                    if vals:
                        from collections import Counter
                        best = Counter(vals).most_common(1)[0][0]

                        mm_enc = re.search(r"I?(\d{1,2}-\d{6}-\d{4})", best, flags=re.I)
                        if mm_enc:
                            return mm_enc.group(1)

                        mm_amz = re.search(r"([0-9]{3}-[0-9]{7}-[0-9]{7})", best)
                        if mm_amz:
                            return mm_amz.group(1)

                        m = re.search(r"\b\d{6,}\b", best.replace(" ", ""))
                        if m:
                            return m.group(0)

                        return best

        # ---------- 5) OLD FALLBACK FROM FILE NAME ----------
        # IMPORTANT: this is last, because otherwise Encompass becomes only 581599.
        m2 = re.findall(r"\d{6,}", base)
        if m2:
            return max(m2, key=len)

        return ""

    def _ensure_norm_columns(df, default_loc: str, saved_path: str):
        import pandas as pd
        import os

        # ÐµÑÐ»Ð¸ ÑÐ¾Ð²ÑÐµÐ¼ Ð½ÐµÑ‡ÐµÐ³Ð¾ â€“ Ð²ÐµÑ€Ð½Ñ‘Ð¼ Ð¿ÑƒÑÑ‚Ð¾Ð¹ df Ñ Ð½ÑƒÐ¶Ð½Ñ‹Ð¼Ð¸ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ°Ð¼Ð¸
        if df is None:
            cols = [
                "part_number", "part_name", "qty", "quantity",
                "unit_cost", "unit_cost_base",
                "location", "row_key", "source_file", "supplier",
                "order_no", "invoice_no", "date",
            ]
            return pd.DataFrame(columns=cols)

        df = df.copy()

        # Ð³Ð°Ñ€Ð°Ð½Ñ‚Ð¸Ñ€ÑƒÐµÐ¼ Ð½Ð°Ð»Ð¸Ñ‡Ð¸Ðµ Ð²ÑÐµÑ… ÐºÐ¾Ð»Ð¾Ð½Ð¾Ðº
        need_cols = [
            "part_number", "part_name", "qty", "quantity",
            "unit_cost", "unit_cost_base",
            "location", "row_key", "source_file", "supplier",
            "order_no", "invoice_no", "date",
        ]
        for c in need_cols:
            if c not in df.columns:
                df[c] = None

        # ----- qty / quantity -----
        qty = pd.to_numeric(df["qty"], errors="coerce")
        quantity = pd.to_numeric(df["quantity"], errors="coerce")

        df.loc[qty.isna() & quantity.notna(), "qty"] = quantity
        df.loc[quantity.isna() & qty.notna(), "quantity"] = qty

        df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0).astype(int)
        df.loc[df["qty"] < 0, "qty"] = 0
        df["quantity"] = df["qty"].astype(int)

        # ----- unit_cost / unit_cost_base -----
        df["unit_cost_base"] = pd.to_numeric(df["unit_cost_base"], errors="coerce")
        df["unit_cost"]      = pd.to_numeric(df["unit_cost"], errors="coerce")

        # Ð³Ð´Ðµ base Ð¿ÑƒÑÑ‚Ð°Ñ, Ð¿Ð¾Ð´ÑÑ‚Ð°Ð²Ð»ÑÐµÐ¼ unit_cost
        mask_no_base = df["unit_cost_base"].isna()
        df.loc[mask_no_base, "unit_cost_base"] = df.loc[mask_no_base, "unit_cost"]

        # ----- source_file -----
        sf_empty = df["source_file"].isna() | (df["source_file"].astype(str).str.strip() == "")
        df.loc[sf_empty, "source_file"] = saved_path

        # ----- location -----
        loc_empty = df["location"].isna() | (df["location"].astype(str).str.strip() == "")
        df.loc[loc_empty, "location"] = (default_loc or "MAIN")
        df["location"] = (
            df["location"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        # ----- Ð½Ð¾Ñ€Ð¼Ð°Ð»Ð¸Ð·Ð°Ñ†Ð¸Ñ ÑÑ‚Ñ€Ð¾ÐºÐ¾Ð²Ñ‹Ñ… Ð¿Ð¾Ð»ÐµÐ¹ (Ð‘Ð•Ð— row_key!) -----
        for col in ("part_number", "part_name", "supplier",
                    "order_no", "invoice_no", "source_file"):
            df[col] = (
                df[col]
                .astype(str)
                .replace({"None": ""})
                .fillna("")
                .str.strip()
            )

        # ===== Ð’Ð¡Ð•Ð“Ð”Ð Ð¿ÐµÑ€ÐµÑÑ‡Ð¸Ñ‚Ñ‹Ð²Ð°ÐµÐ¼ row_key Ð¿Ð¾ Ð½Ð¾Ð²Ð¾Ð¹ ÑÑ…ÐµÐ¼Ðµ =====
        # Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ñ‚ÑŒ ÑÑ‚Ð°Ñ€Ñ‹Ðµ ÐºÐ»ÑŽÑ‡Ð¸ Ð²Ð¸Ð´Ð° "137292700/REL"
        df = df.reset_index(drop=False).rename(columns={"index": "__row_i"})
        file_id = os.path.basename(str(saved_path or ""))

        def _mk_key(row):
            pn = str(row.get("part_number", "")).strip().upper()
            loc = str(row.get("location", "")).strip().upper()
            try:
                qty_local = int(pd.to_numeric(row.get("qty", 0), errors="coerce") or 0)
            except Exception:
                qty_local = 0
            cost_base = row.get("unit_cost_base", None)
            if pd.isna(cost_base):
                cost_base = "NA"
            else:
                try:
                    cost_base = float(cost_base)
                except Exception:
                    cost_base = "NA"
            i = int(row.get("__row_i", 0) or 0)
            return f"{file_id}|{i}|{pn}|{loc}|{qty_local}|{cost_base}"

        try:
            tmp = df.apply(_mk_key, axis=1)

            # tmp Ð´Ð¾Ð»Ð¶ÐµÐ½ Ð±Ñ‹Ñ‚ÑŒ Series (Ð¾Ð´Ð½Ð° ÐºÐ¾Ð»Ð¾Ð½ÐºÐ°). Ð•ÑÐ»Ð¸ DataFrame â€” Ð·Ð½Ð°Ñ‡Ð¸Ñ‚ Ð´Ð¾ÐºÑƒÐ¼ÐµÐ½Ñ‚ Ð½Ðµ Ñ‚Ð¾Ð³Ð¾ Ñ„Ð¾Ñ€Ð¼Ð°Ñ‚Ð°.
            if hasattr(tmp, "columns"):
                # apply Ð²ÐµÑ€Ð½ÑƒÐ» DataFrame -> _mk_key Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ Ð½Ðµ 1 Ð·Ð½Ð°Ñ‡ÐµÐ½Ð¸Ðµ, Ð¸Ð»Ð¸ Ð²Ñ…Ð¾Ð´ Ð½Ðµ Ñ‚Ð¾Ñ‚
                raise ValueError("Unsupported document format (not a receiving invoice).")

            df["row_key"] = tmp.astype(str)

        except Exception as e:
            # ÐŸÐ¾Ð¼ÐµÑ‡Ð°ÐµÐ¼ ÐºÐ°Ðº "Ð½ÐµÐ¿Ð¾Ð´Ð´ÐµÑ€Ð¶Ð¸Ð²Ð°ÐµÐ¼Ñ‹Ð¹ Ð¸Ð¼Ð¿Ð¾Ñ€Ñ‚" Ð²Ð¼ÐµÑÑ‚Ð¾ 500
            df["__import_error__"] = f"Unsupported file type/format for receiving import: {e}"
            return df

        if "__row_i" in df.columns:
            df = df.drop(columns=["__row_i"])

        # ----- Ð²Ñ‹Ð±Ñ€Ð°ÑÑ‹Ð²Ð°ÐµÐ¼ Ð¿Ð¾Ð»Ð½Ð¾ÑÑ‚ÑŒÑŽ Ð¿ÑƒÑÑ‚Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ -----
        drop_mask = (
            (df["part_number"].astype(str).str.strip() == "") &
            (df["part_name"].astype(str).str.strip() == "") &
            (df["qty"] == 0) &
            (df["unit_cost_base"].fillna(0) == 0)
        )
        if drop_mask.any():
            df = df[~drop_mask].copy()

        return df

    def _detect_supplier_from_content(saved_path: str, df_hint):
        """
        ÐŸÑ‹Ñ‚Ð°ÐµÑ‚ÑÑ Ð¾Ð¿Ñ€ÐµÐ´ÐµÐ»Ð¸Ñ‚ÑŒ Ð¿Ð¾ÑÑ‚Ð°Ð²Ñ‰Ð¸ÐºÐ°:
        1) Ð¿Ð¾ Ð¸Ð¼ÐµÐ½Ð¸ Ñ„Ð°Ð¹Ð»Ð°
        2) Ð¿Ð¾ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ°Ð¼ / Ð·Ð½Ð°Ñ‡ÐµÐ½Ð¸ÑÐ¼ df_hint
        3) Ð¿Ð¾ Ñ‚ÐµÐºÑÑ‚Ñƒ PDF:
           - ÑÐ½Ð°Ñ‡Ð°Ð»Ð° fitz (ÐµÑÐ»Ð¸ ÑƒÑÑ‚Ð°Ð½Ð¾Ð²Ð»ÐµÐ½)
           - Ð¿Ð¾Ñ‚Ð¾Ð¼ pdfminer (ÐµÑÐ»Ð¸ ÑƒÑÑ‚Ð°Ð½Ð¾Ð²Ð»ÐµÐ½)
           - ÐµÑÐ»Ð¸ Ð¾Ð±Ð° Ð½ÐµÐ´Ð¾ÑÑ‚ÑƒÐ¿Ð½Ñ‹, Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÐ¼ pdfplumber ÐºÐ°Ðº fallback
        """
        try:
            base = (saved_path or "").lower()
            if "reliable" in base:
                return "Reliable Parts"
            if "marcone" in base or "marcon" in base:
                return "Marcone"
            if "amazon" in base or "order-document" in base:
                return "Amazon"
            if "encompass" in base:
                return "Encompass"

            blob = ""
            # --- 1) df_hint: Ð·Ð°Ð³Ð¾Ð»Ð¾Ð²ÐºÐ¸ + Ð¿ÐµÑ€Ð²Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸
            if df_hint is not None:
                try:
                    blob = " ".join(df_hint.columns.astype(str))
                except Exception:
                    pass
                try:
                    blob += " " + " ".join(
                        [str(x) for x in df_hint.head(30).astype(str).values.ravel()]
                    )
                except Exception:
                    pass

            blob_l = blob.lower()
            if "reliable" in blob_l:
                return "Reliable Parts"
            if "marcone" in blob_l or "marcon" in blob_l:
                return "Marcone"
            if "amazon" in blob_l:
                return "Amazon"
            if "encompass" in blob_l:
                return "Encompass"

            # --- 2) PDF Ñ‚ÐµÐºÑÑ‚
            text = ""
            # 2a. fitz (PyMuPDF), ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ
            try:
                import fitz  # type: ignore
                with fitz.open(saved_path) as d:
                    for i in range(min(3, d.page_count)):
                        text += d[i].get_text() + "\n"
            except Exception:
                # 2b. pdfminer, ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ
                try:
                    from pdfminer.high_level import extract_text  # type: ignore
                    text = extract_text(saved_path) or ""
                except Exception:
                    text = ""

            # 2c. fallback Ñ‡ÐµÑ€ÐµÐ· pdfplumber, ÐµÑÐ»Ð¸ Ñ‚ÐµÐºÑÑ‚ Ð²ÑÑ‘ ÐµÑ‰Ñ‘ Ð¿ÑƒÑÑ‚Ð¾Ð¹
            if not text:
                try:
                    import pdfplumber  # type: ignore
                    with pdfplumber.open(saved_path) as pdf:
                        for page in pdf.pages[:3]:
                            t = page.extract_text() or ""
                            if t:
                                text += t + "\n"
                except Exception:
                    pass

            tl = (text or "").lower()
            if "reliable parts" in tl or "reliable parts inc" in tl or "reliableparts" in tl:
                return "Reliable Parts"
            if "marcone" in tl or "marcone supply" in tl:
                return "Marcone"
            if "amazon.com order number" in tl or "amazon.com" in tl or "amazon" in tl:
                return "Amazon"
            if "encompass" in tl:
                return "Encompass"
        except Exception:
            pass
        return None

    def _merge_locations_stable(old_loc: str | None, new_loc: str | None) -> str:
        out = []
        for raw in (old_loc, new_loc):
            if not raw:
                continue
            for token in str(raw).upper().split("/"):
                t = token.strip()
                if t and t not in out:
                    out.append(t)
        return "/".join(out)

    def _parse_invoice_date_from_form(field_name: str = "invoice_date") -> date:
        raw = (request.form.get(field_name) or "").strip()
        if not raw:
            return date.today()
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(raw, fmt).date()
            except ValueError:
                continue
        return date.today()

    # -------- extra: Ð¿Ñ€Ð¸Ð¼ÐµÐ½Ð¸Ñ‚ÑŒ ÐžÐ”Ð˜Ð Ð ÐÐ— --------------------------------------
    def _apply_extra_to_df_once(df, extra_expenses_float, eps=1e-6):
        import pandas as pd

        df = df.copy()
        df["quantity"] = pd.to_numeric(df.get("quantity"), errors="coerce").fillna(0).astype(int)
        df["unit_cost_base"] = pd.to_numeric(df.get("unit_cost_base"), errors="coerce").fillna(0.0)
        if "unit_cost" not in df.columns:
            df["unit_cost"] = df["unit_cost_base"]
        df["unit_cost"] = pd.to_numeric(df.get("unit_cost"), errors="coerce")

        subtotal_base = float((df["quantity"] * df["unit_cost_base"]).sum() or 0.0)
        current_total = float((df["quantity"] * df["unit_cost"]).sum() or 0.0)
        extra = float(extra_expenses_float or 0.0)
        target_total = subtotal_base + extra

        if abs(current_total - target_total) <= float(eps or 1e-6):
            return df, subtotal_base, target_total

        return _distribute_extra_and_adjust_costs(df, extra)

    def _distribute_extra_and_adjust_costs(df, extra_expenses_float):
        import pandas as pd

        df = df.copy()
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
        df["unit_cost_base"] = pd.to_numeric(df["unit_cost_base"], errors="coerce")

        df["line_base_total"] = df["quantity"] * df["unit_cost_base"]
        subtotal_base = float(df["line_base_total"].sum() or 0.0)

        if subtotal_base > 0 and extra_expenses_float:
            def _adj_cost(row):
                qty = row["quantity"]
                base_cost = row["unit_cost_base"]
                if qty <= 0:
                    return base_cost
                share = (row["line_base_total"] / subtotal_base) if subtotal_base > 0 else 0.0
                extra_for_row = extra_expenses_float * share
                per_item_fee = extra_for_row / qty
                return base_cost + per_item_fee

            df["unit_cost"] = df.apply(_adj_cost, axis=1)
        else:
            df["unit_cost"] = df["unit_cost_base"]

        df["unit_cost"] = df["unit_cost"].astype(float)
        grand_total = subtotal_base + float(extra_expenses_float or 0.0)
        return df, subtotal_base, grand_total

    # ==========================================================================
    enabled = int(current_app.config.get("WCCR_IMPORT_ENABLED", 0))
    dry     = int(current_app.config.get("WCCR_IMPORT_DRY_RUN", 1))

    if request.method == "POST":
        keys = list(request.form.keys())
        flash(
            f"DEBUG: method=POST, keys={keys[:12]}{' ...' if len(keys) > 12 else ''}, "
            f"enabled={enabled}, dry={dry}",
            "info"
        )

    # ===== A) POST Ð¸Ð· Ð¿Ñ€ÐµÐ²ÑŒÑŽ (Save / Apply) ===================================
    if (
        request.method == "POST" and
        (
            ("save" in request.form) or
            ("apply" in request.form) or
            any(k.startswith("units[") or k.startswith("rows[") for k in request.form.keys())
        )
    ):
        saved_path = (request.form.get("saved_path") or "").strip()

        # WCCR AUTO PDF V1.3D - validate original
        _wccr_v13d_pdf = None

        if "apply" in request.form:
            from flask import session as flask_session, abort
            import hashlib

            pdf_state = flask_session.get("wccr_v13d_pdf")

            if pdf_state:
                expected_path = pdf_state.get("path", "")
                actual_path = os.path.realpath(saved_path)

                if (
                    not expected_path
                    or not os.path.isfile(expected_path)
                    or os.path.islink(saved_path)
                    or actual_path != expected_path
                    or pdf_state.get("user") != str(
                        getattr(current_user, "id", "")
                    )
                ):
                    abort(403)

                upload_root = os.path.realpath(
                    current_app.config.get(
                        "UPLOAD_FOLDER",
                        os.path.join(
                            current_app.instance_path, "uploads"
                        )
                    )
                )

                if os.path.commonpath(
                    [upload_root, actual_path]
                ) != upload_root:
                    abort(403)

                with open(actual_path, "rb") as pdf_stream:
                    pdf_data = pdf_stream.read(
                        10 * 1024 * 1024 + 1
                    )

                if (
                    len(pdf_data) > 10 * 1024 * 1024
                    or not pdf_data.startswith(b"%PDF-")
                    or b"%%EOF" not in pdf_data[-2048:]
                    or hashlib.sha256(pdf_data).hexdigest()
                        != pdf_state.get("sha256")
                ):
                    abort(400)

                _wccr_v13d_pdf = (
                    pdf_data,
                    pdf_state.get("filename") or "invoice.pdf",
                )
            elif saved_path.lower().endswith(".pdf"):
                flash(
                    "PDF import session expired. Upload PDF again.",
                    "danger"
                )
                return redirect(
                    url_for("inventory.import_parts_upload")
                )

        extra_expenses_raw = (request.form.get("extra_expenses") or "").strip()
        try:
            extra_expenses_val = float(extra_expenses_raw)
        except Exception:
            extra_expenses_val = 0.0

        invoice_date_raw = (request.form.get("invoice_date") or "").strip()
        invoice_date_val = _parse_invoice_date_from_form("invoice_date")

        # ÐÐžÐ’ÐžÐ•: Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼ supplier Ð¸Ð· visible-Ð¿Ð¾Ð»Ñ Ð¸Ð»Ð¸ ÑÐºÑ€Ñ‹Ñ‚Ð¾Ð³Ð¾ supplier_hint
        supplier_from_form = (request.form.get("supplier") or
                              request.form.get("supplier_name") or
                              request.form.get("supplier_hint") or "").strip()

        if not saved_path:
            flash("Saved path is empty. Upload the file again.", "warning")

        import pandas as pd

        rows = parse_preview_rows_relaxed(request.form)
        if not rows:
            flash('No rows were submitted for import.', "warning")
            return render_template(
                "import_preview.html",
                rows=[],
                saved_path=saved_path,
                supplier_hint=supplier_from_form,
                extra_expenses=extra_expenses_val,
                subtotal_base=0.0,
                grand_total=extra_expenses_val,
                invoice_date=invoice_date_raw,
            )

        # âœ… IMPORTANT: ÑÑ‚Ñ€Ð¾Ð¸Ð¼ norm Ð¿Ñ€ÑÐ¼Ð¾ Ð¸Ð· rows, Ñ‡Ñ‚Ð¾Ð±Ñ‹ unit_cost_base Ð½Ðµ Ñ‚ÐµÑ€ÑÐ»ÑÑ
        norm = pd.DataFrame(rows)
        norm = _coerce_norm_df(norm)

        # ÑÐ¾Ð²Ð¼ÐµÑÑ‚Ð¸Ð¼Ð¾ÑÑ‚ÑŒ: qty <-> quantity
        if "qty" not in norm.columns and "quantity" in norm.columns:
            norm["qty"] = norm["quantity"]
        if "quantity" not in norm.columns and "qty" in norm.columns:
            norm["quantity"] = norm["qty"]

        # ÐµÑÐ»Ð¸ ÑŽÐ·ÐµÑ€ Ð½Ðµ Ð²Ð²Ñ‘Ð» supplier â€” Ð¿Ñ€Ð¾Ð±ÑƒÐµÐ¼ ÑƒÐ³Ð°Ð´Ð°Ñ‚ÑŒ; ÐµÑÐ»Ð¸ Ð²ÑÑ‘ Ñ€Ð°Ð²Ð½Ð¾ Ð¿ÑƒÑÑ‚Ð¾, Ñ€ÑƒÐ³Ð°ÐµÐ¼ÑÑ
        supplier_hint = (
            supplier_from_form or
            _detect_supplier_from_content(saved_path, norm) or ""
        )
        if not supplier_hint:
            flash("Supplier is required. Please fill Supplier field.", "danger")

        default_loc = _supplier_to_default_location(supplier_hint)

        if norm is None or norm.empty:
            flash('No data available to apply this import.', "warning")
            return render_template(
                "import_preview.html",
                rows=[],
                saved_path=saved_path,
                supplier_hint=supplier_hint,
                extra_expenses=extra_expenses_val,
                subtotal_base=0.0,
                grand_total=extra_expenses_val,
                invoice_date=invoice_date_raw,
            )

        norm = _ensure_norm_columns(norm, default_loc, saved_path)
        norm, subtotal_base, grand_total = _apply_extra_to_df_once(norm, extra_expenses_val)

        import pandas as pd
        norm["quantity"] = pd.to_numeric(norm["quantity"], errors="coerce").fillna(0).astype(int)
        norm["unit_cost_base"] = pd.to_numeric(norm["unit_cost_base"], errors="coerce").fillna(0.0)

        # âœ… IMPORTANT: Ð²ÑÐµÐ³Ð´Ð° ÑÑ‡Ð¸Ñ‚Ð°ÐµÐ¼ unit_cost Ð½Ð° ÑÐµÑ€Ð²ÐµÑ€Ðµ Ð¸Ð· base + extra
        # Ñ‡Ñ‚Ð¾Ð±Ñ‹ Save/Apply ÑÐ¾Ð²Ð¿Ð°Ð´Ð°Ð»Ð¸ Ð¸ Ð½Ðµ Ð·Ð°Ð²Ð¸ÑÐµÐ»Ð¸ Ð¾Ñ‚ JS
        norm, subtotal_base, grand_total = _apply_extra_to_df_once(norm, extra_expenses_val)

        # âœ… FIX: ÑÐ²Ð½Ð¾ ÑÐ¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ fee per unit, Ñ‡Ñ‚Ð¾Ð±Ñ‹ UI Ð¿Ð¾ÐºÐ°Ð·Ñ‹Ð²Ð°Ð» Fee, Ð° Base Ð½Ðµ ÑÑ‚Ð°Ð½Ð¾Ð²Ð¸Ð»ÑÑ Adj
        norm["unit_cost"] = pd.to_numeric(norm.get("unit_cost"), errors="coerce").fillna(0.0)
        norm["extra_alloc_per_unit"] = (norm["unit_cost"] - norm["unit_cost_base"]).clip(lower=0.0)

        # (Ð½Ðµ Ð¾Ð±ÑÐ·Ð°Ñ‚ÐµÐ»ÑŒÐ½Ð¾, Ð½Ð¾ Ð¿Ð¾Ð»ÐµÐ·Ð½Ð¾ â€” Ð°Ð»Ð¸Ð°ÑÑ‹ Ð´Ð»Ñ ÑÐ¾Ð²Ð¼ÐµÑÑ‚Ð¸Ð¼Ð¾ÑÑ‚Ð¸/ÑÑÐ½Ð¾ÑÑ‚Ð¸)
        norm["base_unit_cost"] = norm["unit_cost_base"]
        norm["actual_unit_cost"] = norm["unit_cost"]

        flash(
            f"Supplier hint: {supplier_hint or 'None'}, default location: {default_loc}",
            "info"
        )

        # <<< ÐÐžÐ’ÐžÐ•: Ð¿Ñ€Ð¾Ð±ÑƒÐµÐ¼ Ð²Ð·ÑÑ‚ÑŒ Invoice # Ð¸Ð· Ñ„Ð¾Ñ€Ð¼Ñ‹, Ð° ÐµÑÐ»Ð¸ Ð¿ÑƒÑÑ‚Ð¾ â€” Ð°Ð²Ñ‚Ð¾-Ð¿Ð°Ñ€ÑÐ¸Ð¼ >>>
        invoice_guess = (request.form.get("invoice_number") or "").strip()
        if not invoice_guess:
            invoice_guess = _infer_invoice_number(norm, saved_path, supplier_hint) or ""


        # --- Ð’ÐÐ›Ð˜Ð”ÐÐ¦Ð˜Ð¯: Ð´Ð°Ñ‚Ð° Ð½Ðµ Ð¼Ð¾Ð¶ÐµÑ‚ Ð±Ñ‹Ñ‚ÑŒ Ð² Ð±ÑƒÐ´ÑƒÑ‰ÐµÐ¼ ---
        today = date.today()
        if invoice_date_val and invoice_date_val > today:
            flash("Invoice date cannot be in the future. Please correct Invoice Date.", "danger")
            # Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÐ¼ÑÑ Ð½Ð° Ð¿Ñ€ÐµÐ²ÑŒÑŽ, Ð½Ð¸Ñ‡ÐµÐ³Ð¾ Ð½Ðµ ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ Ð² Ð±Ð°Ð·Ðµ
            return render_template(
                "import_preview.html",
                rows=norm.to_dict(orient="records"),
                saved_path=saved_path,
                supplier_hint=supplier_hint,
                extra_expenses=extra_expenses_val,
                subtotal_base=subtotal_base,
                grand_total=grand_total,
                default_loc=default_loc or "MAIN",
                invoice_date=invoice_date_raw,   # Ð¿Ð¾ÐºÐ°Ð·Ñ‹Ð²Ð°ÐµÐ¼ Ñ‚Ð¾, Ñ‡Ñ‚Ð¾ Ð¾Ð½ Ð²Ð²Ñ‘Ð» (Ð´Ð°Ð¶Ðµ ÐµÑÐ»Ð¸ Ð±ÑƒÐ´ÑƒÑ‰ÐµÐµ)
            )


        # ----- SAVE (Ð¾ÑÑ‚Ð°Ñ‚ÑŒÑÑ Ð½Ð° Ð¿Ñ€ÐµÐ²ÑŒÑŽ) -----
        if "save" in request.form:
            return render_template(
                "import_preview.html",
                rows=norm.to_dict(orient="records"),
                saved_path=saved_path,
                supplier_hint=supplier_hint,
                extra_expenses=extra_expenses_val,
                subtotal_base=subtotal_base,
                grand_total=grand_total,
                default_loc=default_loc or "MAIN",
                invoice_date=invoice_date_raw,
                invoice_number=invoice_guess,
            )


        # ----- APPLY (ÑÐ¾Ð·Ð´Ð°Ñ‚ÑŒ batch) -----
        if "apply" in request.form:
            if dry or not enabled:
                flash('Import is in preview-only mode or disabled.', "info")
                return render_template(
                    "import_preview.html",
                    rows=norm.to_dict(orient="records"),
                    saved_path=saved_path,
                    supplier_hint=supplier_hint,
                    extra_expenses=extra_expenses_val,
                    subtotal_base=subtotal_base,
                    grand_total=grand_total,
                    default_loc=default_loc or "MAIN",
                    invoice_date=invoice_date_raw,
                    invoice_number=invoice_guess,
                )


            session = db.session

            try:
                from models import ReceivingBatch as BatchModel
            except Exception:
                try:
                    from models import Receiving as BatchModel
                except Exception:
                    BatchModel = None

            try:
                from models import ReceivingItem as ItemModel
            except Exception:
                try:
                    from models import ReceivingLine as ItemModel
                except Exception:
                    ItemModel = None

            batch = None
            batch_id_field = None
            if BatchModel is not None:
                B_SUP   = _pick_field(BatchModel, ["supplier_name","supplier","vendor","provider"])
                B_INV   = _pick_field(BatchModel, ["invoice_number","invoice_no","invoice","number"])
                B_DATE  = _pick_field(BatchModel, ["date","invoice_date","received_date"])
                B_CURR  = _pick_field(BatchModel, ["currency"])
                B_NOTES = _pick_field(BatchModel, ["notes","comment","description"])
                B_STAT  = _pick_field(BatchModel, ["status","state"])
                B_C_AT  = _pick_field(BatchModel, ["created_at","created"])
                B_C_BY  = _pick_field(BatchModel, ["created_by"])
                B_P_AT  = _pick_field(BatchModel, ["posted_at"])
                B_P_BY  = _pick_field(BatchModel, ["posted_by"])
                B_ATTP  = _pick_field(BatchModel, ["attachment_path","attachment"])
                B_EXTRA = _pick_field(BatchModel, ["extra_expenses","shipping_fee","freight","expenses"])

                batch_id_field = _pick_field(BatchModel, ["id","batch_id"])

                batch_kwargs = {}
                if B_SUP:   batch_kwargs[B_SUP]   = (supplier_hint or "Unknown")
                if B_INV:   batch_kwargs[B_INV]   = invoice_guess
                if B_DATE:  batch_kwargs[B_DATE]  = invoice_date_val
                if B_CURR:  batch_kwargs[B_CURR]  = "USD"
                note_extra = f" (extra applied: {extra_expenses_val:.2f})" if extra_expenses_val else ""
                if B_NOTES: batch_kwargs[B_NOTES] = f"Imported from {os.path.basename(saved_path)}{note_extra}"
                if B_STAT:  batch_kwargs[B_STAT]  = "new"
                if B_C_AT:  batch_kwargs[B_C_AT]  = datetime.utcnow()
                if B_C_BY:  batch_kwargs[B_C_BY]  = 0
                if B_P_AT:  batch_kwargs[B_P_AT]  = None
                if B_P_BY:  batch_kwargs[B_P_BY]  = None
                if B_ATTP:  batch_kwargs[B_ATTP]  = ""
                if B_EXTRA: batch_kwargs[B_EXTRA] = float(extra_expenses_val or 0.0)

                try:
                    batch = BatchModel(**batch_kwargs)
                    session.add(batch)
                    session.flush()
                except IntegrityError as e:
                    session.rollback()
                    batch = None
                    logging.exception("DB error while creating receiving batch: %s", e)
                    flash('Database error creating receiving batch. Check the server log.', "danger")
                except Exception as e:
                    session.rollback()
                    batch = None
                    logging.exception("Failed to create ReceivingBatch: %s", e)
                    flash('Unable to create receiving batch. Check the server log.', "warning")

            def duplicate_exists(rk: str) -> bool:
                return has_key(rk)

            def _merge_locations_stable_local(old_loc: str | None, new_loc: str | None) -> str:
                return _merge_locations_stable(old_loc, new_loc)

            def make_movement(m: dict) -> None:
                """
                Creates/updates Part and (optionally) creates ReceivingItem/GoodsReceiptLine.

                Writes LOT fields (if ItemModel has them):
                  - base_unit_cost        = BASE (gray)
                  - extra_alloc_per_unit  = EXTRA per unit (adj - base)
                  - actual_unit_cost      = ACTUAL (green) = base + extra

                Keeps compatibility:
                  - unit_cost = actual_unit_cost (so old UI still shows "Unit Cost" as adjusted)
                """

                PartModel = Part

                PN_FIELDS = ["part_number", "number", "sku", "code", "partnum", "pn"]
                NAME_FIELDS = ["name", "part_name", "descr", "description", "title"]
                QTY_FIELDS = ["quantity", "qty", "on_hand", "stock", "count"]
                LOC_FIELDS = ["location", "bin", "shelf", "place", "loc"]
                COST_FIELDS = ["unit_cost", "cost", "price", "unitprice", "last_cost"]
                SUP_FIELDS = ["supplier", "vendor", "provider"]

                pn_field = _pick_field(PartModel, PN_FIELDS)
                name_field = _pick_field(PartModel, NAME_FIELDS)
                qty_field = _pick_field(PartModel, QTY_FIELDS)
                loc_field = _pick_field(PartModel, LOC_FIELDS)
                cost_field = _pick_field(PartModel, COST_FIELDS)
                sup_field = _pick_field(PartModel, SUP_FIELDS)

                if pn_field is None or qty_field is None:
                    raise RuntimeError("ÐÐµ Ð½Ð°Ð¹Ð´ÐµÐ½Ð¾ Ð¿Ð¾Ð»Ðµ PART # Ð¸Ð»Ð¸ QTY Ð² Ð¼Ð¾Ð´ÐµÐ»Ð¸ Part.")

                def _to_int(x, default=0):
                    try:
                        return int(float(str(x).replace(",", "").strip()))
                    except Exception:
                        return int(default)

                def _to_float(x, default=0.0):
                    try:
                        if x is None:
                            return float(default)
                        s = str(x).strip()
                        if not s:
                            return float(default)
                        s = s.replace("$", "").replace(",", "")
                        return float(s)
                    except Exception:
                        return float(default)

                # ---------------- incoming ----------------
                incoming_pn = (m.get("part_number") or "").strip().upper()
                incoming_name = (m.get("part_name") or "").strip()
                incoming_loc = (m.get("location") or "").strip().upper()
                incoming_sup = (supplier_hint or (m.get("supplier") or "")).strip()

                incoming_qty = _to_int(m.get("qty") if m.get("qty") is not None else m.get("quantity"), 0)
                if incoming_qty < 0:
                    incoming_qty = 0

                # ACTUAL/ADJ (green)
                actual_cost = _to_float(m.get("unit_cost"), 0.0)

                import math

                # BASE (gray)
                base_raw = m.get("unit_cost_base", None)
                if base_raw is None:
                    base_raw = m.get("base_unit_cost", None)
                if base_raw is None:
                    base_raw = m.get("base_cost", None)

                # normalize "empty"/nan to None
                try:
                    if isinstance(base_raw, float) and math.isnan(base_raw):
                        base_raw = None
                except Exception:
                    pass
                if isinstance(base_raw, str) and not base_raw.strip():
                    base_raw = None

                # âœ… fallback: parse base_cost from row_key "...|<base_cost>"
                if base_raw is None:
                    rk = (m.get("row_key") or "").strip()
                    if rk and "|" in rk:
                        try:
                            tail = rk.split("|")[-1].strip()
                            if tail:
                                base_raw = float(tail)
                        except Exception:
                            base_raw = None

                base_cost = _to_float(base_raw, actual_cost)

                # extra per unit
                extra_raw = m.get("extra_alloc_per_unit", None)
                if extra_raw is None:
                    extra_per_unit = max(0.0, actual_cost - base_cost)
                else:
                    extra_per_unit = max(0.0, _to_float(extra_raw, 0.0))

                # guards
                if base_cost < 0:
                    base_cost = 0.0
                if actual_cost < 0:
                    actual_cost = 0.0

                # ---------------- find/create Part ----------------
                part = PartModel.query.filter(getattr(PartModel, pn_field) == incoming_pn).first()

                if not part:
                    kwargs = {pn_field: incoming_pn, qty_field: 0}

                    if name_field and incoming_name:
                        kwargs[name_field] = incoming_name
                    if loc_field:
                        kwargs[loc_field] = incoming_loc
                    if cost_field:
                        # keep Part cost = ACTUAL (current behavior)
                        kwargs[cost_field] = float(actual_cost)
                    if sup_field and incoming_sup:
                        kwargs[sup_field] = incoming_sup

                    part = PartModel(**kwargs)
                    session.add(part)
                    try:
                        session.flush()
                    except IntegrityError:
                        session.rollback()
                        part = PartModel.query.filter(getattr(PartModel, pn_field) == incoming_pn).first()
                        if not part:
                            raise

                on_hand_before = int(getattr(part, qty_field) or 0)
                old_loc_before = getattr(part, loc_field) if loc_field else None

                setattr(part, qty_field, on_hand_before + incoming_qty)

                if cost_field:
                    setattr(part, cost_field, float(actual_cost))

                if name_field and incoming_name and not (getattr(part, name_field) or "").strip():
                    setattr(part, name_field, incoming_name)

                if loc_field and incoming_loc:
                    if on_hand_before > 0:
                        merged = _merge_locations_stable_local(old_loc_before, incoming_loc)
                        setattr(part, loc_field, merged)
                    else:
                        setattr(part, loc_field, incoming_loc)

                # ---------------- create ReceivingItem/GoodsReceiptLine ----------------
                if ItemModel is not None and batch is not None and batch_id_field is not None:
                    I_BATCH = _pick_field(ItemModel, ["goods_receipt_id", "batch_id", "receiving_id"])
                    I_PART = _pick_field(ItemModel, ["part_id", "item_part_id"])
                    I_PN = _pick_field(ItemModel, ["part_number", "part", "sku", "code"])
                    I_PNAME = _pick_field(ItemModel, ["part_name", "name", "descr", "description", "title"])
                    I_QTY = _pick_field(ItemModel, ["qty", "quantity"])
                    # WCCR RECEIVING APPLIED QTY FIX V1.0
                    I_APPLIED = _pick_field(ItemModel, ["applied_qty"])
                    if I_APPLIED is None or I_QTY is None:
                        raise RuntimeError(
                            "Receiving model requires quantity and applied_qty"
                        )
                    I_COST = _pick_field(ItemModel, ["unit_cost", "cost", "price", "unitprice"])
                    I_LOC = _pick_field(ItemModel, ["location", "bin", "shelf", "place", "loc"])

                    # LOT fields
                    I_BASE = _pick_field(ItemModel, ["base_unit_cost", "unit_cost_base", "base_cost"])
                    I_EXTRA = _pick_field(ItemModel, ["extra_alloc_per_unit"])
                    I_ACT = _pick_field(ItemModel, ["actual_unit_cost"])

                    try:
                        item_kwargs = {}

                        if I_BATCH:
                            item_kwargs[I_BATCH] = getattr(batch, batch_id_field)

                        if I_PART:
                            item_kwargs[I_PART] = getattr(part, "id", None)
                        else:
                            if I_PN:
                                item_kwargs[I_PN] = incoming_pn
                            if I_PNAME:
                                item_kwargs[I_PNAME] = incoming_name

                        if I_QTY:
                            item_kwargs[I_QTY] = int(incoming_qty or 0)
                            # Import Parts already increases Part.quantity.
                            # Record exactly that applied quantity.
                            item_kwargs[I_APPLIED] = int(incoming_qty or 0)

                        # âœ… costs
                        if I_BASE:
                            item_kwargs[I_BASE] = float(base_cost)
                        if I_EXTRA:
                            item_kwargs[I_EXTRA] = float(extra_per_unit)
                        if I_ACT:
                            item_kwargs[I_ACT] = float(actual_cost)

                        # compatibility: unit_cost = actual
                        if I_COST:
                            item_kwargs[I_COST] = float(actual_cost)

                        if I_LOC:
                            item_kwargs[I_LOC] = incoming_loc

                        if int(item_kwargs.get(I_QTY, 0) or 0) > 0:
                            session.add(ItemModel(**item_kwargs))

                    except IntegrityError as e:
                        session.rollback()
                        logging.exception("DB error while creating ReceivingItem: %s", e)
                        flash('Database error creating receiving item. Check the server log.', "danger")
                    except Exception as e:
                        session.rollback()
                        logging.exception("Failed to create ReceivingItem: %s", e)
                        flash('Unable to create receiving item. Check the server log.', "warning")

                # ---------------- dedup key ----------------
                meta = {
                    "file": m.get("source_file"),
                    "supplier": supplier_hint,
                    "invoice": (invoice_guess or "").strip(),
                    "base_unit_cost": base_cost,
                    "extra_alloc_per_unit": extra_per_unit,
                    "actual_unit_cost": actual_cost,
                }
                try:
                    if batch is not None and batch_id_field:
                        meta["batch_id"] = getattr(batch, batch_id_field)
                except Exception:
                    pass

                add_key(m["row_key"], meta)

            built, errors = build_receive_movements(
                norm,
                duplicate_exists_func=duplicate_exists,
                make_movement_func=make_movement
            )

            try:
                # WCCR AUTO PDF V1.3D - same DB transaction
                if _wccr_v13d_pdf is not None:
                    import hashlib
                    import zlib
                    from sqlalchemy import text as sql_text

                    if batch is None or not batch_id_field:
                        raise RuntimeError(
                            "Cannot attach PDF: receiving batch missing"
                        )

                    pdf_data, pdf_name = _wccr_v13d_pdf
                    pdf_zip = zlib.compress(pdf_data, 6)
                    compressed = len(pdf_zip) < len(pdf_data)

                    receipt_id = getattr(
                        batch, batch_id_field
                    )

                    result = session.execute(
                        sql_text("""
                            INSERT INTO receiving_invoice_document
                            (
                                receipt_id,
                                filename,
                                data,
                                compression,
                                sha256,
                                original_size,
                                uploaded_at
                            )
                            VALUES
                            (
                                :receipt_id,
                                :filename,
                                :data,
                                :compression,
                                :sha256,
                                :original_size,
                                :uploaded_at
                            )
                            ON CONFLICT(receipt_id) DO NOTHING
                        """),
                        {
                            "receipt_id": receipt_id,
                            "filename": pdf_name[:180],
                            "data": (
                                pdf_zip if compressed else pdf_data
                            ),
                            "compression": (
                                "zlib" if compressed else "none"
                            ),
                            "sha256": hashlib.sha256(
                                pdf_data
                            ).hexdigest(),
                            "original_size": len(pdf_data),
                            "uploaded_at": (
                                datetime.utcnow().isoformat()
                            ),
                        }
                    )

                    if result.rowcount != 1:
                        raise RuntimeError(
                            "Original PDF already exists for batch"
                        )

                session.commit()
            except Exception as e:
                session.rollback()
                logging.exception("Final commit failed: %s", e)

                # WCCR COAST APPLY DIAGNOSTIC V2
                try:
                    import traceback as _tb
                    from pathlib import Path as _Path
                    from datetime import datetime as _DateTime

                    _dir = _Path(
                        r"C:\Users\administrator.WEST\PycharmProjects\WEAT_COAST\_diagnostics"
                    )
                    _dir.mkdir(parents=True, exist_ok=True)

                    _file = _dir / "WCCR_COAST_APPLY_EXCEPTION.txt"

                    with _file.open("a", encoding="utf-8") as _out:
                        _out.write("\n" + "=" * 70 + "\n")
                        _out.write("WCCR COAST APPLY ERROR\n")
                        _out.write(
                            "TIME: " + _DateTime.now().isoformat() + "\n"
                        )
                        _out.write("EXCEPTION: " + repr(e) + "\n")
                        _out.write(_tb.format_exc())
                        _out.write("\n")

                except Exception as _diag_error:
                    try:
                        with open(
                            r"C:\Users\administrator.WEST\PycharmProjects\WEAT_COAST\_diagnostics\WCCR_COAST_DIAGNOSTIC_INTERNAL_ERROR.txt",
                            "a",
                            encoding="utf-8"
                        ) as _out:
                            _out.write(repr(_diag_error) + "\n")
                            _out.write(traceback.format_exc() + "\n")
                    except Exception:
                        pass

                flash("Unable to save receiving. All changes were rolled back. Please contact the administrator.", "danger")
                return redirect(url_for("inventory.import_parts_upload"))

            if _wccr_v13d_pdf is not None:
                from flask import session as flask_session

                flask_session.pop("wccr_v13d_pdf", None)
                flash(
                    "Original supplier PDF attached automatically.",
                    "success"
                )

            bid = None
            if batch is not None and batch_id_field:
                try:
                    bid = getattr(batch, batch_id_field or "id", None)
                    fresh_batch = BatchModel.query.get(bid)
                    if fresh_batch is not None:
                        B_STAT = _pick_field(BatchModel, ["status", "state"])
                        B_P_AT = _pick_field(BatchModel, ["posted_at"])
                        B_P_BY = _pick_field(BatchModel, ["posted_by"])
                        B_EXTRA = _pick_field(BatchModel, ["extra_expenses", "shipping_fee", "freight", "expenses"])

                        # âœ… NEW: optional "stock applied" flags (different projects use different names)
                        B_SA_BOOL = _pick_field(BatchModel, ["stock_applied", "is_stock_applied", "applied_to_stock"])
                        B_SA_AT = _pick_field(BatchModel, ["stock_applied_at", "applied_at", "applied_to_stock_at"])
                        B_SA_BY = _pick_field(BatchModel, ["stock_applied_by", "applied_by"])

                        if B_STAT:
                            setattr(fresh_batch, B_STAT, "posted")
                        if B_P_AT:
                            setattr(fresh_batch, B_P_AT, datetime.utcnow())
                        if B_P_BY:
                            try:
                                uid = getattr(current_user, "id", 0)
                            except Exception:
                                uid = 0
                            setattr(fresh_batch, B_P_BY, uid)
                        # âœ… NEW: mark stock applied (import already updated Part quantities)
                        if B_SA_BOOL:
                            setattr(fresh_batch, B_SA_BOOL, True)
                        if B_SA_AT:
                            setattr(fresh_batch, B_SA_AT, datetime.utcnow())
                        if B_SA_BY:
                            try:
                                uid = getattr(current_user, "id", 0)
                            except Exception:
                                uid = 0
                            setattr(fresh_batch, B_SA_BY, uid)

                        # if B_EXTRA and getattr(fresh_batch, B_EXTRA, 0) not in (0, 0.0, None):
                        #     setattr(fresh_batch, B_EXTRA, 0.0)

                        session.add(fresh_batch)
                        session.commit()
                except Exception as e:
                    session.rollback()
                    logging.exception("Failed to finalize batch status: %s", e)
                    flash('Receiving saved, but the batch status could not be finalized as posted.', "warning")

            for e in errors:
                flash(e, "danger")

            if bid is not None:
                flash(
                    f"Stock received and posted. Batch #{bid}. Lines created: {len(built)}",
                    "success"
                )
                return redirect(url_for("inventory.receiving_detail", batch_id=bid))
            else:
                flash(
                    f"Ð¡Ð¾Ð·Ð´Ð°Ð½Ð¾ Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð¾Ð²: {len(built)} (Ð±ÐµÐ· Ð·Ð°Ð¿Ð¸ÑÐ¸ ReceivingBatch)",
                    "warning"
                )
                return redirect(url_for("inventory.import_parts_upload"))

    # ===== B) Ð¿ÐµÑ€Ð²Ð°Ñ Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ° Ñ„Ð°Ð¹Ð»Ð° â†’ Ð¿Ñ€ÐµÐ²ÑŒÑŽ ==================================
    if request.method == "POST":
        # WCCR_SUPPLYHOUSE_SINGLE_UPLOAD_V2
        from flask import session as flask_session
        import hashlib
        import secrets
        import time

        resume_token = (
            request.form.get("supplyhouse_resume_token") or ""
        ).strip()

        if resume_token:
            pending = flask_session.get(
                "wccr_supplyhouse_pending_v2"
            ) or {}

            uid = str(getattr(current_user, "id", "") or "")
            expected_token = str(pending.get("token") or "")
            selected = (
                request.form.get(
                    "supplyhouse_invoice_selection"
                ) or ""
            ).strip().upper()

            valid = (
                bool(uid)
                and bool(expected_token)
                and secrets.compare_digest(
                    resume_token, expected_token
                )
                and pending.get("user") == uid
                and selected in pending.get("invoices", [])
                and 0 <= time.time() - float(
                    pending.get("created", 0)
                ) <= 1800
            )

            if not valid:
                flash(
                    "Invoice selection expired or invalid. "
                    "Please upload the PDF again.",
                    "warning"
                )
                return redirect(
                    url_for("inventory.import_parts_upload")
                )

            path = pending.get("path", "")
            filename = pending.get("filename", "")

            upload_root = os.path.realpath(
                current_app.config.get(
                    "UPLOAD_FOLDER",
                    os.path.join(
                        current_app.instance_path, "uploads"
                    )
                )
            )

            try:
                actual_path = os.path.realpath(path)

                if (
                    not path
                    or os.path.islink(path)
                    or not os.path.isfile(actual_path)
                    or os.path.normcase(
                        os.path.commonpath(
                            [upload_root, actual_path]
                        )
                    ) != os.path.normcase(upload_root)
                    or not filename.lower().endswith(".pdf")
                    or not actual_path.lower().endswith(".pdf")
                ):
                    raise ValueError("Invalid stored PDF")

                with open(actual_path, "rb") as stream:
                    pdf_data = stream.read(
                        10 * 1024 * 1024 + 1
                    )

                if (
                    len(pdf_data) > 10 * 1024 * 1024
                    or not pdf_data.startswith(b"%PDF-")
                    or b"%%EOF" not in pdf_data[-2048:]
                    or hashlib.sha256(pdf_data).hexdigest()
                        != pending.get("sha256")
                ):
                    raise ValueError("Stored PDF changed")

            except (OSError, ValueError):
                flash(
                    "Stored PDF unavailable or invalid. "
                    "Please upload it again.",
                    "danger"
                )
                return redirect(
                    url_for("inventory.import_parts_upload")
                )

            path = actual_path

            flask_session["wccr_v13d_pdf"] = {
                "path": path,
                "filename": filename,
                "sha256": pending["sha256"],
                "user": uid,
            }

        else:
            flask_session.pop(
                "wccr_supplyhouse_pending_v2", None
            )
            f = request.files.get("file")
            if not f or not f.filename.strip():
                flash('Please select a file (.pdf, .xlsx, .xls or .csv).', "warning")
                return redirect(request.url)

            filename   = secure_filename(f.filename)
            upload_dir = current_app.config.get(
                "UPLOAD_FOLDER",
                os.path.join(current_app.instance_path, "uploads")
            )
            os.makedirs(upload_dir, exist_ok=True)
            # WCCR AUTO PDF V1.3D - unique upload
            import uuid
            path = os.path.join(
                upload_dir, f"{uuid.uuid4().hex}_{filename}"
            )
            f.save(path)

            from flask import session as flask_session
            import hashlib

            flask_session.pop("wccr_v13d_pdf", None)

            if filename.lower().endswith(".pdf"):

                with open(path, "rb") as pdf_stream:
                    pdf_data = pdf_stream.read(10 * 1024 * 1024 + 1)

                if (
                    len(pdf_data) > 10 * 1024 * 1024
                    or not pdf_data.startswith(b"%PDF-")
                    or b"%%EOF" not in pdf_data[-2048:]
                ):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    flash("Invalid PDF or PDF exceeds 10 MB.", "danger")
                    return redirect(
                        url_for("inventory.import_parts_upload")
                    )

                flask_session["wccr_v13d_pdf"] = {
                    "path": os.path.realpath(path),
                    "filename": filename,
                    "sha256": hashlib.sha256(pdf_data).hexdigest(),
                    "user": str(getattr(current_user, "id", "")),
                }

        ext = os.path.splitext(path)[1].lower()
        # WCCR WCP PARSER V1.3
        from .wcp_parser_v1 import is_wcp_pdf, parse_wcp_pdf
        is_wcp = False
        wcp_invoice = ""
        wcp_shipping = 0.0
        # WCCR COAST PARSER V1
        from .miele_parser_v1 import is_miele_pdf, parse_miele_pdf
        from .coast_parser_v1 import is_coast_pdf, parse_coast_pdf
        coast_invoice = ""
        coast_freight = 0.0
        # WCCR SUPPLYHOUSE PARSER V6
        from .supplyhouse_parser_v1 import (
            is_supplyhouse_pdf, parse_supplyhouse_pdf
        )
        is_supplyhouse = False
        supplyhouse_invoice = ""
        supplyhouse_extra = 0.0

        from .kimball_parser_v1 import (
            is_kimball_pdf, parse_kimball_pdf
        )

        is_kimball = False
        kimball_invoice = ""
        kimball_shipping = 0.0
        kimball_date = ""
        is_miele = ext == ".pdf" and is_miele_pdf(path)
        miele_invoice = ''
        miele_freight = 0.0
        if is_miele:
            df, miele_invoice, miele_freight = parse_miele_pdf(path)
        else:
            is_coast = ext == ".pdf" and is_coast_pdf(path)
            if is_coast:
                df, coast_invoice, coast_freight = parse_coast_pdf(path)
            else:
                is_wcp = ext == ".pdf" and is_wcp_pdf(path)
                if is_wcp:
                    df, wcp_invoice, wcp_shipping = parse_wcp_pdf(path)
                else:
                    is_supplyhouse = (
                        ext == ".pdf" and is_supplyhouse_pdf(path)
                    )
                    if is_supplyhouse:
                        # WCCR_SUPPLYHOUSE_MULTI_V2_STEP3
                        from .supplyhouse_parser_v2 import (
                            parse_supplyhouse_multi_pdf
                        )

                        try:
                            supplyhouse_results = (
                                parse_supplyhouse_multi_pdf(path)
                            )
                        except ValueError as exc:
                            flask_session.pop("wccr_v13d_pdf", None)
                            flash(str(exc), "danger")
                            return redirect(
                                url_for("inventory.import_parts_upload")
                            )

                        selected_invoice = (
                            request.form.get(
                                "supplyhouse_invoice_selection"
                            ) or ""
                        ).strip().upper()

                        if len(supplyhouse_results) > 1:
                            available_invoices = [
                                item[1]
                                for item in supplyhouse_results
                            ]

                            if selected_invoice not in available_invoices:
                                pdf_state = dict(
                                    flask_session.get(
                                        "wccr_v13d_pdf"
                                    ) or {}
                                )

                                if not pdf_state.get("sha256"):
                                    flash(
                                        "PDF session unavailable.",
                                        "danger"
                                    )
                                    return redirect(
                                        url_for(
                                            "inventory.import_parts_upload"
                                        )
                                    )

                                selection_token = secrets.token_hex(32)

                                flask_session[
                                    "wccr_supplyhouse_pending_v2"
                                ] = dict(
                                    pdf_state,
                                    token=selection_token,
                                    invoices=available_invoices,
                                    created=time.time()
                                )

                                return render_template(
                                    "supplyhouse_invoice_select_v2.html",
                                    invoices=available_invoices,
                                    filename=filename,
                                    resume_token=selection_token
                                )

                            df, supplyhouse_invoice, supplyhouse_extra = next(
                                item for item in supplyhouse_results
                                if item[1] == selected_invoice
                            )
                        else:
                            df, supplyhouse_invoice, supplyhouse_extra = (
                                supplyhouse_results[0]
                            )
                    else:
                        is_kimball = (
                            ext == ".pdf"
                            and is_kimball_pdf(path)
                        )

                        if is_kimball:
                            try:
                                df, kimball_invoice, kimball_shipping = (
                                    parse_kimball_pdf(path)
                                )

                                kimball_date = datetime.strptime(
                                    str(df.iloc[0]["date"]),
                                    "%m/%d/%Y"
                                ).strftime("%Y-%m-%d")

                            except ValueError as exc:
                                flask_session.pop(
                                    "wccr_v13d_pdf", None
                                )

                                flash(
                                    "Kimball import: " + str(exc),
                                    "danger"
                                )

                                return redirect(
                                    url_for(
                                        "inventory.import_parts_upload"
                                    )
                                )

                        else:
                            df = dataframe_from_pdf(path, try_ocr=False) if ext == ".pdf" else load_table(path)

        supplier_hint = (
            "Miele" if is_miele else
        "Coast Appliance Parts" if is_coast else
            "West Coast Parts Distributing" if is_wcp else
            "SupplyHouse.com" if is_supplyhouse else
            "Kimball Appliance Parts" if is_kimball else
            _detect_supplier_from_content(path, df)
        )

        # WCCR_RELIABLE_METADATA_V1
        reliable_meta = None
        if (
            ext == ".pdf"
            and not (is_miele or is_coast or is_wcp or is_supplyhouse or is_kimball)
            and supplier_hint
            and "reliable" in supplier_hint.lower()
        ):
            from .reliable_metadata_v1 import parse_reliable_metadata
            reliable_meta = parse_reliable_metadata(path)


        # WCCR_MARCONE_METADATA_V1
        marcone_meta = None
        if (
            ext == ".pdf"
            and not (is_miele or is_coast or is_wcp or is_supplyhouse or is_kimball)
            and supplier_hint
            and "marcone" in supplier_hint.lower()
        ):
            from .marcone_metadata_v1 import parse_marcone_metadata
            marcone_meta = parse_marcone_metadata(path)

        default_loc   = _supplier_to_default_location(supplier_hint)
        flash(
            f"Supplier hint: {supplier_hint or 'None'}, default location: {default_loc}",
            "info"
        )

        if not (is_miele or is_coast or is_wcp or is_supplyhouse or is_kimball):
            df = drop_vendor_noise_rows(df)
        df = fix_pn_and_description_in_df(df)

        if df is None or df.empty:
            flash('No recognizable table found in this file. It may be a scanned PDF.', "danger")
            return render_template(
                "import_preview.html",
                rows=[],
                saved_path=path,
                supplier_hint=supplier_hint or "",
                extra_expenses=0.0,
                subtotal_base=0.0,
                grand_total=0.0,
            )

        if is_miele or is_coast or is_wcp or is_supplyhouse or is_kimball:
            norm, issues = df.copy(), []
        else:
            norm, issues = normalize_table(
                df,
                supplier_hint=supplier_hint,
                source_file=path,
                default_location=default_loc,
            )
        for msg in issues:
            flash(msg, "warning")

        norm = _ensure_norm_columns(norm, default_loc, path)

        # Graceful reject for unsupported/non-receiving documents.
        # Do not use iloc[0] unless an actual error row exists.
        if "__import_error__" in norm.columns:
            error_values = (
                norm["__import_error__"]
                .dropna()
                .astype(str)
                .str.strip()
            )
            error_values = error_values[error_values.ne("")]

            if not error_values.empty:
                msg = error_values.iloc[0]
            else:
                msg = "No receiving line items were recognized in this file."

            flash(msg, "warning")
            return redirect(request.referrer or url_for("inventory.import_parts_upload"))

        if norm is None or norm.empty:
            flash(
                "No receiving line items were recognized in this file.",
                "warning",
            )
            return redirect(request.referrer or url_for("inventory.import_parts_upload"))

        norm, subtotal_base, grand_total = _distribute_extra_and_adjust_costs(
            norm, (
                miele_freight if is_miele else
                coast_freight if is_coast else
                wcp_shipping if is_wcp else
                supplyhouse_extra if is_supplyhouse else
                kimball_shipping if is_kimball else
                float(reliable_meta["freight"]) if reliable_meta else
                float(marcone_meta["extra"]) if marcone_meta else 0.0
            )
        )

        import pandas as pd
        norm["unit_cost_base"] = pd.to_numeric(norm.get("unit_cost_base"), errors="coerce").fillna(0.0)
        norm["unit_cost"] = pd.to_numeric(norm.get("unit_cost"), errors="coerce").fillna(0.0)
        norm["extra_alloc_per_unit"] = (norm["unit_cost"] - norm["unit_cost_base"]).clip(lower=0.0)
        norm["base_unit_cost"] = norm["unit_cost_base"]
        norm["actual_unit_cost"] = norm["unit_cost"]

        rows = norm.to_dict(orient="records")
        rows = fix_norm_records(rows, default_loc)

        # ÐÐžÐ’ÐžÐ•: Ð°Ð²Ñ‚Ð¾-Ð´Ð¾Ð³Ð°Ð´ÐºÐ° Invoice #
        invoice_guess = (
            miele_invoice if is_miele else
            coast_invoice if is_coast else
            wcp_invoice if is_wcp else
            supplyhouse_invoice if is_supplyhouse else
            kimball_invoice if is_kimball else
            reliable_meta["invoice"] if reliable_meta else
            marcone_meta["invoice"] if marcone_meta else
            (_infer_invoice_number(norm, path, supplier_hint) or "")
        )

        return render_template(
            "import_preview.html",
            rows=rows,
            saved_path=path,
            supplier_hint=supplier_hint or "",
            extra_expenses=(
                miele_freight if is_miele else
                coast_freight if is_coast else
                wcp_shipping if is_wcp else
                supplyhouse_extra if is_supplyhouse else
                kimball_shipping if is_kimball else
                float(reliable_meta["freight"]) if reliable_meta else
                float(marcone_meta["extra"]) if marcone_meta else 0.0
            ),
            subtotal_base=subtotal_base,
            grand_total=grand_total,
            invoice_number=invoice_guess,
            **({"invoice_date": kimball_date} if is_kimball else {}),
        )


    # ===== C) GET â†’ Ð¿Ð¾ÐºÐ°Ð·Ð°Ñ‚ÑŒ Ñ„Ð¾Ñ€Ð¼Ñƒ Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¸ ===================================
    return render_template("import_parts.html")

@inventory_bp.get("/orders/", endpoint="list_orders")
def list_orders():
    from flask import request, render_template
    from extensions import db
    # from models.order_item import OrderItem

    q = (request.args.get("q") or "").strip()
    base = OrderItem.query.order_by(OrderItem.date_ordered.desc(), OrderItem.id.desc())
    if q:
        like = f"%{q}%"
        base = base.filter(
            db.or_(
                OrderItem.technician.ilike(like),
                OrderItem.order_number.ilike(like),
            )
        )
    items = base.limit(500).all()
    return render_template("orders_list.html", items=items, q=q)

# ========= ORDERS: Ð¾Ñ‚Ð¼ÐµÑ‚Ð¸Ñ‚ÑŒ ÐºÐ°Ðº Ð¿Ð¾Ð»ÑƒÑ‡ÐµÐ½Ð¾ (Ð¸ Ð¿Ð¾Ð¿Ð¾Ð»Ð½Ð¸Ñ‚ÑŒ ÑÐºÐ»Ð°Ð´) =========
@inventory_bp.post("/orders/<int:item_id>/received", endpoint="mark_received")
def mark_received(item_id):
    from flask import redirect, url_for, flash
    from flask_login import current_user
    from datetime import datetime
    from models import db
    from models import OrderItem
    from models import Part  # Ñ‚Ð²Ð¾Ñ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÑŽÑ‰Ð°Ñ Ð¼Ð¾Ð´ÐµÐ»ÑŒ ÑÐºÐ»Ð°Ð´Ð°

    # ÐŸÐ¾Ð¼Ð¾Ñ‰Ð½Ð¸Ðº: Ð¿Ð¾Ð´Ð¾Ð±Ñ€Ð°Ñ‚ÑŒ Ð¸Ð¼ÐµÐ½Ð° Ð¿Ð¾Ð»ÐµÐ¹ Ð¸Ð· Ñ‚Ð²Ð¾ÐµÐ¹ Ð¼Ð¾Ð´ÐµÐ»Ð¸ Part
    PN_FIELDS   = ["part_number","number","sku","code","partnum","pn"]
    QTY_FIELDS  = ["quantity","qty","on_hand","stock","count"]
    LOC_FIELDS  = ["location","bin","shelf","place","loc"]
    NAME_FIELDS = ["name","part_name","descr","description","title"]
    COST_FIELDS = ["unit_cost","cost","price","unitprice","last_cost"]
    SUP_FIELDS  = ["supplier","vendor","provider"]
    def pick_field(model, candidates):
        for f in candidates:
            if hasattr(model, f): return f
        return None

    item = OrderItem.query.get_or_404(item_id)
    if item.status == "received":
        flash("Already received.", "info")
        return redirect(url_for("inventory.list_orders"))

    pn_field   = pick_field(Part, PN_FIELDS)
    qty_field  = pick_field(Part, QTY_FIELDS)
    loc_field  = pick_field(Part, LOC_FIELDS)
    name_field = pick_field(Part, NAME_FIELDS)
    cost_field = pick_field(Part, COST_FIELDS)
    sup_field  = pick_field(Part, SUP_FIELDS)
    if not pn_field or not qty_field:
        flash("Part model missing PN or QTY field.", "danger")
        return redirect(url_for("inventory.list_orders"))

    # ÐÐ°Ð¹Ñ‚Ð¸/ÑÐ¾Ð·Ð´Ð°Ñ‚ÑŒ Ð¿Ð¾Ð·Ð¸Ñ†Ð¸ÑŽ Ð½Ð° ÑÐºÐ»Ð°Ð´Ðµ (Ð¿Ð¾ PN + Ð»Ð¾ÐºÐ°Ñ†Ð¸Ñ, ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ)
    filters = {pn_field: item.part_number}
    if loc_field and item.location:
        filters[loc_field] = item.location
    part = Part.query.filter_by(**filters).first()
    if not part:
        kwargs = dict(filters)
        kwargs[qty_field] = 0
        if name_field and item.part_name: kwargs[name_field] = item.part_name
        if cost_field and item.unit_cost is not None: kwargs[cost_field] = float(item.unit_cost)
        if sup_field and item.supplier: kwargs[sup_field] = item.supplier
        part = Part(**kwargs)
        db.session.add(part)
        db.session.flush()

    # + Ð¾ÑÑ‚Ð°Ñ‚Ð¾Ðº
    setattr(part, qty_field, (getattr(part, qty_field) or 0) + int(item.qty_ordered or 0))

    # ÑÑ‚Ð°Ñ‚ÑƒÑ Ð·Ð°ÐºÐ°Ð·Ð°
    item.status = "received"
    item.date_received = datetime.utcnow()
    who = getattr(current_user, "email", "system")
    item.notes = (item.notes or "")
    if who not in (item.notes or ""):
        item.notes = (item.notes + f"\nReceived by {who} at {item.date_received.isoformat()}").strip()

    db.session.commit()
    flash("Marked as received and stock updated.", "success")
    return redirect(url_for("inventory.list_orders"))

@inventory_bp.route("/import-settings", methods=["GET", "POST"], endpoint="import_settings")
@login_required
def import_settings():
    # Ð¿Ñ€Ð¾ÑÑ‚Ð°Ñ Ð·Ð°Ñ‰Ð¸Ñ‚Ð°: Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð°Ð´Ð¼Ð¸Ð½/ÑÑƒÐ¿ÐµÑ€Ð°Ð´Ð¼Ð¸Ð½
    if getattr(current_user, "role", None) not in (ROLE_ADMIN, ROLE_SUPERADMIN):
        abort(403)

    if request.method == "POST":
        ocr_on = 1 if request.form.get("pdf_ocr_enabled") == "on" else 0
        set_setting("pdf_ocr_enabled", bool(ocr_on))
        flash("ÐÐ°ÑÑ‚Ñ€Ð¾Ð¹ÐºÐ¸ ÑÐ¾Ñ…Ñ€Ð°Ð½ÐµÐ½Ñ‹.", "success")
        return redirect(url_for("inventory.import_settings"))

    ocr_enabled = bool(get_setting("pdf_ocr_enabled", False))
    return render_template("import_settings.html", ocr_enabled=ocr_enabled)
@inventory_bp.route('/reports/create_return_invoice', methods=['POST'])
@login_required
def create_return_invoice():
    if current_user.role not in ['superadmin', 'admin']:
        flash("Access denied", "danger")
        return redirect(url_for('inventory.reports'))

    # Ð¸Ð´ÐµÐ½Ñ‚Ð¸Ñ„Ð¸ÐºÐ°Ñ‚Ð¾Ñ€Ñ‹ Ð¸ÑÑ…Ð¾Ð´Ð½Ð¾Ð¹ Ð³Ñ€ÑƒÐ¿Ð¿Ñ‹ (Ð½Ð° Ð²ÑÑÐºÐ¸Ð¹ ÑÐ»ÑƒÑ‡Ð°Ð¹)
    issued_to_old     = (request.form.get('issued_to_old') or request.form.get('issued_to') or '').strip()
    reference_job_old = (request.form.get('reference_job_old') or request.form.get('reference_job') or '').strip() or None
    s                 = (request.form.get('issue_date_old') or request.form.get('issue_date') or '').strip()
    issued_by         = (request.form.get('issued_by') or '').strip()
    issue_date_old    = _parse_dt_flex(s)

    # Ð²Ñ‹Ð±Ñ€Ð°Ð½Ð½Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð´Ð»Ñ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ð°
    line_ids = request.form.getlist('line_ids') or request.form.getlist('line_ids[]')
    if not line_ids:
        flash("No lines selected.", "warning")
        return redirect(url_for('inventory.reports'))

    try:
        line_ids = [int(x) for x in line_ids]
    except ValueError:
        flash("Invalid selection.", "danger")
        return redirect(url_for('inventory.reports'))

    # Ð¿Ð¾Ð´ ÐºÐ°Ð¶Ð´ÑƒÑŽ ÑÑ‚Ñ€Ð¾ÐºÑƒ Ð²Ð¾Ð·ÑŒÐ¼Ñ‘Ð¼ qty_X
    rows = IssuedPartRecord.query.filter(IssuedPartRecord.id.in_(line_ids)).all()
    if not rows:
        flash("Selected lines not found.", "warning")
        return redirect(url_for('inventory.reports'))

    created = 0
    for r in rows:
        qty_raw = request.form.get(f"qty_{r.id}")
        try:
            qty = int(qty_raw or 0)
        except Exception:
            qty = 0
        qty = max(0, min(qty, int(r.quantity or 0)))  # Ð½ÐµÐ»ÑŒÐ·Ñ Ð²ÐµÑ€Ð½ÑƒÑ‚ÑŒ Ð±Ð¾Ð»ÑŒÑˆÐµ, Ñ‡ÐµÐ¼ Ð²Ñ‹Ð´Ð°Ð»Ð¸
        if qty <= 0:
            continue

        # ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ð½ÑƒÑŽ Ð·Ð°Ð¿Ð¸ÑÑŒ (Ð¾Ñ‚Ñ€Ð¸Ñ†Ð°Ñ‚ÐµÐ»ÑŒÐ½Ð¾Ðµ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾)
        ret = IssuedPartRecord(
            part_id=r.part_id,
            quantity=-qty,
            issued_to=r.issued_to,
            reference_job=f"RETURN {r.reference_job or ''}".strip(),
            issued_by=current_user.username,
            issue_date=datetime.utcnow(),
            unit_cost_at_issue=r.unit_cost_at_issue,
        )
        # Ð¿Ñ€Ð¸ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ðµ Ð½Ð° ÑÐºÐ»Ð°Ð´ Ð´Ð¾Ð±Ð°Ð²Ð¸Ð¼ ÐºÐ¾Ð»-Ð²Ð¾ Ð¾Ð±Ñ€Ð°Ñ‚Ð½Ð¾
        part = Part.query.get(r.part_id)
        if part:
            part.quantity = int(part.quantity or 0) + qty

        db.session.add(ret)
        created += 1

    if created == 0:
        flash("Nothing to return.", "warning")
        return redirect(url_for('inventory.reports'))

    db.session.commit()
    flash(f"Return invoice created ({created} lines).", "success")
    return redirect(url_for('inventory.reports'))

@inventory_bp.route('/reports/delete_return_invoice', methods=['POST'])
@login_required
def delete_return_invoice():
    # WCCR ISSUE SAFETY V2.1 - legacy destructive action blocked
    current_app.logger.warning(
        "WCCR blocked legacy issue deletion: delete_return_invoice; user_id=%s",
        getattr(current_user, "id", None),
    )
    flash("Invoice deletion is temporarily disabled while safe cancellation is being implemented.", "warning")
    return redirect(url_for("inventory.reports_grouped"))

@inventory_bp.route('/reports/return_selected', methods=['POST'])
@login_required
def return_selected():
    from flask import request, redirect, url_for, flash
    from sqlalchemy import func
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from extensions import db
    from flask_login import current_user

    from models import (
        IssuedPartRecord,
        ReturnDestination,
        Part,
        SupplierReturnBatch,
        SupplierReturnItem,
    )
    from services.lot_costing import pick_receipt_line_for_return, receipt_line_base_cost
    from services.supplier_returns_services import post_batch

    def _back_to_same_invoice(default_invoice_number=None):
        inv_no = default_invoice_number

        if inv_no is None:
            raw_ids = request.form.getlist('record_ids[]') or request.form.getlist('record_ids')
            try:
                ids = [int(x) for x in raw_ids if str(x).strip()]
            except ValueError:
                ids = []

            if ids:
                first_row = IssuedPartRecord.query.filter(IssuedPartRecord.id == ids[0]).first()
                if first_row:
                    inv_no = getattr(first_row, "invoice_number", None)

        if inv_no is not None:
            return redirect(url_for('inventory.reports_grouped', invoice_number=inv_no))

        return redirect(request.referrer or url_for('inventory.reports_grouped'))

    if current_user.role not in ['superadmin', 'admin']:
        flash("Access denied", "danger")
        return _back_to_same_invoice()

    LA_TZ = ZoneInfo("America/Los_Angeles")
    now_la = datetime.now(LA_TZ)
    now_dt = now_la.astimezone(timezone.utc).replace(tzinfo=None)

    raw_ids = request.form.getlist('record_ids[]') or request.form.getlist('record_ids')
    try:
        selected_ids = [int(x) for x in raw_ids if str(x).strip()]
    except ValueError:
        selected_ids = []

    if not selected_ids:
        flash("No rows selected.", "warning")
        return _back_to_same_invoice()

    rows = IssuedPartRecord.query.filter(IssuedPartRecord.id.in_(selected_ids)).all()
    if not rows:
        flash("Selected records not found.", "warning")
        return _back_to_same_invoice()

    issued_by = getattr(current_user, 'username', '') or 'system'
    first = rows[0]
    inv_no_first = getattr(first, "invoice_number", None)

    batch_issued_to = first.issued_to
    batch_reference = (first.reference_job or '').strip() or 'STOCK'
    return_reference = f"RETURN {batch_reference.upper()}"
    batch_location = first.location

    created: list[IssuedPartRecord] = []
    vendor_groups: dict[str, list[dict]] = {}

    for src in rows:
        try:
            want = int(request.form.get(f"qty_{src.id}", "1") or "1")
        except ValueError:
            want = 1

        if want <= 0:
            continue

        already = _already_returned_qty_for_source(src)
        issued_qty = int(src.quantity or 0)
        if issued_qty <= 0:
            continue

        max_can_return = max(0, issued_qty - already)
        qty = min(want, max_can_return)
        if qty <= 0:
            continue

        r_to = (request.form.get(f"return_to_{src.id}") or "").strip().upper()
        r_dest_raw = (request.form.get(f"return_dest_{src.id}") or "").strip()

        dest_id = None

        if r_to not in ("STOCK", "VENDOR"):
            flash("Please select Return To (STOCK or VENDOR) for all returned lines.", "danger")
            db.session.rollback()
            return _back_to_same_invoice(inv_no_first)

        if r_to == "VENDOR":
            if not r_dest_raw:
                flash("Please select Vendor Company for all VENDOR return lines.", "danger")
                db.session.rollback()
                return _back_to_same_invoice(inv_no_first)

            if r_dest_raw.isdigit():
                dest_id = int(r_dest_raw)
            else:
                name = r_dest_raw.strip()
                existing = (
                    db.session.query(ReturnDestination)
                    .filter(func.lower(ReturnDestination.name) == name.lower())
                    .first()
                )
                if not existing:
                    existing = ReturnDestination(name=name, is_active=True)
                    db.session.add(existing)
                    db.session.flush()
                dest_id = existing.id

        pn = None
        if getattr(src, "part", None) and getattr(src.part, "part_number", None):
            pn = (src.part.part_number or "").strip()
        else:
            p = Part.query.get(src.part_id)
            pn = (p.part_number or "").strip() if p else None

        raw_inv_ref = (getattr(src, "inv_ref", None) or "").strip()
        receipt_inv = raw_inv_ref
        is_stock_issue = (not raw_inv_ref) or (raw_inv_ref.upper() == "STOCK")

        if not pn:
            flash(f"Cannot create return: missing part_number for source row id={src.id}.", "danger")
            db.session.rollback()
            return _back_to_same_invoice(inv_no_first)

        line = None

        if not is_stock_issue:
            line, _cs = pick_receipt_line_for_return(
                part_number=pn,
                inv_ref=receipt_inv,
            )
            if not line:
                flash(
                    f"Cannot create BASE return: receipt line not found for part {pn} "
                    f"with supplier invoice '{receipt_inv}'. "
                    f"Tip: if invoice contains multiple numbers, separate them with space/comma.",
                    "danger",
                )
                db.session.rollback()
                return _back_to_same_invoice(inv_no_first)

            base_cost = round(float(receipt_line_base_cost(line) or 0.0), 2)
        else:
            issued_cost = getattr(src, "unit_cost_at_issue", None)
            if issued_cost is None:
                issued_cost = 0.0
            try:
                base_cost = round(float(issued_cost or 0.0), 2)
            except Exception:
                base_cost = 0.0

        src_inv_no = getattr(src, "invoice_number", None)
        src_inv_key = None
        if src_inv_no is not None:
            try:
                src_inv_key = str(int(src_inv_no))
            except Exception:
                src_inv_key = (str(src_inv_no).strip() or None)

        ret = IssuedPartRecord(
            part_id=src.part_id,
            quantity=-qty,
            issued_to=src.issued_to,
            issued_by=issued_by,
            reference_job=return_reference,
            issue_date=now_dt,
            unit_cost_at_issue=base_cost,
            location=src.location,
            inv_ref=(src_inv_key or None),
            return_to=r_to,
            return_destination_id=dest_id,
            source_receipt_line_id=getattr(line, "id", None),
            cost_source="BASE_RETURN",
        )

        db.session.add(ret)
        db.session.flush()  # Ð²Ð°Ð¶Ð½Ð¾: Ð½ÑƒÐ¶ÐµÐ½ ret.id Ð´Ð»Ñ ÑÐ²ÑÐ·Ð¸ Ñ supplier return
        created.append(ret)

        p_obj = getattr(src, "part", None) or Part.query.get(src.part_id)
        if p_obj:
            p_obj.quantity = (p_obj.quantity or 0) + qty
            db.session.add(p_obj)

        if r_to == "VENDOR":
            try:
                part = getattr(src, "part", None) or Part.query.get(src.part_id)
                if not part:
                    continue

                supplier_label = None
                if dest_id:
                    dest_obj = db.session.get(ReturnDestination, dest_id)
                    if dest_obj and dest_obj.name:
                        supplier_label = dest_obj.name

                if not supplier_label:
                    supplier_label = (r_dest_raw or "").strip() or "VENDOR"

                # Ð¼Ð¾Ð¶Ð½Ð¾ Ð´Ð¾Ð±Ð°Ð²Ð¸Ñ‚ÑŒ Ð´Ð°Ñ‚Ñƒ Ðº supplier, ÐºÐ°Ðº Ñƒ Ñ‚ÐµÐ±Ñ Ð² Ð´Ñ€ÑƒÐ³Ð¸Ñ… batch
                supplier_label = f"{supplier_label} {now_la.strftime('%m/%d/%y')}"

                tech_job_label = f"{(src.issued_to or '').strip()} {(src.reference_job or '').strip()}".strip()

                vendor_groups.setdefault(supplier_label, []).append({
                    "ret": ret,
                    "part_number": part.part_number,
                    "part_name": part.name,
                    "qty": qty,
                    "unit_cost": ret.unit_cost_at_issue or 0.0,
                    "location": ret.location,
                    "tech_note": tech_job_label,
                })

            except Exception as e:
                print("AUTO SUPPLIER RETURN PREP ERROR:", e)
                flash(f"Vendor return failed: {e}", "danger")
                # WCCR RETURN SAFETY V1.4B FIX
                db.session.rollback()
                return _back_to_same_invoice(inv_no_first)

    if not created:
        flash("Nothing to return.", "warning")
        db.session.rollback()
        return _back_to_same_invoice(inv_no_first)

    # one supplier batch per supplier
    for supplier_label, items in vendor_groups.items():
        try:
            first_ret = items[0]["ret"]

            batch_sr = SupplierReturnBatch(
                supplier_name=supplier_label,
                status="draft",
                created_by=current_user.username,
                source_kind="reports_return",
                source_return_record_id=first_ret.id,
            )
            db.session.add(batch_sr)
            db.session.flush()

            for row in items:
                item_sr = SupplierReturnItem(
                    batch_id=batch_sr.id,
                    part_number=row["part_number"],
                    part_name=row["part_name"],
                    qty_returned=row["qty"],
                    unit_cost=row["unit_cost"],
                    location=row["location"],
                    tech_note=row["tech_note"],
                    # WCCR RETURN SAFETY V1.4A
                    issued_part_record_id=row["ret"].id,
                )
                db.session.add(item_sr)

            db.session.flush()

            res = post_batch(batch_id=batch_sr.id, actor=current_user.username, commit=False)
            if not res.get("ok"):
                raise RuntimeError(res.get("errors"))

        except Exception as e:
            print("AUTO SUPPLIER RETURN ERROR:", e)
            flash(f"Vendor return failed for {supplier_label}: {e}", "danger")
            # WCCR RETURN SAFETY V1.4B FIX
            db.session.rollback()
            return _back_to_same_invoice(inv_no_first)

    try:
        batch = _create_batch_for_records(
            created,
            issued_to=batch_issued_to,
            issued_by=issued_by,
            reference_job=return_reference,
            issue_date=now_dt,
            location=batch_location,
        )
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        flash(f"Failed to create return invoice: {e}", "danger")
        return _back_to_same_invoice(inv_no_first)

    flash(f"Return invoice #{batch.invoice_number} created ({len(created)} lines).", "success")
    return redirect(url_for('inventory.reports_grouped', invoice_number=batch.invoice_number))

def _already_returned_qty_for_source(src) -> int:
    """
    Count quantity already returned against THIS source issue context.

    Source identity:
      - same part
      - same technician
      - same job
      - same source ISSUE invoice_number via return.inv_ref
      - same receipt line when available

    This keeps Invoice A, Invoice B and STOCK-issued invoices independent.
    """
    if src is None:
        return 0

    if (getattr(src, "quantity", 0) or 0) <= 0:
        return 0

    src_ref = (getattr(src, "reference_job", None) or "").strip()
    if not src_ref:
        return 0

    want_return_ref = f"RETURN {src_ref.upper()}"

    # return_selected() stores source issue invoice_number in ret.inv_ref
    src_invoice_number = getattr(src, "invoice_number", None)

    src_invoice_key = None
    if src_invoice_number is not None:
        try:
            src_invoice_key = str(int(src_invoice_number))
        except Exception:
            src_invoice_key = str(src_invoice_number).strip() or None

    q = (
        db.session.query(
            func.coalesce(
                func.sum(IssuedPartRecord.quantity),
                0
            )
        )
        .filter(
            IssuedPartRecord.part_id == src.part_id,
            IssuedPartRecord.issued_to == src.issued_to,
            IssuedPartRecord.quantity < 0,
            func.upper(
                func.coalesce(
                    IssuedPartRecord.reference_job,
                    ""
                )
            ) == want_return_ref,
        )
    )

    # Exact source ISSUE invoice.
    if src_invoice_key:
        q = q.filter(
            func.trim(
                func.coalesce(
                    IssuedPartRecord.inv_ref,
                    ""
                )
            ) == src_invoice_key
        )

    # For vendor-issued parts we can be even stricter:
    # match the exact GoodsReceiptLine when both sides have it.
    src_receipt_line_id = getattr(
        src,
        "source_receipt_line_id",
        None
    )

    if src_receipt_line_id is not None:
        q = q.filter(
            IssuedPartRecord.source_receipt_line_id
            == src_receipt_line_id
        )

    # WCCR STOCK RETURN FIX V1
    # A STOCK-issued source has no receipt line.
    # Do not count VENDOR returns from a different receipt lot
    # against this STOCK-issued quantity.
    if src_receipt_line_id is None:
        q = q.filter(
            IssuedPartRecord.source_receipt_line_id.is_(None)
        )

    total_neg = q.scalar() or 0

    return abs(int(total_neg))


@inventory_bp.get("/receiving/by-invoice/<path:inv>", endpoint="receiving_by_invoice")
@login_required
def receiving_by_invoice(inv):
    # ERP ACCESS 03A - RECEIVING BY INVOICE
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Receiving access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from flask import redirect, url_for, flash, request
    from sqlalchemy import func
    from extensions import db
    from models import GoodsReceipt  # Ð¸Ð»Ð¸ ReceivingBatch (ÐºÐ°Ðº Ñƒ Ñ‚ÐµÐ±Ñ Ð¼Ð¾Ð´ÐµÐ»ÑŒ Ð½Ð°Ð·Ñ‹Ð²Ð°ÐµÑ‚ÑÑ)

    inv = (inv or "").strip()
    if not inv:
        return redirect(url_for("inventory.receiving_list"))

    # Ð¸Ñ‰ÐµÐ¼ ÑÐ°Ð¼Ñ‹Ð¹ ÑÐ²ÐµÐ¶Ð¸Ð¹ batch Ð¿Ð¾ invoice_number (ÑÑ‚Ñ€Ð¾ÐºÐ¾Ð¹)
    batch = (
        db.session.query(GoodsReceipt)
        .filter(func.trim(GoodsReceipt.invoice_number) == inv)
        .order_by(
            GoodsReceipt.invoice_date.desc().nullslast(),
            GoodsReceipt.id.desc()
        )
        .first()
    )

    if not batch:
        flash(f"Receiving invoice not found: {inv}", "warning")
        # ÑƒÐ´Ð¾Ð±Ð½Ð¾ Ð²ÐµÑ€Ð½ÑƒÑ‚ÑŒ Ð² ÑÐ¿Ð¸ÑÐ¾Ðº receiving ÑƒÐ¶Ðµ Ñ Ð¿Ð¾Ð¸ÑÐºÐ¾Ð¼
        return redirect(url_for("inventory.receiving_list", q=inv))

    # âš ï¸ Ð¸Ð¼Ñ endpoint Ð¼Ð¾Ð¶ÐµÑ‚ Ð¾Ñ‚Ð»Ð¸Ñ‡Ð°Ñ‚ÑŒÑÑ: receiving_detail / receiving_view / receiving_edit
    return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))


@inventory_bp.get("/receiving", endpoint="receiving_list")
@login_required
def receiving_list():
    # ERP ACCESS 03A - RECEIVING LIST
    # DEFAULT preserves legacy behavior:
    # any authenticated user may view Receiving.
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Receiving access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    import time

    from sqlalchemy import func, inspect as sa_inspect
    from sqlalchemy.orm import selectinload

    from models import User

    started = time.perf_counter()

    current_app.logger.debug(
        "### DEBUG receiving_list USING MODEL %s FROM %s TABLENAME=%s",
        ReceivingBatch,
        __file__,
        getattr(ReceivingBatch, "__tablename__", "?"),
    )

    DEFAULT_LIMIT = 200
    SEARCH_LIMIT = 500

    global_q = (request.args.get("q") or "").strip()
    d1 = (request.args.get("date_from") or "").strip()
    d2 = (request.args.get("date_to") or "").strip()
    status = (request.args.get("status") or "").strip()

    # ============================================================
    # FILTER DATES
    # ============================================================

    def _parse_date(s):
        try:
            return datetime.strptime(s, "%Y-%m-%d").date()
        except Exception:
            return None

    d1p = _parse_date(d1)
    d2p = _parse_date(d2)

    # ============================================================
    # BASE QUERY
    # ============================================================

    from models import GoodsReceiptLine

    q = ReceivingBatch.query

    if status in ("draft", "posted"):
        q = q.filter(
            ReceivingBatch.status == status
        )

    if d1p:
        q = q.filter(
            or_(
                ReceivingBatch.invoice_date.is_(None),
                ReceivingBatch.invoice_date >= d1p,
            )
        )

    if d2p:
        q = q.filter(
            or_(
                ReceivingBatch.invoice_date.is_(None),
                ReceivingBatch.invoice_date <= d2p,
            )
        )

    # ============================================================
    # EAGER LOAD LINES
    #
    # Support both relationship names:
    # ReceivingBatch.items
    # ReceivingBatch.lines
    #
    # Also preload line.part if that relationship exists.
    # This removes the N+1 query problem.
    # ============================================================

    try:
        batch_mapper = sa_inspect(ReceivingBatch)

        relationship_names = {
            rel.key
            for rel in batch_mapper.relationships
        }

        line_rel_name = None

        if "items" in relationship_names:
            line_rel_name = "items"
        elif "lines" in relationship_names:
            line_rel_name = "lines"

        if line_rel_name:
            line_rel = batch_mapper.relationships[line_rel_name]
            line_attr = getattr(
                ReceivingBatch,
                line_rel_name,
            )

            loader = selectinload(line_attr)

            line_model = line_rel.mapper.class_
            line_mapper = sa_inspect(line_model)

            line_relationship_names = {
                rel.key
                for rel in line_mapper.relationships
            }

            if "part" in line_relationship_names:
                loader = loader.selectinload(
                    getattr(line_model, "part")
                )

            q = q.options(loader)

    except Exception:
        # Optimization must never break Receiving.
        current_app.logger.exception(
            "RECEIVING_LIST eager-load setup failed"
        )

    # ============================================================
    # ORDER
    # ============================================================


    # WCCR RECEIVING SEARCH V1.1
    # Filter before LIMIT, including historical invoices.
    if global_q:
        from sqlalchemy import exists, select

        pattern = f"%{global_q}%"

        matching_line = (
            select(GoodsReceiptLine.id)
            .where(
                GoodsReceiptLine.goods_receipt_id
                == ReceivingBatch.id
            )
            .where(
                or_(
                    GoodsReceiptLine.part_number.ilike(pattern),
                    GoodsReceiptLine.part_name.ilike(pattern),
                )
            )
            .exists()
        )

        q = q.filter(
            or_(
                ReceivingBatch.invoice_number.ilike(pattern),
                ReceivingBatch.supplier_name.ilike(pattern),
                matching_line,
            )
        )

    qry = q.order_by(
        ReceivingBatch.invoice_date.desc().nullslast(),
        ReceivingBatch.id.desc(),
    )

    # ============================================================
    # LIMIT
    #
    # Previously search removed ALL limits and could load the
    # entire receiving history into Python.
    # ============================================================

    if global_q:
        qry = qry.limit(SEARCH_LIMIT)

    elif not d1p and not d2p and not status:
        qry = qry.limit(DEFAULT_LIMIT)

    load_started = time.perf_counter()

    batches = qry.all()

    load_elapsed = time.perf_counter() - load_started

    # ============================================================
    # SEARCH
    # ============================================================


    search_started = time.perf_counter()
    search_elapsed = time.perf_counter() - search_started

    # ============================================================
    # TOTALS
    # ============================================================

    totals_started = time.perf_counter()

    totals = {}

    for b in batches:
        try:
            lines = (
                getattr(b, "items", None)
                or getattr(b, "lines", None)
                or []
            )

            total = 0.0

            for ln in lines:
                qty = (
                    getattr(ln, "qty", None)
                    or getattr(
                        ln,
                        "quantity",
                        0,
                    )
                    or 0
                )

                cost = (
                    getattr(
                        ln,
                        "unit_cost",
                        None,
                    )
                    or getattr(
                        ln,
                        "price",
                        None,
                    )
                    or 0.0
                )

                try:
                    total += (
                        float(cost)
                        * int(qty)
                    )
                except Exception:
                    pass

            totals[b.id] = total

        except Exception:
            totals[b.id] = 0.0

    totals_elapsed = (
        time.perf_counter()
        - totals_started
    )

    # ============================================================
    # PERMISSIONS
    # ============================================================

    can_admin = bool(
        getattr(
            current_user,
            "is_superadmin",
            False,
        )
        or getattr(
            current_user,
            "is_super_admin",
            False,
        )
        or getattr(
            current_user,
            "is_admin",
            False,
        )
    )

    # ============================================================
    # USER MAP
    #
    # Usernames change very rarely, so do not hit the DB on every
    # Receiving page load. Cache the map for 60 seconds.
    # ============================================================

    users_started = time.perf_counter()

    user_ids = set()

    for b in batches:
        for uid in (
            getattr(b, "created_by", None),
            getattr(b, "updated_by", None),
            getattr(b, "posted_by", None),
        ):
            if uid:
                try:
                    user_ids.add(int(uid))
                except Exception:
                    pass

    now_mono = time.monotonic()

    if now_mono < _RECEIVING_USER_MAP_CACHE["expires_at"]:
        cached_map = _RECEIVING_USER_MAP_CACHE["value"]

    else:
        user_query_started = time.perf_counter()

        # Load only two scalar columns instead of full User objects.
        rows = (
            db.session.query(
                User.id,
                User.username,
            )
            .all()
        )

        cached_map = {
            int(uid): username
            for uid, username in rows
        }

        _RECEIVING_USER_MAP_CACHE["value"] = cached_map
        _RECEIVING_USER_MAP_CACHE["expires_at"] = now_mono + 60.0

        user_query_elapsed = (
            time.perf_counter()
            - user_query_started
        )

        if user_query_elapsed >= 0.5:
            current_app.logger.warning(
                "RECEIVING USER_MAP QUERY SLOW | "
                "elapsed=%.3fs | users=%s",
                user_query_elapsed,
                len(cached_map),
            )

    user_map = {
        uid: cached_map.get(uid, str(uid))
        for uid in user_ids
    }

    users_elapsed = (
        time.perf_counter()
        - users_started
    )
    # ============================================================
    # PERF
    # ============================================================

    before_render = time.perf_counter()

    current_app.logger.warning(
        "RECEIVING_LIST PERF | "
        "rows=%s | "
        "db_load=%.3fs | "
        "search=%.3fs | "
        "totals=%.3fs | "
        "users=%.3fs | "
        "before_render=%.3fs | "
        "q=%r",
        len(batches),
        load_elapsed,
        search_elapsed,
        totals_elapsed,
        users_elapsed,
        before_render - started,
        global_q or None,
    )

    return render_template(
        "receiving_list.html",
        batches=batches,
        totals=totals,
        can_admin=can_admin,
        limit=DEFAULT_LIMIT,
        user_map=user_map,
        filters={
            "q": global_q,
            "date_from": d1,
            "date_to": d2,
            "status": status,
        },
    )

def _batch_consumed_forbid_unpost(batch) -> bool:
    """
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ True ÐµÑÐ»Ð¸ Ð¸Ð· Ð­Ð¢ÐžÐ“Ðž Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð° ÑƒÐ¶Ðµ Ñ‡Ñ‚Ð¾-Ñ‚Ð¾ ÑƒÑˆÐ»Ð¾ Ñ‚ÐµÑ…Ð½Ð¸ÐºÐ°Ð¼.
    Ð’ ÑÑ‚Ð¾Ð¼ ÑÐ»ÑƒÑ‡Ð°Ðµ unpost ÐÐ•Ð›Ð¬Ð—Ð¯ Ð´ÐµÐ»Ð°Ñ‚ÑŒ (Ð¸Ð½Ð°Ñ‡Ðµ ÑÐ»Ð¾Ð¼Ð°ÐµÑˆÑŒ Ð¾ÑÑ‚Ð°Ñ‚ÐºÐ¸).

    Ð›Ð¾Ð³Ð¸ÐºÐ°:
    - ÑÐ¾Ð±ÐµÑ€Ñ‘Ð¼ Ð²ÑÐµ part_number Ð¸Ð· ÑÑ‚Ñ€Ð¾Ðº Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð° (batch.items / batch.lines)
    - Ð½Ð°Ð¹Ð´Ñ‘Ð¼ Part.id Ð´Ð»Ñ ÑÑ‚Ð¸Ñ… part_number
    - Ð¿Ñ€Ð¾Ð²ÐµÑ€Ð¸Ð¼ IssuedPartRecord Ð¿Ð¾ ÑÑ‚Ð¸Ð¼ Part.id
    - ÐµÑÐ»Ð¸ ÐµÑÑ‚ÑŒ Ñ…Ð¾Ñ‚Ñ Ð±Ñ‹ Ð¾Ð´Ð½Ð° Ð²Ñ‹Ð´Ð°Ñ‡Ð° -> True
    """
    from sqlalchemy import func
    from extensions import db
    from models import Part, IssuedPartRecord

    # Ð¿Ð¾Ð»ÑƒÑ‡Ð°ÐµÐ¼ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð¿Ð°Ñ€Ñ‚Ð¸Ð¸
    lines = (
        getattr(batch, "lines", None)
        or getattr(batch, "items", None)
        or []
    )

    # ÑÐ¾Ð±ÐµÑ€Ñ‘Ð¼ PN Ð¸Ð· ÑÑ‚Ñ€Ð¾Ðº
    part_numbers_upper = []
    for it in lines:
        pn = (getattr(it, "part_number", "") or "").strip()
        if pn:
            part_numbers_upper.append(pn.upper())

    # ÐµÑÐ»Ð¸ Ð½ÐµÑ‚ Ð½Ð¾Ñ€Ð¼Ð°Ð»ÑŒÐ½Ñ‹Ñ… PN -> ÑÑ‡Ð¸Ñ‚Ð°ÐµÐ¼ Ñ‡Ñ‚Ð¾ Ñ€Ð°ÑÑ…Ð¾Ð´ Ð½Ðµ Ð´Ð¾ÐºÐ°Ð·Ð°Ð½ => unpost Ñ€Ð°Ð·Ñ€ÐµÑˆÐ°ÐµÐ¼
    if not part_numbers_upper:
        return False

    # Ð½Ð°Ð¹Ð´Ñ‘Ð¼ ID Ð´ÐµÑ‚Ð°Ð»ÐµÐ¹ Ð¿Ð¾ PN
    part_ids = [
        row[0]
        for row in (
            db.session.query(Part.id)
            .filter(func.upper(func.trim(Part.part_number)).in_(part_numbers_upper))
            .all()
        )
    ]

    if not part_ids:
        # Ð½Ðµ Ð½Ð°ÑˆÐ»Ð¸ Part Ð²Ð¾Ð¾Ð±Ñ‰Ðµ -> ÑÑ‡Ð¸Ñ‚Ð°ÐµÐ¼ Ñ‡Ñ‚Ð¾ Ð½ÐµÑ‡ÐµÐ³Ð¾ ÑÐ²ÐµÑ€ÑÑ‚ÑŒ => Ð½Ðµ Ð±Ð»Ð¾ÐºÐ¸Ñ€ÑƒÐµÐ¼
        return False

    # Ð¸Ñ‰ÐµÐ¼ Ñ…Ð¾Ñ‚ÑŒ Ð¾Ð´Ð½Ñƒ Ð²Ñ‹Ð´Ð°Ñ‡Ñƒ Ð¿Ð¾ ÑÑ‚Ð¸Ð¼ Part.id
    used = (
        db.session.query(IssuedPartRecord.id)
        .filter(IssuedPartRecord.part_id.in_(part_ids))
        .limit(1)
        .first()
    )

    # True => Ð£Ð–Ð• Ð•Ð¡Ð¢Ð¬ Ð ÐÐ¡Ð¥ÐžÐ” -> Ð±Ð»Ð¾ÐºÐ¸Ñ€ÑƒÐµÐ¼ unpost
    return used is not None


# --- Receiving: post/unpost toggle -------------------------------------------

@inventory_bp.post("/receiving/<int:batch_id>/toggle", endpoint="receiving_toggle")
@login_required
def receiving_toggle(batch_id: int):
    from flask import flash, redirect, url_for, current_app
    from flask_login import current_user
    from extensions import db
    from models import ReceivingBatch
    from services.receiving import post_receiving_batch, unpost_receiving_batch

    log = current_app.logger

    # --- ÐºÑ‚Ð¾ Ð¼Ð¾Ð¶ÐµÑ‚ Ð¶Ð°Ñ‚ÑŒ Post / Unpost Ñ‡ÐµÑ€ÐµÐ· toggle ---
    role_low = (getattr(current_user, "role", "") or "").strip().lower()
    is_adminish = (
        role_low in ("admin", "superadmin")
        or getattr(current_user, "is_admin", False)
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )
    # ERP ACCESS 03A - RECEIVING TOGGLE
    # Authorization is evaluated after we know whether this
    # request is POST or UNPOST. Existing business guards below
    # remain unchanged.

    batch = db.session.get(ReceivingBatch, batch_id)
    if not batch:
        flash("Batch not found.", "warning")
        return redirect(url_for("inventory.receiving_list"))

    status_now = (getattr(batch, "status", "") or "").strip().lower()
    was_posted_at = getattr(batch, "posted_at", None)

    receiving_action_permission = (
        "erp.receiving.unpost"
        if status_now == "posted"
        else "erp.receiving.post"
    )

    receiving_module_allowed = ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    )

    receiving_action_allowed = ErpAccessService.is_allowed(
        current_user,
        receiving_action_permission,
        default_allowed=is_adminish,
    )

    if not (
        receiving_module_allowed
        and receiving_action_allowed
    ):
        flash(
            "Access denied for this Receiving operation.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.receiving_detail",
                batch_id=batch_id,
            )
        )

    # =========================================================
    # CASE 1: ÑÐµÐ¹Ñ‡Ð°Ñ Ð½Ðµ POSTED -> Ñ…Ð¾Ñ‚Ð¸Ð¼ POST (Ð¿Ñ€Ð¸Ñ…Ð¾Ð´ Ð½Ð° ÑÐºÐ»Ð°Ð´)
    # =========================================================
    if status_now != "posted":
        # Ð·Ð°Ñ‰Ð¸Ñ‚Ð° Ð¾Ñ‚ Ð´Ð²Ð¾Ð¹Ð½Ð¾Ð³Ð¾ Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð°:
        # ÐµÑÐ»Ð¸ batch ÑƒÐ¶Ðµ ÐºÐ¾Ð³Ð´Ð°-Ñ‚Ð¾ Ð±Ñ‹Ð» Ð¿Ñ€Ð¾Ð²ÐµÐ´Ñ‘Ð½ (posted_at Ð½Ðµ Ð¿ÑƒÑÑ‚Ð¾Ð¹),
        # Ñ‚Ð¾ ÑÐºÐ»Ð°Ð´ Ð¿Ð¾Ð²Ñ‚Ð¾Ñ€Ð½Ð¾ Ð½Ðµ Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼, Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð²ÐµÑ€Ð½Ñ‘Ð¼ ÑÑ‚Ð°Ñ‚ÑƒÑ "posted".
        if was_posted_at:
            log.warning(
                "[RECEIVING_TOGGLE] Batch %s already had stock applied earlier "
                "(posted_at=%s). Setting status back to POSTED without re-applying stock.",
                batch.id, was_posted_at
            )
            batch.status = "posted"
            db.session.commit()
            flash("Batch marked as POSTED (stock was already applied earlier).", "info")
            return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

        # Ð½Ð¾Ñ€Ð¼Ð°Ð»ÑŒÐ½Ñ‹Ð¹ Ð¿ÑƒÑ‚ÑŒ: Ð¿ÐµÑ€Ð²Ð°Ñ Ð¿Ñ€Ð¾Ð²Ð¾Ð´ÐºÐ° -> Ð¿Ð»ÑŽÑÑƒÐµÐ¼ Ð¾ÑÑ‚Ð°Ñ‚Ð¾Ðº Ñ‡ÐµÑ€ÐµÐ· ÑÐµÑ€Ð²Ð¸Ñ
        try:
            post_receiving_batch(
                batch.id,
                getattr(current_user, "id", None)
            )
            flash(
                f"Batch #{batch.id} posted and stock updated.",
                "success"
            )
        except Exception as e:
            db.session.rollback()
            log.exception(
                "[RECEIVING_TOGGLE] post failed for batch %s",
                batch.id
            )
            flash(f"Failed to post: {e}", "danger")

        return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

    # =========================================================
    # CASE 2: ÑÐµÐ¹Ñ‡Ð°Ñ POSTED -> Ñ…Ð¾Ñ‚Ð¸Ð¼ UNPOST (ÑÐ½ÑÑ‚ÑŒ ÑÐ¾ ÑÐºÐ»Ð°Ð´Ð°)
    # =========================================================
    # helper: ÑÑƒÐ¿ÐµÑ€-Ð°Ð´Ð¼Ð¸Ð½?
    def is_superadmin(u) -> bool:
        r = (getattr(u, "role", "") or "").strip().lower()
        return (
            r == "superadmin"
            or getattr(u, "is_superadmin", False)
            or getattr(u, "is_super_admin", False)
        )

    # Ð•ÑÐ»Ð¸ Ð¿Ð°Ñ€Ñ‚Ð¸Ñ ÑƒÐ¶Ðµ "Ð¿Ð¾Ñ‚Ñ€ÐµÐ±Ð»ÐµÐ½Ð°" (Ð¸Ð· Ð½ÐµÑ‘ Ñ‡Ñ‚Ð¾-Ñ‚Ð¾ Ð²Ñ‹Ð´Ð°Ð»Ð¸ Ñ‚ÐµÑ…Ð½Ð¸ÐºÑƒ Ð¿Ð¾ÑÐ»Ðµ Ð¿Ð¾ÑÑ‚Ð¸Ð½Ð³Ð°),
    # Ñ‚Ð¾ Ð¼Ñ‹ Ð½Ðµ Ð´Ð°Ñ‘Ð¼ Ð¾Ð±Ñ‹Ñ‡Ð½Ð¾Ð¼Ñƒ Ð°Ð´Ð¼Ð¸Ð½Ñƒ ÑÐ½Ð¸Ð¼Ð°Ñ‚ÑŒ ÑÐºÐ»Ð°Ð´, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ ÑƒÐ¹Ñ‚Ð¸ Ð² Ð¼Ð¸Ð½ÑƒÑ.
    # superadmin Ð¼Ð¾Ð¶ÐµÑ‚ ÑÐ´ÐµÐ»Ð°Ñ‚ÑŒ Ñ„Ð¾Ñ€Ñ-Ñ‡Ð¸ÑÑ‚ÐºÑƒ Ñ‡ÐµÑ€ÐµÐ· Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½ÑƒÑŽ ÐºÐ½Ð¾Ð¿ÐºÑƒ /receiving/<id>/unpost.
    if _batch_consumed_forbid_unpost(batch):
        log.debug(
            "[RECEIVING_TOGGLE] Blocked UNPOST for batch %s: already consumed.",
            batch.id,
        )

        if not is_superadmin(current_user):
            flash(
                "Cannot unpost: items from this batch were already issued to technicians.",
                "danger"
            )
            return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

        # ÑÑƒÐ¿ÐµÑ€-Ð°Ð´Ð¼Ð¸Ð½Ñƒ Ð½Ðµ Ð´ÐµÐ»Ð°ÐµÐ¼ Ð°Ð²Ñ‚Ð¾-rollback Ñ‚ÑƒÑ‚,
        # Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ðµ ÑÐ»Ð¾Ð²Ð¸Ñ‚ÑŒ Ð½ÐµÐ¾Ð¶Ð¸Ð´Ð°Ð½Ð½Ñ‹Ð¹ Ð¼Ð¸Ð½ÑƒÑ: Ð¾Ð½ Ð´Ð¾Ð»Ð¶ÐµÐ½ Ð½Ð°Ð¶Ð°Ñ‚ÑŒ ÑÐ²Ð¾ÑŽ Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½ÑƒÑŽ Unpost ÐºÐ½Ð¾Ð¿ÐºÑƒ,
        # ÐºÐ¾Ñ‚Ð¾Ñ€Ð°Ñ Ð¸Ð´Ñ‘Ñ‚ Ð½Ð° /receiving/<id>/unpost (Ñ‚Ð°Ð¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ superadmin).
        flash(
            "This batch was already consumed. Use SUPERADMIN Unpost button instead.",
            "warning"
        )
        return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

    # Ð½Ð¾Ñ€Ð¼Ð°Ð»ÑŒÐ½Ð¾: Ð¿Ð°Ñ€Ñ‚Ð¸Ñ posted Ð¸ Ð½Ðµ Ð±Ñ‹Ð»Ð° Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ð½Ð° -> Ð¼Ð¾Ð¶Ð½Ð¾ Ð±ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ð¾ ÑÐ½ÑÑ‚ÑŒ ÑÐ¾ ÑÐºÐ»Ð°Ð´Ð°
    try:
        unpost_receiving_batch(
            batch.id,
            getattr(current_user, "id", None)
        )
        flash(
            f"Batch #{batch.id} reverted to draft and stock rolled back.",
            "warning"
        )
    except Exception as e:
        db.session.rollback()
        log.exception(
            "[RECEIVING_TOGGLE] unpost failed for batch %s",
            batch.id
        )
        flash(f"Failed to unpost: {e}", "danger")

    return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

@inventory_bp.get("/receiving/new", endpoint="receiving_new")
@login_required
def receiving_new():
    from flask import flash, redirect, url_for
    from flask_login import current_user

    role = (getattr(current_user, "role", "") or "").lower()

    # ERP ACCESS 03A - RECEIVING NEW
    legacy_create_allowed = (
        role in ("admin", "superadmin")
    )

    if not (
        ErpAccessService.is_allowed(
            current_user,
            "erp.receiving.access",
            default_allowed=True,
        )
        and ErpAccessService.is_allowed(
            current_user,
            "erp.receiving.create",
            default_allowed=legacy_create_allowed,
        )
    ):
        flash(
            "Access denied: you cannot create Receiving batches.",
            "danger",
        )
        return redirect(
            url_for("inventory.receiving_list")
        )

    # ÐÐ˜Ð§Ð•Ð“Ðž Ð½Ðµ Ñ„Ð»ÑÑˆÐ¸Ñ‚ÑŒ Ð¿Ñ€Ð¾ "only superadmin can edit Receiving"
    # Ð¿Ð¾Ñ‚Ð¾Ð¼Ñƒ Ñ‡Ñ‚Ð¾ ÑÑ‚Ð¾ Ð½Ðµ Ñ€ÐµÐ´Ð°ÐºÑ‚Ð¸Ñ€Ð¾Ð²Ð°Ð½Ð¸Ðµ ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÑŽÑ‰ÐµÐ³Ð¾, ÑÑ‚Ð¾ ÐÐžÐ’Ð«Ð™ (batch=None)

    return render_template(
        "receiving_edit.html",
        batch=None,
        today=datetime.utcnow().date()
    )


@inventory_bp.post("/receiving/<int:batch_id>/unpost", endpoint="receiving_unpost")
@login_required
def receiving_unpost(batch_id: int):
    if not _is_superadmin():
        flash("Access denied: only superadmin can unpost.", "danger")
        return redirect(url_for("inventory.receiving_detail", batch_id=batch_id))

    try:
        unpost_receiving_batch(batch_id, getattr(current_user, "id", None))
        flash("Batch unposted & stock rolled back.", "success")
    except Exception as e:
        current_app.logger.exception("Unpost failed")
        flash(f"Unpost failed: {e}", "danger")
    return redirect(url_for("inventory.receiving_detail", batch_id=batch_id))
# WCCR V1.3C - import endpoint
@inventory_bp.post(
    "/receiving/import/apply",
    endpoint="receiving_import_apply"
)
@inventory_bp.post("/receiving/save", endpoint="receiving_save")
@login_required
def receiving_save():
    """
    Ð¡Ð¾Ð·Ð´Ð°Ñ‘Ñ‚ Ð¸Ð»Ð¸ Ð¾Ð±Ð½Ð¾Ð²Ð»ÑÐµÑ‚ ReceivingBatch (GoodsReceipt) + ÑÑ‚Ñ€Ð¾ÐºÐ¸.
    Ð”Ð¾Ð±Ð°Ð²Ð»ÐµÐ½Ð¾:
      - extra_expenses (shipping/etc) Ð»ÐµÐ¶Ð¸Ñ‚ Ð² batch.extra_expenses
      - unit_cost ÑÑ‚Ñ€Ð¾Ðº Ð¿ÐµÑ€ÐµÑÑ‡Ð¸Ñ‚Ñ‹Ð²Ð°ÐµÑ‚ÑÑ Ñ ÑƒÑ‡Ñ‘Ñ‚Ð¾Ð¼ Ñ€Ð°ÑÐ¿Ñ€ÐµÐ´ÐµÐ»ÐµÐ½Ð¸Ñ extra_expenses
        Ð¿Ñ€Ð¾Ð¿Ð¾Ñ€Ñ†Ð¸Ð¾Ð½Ð°Ð»ÑŒÐ½Ð¾ (qty * base_cost).
    Ð•ÑÐ»Ð¸ action == "post", Ð²Ñ‹Ð·Ñ‹Ð²Ð°ÐµÐ¼ post_receiving_batch() Ñ‡Ñ‚Ð¾Ð±Ñ‹
    ÑÐ¿Ð¸ÑÐ°Ñ‚ÑŒ Ð² ÑÐºÐ»Ð°Ð´ Ð¸ Ð¿Ð¾Ð¼ÐµÑ‚Ð¸Ñ‚ÑŒ batch ÐºÐ°Ðº posted.
    """
    from flask import request, redirect, url_for, flash
    from datetime import datetime
    from flask_login import current_user

    from extensions import db
    from models import ReceivingBatch, ReceivingItem, Part
    from sqlalchemy import func

    today = datetime.utcnow().date()

    def _parse_invoice_date(raw: str | None):
        raw = (raw or "").strip()
        if not raw:
            return None
        for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
            try:
                return datetime.strptime(raw, fmt).date()
            except Exception:
                continue
        return None

    _v13c_pdf = None

    if request.endpoint == "inventory.receiving_import_apply":
        import hashlib
        import hmac
        from pathlib import Path
        from flask import session, abort, current_app

        state = session.get("wccr_v13c_import") or {}
        supplied = request.form.get("wccr_import_token", "")

        if (
            not supplied
            or not state.get("token")
            or not hmac.compare_digest(supplied, state["token"])
            or state.get("user_id") != str(
                getattr(current_user, "id", "")
            )
            or request.form.get("batch_id")
        ):
            abort(403)

        stored = state.get("stored_name", "")
        if not stored or Path(stored).name != stored:
            abort(400)

        directory = (
            Path(current_app.instance_path) / "uploads"
        ).resolve()
        pdf_path = directory / stored

        if (
            pdf_path.is_symlink()
            or not pdf_path.is_file()
            or pdf_path.resolve().parent != directory
        ):
            abort(400)

        raw = pdf_path.read_bytes()

        if (
            len(raw) > 10 * 1024 * 1024
            or not raw.startswith(b"%PDF-")
            or b"%%EOF" not in raw[-2048:]
            or hashlib.sha256(raw).hexdigest()
                != state.get("sha256")
        ):
            abort(400)

        _v13c_pdf = (
            pdf_path,
            raw,
            state.get("original_name") or stored,
        )

    f = request.form
    batch_id = (f.get("batch_id") or "").strip()
    action = (f.get("action") or "").strip().lower()
    force_existing = (f.get("force_existing") or "").strip() == "1"

    # Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼ extra_expenses ÐºÐ°Ðº float
    try:
        extra_expenses_total = float(f.get("extra_expenses") or 0.0)
    except Exception:
        extra_expenses_total = 0.0
    if extra_expenses_total < 0:
        extra_expenses_total = 0.0

    # ---------------- ROLE HELPERS ----------------
    role_low = (getattr(current_user, "role", "") or "").strip().lower()

    def is_super(u) -> bool:
        rl = (getattr(u, "role", "") or "").strip().lower()
        if rl == "superadmin":
            return True
        if getattr(u, "is_superadmin", False):
            return True
        if getattr(u, "is_super_admin", False):
            return True
        return False

    def is_adminish(u) -> bool:
        rl = (getattr(u, "role", "") or "").strip().lower()
        if rl in ("admin", "superadmin"):
            return True
        if getattr(u, "is_admin", False):
            return True
        if getattr(u, "is_superadmin", False):
            return True
        if getattr(u, "is_super_admin", False):
            return True
        return False

    user_is_super = is_super(current_user)
    user_is_adminish = is_adminish(current_user)

    # figure out: new batch or editing existing
    is_new_batch = (not batch_id) and (not force_existing)

    # ------------- ACCESS CONTROL -------------
    # 1) Ð½Ð¾Ð²Ñ‹Ð¹ Ð±Ð°Ñ‚Ñ‡ Ð¼Ð¾Ð¶ÐµÑ‚ ÑÐ¾Ð·Ð´Ð°Ñ‚ÑŒ admin / superadmin
    # 2) ÑÑƒÑ‰ÐµÑÑ‚Ð²ÑƒÑŽÑ‰Ð¸Ð¹ Ð±Ð°Ñ‚Ñ‡:
    #    - draft: admin Ð¸Ð»Ð¸ superadmin Ð¼Ð¾Ð¶ÐµÑ‚ Ñ€ÐµÐ´Ð°ÐºÑ‚Ð¸Ñ€Ð¾Ð²Ð°Ñ‚ÑŒ
    #    - posted:
    #         Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ðµ Ð°Ð´Ð¼Ð¸Ð½Ñ‹ Ñ€ÐµÐ´Ð°ÐºÑ‚Ð¸Ñ€Ð¾Ð²Ð°Ñ‚ÑŒ Ð½Ðµ Ð¼Ð¾Ð³ÑƒÑ‚;
    #         superadmin Ð¼Ð¾Ð¶ÐµÑ‚ Ð¿Ñ€Ð°Ð²Ð¸Ñ‚ÑŒ Ð¢ÐžÐ›Ð¬ÐšÐž ÑˆÐ°Ð¿ÐºÑƒ (supplier, invoice, date, notes, currency)
    #         Ð±ÐµÐ· Ð¸Ð·Ð¼ÐµÐ½ÐµÐ½Ð¸Ñ ÑÑ‚Ñ€Ð¾Ðº.
    # ========================================================
    # ERP ACCESS 03A - RECEIVING SAVE
    # ========================================================

    legacy_role_low = (
        getattr(current_user, "role", "")
        or ""
    ).strip().lower()

    legacy_adminish = (
        legacy_role_low in ("admin", "superadmin")
        or getattr(current_user, "is_admin", False)
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )

    legacy_super = (
        legacy_role_low == "superadmin"
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )

    module_allowed = ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    )

    access_batch = None
    access_status = ""

    if not is_new_batch:
        try:
            access_batch = db.session.get(
                ReceivingBatch,
                int(batch_id),
            )
        except Exception:
            access_batch = None

        if access_batch is not None:
            access_status = (
                getattr(
                    access_batch,
                    "status",
                    "",
                )
                or ""
            ).strip().lower()

    if is_new_batch:
        save_permission = (
            "erp.receiving.create"
        )
        save_default = legacy_adminish

    elif access_status == "posted":
        save_permission = (
            "erp.receiving.edit_posted"
        )
        save_default = legacy_super

    else:
        # Current registry intentionally treats editing a
        # DRAFT Receiving as part of Create Receiving.
        save_permission = (
            "erp.receiving.create"
        )
        save_default = legacy_adminish

    save_allowed = ErpAccessService.is_allowed(
        current_user,
        save_permission,
        default_allowed=save_default,
    )

    if not (
        module_allowed
        and save_allowed
    ):
        flash(
            "Access denied for this Receiving change.",
            "danger",
        )

        if access_batch is not None:
            return redirect(
                url_for(
                    "inventory.receiving_detail",
                    batch_id=access_batch.id,
                )
            )

        return redirect(
            url_for("inventory.receiving_list")
        )

    # Legacy guards later in this function must recognize
    # an explicit ERP ALLOW as authorized.
    if is_new_batch and save_allowed:
        user_is_adminish = True

    if (
        (not is_new_batch)
        and access_status == "posted"
        and save_allowed
    ):
        user_is_super = True

    # Receive & Post Stock requires BOTH save/create permission
    # and explicit POST permission.
    if action == "post":
        post_allowed = ErpAccessService.is_allowed(
            current_user,
            "erp.receiving.post",
            default_allowed=legacy_adminish,
        )

        if not (
            module_allowed
            and post_allowed
        ):
            flash(
                "Access denied: you cannot Post Receiving.",
                "danger",
            )

            if access_batch is not None:
                return redirect(
                    url_for(
                        "inventory.receiving_detail",
                        batch_id=access_batch.id,
                    )
                )

            return redirect(
                url_for("inventory.receiving_list")
            )

    if is_new_batch:
        if not user_is_adminish:
            flash("Access denied. Only admin or superadmin can create receiving.", "danger")
            return redirect(url_for("inventory.receiving_list"))

        batch = ReceivingBatch(created_by=getattr(current_user, "id", None))
        batch.status = "draft"
        batch.created_at = datetime.utcnow()

        # header fields
        batch.supplier_name = (f.get("supplier_name") or "").strip() or "UNKNOWN"
        batch.invoice_number = (f.get("invoice_number") or "").strip() or None

        # --- Ð’Ð°Ð»Ð¸Ð´Ð°Ñ†Ð¸Ñ Ð´Ð°Ñ‚Ñ‹: Ð½Ðµ Ð¿Ð¾Ð·Ð²Ð¾Ð»ÑÐµÐ¼ Ð±ÑƒÐ´ÑƒÑ‰ÐµÐµ ---
        inv_date_val = _parse_invoice_date(f.get("invoice_date"))
        if inv_date_val and inv_date_val > today:
            flash("Invoice date cannot be in the future.", "danger")
            return redirect(url_for("inventory.receiving_new"))
        batch.invoice_date = inv_date_val

        batch.currency = (f.get("currency") or "USD").strip()[:8] or "USD"
        batch.notes    = (f.get("notes") or "").strip() or None

    else:
        # existing batch
        try:
            batch = ReceivingBatch.query.get(int(batch_id))
        except Exception:
            batch = None

        if not batch:
            flash("Receiving batch not found.", "danger")
            return redirect(url_for("inventory.receiving_list"))

        status_low = (getattr(batch, "status", "") or "").strip().lower()

        # Ñ€ÐµÐ¶Ð¸Ð¼ "Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÑˆÐ°Ð¿ÐºÐ°" Ð´Ð»Ñ superadmin, ÐºÐ¾Ð³Ð´Ð° Ð¿Ð°Ñ€Ñ‚Ð¸Ñ ÑƒÐ¶Ðµ posted
        header_only_mode = False
        if status_low == "posted":
            if not user_is_super:
                flash("Batch is posted. Unpost first, then edit.", "danger")
                return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))
            header_only_mode = True

        # update header fields from form
        batch.supplier_name  = (f.get("supplier_name") or "").strip() or (batch.supplier_name or "UNKNOWN")
        batch.invoice_number = (f.get("invoice_number") or "").strip() or None

        # --- Ð’Ð°Ð»Ð¸Ð´Ð°Ñ†Ð¸Ñ Ð´Ð°Ñ‚Ñ‹: Ð½Ðµ Ð¿Ð¾Ð·Ð²Ð¾Ð»ÑÐµÐ¼ Ð±ÑƒÐ´ÑƒÑ‰ÐµÐµ ---
        inv_date_val = _parse_invoice_date(f.get("invoice_date"))
        if inv_date_val and inv_date_val > today:
            flash("Invoice date cannot be in the future.", "danger")
            return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))
        batch.invoice_date = inv_date_val

        batch.currency = ((f.get("currency") or "USD").strip()[:8] or "USD")
        batch.notes    = (f.get("notes") or "").strip() or None

        # Ð•ÑÐ»Ð¸ superadmin Ñ€ÐµÐ´Ð°ÐºÑ‚Ð¸Ñ€ÑƒÐµÑ‚ ÑƒÐ¶Ðµ posted Ð¿Ð°Ñ€Ñ‚Ð¸ÑŽ â€” Ð¼ÐµÐ½ÑÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ ÑˆÐ°Ð¿ÐºÑƒ,
        # ÑÑ‚Ñ€Ð¾ÐºÐ¸ ÐÐ• Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼.
        if header_only_mode:
            db.session.add(batch)
            db.session.commit()
            flash("Batch header updated.", "success")
            return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

        # draft-Ñ€ÐµÐ¶Ð¸Ð¼: Ð¼Ð¾Ð¶Ð½Ð¾ Ð¿Ñ€Ð°Ð²Ð¸Ñ‚ÑŒ Ð²ÑÑ‘, Ð¿ÐµÑ€ÐµÑÑ‚Ñ€Ð°Ð¸Ð²Ð°ÐµÐ¼ ÑÑ‚Ñ€Ð¾ÐºÐ¸
        batch.items.clear()

    # ------------- ÐŸÐÐ Ð¡Ð˜Ðœ Ð¡Ð¢Ð ÐžÐšÐ˜ Ð˜ Ð¡Ð§Ð˜Ð¢ÐÐ•Ðœ Ð ÐÐ¡ÐŸÐ Ð•Ð”Ð•Ð›Ð•ÐÐ˜Ð• ----------------
    tmp_rows = []
    idx = 0
    while True:
        basekey = f"rows[{idx}]"
        if not any(k.startswith(basekey) for k in f.keys()):
            break

        pn_val = (f.get(f"{basekey}[part_number]") or "").strip().upper()
        if pn_val:
            # qty
            try:
                qty_val = int(f.get(f"{basekey}[quantity]") or 0)
            except Exception:
                qty_val = 0

            # âœ… base cost must come from unit_cost_base (invoice/base)
            raw_base = f.get(f"{basekey}[unit_cost_base]")
            if raw_base is None:
                # safe fallback for older forms
                raw_base = f.get(f"{basekey}[base_unit_cost]") or f.get(f"{basekey}[unit_cost]")

            try:
                base_cost_val = float(raw_base or 0.0)
            except Exception:
                base_cost_val = 0.0

            loc_val = (f.get(f"{basekey}[location]") or "").strip()[:64]
            pn_name = (f.get(f"{basekey}[part_name]") or "").strip()

            tmp_rows.append({
                "part_number": pn_val,
                "part_name": pn_name,
                "qty": qty_val,
                "base_cost": base_cost_val,
                "location": loc_val,
            })

        idx += 1

    # subtotal (qty * base)
    subtotal = 0.0
    for r in tmp_rows:
        subtotal += (r["qty"] or 0) * (r["base_cost"] or 0.0)

    # compute per-line allocation
    for r in tmp_rows:
        qty = r["qty"] or 0
        base_cost = r["base_cost"] or 0.0

        per_item_fee = 0.0
        if subtotal > 0 and qty > 0 and extra_expenses_total > 0:
            line_total = qty * base_cost
            share = line_total / subtotal
            extra_for_line = extra_expenses_total * share
            per_item_fee = extra_for_line / qty

        r["per_item_fee"] = per_item_fee
        r["actual_cost"] = base_cost + per_item_fee

    # write header extra_expenses
    batch.extra_expenses = float(extra_expenses_total or 0.0)

    # âœ… create lines with full cost provenance
    for r in tmp_rows:
        if not r["part_number"]:
            continue

        item = ReceivingItem(
            part_number=r["part_number"],
            part_name=r["part_name"] or "",
            quantity=int(r["qty"] or 0),

            # legacy
            unit_cost=float(r["actual_cost"] or 0.0),

            # provenance (your model fields)
            base_unit_cost=float(r["base_cost"] or 0.0),
            extra_alloc_per_unit=float(r["per_item_fee"] or 0.0),
            actual_unit_cost=float(r["actual_cost"] or 0.0),

            location=r["location"] or "",
        )
        batch.items.append(item)

    # sync part names into Part table (non-destructive)
    if batch.items:
        for it in batch.items:
            pn_sync = (it.part_number or "").strip().upper()
            new_name = (it.part_name or "").strip()
            if not pn_sync or not new_name:
                continue
            part_obj = Part.query.filter(func.upper(Part.part_number) == pn_sync).first()
            if part_obj:
                old_name = (getattr(part_obj, "name", "") or "").strip()
                if old_name != new_name and new_name:
                    part_obj.name = new_name

    # ÑÐ¾Ñ…Ñ€Ð°Ð½Ð¸Ñ‚ÑŒ draft (Ñ extra_expenses Ð¸ Ñ adj_cost Ð² ÑÑ‚Ñ€Ð¾ÐºÐ°Ñ…)
    db.session.add(batch)
    db.session.commit()

    # WCCR V1.3C - original PDF storage.
    if _v13c_pdf is not None:
        import hashlib
        import sqlite3
        import zlib
        from pathlib import Path
        from flask import current_app, session

        pdf_path, raw, original_name = _v13c_pdf
        compressed = zlib.compress(raw, 6)
        use_compression = len(compressed) < len(raw)

        try:
            with sqlite3.connect(
                Path(current_app.instance_path) / "inventory.db",
                timeout=30
            ) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """INSERT INTO receiving_invoice_document
                       (receipt_id, filename, data, compression,
                        sha256, original_size, uploaded_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        batch.id,
                        original_name[:180],
                        compressed if use_compression else raw,
                        "zlib" if use_compression else "none",
                        hashlib.sha256(raw).hexdigest(),
                        len(raw),
                        datetime.utcnow().isoformat(),
                    )
                )
        except Exception:
            current_app.logger.exception(
                "WCCR V1.3C PDF storage failed: batch=%s",
                batch.id
            )
            flash(
                "Draft created, but PDF storage failed. "
                "Stock was NOT posted. "
                "Attach the PDF manually.",
                "danger"
            )
            return redirect(
                url_for(
                    "inventory.receiving_detail",
                    batch_id=batch.id
                )
            )

        session.pop("wccr_v13c_import", None)

        try:
            pdf_path.unlink()
        except OSError:
            current_app.logger.warning(
                "Temporary PDF cleanup failed: %s",
                pdf_path
            )

        flash(
            "Original supplier PDF saved automatically.",
            "success"
        )

    # ÐµÑÐ»Ð¸ Ð½Ð°Ð¶Ð°Ð»Ð¸ "Receive & Post Stock"
    if action == "post":
        from services.receiving import post_receiving_batch
        post_receiving_batch(batch.id, getattr(current_user, "id", None))
        flash("Batch posted & stock updated.", "success")
    else:
        flash("Draft saved.", "success")

    return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

@inventory_bp.get("/receiving/<int:batch_id>", endpoint="receiving_detail")
@login_required
def receiving_detail(batch_id):
    # ERP ACCESS 03A - RECEIVING DETAIL
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    ):
        flash(
            "Access denied: Receiving access is disabled.",
            "danger",
        )
        return redirect(
            url_for("inventory.dashboard")
        )

    from models import ReceivingBatch, Part, IssuedPartRecord
    from sqlalchemy import func
    from flask import current_app

    log = current_app.logger

    batch = db.session.get(ReceivingBatch, batch_id)
    if not batch:
        flash("Batch not found.", "warning")
        return redirect(url_for("inventory.receiving_list"))

    # ÑÐ¾Ð±Ñ€Ð°Ñ‚ÑŒ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð±Ð°Ñ‚Ñ‡Ð°
    lines = (
        getattr(batch, "lines", None)
        or getattr(batch, "items", None)
        or []
    )

    # ---------- helpers to compute money safely ----------
    def _to_int(x):
        try:
            return int(x)
        except Exception:
            try:
                return int(float(str(x).replace(",", ".")))
            except Exception:
                return 0

    def _to_float(x):
        try:
            return float(x)
        except Exception:
            try:
                return float(str(x).replace(",", ".").replace("$", ""))
            except Exception:
                return 0.0

    batch_total = 0.0
    for it in lines:
        qty = _to_int(getattr(it, "quantity", None) or getattr(it, "qty", 0))
        cost = _to_float(
            getattr(it, "unit_cost", None) or getattr(it, "unit_cost_at_issue", 0.0)
        )
        batch_total += qty * cost

    # ---------- detect "consumed" ----------
    def _batch_has_been_consumed(_batch):
        """
        ÐŸÑ€Ð¾Ð²ÐµÑ€ÑÐµÑ‚, Ð±Ñ‹Ð»Ð° Ð»Ð¸ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ð½Ð° Ñ…Ð¾Ñ‚Ñ Ð±Ñ‹ Ð¾Ð´Ð½Ð° Ð´ÐµÑ‚Ð°Ð»ÑŒ
        ÐŸÐžÐ¡Ð›Ð• ÑÐ¾Ð·Ð´Ð°Ð½Ð¸Ñ/Ð¿ÑƒÐ±Ð»Ð¸ÐºÐ°Ñ†Ð¸Ð¸ Ñ‚ÐµÐºÑƒÑ‰ÐµÐ³Ð¾ receiving batch.

        Ð’Ð°Ð¶Ð½Ð¾:
        - ÑÑ‚Ð°Ñ€Ñ‹Ðµ Ð²Ñ‹Ð´Ð°Ñ‡Ð¸ Ñ‚Ð¾Ð¹ Ð¶Ðµ Part ÐÐ• ÑÑ‡Ð¸Ñ‚Ð°ÑŽÑ‚ÑÑ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·Ð¾Ð²Ð°Ð½Ð¸ÐµÐ¼ Ð½Ð¾Ð²Ð¾Ð³Ð¾ batch;
        - Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‚Ñ‹ quantity < 0 ÑÐ°Ð¼Ð¸ Ð¿Ð¾ ÑÐµÐ±Ðµ Ð½Ðµ ÑÑ‡Ð¸Ñ‚Ð°ÑŽÑ‚ÑÑ consumption;
        - Ð¿Ñ€Ð¾Ð²ÐµÑ€ÑÐµÐ¼ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ñ€ÐµÐ°Ð»ÑŒÐ½Ñ‹Ðµ Ð²Ñ‹Ð´Ð°Ñ‡Ð¸ quantity > 0.

        Ð­Ñ‚Ð¾ Ð±ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ñ‹Ð¹ Ð¿Ñ€Ð¾Ð¼ÐµÐ¶ÑƒÑ‚Ð¾Ñ‡Ð½Ñ‹Ð¹ Ð²Ð°Ñ€Ð¸Ð°Ð½Ñ‚ Ð´Ð¾ Ð¿ÐµÑ€ÐµÑ…Ð¾Ð´Ð°
        Ð½Ð° Ñ‚Ð¾Ñ‡Ð½ÑƒÑŽ ÑÐ²ÑÐ·ÑŒ IssuedPartRecord -> GoodsReceiptLine.
        """

        status_low_local = (
            getattr(_batch, "status", "") or ""
        ).strip().lower()

        if status_low_local != "posted":
            log.warning(
                f"[RECV_DETAIL consume-check] batch {batch_id}: "
                f"not posted -> consumed=False"
            )
            return False

        batch_rows = (
            getattr(_batch, "lines", None)
            or getattr(_batch, "items", None)
            or []
        )

        # ---------------------------------------------------------
        # 1. Part IDs directly from receiving rows
        # ---------------------------------------------------------
        direct_part_ids = set()

        for row in batch_rows:
            part_id = getattr(row, "part_id", None)

            if part_id is not None:
                try:
                    direct_part_ids.add(int(part_id))
                except (TypeError, ValueError):
                    pass

        # ---------------------------------------------------------
        # 2. Part numbers from receiving rows
        # ---------------------------------------------------------
        raw_pns = set()

        for row in batch_rows:
            pn_val = getattr(row, "part_number", None)

            if pn_val:
                pn_norm = str(pn_val).strip().upper()

                if pn_norm:
                    raw_pns.add(pn_norm)

        raw_pns = list(raw_pns)

        log.warning(
            f"[RECV_DETAIL consume-check] batch {batch_id}: "
            f"raw_pns={raw_pns}, "
            f"direct_part_ids={sorted(direct_part_ids)}"
        )

        # ---------------------------------------------------------
        # 3. Resolve Part.id from part numbers
        # ---------------------------------------------------------
        part_ids_from_pn = set()

        if raw_pns:
            rows_parts = (
                db.session.query(
                    Part.id,
                    Part.part_number,
                )
                .filter(
                    func.upper(
                        func.trim(Part.part_number)
                    ).in_(raw_pns)
                )
                .all()
            )

            part_ids_from_pn = {
                int(part_id)
                for part_id, _part_number in rows_parts
            }

            log.warning(
                f"[RECV_DETAIL consume-check] batch {batch_id}: "
                f"part_ids_from_pn={sorted(part_ids_from_pn)}, "
                f"parts_matched={[pn for _, pn in rows_parts]}"
            )

        # ---------------------------------------------------------
        # 4. Final Part IDs
        # ---------------------------------------------------------
        all_part_ids = direct_part_ids | part_ids_from_pn

        log.warning(
            f"[RECV_DETAIL consume-check] batch {batch_id}: "
            f"all_part_ids={sorted(all_part_ids)}"
        )

        if not all_part_ids:
            log.warning(
                f"[RECV_DETAIL consume-check] batch {batch_id}: "
                f"no part ids -> consumed=False"
            )
            return False

        # ---------------------------------------------------------
        # 5. Determine when THIS receiving batch entered the system
        #
        # Prefer posted_at if model has it.
        # created_at is the safe fallback.
        # ---------------------------------------------------------
        batch_cutoff = (
            getattr(_batch, "posted_at", None)
            or getattr(_batch, "created_at", None)
        )

        if batch_cutoff is None:
            log.error(
                f"[RECV_DETAIL consume-check] batch {batch_id}: "
                f"cannot determine batch cutoff "
                f"(no posted_at / created_at)"
            )

            # Fail safe:
            # do not accidentally lock the batch because of
            # unrelated historical issues.
            return False

        log.warning(
            f"[RECV_DETAIL consume-check] batch {batch_id}: "
            f"batch_cutoff={batch_cutoff}"
        )

        # ---------------------------------------------------------
        # 6. Look only for POSITIVE issues made after THIS batch
        # ---------------------------------------------------------
        issued_rows = (
            db.session.query(
                IssuedPartRecord.id,
                IssuedPartRecord.part_id,
                IssuedPartRecord.quantity,
                IssuedPartRecord.issue_date,
            )
            .filter(
                IssuedPartRecord.part_id.in_(all_part_ids),
                IssuedPartRecord.quantity > 0,
                IssuedPartRecord.issue_date >= batch_cutoff,
            )
            .order_by(IssuedPartRecord.issue_date.asc())
            .limit(5)
            .all()
        )

        consumed = bool(issued_rows)

        log.warning(
            f"[RECV_DETAIL consume-check] batch {batch_id}: "
            f"issued_after_batch={issued_rows}, "
            f"consumed={consumed}"
        )

        return consumed

    consumed = _batch_has_been_consumed(batch)

    # ---------- role / permissions ----------
    role_low = (getattr(current_user, "role", "") or "").lower()
    is_super = (
        role_low in ["admin", "superadmin"]
        or getattr(current_user, "is_admin", False)
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )

    status_low = (getattr(batch, "status", "") or "").strip().lower()
    is_posted = (status_low == "posted")

    # can_edit: ÑÑƒÐ¿ÐµÑ€ + Ð½Ðµ consumed
    can_edit = bool(is_super and (not consumed))

    # can_unpost: ÑÑƒÐ¿ÐµÑ€ + posted + Ð½Ðµ consumed
    can_unpost = bool(is_super and is_posted and (not consumed))

    log.warning(
        f"[RECV_DETAIL FLAGS] batch {batch_id} "
        f"status={batch.status} posted?={is_posted} consumed?={consumed} "
        f"is_super={is_super} => can_edit={can_edit} can_unpost={can_unpost}"
    )
    print(
        f"[RECV_DETAIL FLAGS] batch {batch_id} "
        f"status={batch.status} posted?={is_posted} consumed?={consumed} "
        f"is_super={is_super} => can_edit={can_edit} can_unpost={can_unpost}"
    )

    return render_template(
        "receiving_detail.html",
        batch=batch,
        lines=lines,
        batch_total=batch_total,

        readonly=(not can_edit),
        can_edit=can_edit,
        can_unpost=can_unpost,
        consumed=consumed,
    )

@inventory_bp.post("/receiving/<int:batch_id>/post", endpoint="receiving_post")
@login_required
def receiving_post(batch_id):
    # ERP ACCESS 03A - RECEIVING POST
    role_low = (
        getattr(current_user, "role", "")
        or ""
    ).strip().lower()

    legacy_post_allowed = (
        role_low in ("admin", "superadmin")
        or getattr(current_user, "is_admin", False)
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )

    if not (
        ErpAccessService.is_allowed(
            current_user,
            "erp.receiving.access",
            default_allowed=True,
        )
        and ErpAccessService.is_allowed(
            current_user,
            "erp.receiving.post",
            default_allowed=legacy_post_allowed,
        )
    ):
        flash(
            "Access denied: you cannot Post Receiving.",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.receiving_detail",
                batch_id=batch_id,
            )
        )

    from extensions import db
    from models import ReceivingBatch

    batch = db.session.get(ReceivingBatch, batch_id)
    if not batch:
        flash("Batch not found", "danger")
        return redirect(url_for("inventory.receiving_list"))

    status_now = (batch.status or "").strip().lower()

    # ÐšÐ Ð˜Ð¢Ð˜Ð§Ð•Ð¡ÐšÐ˜Ð™ Ð¤Ð˜Ð›Ð¬Ð¢Ð :
    # ÐµÑÐ»Ð¸ Ð¿Ð°Ñ€Ñ‚Ð¸ÑŽ ÑƒÐ¶Ðµ ÐºÐ¾Ð³Ð´Ð°-Ñ‚Ð¾ Ñ„Ð°ÐºÑ‚Ð¸Ñ‡ÐµÑÐºÐ¸ Ð¾Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð¾Ð²Ð°Ð»Ð¸ (Ñ‚Ð²Ð¾Ð¹ "Ð¿Ñ€Ð¸Ð·Ñ€Ð°Ðº"),
    # Ñ‚Ð¾ Ð¿Ð¾Ð²Ñ‚Ð¾Ñ€Ð½Ð¾ ÑÐºÐ»Ð°Ð´ Ñ‚Ñ€Ð¾Ð³Ð°Ñ‚ÑŒ Ð½ÐµÐ»ÑŒÐ·Ñ.
    #
    # ÐŸÑ€Ð¾ÑÑ‚Ð°Ñ Ð·Ð°Ñ‰Ð¸Ñ‚Ð°: ÐµÑÐ»Ð¸ status ÑƒÐ¶Ðµ 'posted' -> Ð½Ðµ Ð·Ð¾Ð²Ñ‘Ð¼ post_receiving_batch
    # (ÑÑ‚Ð¾ ÑƒÐ¶Ðµ Ð±Ñ‹Ð»Ð¾), ÐÐž Ñ‚Ð°ÐºÐ¶Ðµ ÐµÑÐ»Ð¸ status == 'draft', ÐÐž batch.posted_at ÑƒÐ¶Ðµ Ð½Ðµ Ð¿ÑƒÑÑ‚Ð¾Ð¹,
    # Ð·Ð½Ð°Ñ‡Ð¸Ñ‚ ÐµÑ‘ ÑƒÐ¶Ðµ Ð¿Ñ€Ð¾Ð²Ð¾Ð´Ð¸Ð»Ð¸ Ð¸ Ð¿Ð¾Ñ‚Ð¾Ð¼ ÐºÑ‚Ð¾-Ñ‚Ð¾ Ð¾Ñ‚ÐºÐ°Ñ‚Ð¸Ð» Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿Ð¾Ð»Ðµ status.
    #
    already_posted_once = False
    if status_now == "posted":
        already_posted_once = True
    else:
        # Ð¸Ð½Ð¾Ð³Ð´Ð° Ð±Ð°Ð³ Ð¾Ñ‚ÐºÐ°Ñ‚Ñ‹Ð²Ð°ÐµÑ‚ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿Ð¾Ð»Ðµ status, Ð½Ð¾ Ð¾ÑÑ‚Ð°Ð²Ð»ÑÐµÑ‚ posted_at
        if getattr(batch, "posted_at", None):
            already_posted_once = True

    if already_posted_once:
        flash("Batch already applied to stock. Status updated to POSTED.", "info")
        # Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð²Ñ‹ÑÑ‚Ð°Ð²Ð¸Ð¼ ÑÑ‚Ð°Ñ‚ÑƒÑ Ð² Ð‘Ð”, Ð±ÐµÐ· Ð¿Ð¾Ð²Ñ‚Ð¾Ñ€Ð½Ð¾Ð³Ð¾ Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð°
        batch.status = "posted"
        db.session.commit()
        return redirect(url_for("inventory.receiving_detail", batch_id=batch_id))

    # Ð½Ð¾Ñ€Ð¼Ð°Ð»ÑŒÐ½Ñ‹Ð¹ Ð¿ÑƒÑ‚ÑŒ: Ñ€ÐµÐ°Ð»ÑŒÐ½Ð¾ ÐµÑ‰Ñ‘ Ð½Ðµ Ð¿Ñ€Ð¸Ñ…Ð¾Ð´Ð¸Ð»Ð¸ -> Ð´ÐµÐ»Ð°ÐµÐ¼ Ð¿Ñ€Ð¸Ñ…Ð¾Ð´
    post_receiving_batch(batch_id, getattr(current_user, "id", None))
    flash("Batch posted", "success")
    return redirect(url_for("inventory.receiving_detail", batch_id=batch_id))

# __________________________________________________________________________________________________________
def create_receiving_from_rows(
    *,
    supplier_name: str,
    invoice_number: str | None,
    invoice_date: date | None,
    currency: str | None,
    notes: str | None,
    rows: list[dict],
    created_by=None,
    auto_post: bool = False
) -> ReceivingBatch:

    """
    Ð”ÐµÐ»Ð°ÐµÑ‚ Ñ‚Ð°Ðº:
      1. ÑÐ¾Ð·Ð´Ð°Ñ‘Ñ‚ ReceivingBatch ÐºÐ°Ðº draft + ÑÑ‚Ñ€Ð¾ÐºÐ¸
      2. commit (Ñ‡Ñ‚Ð¾Ð± Ð±Ñ‹Ð» id)
      3. ÐµÑÐ»Ð¸ auto_post == True:
            - Ð²Ñ‹Ð·Ñ‹Ð²Ð°ÐµÑ‚ post_receiving_batch(batch.id)
              (ÑÑ‚Ð¾ Ð¿Ð»ÑŽÑÐ°Ð½Ñ‘Ñ‚ ÑÐºÐ»Ð°Ð´ Ð¸ Ð¿Ð¾ÑÑ‚Ð°Ð²Ð¸Ñ‚ status='posted')
            - Ð¿ÐµÑ€ÐµÑ‡Ð¸Ñ‚Ñ‹Ð²Ð°ÐµÑ‚ batch Ð¸Ð· Ð±Ð°Ð·Ñ‹ (ÑƒÐ¶Ðµ posted)
            - expunge() ÑÑ‚Ñƒ ÑÐ²ÐµÐ¶ÑƒÑŽ Ð²ÐµÑ€ÑÐ¸ÑŽ, Ñ‡Ñ‚Ð¾Ð±Ñ‹ ÑÑ‚Ð°Ñ‚ÑƒÑ 'posted' Ð½Ðµ Ð·Ð°Ñ‚Ñ‘Ñ€ÑÑ Ð¾Ð±Ñ€Ð°Ñ‚Ð½Ð¾
         Ð¸ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ Ð¸Ð¼ÐµÐ½Ð½Ð¾ Ð­Ð¢Ð£ Ð²ÐµÑ€ÑÐ¸ÑŽ
      4. ÐµÑÐ»Ð¸ auto_post == False:
            - Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð²Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ draft, Ñ‚Ð¾Ð¶Ðµ expunge, Ñ‡Ñ‚Ð¾Ð± Ð½Ðµ Ð·Ð°Ñ‚Ð¸Ñ€Ð°Ð» Ð¿Ð¾Ñ‚Ð¾Ð¼
    """

    # 1. Ð¡ÐžÐ—Ð”ÐÐ¢Ð¬ batch ÐºÐ°Ðº draft
    batch = ReceivingBatch(
        supplier_name=(supplier_name or "").strip(),
        invoice_number=(invoice_number or "").strip() or None,
        invoice_date=invoice_date,
        currency=(currency or "USD").strip()[:8],
        notes=(notes or "").strip() or None,
        status="draft",
        created_at=datetime.utcnow(),
        created_by=created_by,
    )
    db.session.add(batch)
    db.session.flush()  # batch.id Ñ‚ÐµÐ¿ÐµÑ€ÑŒ ÐµÑÑ‚ÑŒ

    # 1.5. Ð¡ÐžÐ—Ð”ÐÐ¢Ð¬ ÑÑ‚Ñ€Ð¾ÐºÐ¸
    line_no = 1
    for r in rows:
        pn = (r.get("part_number") or r.get("pn") or "").strip()
        if not pn:
            continue

        qty = int((r.get("quantity") or r.get("qty") or 0) or 0)
        if qty <= 0:
            continue

        # --- incoming costs from UI/import ---
        # r["unit_cost"] here should be ACTUAL/ADJ (like your import preview green column)
        # r may also contain base cost under: unit_cost_base / base_unit_cost / base_cost
        def _to_float(x, default=0.0):
            try:
                return float(x)
            except Exception:
                return float(default)

        actual_cost = _to_float(r.get("unit_cost") or r.get("price") or 0.0, 0.0)

        base_cost_raw = (
            r.get("unit_cost_base")
            or r.get("base_unit_cost")
            or r.get("base_cost")
        )
        base_cost = _to_float(base_cost_raw, actual_cost)

        extra_per_unit_raw = r.get("extra_alloc_per_unit")
        if extra_per_unit_raw is None:
            extra_per_unit = actual_cost - base_cost
        else:
            extra_per_unit = _to_float(extra_per_unit_raw, 0.0)

        # guards
        if extra_per_unit < 0:
            extra_per_unit = 0.0
        if base_cost < 0:
            base_cost = 0.0

        line_kwargs = dict(
            line_no=line_no,
            part_number=pn,
            part_name=(r.get("part_name") or r.get("description") or r.get("descr") or "").strip() or None,
            quantity=qty,

            # compatibility: unit_cost stays ACTUAL (as before)
            unit_cost=actual_cost,

            # âœ… new lot fields (already exist in GoodsReceiptLine)
            base_unit_cost=base_cost,
            extra_alloc_per_unit=extra_per_unit,
            actual_unit_cost=actual_cost,

            location=(r.get("location") or r.get("supplier") or "").strip() or None,
        )

        # IMPORTANT: GoodsReceiptLine uses goods_receipt_id, not batch_id
        # (you have alias ReceivingItem = GoodsReceiptLine)
        line_kwargs["goods_receipt_id"] = batch.id

        # Ð’ÐÐ–ÐÐž: Ñƒ Ñ‚ÐµÐ±Ñ ReceivingItem ÑÐµÐ¹Ñ‡Ð°Ñ ÑÐ¾Ð·Ð´Ð°Ñ‘Ñ‚ÑÑ Ñ batch_id=gr.id
        # ÐµÑÐ»Ð¸ Ñƒ Ñ‚Ð²Ð¾ÐµÐ¹ Ð¼Ð¾Ð´ÐµÐ»Ð¸ ÑÑ‚Ñ€Ð¾Ðº Ñ€ÐµÐ°Ð»ÑŒÐ½Ð¾ Ð¿Ð¾Ð»Ðµ Ð½Ð°Ð·Ñ‹Ð²Ð°ÐµÑ‚ÑÑ goods_receipt_id,
        # Ñ‚Ð¾ Ð·Ð°Ð¼ÐµÐ½Ð¸ Ð·Ð´ÐµÑÑŒ Ð½Ð° goods_receipt_id=batch.id
        line_kwargs["batch_id"] = batch.id

        line = ReceivingItem(**line_kwargs)
        db.session.add(line)

        line_no += 1

    # 2. commit draft+ÑÑ‚Ñ€Ð¾ÐºÐ¸, Ñ‚ÐµÐ¿ÐµÑ€ÑŒ batch Ð¸ items Ð² Ð±Ð°Ð·Ðµ
    db.session.commit()

    # 3. ÐµÑÐ»Ð¸ ÐÐ• Ð½ÑƒÐ¶Ð½Ð¾ Ð°Ð²Ñ‚Ð¾Ð¿Ð¾ÑÑ‚Ð¸Ñ‚ÑŒ â†’ Ð¿Ñ€Ð¾ÑÑ‚Ð¾ Ð²ÐµÑ€Ð½ÑƒÑ‚ÑŒ draft (Ð½Ð¾ Ð²Ñ‹Ð½ÐµÑÑ‚Ð¸ Ð¸Ð· ÑÐµÑÑÐ¸Ð¸)
    if not auto_post:
        fresh_draft = db.session.get(ReceivingBatch, batch.id)
        try:
            from flask import current_app
            current_app.logger.debug(
                "### DEBUG create_receiving_from_rows draft return id=%s status=%s",
                fresh_draft.id,
                fresh_draft.status,
            )
        except Exception:
            pass

        db.session.expunge(fresh_draft)
        return fresh_draft

    # 4. auto_post == True â†’ Ð¿Ñ€Ð¾Ð²Ð¾Ð´Ð¸Ð¼ Ð½Ð° ÑÐºÐ»Ð°Ð´ Ð¸ ÑÑ‚Ð°Ð²Ð¸Ð¼ posted
    post_receiving_batch(batch.id, current_user_id=created_by)

    # Ð¿ÐµÑ€ÐµÑ‡Ð¸Ñ‚Ñ‹Ð²Ð°ÐµÐ¼ ÑƒÐ¶Ðµ ÐŸÐžÐ¡Ð¢ÐÐ£Ð¢Ð£Ð® Ð²ÐµÑ€ÑÐ¸ÑŽ
    posted_batch = db.session.get(ReceivingBatch, batch.id)

    try:
        from flask import current_app
        current_app.logger.debug(
            "### DEBUG create_receiving_from_rows AFTER POST id=%s status=%s",
            posted_batch.id,
            posted_batch.status,
        )
    except Exception:
        pass

    # ÐšÐ Ð˜Ð¢Ð˜Ð§Ð•Ð¡ÐšÐ˜Ð™ ÐœÐžÐœÐ•ÐÐ¢:
    # Ð²Ñ‹Ð½Ð¸Ð¼Ð°ÐµÐ¼ Ð¾Ð±ÑŠÐµÐºÑ‚ Ð¸Ð· ÑÐµÑÑÐ¸Ð¸, Ñ‡Ñ‚Ð¾Ð±Ñ‹ Ð½Ð¸ÐºÐ°ÐºÐ¾Ð¹ ÑÐ»ÐµÐ´ÑƒÑŽÑ‰Ð¸Ð¹ commit Ð² ÑÑ‚Ð¾Ð¼ Ð¶Ðµ request
    # Ð½Ðµ ÑÐ¼Ð¾Ð³ ÑÐ»ÑƒÑ‡Ð°Ð¹Ð½Ð¾ Ð·Ð°Ð»Ð¸Ñ‚ÑŒ Ð¾Ð±Ñ€Ð°Ñ‚Ð½Ð¾ ÑÑ‚Ð°Ñ€Ñ‹Ð¹ ÑÑ‚Ð°Ñ‚ÑƒÑ 'draft'
    db.session.expunge(posted_batch)

    try:
        from flask import current_app
        current_app.logger.debug(
            "### DEBUG CFR (create_receiving_from_rows) RETURNING batch_id=%s status=%s auto_post=%s file=%s",
            gr.id,
            getattr(gr, "status", None),
            auto_post,
            __file__,
        )
    except Exception:
        pass

    return posted_batch


def _norm_cols(df):
    """
    ÐÐ¾Ñ€Ð¼Ð°Ð»Ð¸Ð·Ð°Ñ†Ð¸Ñ ÐºÐ¾Ð»Ð¾Ð½Ð¾Ðº DF Ðº Ð¸Ð¼ÐµÐ½Ð°Ð¼: part_number, part_name, quantity, unit_cost, supplier, location.
    + Ð¤Ð¸ÐºÑ: Ñ€Ð°Ð·Ð»ÐµÐ¿Ð¸Ñ‚ÑŒ 'PN DESCRIPTION' -> PN Ð¸ DESCRIPTION Ð¿Ð¾ Ð¿ÐµÑ€Ð²Ð¾Ð¼Ñƒ Ð¿Ñ€Ð¾Ð±ÐµÐ»Ñƒ.
    + ÐžÑ‚ÑÐµÐ²: 'Shipment marking/Shipmentmarking' Ð¸ Ð¸Ñ‚Ð¾Ð³Ð¾Ð²Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ (Order total/Subtotal/...).
    """
    import re
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*names):
        for n in names:
            for key, orig in cols.items():
                if key == n.lower():
                    return orig
        # Â«ÑƒÐ¼Ð½Ñ‹ÐµÂ» ÑÐ¾Ð²Ð¿Ð°Ð´ÐµÐ½Ð¸Ñ
        for key, orig in cols.items():
            if any(k in key for k in names):
                return orig
        return None

    c_pn  = pick("PART #","PART#","PART","PN","part_number")
    c_nm  = pick("DESCR.","DESCRIPTION","DESC","NAME","part_name")
    c_qty = pick("QTY","QUANTITY","qty ordered","qty shipped","quantity")
    c_uc  = pick("UNIT COST","UNIT PRICE","COST","PRICE","unit_cost")
    c_sup = pick("SUPPLIER","VENDOR","FROM","supplier")
    c_loc = pick("LOCATION","BIN","SHELF","location")

    # --- Ð ÐµÐ³ÑÐºÑÐ¿Ñ‹ Ð¸ Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ñ‹ ---
    marker_rx = re.compile(r'^\s*shipment\s*mark(?:ing)?\s*[:\-]?', re.I)
    totals_rx = re.compile(r'^\s*(order\s*total|orderinetot|ordertot|subtotal|total)\b', re.I)
    # Ð´Ð¾Ð¿ÑƒÑÑ‚Ð¸Ð¼Ñ‹Ð¹ Ñ‚Ð¾ÐºÐµÐ½ PN: Ð±ÑƒÐºÐ²Ñ‹/Ñ†Ð¸Ñ„Ñ€Ñ‹ Ð¸ Ñ‡Ð°ÑÑ‚Ð¾ Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÐµÐ¼Ñ‹Ðµ ÑÐ¸Ð¼Ð²Ð¾Ð»Ñ‹ ('-','/','.', '_')
    pn_token_rx = re.compile(r'^[A-Z0-9][A-Z0-9\-\/\._]*$', re.I)

    def split_pn_desc(text: str):
        """Ð Ð°Ð·Ð´ÐµÐ»Ð¸Ñ‚ÑŒ 'PN rest...' -> (PN, 'rest...') ÐµÑÐ»Ð¸ Ð¿ÐµÑ€Ð²Ñ‹Ð¹ Ñ‚Ð¾ÐºÐµÐ½ Ð¿Ð¾Ñ…Ð¾Ð¶ Ð½Ð° PN."""
        s = (text or "").strip()
        if not s:
            return "", ""
        parts = s.split()
        if len(parts) <= 1:
            return s, ""
        first, rest = parts[0], " ".join(parts[1:])
        if pn_token_rx.match(first):
            return first, rest
        return "", s  # Ð¿ÐµÑ€Ð²Ñ‹Ð¹ Ñ‚Ð¾ÐºÐµÐ½ Ð½Ðµ Ð¿Ð¾Ñ…Ð¾Ð¶ Ð½Ð° PN â€” ÑÑ‡Ð¸Ñ‚Ð°ÐµÐ¼ Ð²ÑÑ‘ Ð¾Ð¿Ð¸ÑÐ°Ð½Ð¸ÐµÐ¼

    out = []
    for _, row in df.iterrows():
        raw_pn = str(row.get(c_pn, "")).strip() if c_pn else ""
        raw_nm = str(row.get(c_nm, "")).strip() if c_nm else ""

        # 1) ÐžÑ‚ÑÐµÐ² Ð¼ÑƒÑÐ¾Ñ€Ð°: Shipment marking, Order total Ð¸ Ñ‚.Ð¿.
        if (raw_pn and marker_rx.match(raw_pn)) or (raw_nm and marker_rx.match(raw_nm)):
            continue
        if totals_rx.match(raw_pn) or totals_rx.match(raw_nm):
            continue

        # 2) ÐŸÑ€Ð¸Ð²ÐµÐ´ÐµÐ½Ð¸Ðµ PN/NAME
        pn, nm = raw_pn, raw_nm

        # a) ÑÐ»ÑƒÑ‡Ð°Ð¹: PN ÑÐºÐ»ÐµÐµÐ½ Ñ Ð¾Ð¿Ð¸ÑÐ°Ð½Ð¸ÐµÐ¼ Ð² ÑÐ°Ð¼Ð¾Ð¼ PN (ÐµÑÑ‚ÑŒ Ð¿Ñ€Ð¾Ð±ÐµÐ»)
        if pn and " " in pn:
            p_guess, rest = split_pn_desc(pn)
            if p_guess:
                pn = p_guess
                # ÐµÑÐ»Ð¸ Ð¾Ð¿Ð¸ÑÐ°Ð½Ð¸Ñ Ð½Ðµ Ð±Ñ‹Ð»Ð¾ â€” Ð±ÐµÑ€Ñ‘Ð¼ Ð¾ÑÑ‚Ð°Ñ‚Ð¾Ðº; ÐµÑÐ»Ð¸ Ð±Ñ‹Ð»Ð¾ â€” Ð¿Ñ€Ð¸Ð¿Ð¸ÑÑ‹Ð²Ð°ÐµÐ¼ ÑÐ¿Ñ€Ð°Ð²Ð°
                nm = (nm or "").strip()
                nm = (rest if not nm else f"{nm} {rest}").strip()

        # b) ÑÐ»ÑƒÑ‡Ð°Ð¹: PN Ð¿ÑƒÑÑ‚, Ð° Ð² DESCRIPTION Ð»ÐµÐ¶Ð¸Ñ‚ "PN rest..."
        if not pn and nm:
            p_guess, rest = split_pn_desc(nm)
            if p_guess:
                pn = p_guess
                nm = rest

        # c) Ð¸Ð½Ð¾Ð³Ð´Ð° Ð¾Ð±Ðµ ÐºÐ¾Ð»Ð¾Ð½ÐºÐ¸ Ð¾Ð´Ð¸Ð½Ð°ÐºÐ¾Ð²Ñ‹Ðµ (Ð´ÑƒÐ±Ð»Ð¸ÐºÐ°Ñ‚) â€” Ð¾Ñ‡Ð¸ÑÑ‚Ð¸Ð¼ Ð¾Ð¿Ð¸ÑÐ°Ð½Ð¸Ðµ
        if nm and pn and nm.strip().upper() == pn.strip().upper():
            nm = ""

        # 3) Ð§Ð¸ÑÐ»Ð°
        qty_raw = str(row.get(c_qty, "")).replace(",", "") if c_qty else ""
        uc_raw  = str(row.get(c_uc, "")).replace("$", "").replace(",", "") if c_uc else ""
        try:
            qty = int(float(qty_raw or "0"))
        except Exception:
            qty = 0
        try:
            uc = float(uc_raw or "0")
        except Exception:
            uc = 0.0

        # 4) ÐŸÑƒÑÑ‚Ñ‹Ðµ ÑÑ‚Ñ€Ð¾ÐºÐ¸ Ð²Ñ‹ÐºÐ¸Ð´Ñ‹Ð²Ð°ÐµÐ¼
        if not pn and not nm and qty == 0 and uc == 0.0:
            continue

        out.append({
            "part_number": pn,
            "part_name": nm,
            "quantity": qty,
            "unit_cost": uc,
            "supplier": (str(row.get(c_sup, "")).strip() if c_sup else ""),
            "location": (str(row.get(c_loc, "")).strip() if c_loc else ""),
        })
    return out

# @inventory_bp.get("/receiving/import")
# @login_required
# def receiving_import_form():
#     """Ð¤Ð¾Ñ€Ð¼Ð° Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¸ PDF (Ð¸Ð»Ð¸ CSV, ÐµÑÐ»Ð¸ Ð·Ð°Ñ…Ð¾Ñ‡ÐµÑˆÑŒ)."""
#     return render_template("receiving_import_upload.html")

@inventory_bp.route("/receiving/import", methods=["GET", "POST"])
@login_required
def receiving_import_upload():
    # legacy path disabled, use /import instead
    flash("Use Import Parts page instead.", "warning")
    return redirect(url_for("inventory.import_parts"))

@inventory_bp.get("/receiving/<int:batch_id>/attachment")
@login_required
def download_receiving_attachment(batch_id):
    # ERP ACCESS 03A - RECEIVING ATTACHMENT
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    ):
        return ("Forbidden", 403)

    import os
    from flask import send_file, abort
    from models import GoodsReceipt

    gr = GoodsReceipt.query.get_or_404(batch_id)
    p = (gr.attachment_path or "").strip()
    if not p or not os.path.exists(p):
        abort(404)
    return send_file(
        p,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=os.path.basename(p)
    )

@inventory_bp.get("/add-batch", endpoint="add_part_batch_form")
@login_required
def add_part_batch_form():
    """
    Scan / Add Multiple Parts UI.
    ÐŸÐ¾ÐºÐ°Ð·Ñ‹Ð²Ð°ÐµÐ¼ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñƒ Ñ Ð¿Ð¾Ð»ÐµÐ¼ ÑÐºÐ°Ð½ÐµÑ€Ð° Ð¸ Ñ‚Ð°Ð±Ð»Ð¸Ñ†ÐµÐ¹ batchItems (JS).
    """
    # ERP ACCESS PATCH 04A-V2 STEP 2 - INVENTORY ACTION
    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.part_create",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Add Part permission is disabled.",
        )

    # Ð´Ð¾ÑÑ‚ÑƒÐ¿Ñ‹ Ð¼Ð¾Ð¶Ð½Ð¾ Ð¾Ð³Ñ€Ð°Ð½Ð¸Ñ‡Ð¸Ñ‚ÑŒ ÐµÑÐ»Ð¸ Ñ…Ð¾Ñ‡ÐµÑˆÑŒ:
    # if (current_user.role or '').lower() not in ('admin','superadmin'):
    #     flash("Access denied", "danger")
    #     return redirect(url_for("inventory.dashboard"))

    return render_template("add_part.html")

@inventory_bp.post("/add-batch", endpoint="add_part_batch")
@login_required
def add_part_batch():
    # ERP ACCESS PATCH 04A-V2 STEP 2 - INVENTORY ACTION
    role_low = (getattr(current_user, "role", "") or "").lower()
    legacy_admin_allowed = role_low in ("admin", "superadmin")

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Inventory access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.inventory.part_create",
        default_allowed=legacy_admin_allowed,
    ):
        abort(
            403,
            description="Access denied: Add Part permission is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.access",
        default_allowed=True,
    ):
        abort(
            403,
            description="Access denied: Receiving access is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.create",
        default_allowed=legacy_admin_allowed,
    ):
        abort(
            403,
            description="Access denied: Receiving create permission is disabled.",
        )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.receiving.post",
        default_allowed=legacy_admin_allowed,
    ):
        abort(
            403,
            description="Access denied: Receiving post permission is disabled.",
        )

    # --- Ð½Ð°Ð´Ñ‘Ð¶Ð½Ð¾Ðµ Ñ‡Ñ‚ÐµÐ½Ð¸Ðµ payload ---
    payload_raw = (request.form.get("batch_payload") or "").strip()
    if not payload_raw:
        current_app.logger.debug("Empty batch_payload in POST form")
        flash("Invalid batch data: empty payload", "danger")
        return redirect(url_for("inventory.dashboard"))

    try:
        items = json.loads(payload_raw)
    except Exception:
        current_app.logger.exception("Bad batch_payload JSON: %r", payload_raw[:500])
        flash("Invalid batch data: JSON parse error", "danger")
        return redirect(url_for("inventory.dashboard"))

    if not isinstance(items, list) or not items:
        flash("Invalid batch data: expected non-empty list", "danger")
        return redirect(url_for("inventory.dashboard"))

    # ---------- 1. ÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ batch (draft) ----------
    supplier_hint = "ADD-BATCH"
    invoice_hint  = datetime.utcnow().strftime("BULK-%Y%m%d-%H%M%S")

    batch = ReceivingBatch(
        supplier_name = supplier_hint,
        invoice_number = invoice_hint,
        invoice_date = datetime.utcnow().date(),
        currency = "USD",
        notes = "Created via /add-batch",
        status = "draft",
        created_at = datetime.utcnow(),
        created_by = getattr(current_user, "id", None),
    )
    db.session.add(batch)
    db.session.flush()  # batch.id

    # ---------- 2. ÑÑ‚Ñ€Ð¾ÐºÐ¸ ----------
    line_no = 1
    for row in items:
        pn  = (row.get("part_number") or "").strip().upper()
        nm  = (row.get("name") or "").strip()
        loc = (row.get("loc") or "").strip().upper()
        try:
            qty = int(row.get("qty") or 0)
        except Exception:
            qty = 0
        try:
            unit_cost_val = float(row.get("cost")) if row.get("cost") not in (None, "") else 0.0
        except Exception:
            unit_cost_val = 0.0

        if not pn or qty <= 0:
            current_app.logger.debug("Skip invalid row in add-batch: %r", row)
            continue

        line = ReceivingItem(
            goods_receipt_id = batch.id,   # Ð²Ð°Ð¶Ð½Ð¾: Ð½Ð¾Ð²Ð¾Ðµ Ð¸Ð¼Ñ FK
            line_no          = line_no,
            part_number      = pn,
            part_name        = nm or None,
            quantity         = qty,
            unit_cost        = unit_cost_val,
            location         = loc or None,
        )
        db.session.add(line)
        line_no += 1

    # ---------- 3. commit draft ----------
    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        current_app.logger.exception("Failed to commit draft receiving batch")
        flash(f"Failed to save new batch: {e}", "danger")
        return redirect(url_for("inventory.dashboard"))

    # ---------- 4. post (Ð¾Ð±Ð½Ð¾Ð²Ð»ÐµÐ½Ð¸Ðµ ÑÐºÐ»Ð°Ð´Ð°) ----------
    from services.receiving import post_receiving_batch
    try:
        post_receiving_batch(batch.id, getattr(current_user, "id", None))
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        current_app.logger.exception("Failed to post receiving batch")
        flash(f"Batch saved as draft but failed to post stock: {e}", "warning")
        return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))

    flash(f"Stock received and posted. Batch #{batch.id}", "success")
    return redirect(url_for("inventory.receiving_detail", batch_id=batch.id))


    # WCCR_PAYROLL_APPROVAL_PREPARATION_V1
# WCCR_ATTENDANCE_PAYROLL_V29B_BEGIN
@inventory_bp.route("/attendance-payroll", methods=["GET"])
@inventory_bp.route(
    "/attendance-payroll/<string:section>", methods=["GET"]
)
@login_required
def attendance_payroll_dashboard(section="overview"):
    from flask import abort, render_template
    from flask_login import current_user
    from flask import session as _void_session
    from services.erp_access_service import ErpAccessService
    from services.attendance_review_permissions import can_review_action

    # WCCR_FLEX_ACCESS_V11
    # Access is based on individual permissions, not base roles.
    role = (getattr(current_user, "role", "") or "").strip().lower()

    permissions = {
        "attendance_view": "erp.attendance.view_all",
        "attendance_review": "erp.attendance.review_shifts",
        "attendance_manage": "erp.attendance.manage_users",
        "payroll_view": "erp.payroll.view",
        "payroll_rates": "erp.payroll.manage_rates",
        "payroll_approve": "erp.payroll.approve",
    }

    # WCCR_FLEX_ACCESS_V13
    # Every operational permission requires individual ALLOW.
    # No role-based bypass, including Superadmin.
    def allowed(code):
        return bool(ErpAccessService.is_allowed(
            current_user, code, default_allowed=False
        ))

    access = {
        key: allowed(code)
        for key, code in permissions.items()
    }
    access['attendance_review'] = can_review_action(
        current_user, 'review'
    )
    access["attendance_edit"] = can_review_action(
        current_user, "edit"
    )

    sections = {
        "overview": None,
        "attendance": "attendance_view",
        "timesheets": "attendance_view",
        "pay-settings": "payroll_rates",
        "payroll-preview": "payroll_view",
        "payroll-approval": "payroll_approve",
        "my-access": None,
    }

    if section not in sections:
        abort(404)

    # WCCR_FLEX_ACCESS_V11: no module rights means no entry.
    if not any(access.values()):
        abort(403)

    required = sections[section]
    if required is not None and not access[required]:
        abort(403)

    attendance_data = None
    timesheet_from = ""
    timesheet_to = ""
    selected_start = None
    selected_end = None

    # WCCR_SHIFT_VOID_RESTORE_V11
    import secrets as _void_secrets_v11
    from flask import session as _void_session_v11
    if section in ("overview", "timesheets"):
        if not _void_session_v11.get("wccr_void_v1_csrf"):
            _void_session_v11["wccr_void_v1_csrf"] = (
                _void_secrets_v11.token_urlsafe(32)
            )

    # WCCR_ACCOUNTING_TIMESHEET_V61
    if section == "timesheets":
        # WCCR_SHIFT_VOID_RESTORE_V1
        import secrets as _void_secrets
        from flask import session as _void_session
        if not _void_session.get("wccr_void_v1_csrf"):
            _void_session["wccr_void_v1_csrf"] = (
                _void_secrets.token_urlsafe(32)
            )
        from flask import request, abort
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo

        local_today = datetime.now(
            ZoneInfo("America/Los_Angeles")
        ).date()

        try:
            selected_start = datetime.strptime(
                request.args.get(
                    "from",
                    (local_today - timedelta(days=13)).isoformat()
                ),
                "%Y-%m-%d"
            ).date()
            selected_end = datetime.strptime(
                request.args.get("to", local_today.isoformat()),
                "%Y-%m-%d"
            ).date()
        except (ValueError, TypeError):
            abort(400)

        if (
            selected_end < selected_start
            or selected_end > local_today
            or (selected_end - selected_start).days > 30
        ):
            abort(400)

        timesheet_from = selected_start.isoformat()
        timesheet_to = selected_end.isoformat()


    if section in ("overview", "attendance", "timesheets"):
        if access["attendance_view"]:
            # WCCR_PAYROLL_DB_SCOPE_FIX: use global extensions.db
            from services.employee_time_policy import (
                load_policy
            )
            from services.attendance_dashboard_service import (
                get_attendance_dashboard_data
            )

            policy = load_policy()
            attendance_data = get_attendance_dashboard_data(
                db,
                paid_break_minutes=policy["paid_break_minutes"],
                    can_review=access["attendance_review"],
                start_date=selected_start,
                end_date=selected_end
            )


    # WCCR_RETRO_LUNCH_TIMESHEET_V1
    retro_day_controls = {}

    if (
        section in ("overview", "timesheets")
        and attendance_data is not None
        and access["attendance_view"]
    ):
        from services.attendance_retro_lunch_http_v1 import (
            HTTP_ENABLED as _retro_http,
            can_access as _retro_access,
            local_today as _retro_today,
        )
        from services.attendance_retro_lunch_shared_v1 import (
            RETRO_LUNCH_ENABLED as _retro_enabled,
            ALLOCATION_KEY as _retro_allocation_key,
        )
        from services.attendance_report_daily_v2 import (
            calculate_daily_report as _retro_daily,
        )
        from services.employee_time_settings import (
            make_csrf_token as _retro_csrf,
        )

        _retro_date = _retro_today()

        _retro_can_edit = bool(
            _retro_http and _retro_enabled
            and _retro_access(current_user)
        )

        _retro_enabled_users = set()

        if _retro_can_edit:
            _retro_enabled_users = {
                uid for (uid,) in db.session.query(User.id)
                .filter(
                    User.employee_auto_lunch_enabled.is_(True),
                    User.role != "technician",
                ).all()
            }

        for _retro_row in attendance_data.get(
            "daily_timesheets", []
        ):
            _retro_uid = _retro_row["user_id"]
            _retro_day = str(_retro_row["date"])

            _retro_saved = _retro_row.get(
                _retro_allocation_key
            )

            if _retro_enabled and _retro_saved:
                _retro_result = _retro_daily(
                    _retro_row,
                    today=_retro_date,
                )

                _retro_row["_retro_display"] = {
                    "worked": _retro_result.get("worked_seconds"),
                    "lunch": _retro_result.get("lunch_seconds"),
                    "status": _retro_result.get("retro_lunch_status"),
                }

            if not _retro_can_edit:
                continue

            if _retro_day >= _retro_date.isoformat():
                continue

            _retro_parts = [
                p for p in _retro_row.get("parts", [])
                if p.get("status") != "voided"
            ]

            _retro_safe = bool(
                _retro_parts
                and not any(
                    _retro_row.get(k)
                    for k in (
                        "open", "needs_review",
                        "overlap", "unverified"
                    )
                )
                and not any(
                    p.get("open")
                    or p.get("requires_review")
                    or p.get("unverified")
                    or p.get("has_idle")
                    or p.get("lunch") != 0
                    for p in _retro_parts
                )
            )

            if _retro_saved or (
                _retro_safe
                and _retro_uid in _retro_enabled_users
                and any(
                    not p.get("auto_lunch_enabled")
                    for p in _retro_parts
                )
            ):
                retro_day_controls[
                    (_retro_uid, _retro_day)
                ] = {
                    "csrf": _retro_csrf(
                        current_user.id, _retro_uid
                    ),
                    "allocation": _retro_saved,
                }

    # WCCR_V8C5C_FIX41
    # Presentation-only adjustment. Payroll remains untouched.
    if (
        section in ("overview", "timesheets")
        and attendance_data is not None
        and access["attendance_view"]
    ):
        from services.attendance_display_v8c5c import (
            prepare_attendance_display,
        )
        attendance_data = prepare_attendance_display(
            attendance_data
        )

    # WCCR_CORRECTION_QUEUE_UI_V3
    correction_pending_count = None

    if access["attendance_review"]:
        from sqlalchemy import text as correction_sql_text

        correction_pending_count = db.session.execute(
            correction_sql_text(
                "SELECT COUNT(*) "
                "FROM employee_time_correction_requests "
                "WHERE status = :status"
            ),
            {"status": "pending"}
        ).scalar_one()

    # WCCR_PAYROLL_SCHEDULE_V1
    # Read-only biweekly period selector; no payroll persistence.
    payroll_schedule = None
    if section in ("payroll-preview", "payroll-approval"):
        from datetime import date as _pay_date, timedelta as _pay_delta
        from flask import request as _pay_request

        from datetime import datetime as _PayDateTime
        from zoneinfo import ZoneInfo as _PayZoneInfo

        _today = _PayDateTime.now(
            _PayZoneInfo("America/Los_Angeles")
        ).date()

        _default_start = (
            _today - _pay_delta(days=_today.weekday() + 14)
        )
        # WCCR_PAYROLL_PERIOD_V24
        _current_start = (
            _today - _pay_delta(days=_today.weekday())
        )
        _previous_start = _current_start - _pay_delta(days=14)
        _selected_period = _pay_request.args.get("period", "")
        if _selected_period == "current":
            _start_raw = _current_start.isoformat()
        elif _selected_period == "previous":
            _start_raw = _previous_start.isoformat()
        elif _selected_period:
            abort(400)
        else:
            _start_raw = _pay_request.args.get(
                "period_start", _previous_start.isoformat()
            )
        _date_raw = _pay_request.args.get("pay_date", "")

        try:
            _start = _pay_date.fromisoformat(_start_raw)
            if _start.weekday() != 0:
                raise ValueError("Period must begin Monday")
            if not (
                _pay_date(2000, 1, 1) <= _start
                <= _today + _pay_delta(days=366)
            ):
                raise ValueError("Period outside allowed range")

            _end = _start + _pay_delta(days=13)
            _suggested_pay_date = _end + _pay_delta(days=5)
            _payday = (
                _pay_date.fromisoformat(_date_raw)
                if _date_raw else _suggested_pay_date
            )
            if not (
                _end <= _payday
                <= _end + _pay_delta(days=30)
            ):
                raise ValueError("Pay Date outside allowed range")
        except (TypeError, ValueError, OverflowError):
            abort(400)

        payroll_schedule = {
            "start": _start.isoformat(),
            "end": _end.isoformat(),
            "current_start": _current_start.isoformat(),
            "previous_start": _previous_start.isoformat(),
            "is_current": _start == _current_start,
            "is_previous": _start == _previous_start,
            "in_progress": _end > _today,
            "pay_date": _payday.isoformat(),
            "previous": (
                _start - _pay_delta(days=14)
            ).isoformat(),
            "next": (
                _start + _pay_delta(days=14)
            ).isoformat(),
            "default_pay_date": _suggested_pay_date.isoformat(),
        }



    # WCCR_PAYROLL_PREVIEW_V2
    payroll_preview_rows = []
    payroll_preview_totals = None

    if section in ("payroll-preview", "payroll-approval"):
        from decimal import Decimal as _PayDecimal
        from models import User as _PayUser
        from services.employee_time_policy import (
            load_policy as _pay_load_policy
        )
        from services.payroll_gross_preview_v1e import (
            preview_from_database as _pay_preview
        )

        from datetime import date as _PayPeriodDate
        _pay_period_start_date = _PayPeriodDate.fromisoformat(
            payroll_schedule["start"]
        )

        _pay_policy = _pay_load_policy()
        _pay_break = _pay_policy["paid_break_minutes"]

        # WCCR_PAYROLL_MYTIME_HELP_V21
        # Current My Time roster only; historical payroll
        # obligations require separate period-aware review.
        # WCCR_PAYROLL_ROSTER_LIGHT_V4
        # Fetch only fields required for Payroll Preview.
        # Preserve My Time ON filtering and employee ordering.
        _pay_employees = (
            db.session.query(
                _PayUser.id,
                _PayUser.username
            )
            .filter(
                _PayUser.employee_time_tracking_enabled.is_(True)
            )
            .order_by(_PayUser.username.asc())
            .all()
        )

        # WCCR_PAYROLL_TIME_TOTALS_V23
        from decimal import ROUND_HALF_UP as _PayRound

        def _pay_hhmm(value):
            if value is None:
                return None
            minutes = int(
                (_PayDecimal(str(value)) * 60).quantize(
                    _PayDecimal("1"),
                    rounding=_PayRound
                )
            )
            return f"{minutes // 60}:{minutes % 60:02d}"

        _pay_attendance_total = _PayDecimal("0")

        _pay_totals = {
            "hours": _PayDecimal("0"),
            "regular": _PayDecimal("0"),
            "overtime": _PayDecimal("0"),
            "doubletime": _PayDecimal("0"),
            "gross": _PayDecimal("0"),
        }

        # WCCR_PAYROLL_SHARED_DASHBOARD_V1
        # One Attendance calculation for the entire payroll roster.
        # Do not bypass the reader's date and safety validation.
        _pay_shared_dashboard = None
        _pay_shared_dashboard_error = None

        if _pay_employees:
            from services.attendance_dashboard_service import (
                get_attendance_dashboard_data as _pay_dashboard
            )
            from datetime import datetime as _PayNow, timezone as _PayUTC

            _pay_now = _PayNow.now(_PayUTC.utc)
            _pay_period_end_date = (
                _pay_period_start_date
                + _pay_delta(days=13)
            )

            # Future periods are blocked by the existing reader.
            # Avoid requesting future dates from Attendance.
            # WCCR_PAYROLL_LIVE_V25
            if _pay_period_start_date <= _today:
                try:
                    _pay_shared_dashboard = _pay_dashboard(
                        db,
                        paid_break_minutes=_pay_break,
                        can_review=True,
                        now=_pay_now,
                        start_date=_pay_period_start_date,
                        end_date=min(
                            _pay_period_end_date, _today
                        ),
                    )
                except Exception as _pay_dashboard_exc:
                    _pay_shared_dashboard_error = (
                        _pay_dashboard_exc
                    )
                    current_app.logger.exception(
                        "Payroll shared Attendance load failed"
                    )

        for _employee in _pay_employees:
            _row = {
                "employee_id": _employee.id,
                "employee_name": (
                    getattr(_employee, "username", None)
                    or getattr(_employee, "name", None)
                    or ("Employee #" + str(_employee.id))
                ),
                "status": "BLOCKED",
                "reason": "",
                "hours": None,
                "regular": None,
                "overtime": None,
                "doubletime": None,
                "gross": None,
                "completed_hours_display": None,
                "open_shift_count": 0,
                "review_day_count": 0,
            }

            # WCCR_PAYROLL_PERIOD_V24: incomplete period
            # is informational, never a payroll estimate.
            if payroll_schedule["in_progress"]:
                # WCCR_PAYROLL_LIVE_V25
                # Display only: never call Payroll Reader here.
                _row["status"] = "IN_PROGRESS"

                if _pay_shared_dashboard_error is not None:
                    _row["status"] = "BLOCKED"
                    _row["reason"] = (
                        "Attendance temporarily unavailable."
                    )
                elif _pay_shared_dashboard is None:
                    _row["reason"] = (
                        "This period has not started."
                    )
                else:
                    _live_seconds = 0
                    _live_open_ids = set()
                    _live_review_days = set()

                    for _day in _pay_shared_dashboard.get(
                        "daily_timesheets", []
                    ):
                        if _day.get("user_id") != _employee.id:
                            continue

                        _day_date = _day.get("date")
                        if not (
                            payroll_schedule["start"]
                            <= str(_day_date)
                            <= min(
                                payroll_schedule["end"],
                                _today.isoformat()
                            )
                        ):
                            continue

                        _parts = _day.get("parts", [])

                        for _part in _parts:
                            if (
                                _part.get("open") is True
                                and _part.get("status") != "voided"
                            ):
                                _live_open_ids.add(
                                    _part.get("shift_id")
                                )

                        # WCCR_PAYROLL_CLEAN_V26
                        # Open is a normal shift state, not by
                        # itself an Attendance review problem.
                        _needs_review = (
                            _day.get("needs_review") is True
                            or _day.get("overlap") is True
                            or _day.get("unverified") is True
                        )
                        _is_open = _day.get("open") is True

                        if _needs_review:
                            _live_review_days.add(_day_date)

                        # Never count open or unresolved days
                        # as completed payroll hours.
                        if _is_open or _needs_review:
                            continue

                        _seconds = _day.get("worked")
                        if (
                            type(_seconds) is int
                            and _seconds >= 0
                        ):
                            _live_seconds += _seconds
                        else:
                            _live_review_days.add(_day_date)

                    _live_hours = (
                        _PayDecimal(_live_seconds)
                        / _PayDecimal("3600")
                    )

                    _row["hours"] = _live_hours
                    _row["hours_display"] = _pay_hhmm(
                        _live_hours
                    )
                    _row["completed_hours_display"] = (
                        _row["hours_display"]
                    )
                    _row["open_shift_count"] = len(
                        _live_open_ids
                    )
                    _row["review_day_count"] = len(
                        _live_review_days
                    )

                    _row["reason"] = (
                        "Completed Attendance only. "
                        "Open or unresolved days excluded. "
                        "Payroll calculation is blocked."
                    )

                payroll_preview_rows.append(_row)
                continue

            try:
                # WCCR_PAYROLL_HOURS_HELP_V22
                # Attendance hours do not require a pay rate.
                from services.payroll_data_reader_v1c import (
                    load_payroll_sources as _pay_load_sources
                )
                from services.payroll_gross_preview_v1e import (
                    preview_from_prepared as _pay_from_prepared
                )

                if _pay_shared_dashboard_error is not None:
                    raise _pay_shared_dashboard_error

                _prepared = _pay_load_sources(
                    db,
                    employee_id=_employee.id,
                    period_start=_pay_period_start_date,
                    paid_break_minutes=_pay_break,
                    now=_pay_now if _pay_shared_dashboard is not None else None,
                    dashboard=_pay_shared_dashboard,
                )

                _attendance_hours = sum(
                    (
                        _PayDecimal(str(_entry["hours"]))
                        for _entry in _prepared["entries"]
                    ),
                    _PayDecimal("0"),
                )

                _row["hours"] = _attendance_hours
                _row["hours_display"] = _pay_hhmm(
                    _attendance_hours
                )
                _pay_attendance_total += _attendance_hours

                # Rates/statuses are required for gross,
                # but not for displaying attendance hours.
                _result = _pay_from_prepared(_prepared)

                _regular = _PayDecimal(
                    str(_result["regular_hours"])
                )
                _overtime = _PayDecimal(
                    str(_result["overtime_hours"])
                )
                _doubletime = _PayDecimal(
                    str(_result["doubletime_hours"])
                )
                _gross = _PayDecimal(
                    str(_result["gross_pay"])
                )
                _hours = (
                    _regular + _overtime + _doubletime
                )

                _row.update({
                    "status": "ESTIMATE",
                    "hours": _hours,
                    "hours_display": _pay_hhmm(_hours),
                    "regular": _regular,
                    "regular_display": _pay_hhmm(_regular),
                    "overtime": _overtime,
                    "overtime_display": _pay_hhmm(_overtime),
                    "doubletime": _doubletime,
                    "doubletime_display": _pay_hhmm(_doubletime),
                    "gross": _gross,
                })

                _pay_totals["hours"] += _hours
                _pay_totals["regular"] += _regular
                _pay_totals["overtime"] += _overtime
                _pay_totals["doubletime"] += _doubletime
                _pay_totals["gross"] += _gross

            except Exception as _pay_error:
                from services.payroll_calculation_engine_v1a import (
                    PayrollBlocked as _PayrollBlocked
                )

                if isinstance(_pay_error, _PayrollBlocked):
                    _message = str(_pay_error)
                    _help_messages = {
                        "Missing effective rate":
                            "No pay rate for this period. "
                            "Set the effective rate in Edit User.",
                        "Missing pay rate history":
                            "Pay rate not configured. "
                            "Add it in Edit User.",
                        "Missing payroll status history":
                            "Payroll status not configured. "
                            "Check Payroll Settings in Edit User.",
                        "Future payroll period is incomplete":
                            "This pay period has not ended.",
                    }
                    _row["reason"] = _help_messages.get(
                        _message, _message
                    )
                else:
                    current_app.logger.exception(
                        "Payroll preview failed for employee %s",
                        _employee.id,
                    )
                    _row["reason"] = (
                        "Calculation unavailable. "
                        "Check application logs."
                    )

            payroll_preview_rows.append(_row)

        _pay_totals["attendance_hours"] = (
            _pay_attendance_total
        )
        _pay_totals["attendance_display"] = _pay_hhmm(
            _pay_attendance_total
        )
        _pay_totals["regular_display"] = _pay_hhmm(
            _pay_totals["regular"]
        )
        _pay_totals["overtime_display"] = _pay_hhmm(
            _pay_totals["overtime"]
        )
        _pay_totals["doubletime_display"] = _pay_hhmm(
            _pay_totals["doubletime"]
        )

        payroll_preview_totals = _pay_totals

    # WCCR_ADMIN_ATTENDANCE_UI_V1
    from services.attendance_admin_ui_v1 import (
        build_admin_attendance_ui,
    )

    admin_attendance_ui = {}

    if attendance_data and access.get("attendance_view"):
        admin_attendance_ui = build_admin_attendance_ui(
            db,
            current_user,
            attendance_data,
            section,
        )

    return render_template(
        "attendance_payroll_dashboard.html",
        admin_attendance_ui=admin_attendance_ui,
        correction_pending_count=correction_pending_count,
        section=section,
        access=access,
        permission_codes=permissions,
        payroll_read_only=True,
        payroll_schedule=payroll_schedule,
        payroll_preview_rows=payroll_preview_rows,
        payroll_preview_totals=payroll_preview_totals,
        attendance_data=attendance_data,
        retro_day_controls=retro_day_controls,
        timesheet_from=timesheet_from,
        timesheet_to=timesheet_to,
        void_csrf_token=(
            _void_session.get("wccr_void_v1_csrf", "")
            if section in ("overview", "timesheets") else ""
        ),
    )
# WCCR_ATTENDANCE_PAYROLL_V29B_END

# WCCR_ATTENDANCE_REPORT_SERVER_V2
@inventory_bp.route(
    "/attendance-payroll/timesheets/report/<string:report_format>",
    methods=["GET"],
)
@login_required
def attendance_report_v2(report_format):
    from flask import (
        abort, request, current_app,
        render_template, send_file, make_response,
    )
    from flask_login import current_user
    from datetime import datetime, timedelta
    from pathlib import Path
    from zoneinfo import ZoneInfo
    import json

    from services.erp_access_service import ErpAccessService
    from services.employee_time_policy import DEFAULT_POLICY
    from services.attendance_dashboard_service import (
        get_attendance_dashboard_data,
    )
    from services.attendance_report_period_v2 import (
        calculate_period_report,
    )

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.attendance.view_all",
        default_allowed=False,
    ):
        abort(403)

    if report_format not in ("print", "xlsx"):
        abort(404)

    now = datetime.now(
        ZoneInfo("America/Los_Angeles")
    )
    today = now.date()

    try:
        first = datetime.strptime(
            request.args.get("from", ""),
            "%Y-%m-%d",
        ).date()

        last = datetime.strptime(
            request.args.get("to", ""),
            "%Y-%m-%d",
        ).date()

        employee_raw = request.args.get(
            "employee_id", ""
        ).strip()

        employee_id = (
            int(employee_raw)
            if employee_raw else None
        )

        if employee_id is not None and employee_id <= 0:
            raise ValueError("Invalid employee")

        if (
            last < first
            or last > today
            or (last - first).days > 30
        ):
            raise ValueError("Invalid period")

    except (ValueError, TypeError, OverflowError):
        abort(400)

    try:
        # WCCR_ATTENDANCE_WORKWEEK_CONTEXT_FIX_V263
        monday = first - timedelta(
            days=first.weekday()
        )

        sunday = last + timedelta(
            days=6 - last.weekday()
        )

        required_end = min(sunday, today)

        policy_path = (
            Path(current_app.instance_path)
            / "employee_time_policy.json"
        )

        policy = (
            json.loads(
                policy_path.read_text(
                    encoding="utf-8"
                )
            )
            if policy_path.is_file()
            else DEFAULT_POLICY
        )

        paid_break = policy["paid_break_minutes"]

        if (
            type(paid_break) is not int
            or not 0 <= paid_break <= 120
        ):
            raise ValueError("Invalid paid break policy")

        rows = []
        cursor = monday

        while cursor <= required_end:
            chunk_end = min(
                cursor + timedelta(days=27),
                required_end,
            )

            data = get_attendance_dashboard_data(
                db,
                paid_break_minutes=paid_break,
                can_review=True,
                now=now,
                start_date=cursor,
                end_date=chunk_end,
            )

            for row in data["daily_timesheets"]:
                if (
                    employee_id is None
                    or row["user_id"] == employee_id
                ):
                    rows.append(row)

            cursor = chunk_end + timedelta(days=1)

        report = calculate_period_report(
            rows,
            first=first,
            last=last,
            today=today,
            context_start=monday,
            context_end=required_end,
            include_open=False,
        )

        generated = now.strftime(
            "%m/%d/%Y %I:%M:%S %p %Z"
        )

        if report_format == "print":
            response = make_response(
                render_template(
                    "attendance_report_print_v2.html",
                    report=report,
                    generated_at=generated,
                )
            )
        else:
            from services.attendance_report_excel_v2 import (
                build_attendance_xlsx,
            )

            output = build_attendance_xlsx(
                report,
                generated_at=generated,
            )

            suffix = (
                "_employee_" + str(employee_id)
                if employee_id is not None
                else "_all_employees"
            )

            filename = (
                "WCCR_Attendance_"
                + first.isoformat()
                + "_"
                + last.isoformat()
                + suffix
                + ".xlsx"
            )

            response = send_file(
                output,
                mimetype=(
                    "application/vnd.openxmlformats-"
                    "officedocument.spreadsheetml.sheet"
                ),
                as_attachment=True,
                download_name=filename,
                max_age=0,
            )

        response.headers["Cache-Control"] = (
            "private, no-store, max-age=0"
        )
        response.headers["Pragma"] = "no-cache"
        response.headers["X-Content-Type-Options"] = (
            "nosniff"
        )

        return response

    except Exception:
        current_app.logger.exception(
            "WCCR Attendance Report V2 failed"
        )
        abort(503)

# WCCR_ATTENDANCE_REPORT_SERVER_V2_END



# WCCR_SHIFT_VOID_RESTORE_V1
@inventory_bp.route(
    "/attendance-payroll/shift/<int:shift_id>/void-restore",
    methods=["POST"],
)
@login_required
def attendance_shift_void_restore(shift_id):
    import secrets
    from datetime import datetime, timezone, timedelta
    from flask import request, session, abort, flash, redirect, url_for
    from flask_login import current_user
    from sqlalchemy import select, update
    from models import ErpAccessOverride
    from services.employee_time_tracking_models import (
        EmployeeShift, EmployeeTimeAudit
    )

    # Explicit per-user permission; never grant by role.
    permission = db.session.query(ErpAccessOverride).filter_by(
        user_id=current_user.id,
        permission_code="erp.attendance.edit_shifts",
    ).first()

    if (
        permission is None
        or (permission.effect or "").strip().upper() != "ALLOW"
    ):
        abort(403)

    expected_token = session.get("wccr_void_v1_csrf", "")
    submitted_token = request.form.get("csrf_token", "")

    if (
        not expected_token
        or not secrets.compare_digest(
            expected_token, submitted_token
        )
    ):
        abort(400)

    if set(request.form) != {
        "csrf_token", "action", "reason", "expected_status"
    }:
        abort(400)

    action = request.form["action"]
    reason = request.form["reason"].strip()
    expected_status = request.form["expected_status"]

    if action not in ("void", "restore"):
        abort(400)

    if not 10 <= len(reason) <= 1000:
        flash(
            "Reason must contain 10 to 1000 characters.",
            "danger",
        )
        return redirect(url_for(
            "inventory.attendance_payroll_dashboard",
            section="timesheets",
        ))

    shift = db.session.get(EmployeeShift, shift_id)
    if shift is None:
        abort(404)

    if shift.ended_at is None:
        abort(409)

    if shift.status != expected_status:
        abort(409)

    if action == "void":
        if shift.status not in ("closed", "pending_review"):
            abort(409)
        target_status = "voided"
    else:
        if shift.status != "voided":
            abort(409)

        # Recover the original status from the most recent
        # Void audit, not from user-supplied form data.
        latest_void = db.session.execute(
            select(EmployeeTimeAudit)
            .where(
                EmployeeTimeAudit.shift_id == shift_id,
                EmployeeTimeAudit.field_name == "shift_void",
            )
            .order_by(EmployeeTimeAudit.id.desc())
            .limit(1)
        ).scalar_one_or_none()

        if (
            latest_void is None
            or latest_void.old_value not in (
                "closed", "pending_review"
            )
        ):
            abort(409)

        target_status = latest_void.old_value

    def aware_utc(value):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    # Conservative V1 boundary until payroll-period locks
    # are integrated with the real Payroll Engine.
    if aware_utc(shift.started_at) < (
        datetime.now(timezone.utc) - timedelta(days=31)
    ):
        abort(409)

    try:
        result = db.session.execute(
            update(EmployeeShift)
            .where(
                EmployeeShift.id == shift_id,
                EmployeeShift.status == expected_status,
                EmployeeShift.ended_at.is_not(None),
            )
            .values(status=target_status)
            .execution_options(synchronize_session=False)
        )

        if result.rowcount != 1:
            db.session.rollback()
            abort(409)

        db.session.add(EmployeeTimeAudit(
            shift_id=shift_id,
            changed_by_user_id=current_user.id,
            field_name=(
                "shift_void"
                if action == "void"
                else "shift_restore"
            ),
            old_value=expected_status,
            new_value=target_status,
            reason=reason,
        ))

        db.session.commit()

    except Exception:
        db.session.rollback()
        raise

    flash(
        "Shift voided." if action == "void"
        else "Shift restored.",
        "success",
    )

    return redirect(url_for(
        "inventory.attendance_payroll_dashboard",
        section="timesheets",
    ))


# WCCR_EDIT_SHIFT_V40
@inventory_bp.route(
    "/attendance-payroll/shift/<int:shift_id>/edit",
    methods=["GET", "POST"]
)
@login_required
# WCCR_OPEN_SHIFT_EDIT_GUARD_V55
def attendance_shift_edit(shift_id):
    import secrets
    from flask import (
        abort, request, render_template, redirect,
        url_for, flash, session,
    )
    from flask_login import current_user
    from services.attendance_review_permissions import (
        require_review_action,
    )
    from services.attendance_shift_edit import (
        get_shift, save_shift, local_string,
        aware, ShiftEditError,
    )

    try:
        require_review_action(current_user, "edit")
    except PermissionError:
        abort(403)

    # WCCR_UNIFIED_ATTENDANCE_EDITOR_V73H1
    # One editor for all closed shifts.
    # Preserve the existing permission guard and legacy POST.
    if request.method == "GET":
        return redirect(
            url_for(
                "auth.attendance_targeted_correction",
                shift_id=shift_id,
            ),
            code=302,
        )

    # WCCR_ATTENDANCE_V53_CORE
    from services.employee_time_tracking_models import (
        EmployeeShift, EmployeeTimeEvent
    )
    from sqlalchemy import select

    shift = db.session.get(EmployeeShift, shift_id)
    if shift is None:
        abort(404)

    events = db.session.execute(
        select(EmployeeTimeEvent)
        .where(EmployeeTimeEvent.shift_id == shift_id)
        .order_by(EmployeeTimeEvent.id)
    ).scalars().all()

    edit_blocked_reason = None
    try:
        shift, events = get_shift(shift_id)
    except ShiftEditError as exc:
        edit_blocked_reason = str(exc)

    token_key = "attendance_shift_edit_v40_token"
    binding_key = "attendance_shift_edit_v40_binding"
    binding = f"{current_user.id}:{shift_id}"

    if request.method == "POST":
        if edit_blocked_reason is not None:
            abort(409)
        submitted = request.form.get("csrf_token", "")
        stored = session.get(token_key, "")
        if (
            not stored
            or session.get(binding_key) != binding
            or not secrets.compare_digest(submitted, stored)
        ):
            abort(400)

        try:
            if set(request.form.keys()) != {
                "csrf_token", "started_at", "ended_at",
                "reason", "expected_start", "expected_end",
            }:
                abort(400)

            save_shift(
                shift_id,
                current_user.id,
                request.form["started_at"],
                request.form["ended_at"],
                request.form["reason"],
                request.form["expected_start"],
                request.form["expected_end"],
            )
            session.pop(token_key, None)
            session.pop(binding_key, None)
            flash(
                "Shift updated. Approval is still required.",
                "success",
            )
            return redirect(url_for(
                "inventory.attendance_payroll_dashboard",
                section="timesheets",
            ))
        except ShiftEditError as exc:
            flash(str(exc), "danger")
        except Exception:
            from flask import current_app
            current_app.logger.exception(
                "Attendance shift edit failed: shift=%s", shift_id
            )
            flash("Unable to save shift.", "danger")

    if session.get(binding_key) != binding:
        session[token_key] = secrets.token_urlsafe(32)
        session[binding_key] = binding

    return render_template(
        "attendance_shift_edit.html",
        shift=shift,
        events=events,
        edit_blocked_reason=edit_blocked_reason,
        csrf_token=session[token_key],
        local_string=local_string,
        started_at=local_string(shift.started_at),
        ended_at=local_string(shift.ended_at),
        expected_start=aware(shift.started_at).isoformat(),
        expected_end=(aware(shift.ended_at).isoformat() if shift.ended_at is not None else ''),
    )


# WCCR RECEIVING ORIGINAL PDF V1A
@inventory_bp.route("/receiving/<int:batch_id>/original-pdf", methods=["GET"])
@login_required
def wccr_receiving_original_pdf(batch_id):
    import io
    import zlib
    import sqlite3
    import hashlib
    from flask import abort, request, send_file
    from models import ReceivingBatch

    if not ErpAccessService.is_allowed(
        current_user, "erp.receiving.access", default_allowed=True
    ):
        abort(403)

    if db.session.get(ReceivingBatch, batch_id) is None:
        abort(404)

    path = current_app.instance_path
    from pathlib import Path
    dbfile = Path(path) / "inventory.db"

    with sqlite3.connect(dbfile) as con:
        row = con.execute(
            """SELECT filename, data, compression, sha256
               FROM receiving_invoice_document
               WHERE receipt_id=?""",
            (batch_id,)
        ).fetchone()

    if not row:
        abort(404)

    filename, payload, compression, digest = row
    try:
        pdf = zlib.decompress(payload) if compression == "zlib" else payload
    except zlib.error:
        abort(500)

    if hashlib.sha256(pdf).hexdigest() != digest:
        current_app.logger.error("Receiving PDF integrity failed: %s", batch_id)
        abort(500)

    return send_file(
        io.BytesIO(pdf),
        mimetype="application/pdf",
        as_attachment=request.args.get("download") == "1",
        download_name=filename
    )


# WCCR ORIGINAL PDF V1.1
def _wccr_pdf_permission(batch, *, edit=False):
    from flask_login import current_user

    if not ErpAccessService.is_allowed(
        current_user, "erp.receiving.access",
        default_allowed=True
    ):
        return False

    if not edit:
        return True

    role = (getattr(current_user, "role", "") or "").lower()
    admin = (
        role in ("admin", "superadmin")
        or getattr(current_user, "is_admin", False)
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )
    superadmin = (
        role == "superadmin"
        or getattr(current_user, "is_superadmin", False)
        or getattr(current_user, "is_super_admin", False)
    )

    posted = (getattr(batch, "status", "") or "").lower() == "posted"
    permission = (
        "erp.receiving.edit_posted"
        if posted else "erp.receiving.create"
    )

    return ErpAccessService.is_allowed(
        current_user, permission,
        default_allowed=superadmin if posted else admin
    )


def _wccr_pdf_check_token():
    import hmac
    from flask import request, session

    supplied = request.form.get("wccr_pdf_token", "")
    expected = session.get("wccr_pdf_token", "")

    return bool(
        supplied and expected
        and hmac.compare_digest(supplied, expected)
    )


@inventory_bp.post("/receiving/<int:batch_id>/original-pdf/upload")
@login_required
def wccr_receiving_original_pdf_upload(batch_id):
    import sqlite3
    import hashlib
    import zlib
    from pathlib import Path
    from flask import (
        request, redirect, url_for, flash, abort, current_app
    )
    from models import ReceivingBatch

    batch = db.session.get(ReceivingBatch, batch_id)
    if batch is None:
        abort(404)

    if not _wccr_pdf_permission(batch, edit=True):
        abort(403)

    if not _wccr_pdf_check_token():
        abort(403)

    destination = url_for(
        "inventory.receiving_detail", batch_id=batch_id
    )

    file = request.files.get("original_pdf")
    if not file or not file.filename:
        flash("Select a PDF file.", "warning")
        return redirect(destination)

    data = file.stream.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        flash("PDF exceeds 10 MB.", "danger")
        return redirect(destination)

    if (
        not data.startswith(b"%PDF-")
        or b"%%EOF" not in data[-2048:]
    ):
        flash("Invalid or incomplete PDF.", "danger")
        return redirect(destination)

    name = Path(
        file.filename.replace("\\", "/")
    ).name[:180]

    if not name.lower().endswith(".pdf"):
        name += ".pdf"

    digest = hashlib.sha256(data).hexdigest()
    compressed = zlib.compress(data, 6)

    use_zip = len(compressed) < len(data)
    payload = compressed if use_zip else data
    method = "zlib" if use_zip else "none"

    dbfile = Path(current_app.instance_path) / "inventory.db"

    try:
        with sqlite3.connect(dbfile, timeout=30) as con:
            con.execute("BEGIN IMMEDIATE")

            old = con.execute(
                """SELECT filename, data, compression,
                          sha256, original_size
                   FROM receiving_invoice_document
                   WHERE receipt_id=?""",
                (batch_id,)
            ).fetchone()

            if old:
                old_data = (
                    zlib.decompress(old[1])
                    if old[2] == "zlib" else old[1]
                )
                if hashlib.sha256(old_data).hexdigest() != old[3]:
                    raise ValueError(
                        "Existing PDF integrity check failed"
                    )

                con.execute(
                    """INSERT INTO receiving_invoice_document_history
                       (receipt_id, filename, data, compression,
                        sha256, original_size, action, actor_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        batch_id, old[0], old[1], old[2],
                        old[3], old[4], "REPLACE",
                        str(getattr(current_user, "id", ""))
                    )
                )

                con.execute(
                    """UPDATE receiving_invoice_document
                       SET filename=?, data=?, compression=?,
                           sha256=?, original_size=?,
                           uploaded_at=CURRENT_TIMESTAMP
                       WHERE receipt_id=?""",
                    (
                        name, payload, method, digest,
                        len(data), batch_id
                    )
                )
            else:
                con.execute(
                    """INSERT INTO receiving_invoice_document
                       (receipt_id, filename, data, compression,
                        sha256, original_size)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        batch_id, name, payload, method,
                        digest, len(data)
                    )
                )

            saved = con.execute(
                """SELECT data, compression, sha256
                   FROM receiving_invoice_document
                   WHERE receipt_id=?""",
                (batch_id,)
            ).fetchone()

            restored = (
                zlib.decompress(saved[0])
                if saved[1] == "zlib" else saved[0]
            )

            if hashlib.sha256(restored).hexdigest() != digest:
                raise ValueError("New PDF verification failed")

    except Exception:
        current_app.logger.exception(
            "Receiving PDF save failed: batch=%s", batch_id
        )
        flash("PDF could not be saved. Check server log.", "danger")
        return redirect(destination)

    flash(
        "Original PDF replaced and archived."
        if old else "Original PDF saved in SQLite.",
        "success"
    )
    return redirect(destination)


@inventory_bp.get("/receiving/<int:batch_id>/original-pdf/status")
@login_required
def wccr_receiving_original_pdf_status(batch_id):
    import sqlite3
    import secrets
    from pathlib import Path
    from flask import jsonify, abort, session, current_app
    from models import ReceivingBatch

    batch = db.session.get(ReceivingBatch, batch_id)
    if batch is None:
        abort(404)

    if not _wccr_pdf_permission(batch):
        abort(403)

    if "wccr_pdf_token" not in session:
        session["wccr_pdf_token"] = secrets.token_hex(32)

    with sqlite3.connect(
        Path(current_app.instance_path) / "inventory.db"
    ) as con:
        row = con.execute(
            """SELECT filename, original_size
               FROM receiving_invoice_document
               WHERE receipt_id=?""",
            (batch_id,)
        ).fetchone()

    return jsonify({
        "exists": bool(row),
        "filename": row[0] if row else None,
        "size": row[1] if row else None,
        "can_modify": bool(
            _wccr_pdf_permission(batch, edit=True)
        ),
        "token": session["wccr_pdf_token"]
    })


@inventory_bp.post("/receiving/<int:batch_id>/original-pdf/delete")
@login_required
def wccr_receiving_original_pdf_delete(batch_id):
    import sqlite3
    import hashlib
    import zlib
    from pathlib import Path
    from flask import (
        abort, redirect, url_for, flash, current_app
    )
    from models import ReceivingBatch

    batch = db.session.get(ReceivingBatch, batch_id)
    if batch is None:
        abort(404)

    if not _wccr_pdf_permission(batch, edit=True):
        abort(403)

    if not _wccr_pdf_check_token():
        abort(403)

    destination = url_for(
        "inventory.receiving_detail", batch_id=batch_id
    )

    try:
        with sqlite3.connect(
            Path(current_app.instance_path) / "inventory.db",
            timeout=30
        ) as con:
            con.execute("BEGIN IMMEDIATE")

            old = con.execute(
                """SELECT filename, data, compression,
                          sha256, original_size
                   FROM receiving_invoice_document
                   WHERE receipt_id=?""",
                (batch_id,)
            ).fetchone()

            if not old:
                flash("No PDF attached.", "warning")
                return redirect(destination)

            original = (
                zlib.decompress(old[1])
                if old[2] == "zlib" else old[1]
            )

            if hashlib.sha256(original).hexdigest() != old[3]:
                raise ValueError("PDF integrity check failed")

            con.execute(
                """INSERT INTO receiving_invoice_document_history
                   (receipt_id, filename, data, compression,
                    sha256, original_size, action, actor_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    batch_id, old[0], old[1], old[2],
                    old[3], old[4], "DELETE",
                    str(getattr(current_user, "id", ""))
                )
            )

            con.execute(
                """DELETE FROM receiving_invoice_document
                   WHERE receipt_id=?""",
                (batch_id,)
            )

    except Exception:
        current_app.logger.exception(
            "Receiving PDF delete failed: batch=%s", batch_id
        )
        flash("PDF deletion failed. Check server log.", "danger")
        return redirect(destination)

    flash(
        "PDF removed from Receiving. Archived copy retained.",
        "success"
    )
    return redirect(destination)


# WCCR_RETRO_LUNCH_HTTP_V1

@inventory_bp.route(
    "/attendance-payroll/timesheets/"
    "<int:user_id>/recalculate-lunch",
    methods=["POST"],
)
@login_required
def attendance_retro_lunch_apply_v1(user_id):
    from flask import (
        abort, request, flash, redirect,
        url_for, current_app,
    )
    from flask_login import current_user

    from services.employee_time_settings import (
        verify_csrf_token,
    )
    from services.employee_time_policy import (
        load_policy,
    )
    from services.attendance_retro_lunch_http_v1 import (
        HTTP_ENABLED,
        can_access,
        local_today,
        parse_period,
        historical_period_guard,
        format_result,
    )
    from services.attendance_retro_lunch_apply_v1 import (
        apply_period,
    )

    if not HTTP_ENABLED:
        abort(404)

    if not can_access(current_user):
        abort(403)

    tokens = request.form.getlist(
        "employee_time_csrf"
    )

    if len(tokens) != 1 or not verify_csrf_token(
        tokens[0], current_user.id, user_id
    ):
        abort(400)

    target = db.session.get(User, user_id)

    if target is None:
        abort(404)

    if (target.role or "").strip().lower() == "technician":
        abort(403)

    if not target.employee_auto_lunch_enabled:
        flash(
            "Enable Auto Lunch before recalculation.",
            "warning",
        )
        return redirect(url_for(
            "inventory.attendance_payroll_dashboard"
        ))

    try:
        first_values = request.form.getlist("first")
        last_values = request.form.getlist("last")

        if (
            len(first_values) != 1
            or len(last_values) != 1
            or first_values[0] != last_values[0]
        ):
            abort(400)

        first, last, skipped_today = parse_period(
            first_values[0],
            last_values[0],
            today=local_today(),
        )

    except (ValueError, TypeError):
        abort(400)

    if first is None:
        flash(
            "No completed historical days selected.",
            "info",
        )
        return redirect(url_for(
            "inventory.attendance_payroll_dashboard"
        ))

    try:
        policy = load_policy()

        # WCCR_RETRO_HTTP_TRANSACTION_BOUNDARY_V1
        if (
            db.session.new
            or db.session.dirty
            or db.session.deleted
        ):
            raise RuntimeError(
                "Unexpected pending ORM changes"
            )

        db.session.rollback()

        outcome = apply_period(
            db,
            actor=current_user,
            user_id=user_id,
            first=first,
            last=last,
            paid_break_minutes=policy[
                "paid_break_minutes"
            ],
            period_is_editable=historical_period_guard,
        )

        flash(
            format_result(outcome, skipped_today),
            "success",
        )

    except PermissionError:
        db.session.rollback()
        abort(403)

    except Exception:
        db.session.rollback()

        current_app.logger.exception(
            "Retro Auto Lunch Apply failed for employee %s",
            user_id,
        )

        flash(
            "Recalculation was not saved. "
            "Review attendance and meal waiver settings.",
            "danger",
        )

    return redirect(url_for(
        "inventory.attendance_payroll_dashboard"
    ))


@inventory_bp.route(
    "/attendance-payroll/timesheets/"
    "<int:user_id>/undo-lunch",
    methods=["POST"],
)
@login_required
def attendance_retro_lunch_undo_v1(user_id):
    from flask import (
        abort, request, flash, redirect,
        url_for, current_app,
    )
    from flask_login import current_user

    from services.employee_time_settings import (
        verify_csrf_token,
    )
    from services.attendance_retro_lunch_http_v1 import (
        HTTP_ENABLED,
        can_access,
        parse_date,
        historical_period_guard,
    )
    from services.attendance_retro_lunch_apply_v1 import (
        undo_allocation,
    )

    if not HTTP_ENABLED:
        abort(404)

    if not can_access(current_user):
        abort(403)

    tokens = request.form.getlist(
        "employee_time_csrf"
    )

    if len(tokens) != 1 or not verify_csrf_token(
        tokens[0], current_user.id, user_id
    ):
        abort(400)

    try:
        ids = request.form.getlist("allocation_id")
        dates = request.form.getlist("work_date")
        reasons = request.form.getlist("reason")

        if (
            len(ids) != 1
            or len(dates) != 1
            or len(reasons) != 1
        ):
            abort(400)

        allocation_id = int(ids[0])
        work_date = parse_date(dates[0])
        reason = reasons[0].strip()

        if (
            allocation_id <= 0
            or not 4 <= len(reason) <= 1000
        ):
            abort(400)

    except (ValueError, TypeError):
        abort(400)

    try:
        # WCCR_RETRO_HTTP_TRANSACTION_BOUNDARY_V1
        if (
            db.session.new
            or db.session.dirty
            or db.session.deleted
        ):
            raise RuntimeError(
                "Unexpected pending ORM changes"
            )

        db.session.rollback()

        undo_allocation(
            db,
            actor=current_user,
            user_id=user_id,
            work_date=work_date,
            allocation_id=allocation_id,
            reason=reason,
            period_is_editable=historical_period_guard,
        )

        flash(
            "Auto Lunch estimate removed.",
            "success",
        )

    except PermissionError:
        db.session.rollback()
        abort(403)

    except Exception:
        db.session.rollback()

        current_app.logger.exception(
            "Retro Auto Lunch Undo failed for employee %s",
            user_id,
        )

        flash(
            "Undo was not saved. "
            "Refresh the attendance record.",
            "danger",
        )

    return redirect(url_for(
        "inventory.attendance_payroll_dashboard"
    ))


# WCCR_ADMIN_ATTENDANCE_HTTP_V1

def _attendance_admin_dispatch_v1(action):
    from flask import (
        abort, request, flash, redirect,
        url_for, current_app
    )
    from flask_login import current_user
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from services.erp_access_service import ErpAccessService
    from services.attendance_admin_http_v1 import (
        HTTP_ENABLED,
        one,
        positive_id,
        authorize,
        parse_add_shift,
    )
    from services.attendance_admin_permissions_v1 import (
        require_admin_shift_action,
    )
    from services.attendance_admin_shift_v1 import (
        AdminShiftError,
        add_completed_shift,
    )
    from services.attendance_admin_clock_v1 import (
        clock_in,
        clock_out,
    )

    if not HTTP_ENABLED:
        abort(404)

    if action not in ("add_shift", "clock_in", "clock_out"):
        abort(404)

    if not ErpAccessService.is_allowed(
        current_user,
        "erp.attendance.view_all",
        default_allowed=False,
    ):
        abort(403)

    try:
        require_admin_shift_action(current_user, action)
    except PermissionError:
        abort(403)

    try:
        employee_id = positive_id(
            one(request.form, "employee_id")
        )
        authorize(
            current_user,
            employee_id,
            request.form,
            action,
        )
    except PermissionError:
        abort(403)
    except AdminShiftError:
        abort(400)

    section = (
        "timesheets"
        if action == "add_shift"
        else "attendance"
    )

    destination = url_for(
        "inventory.attendance_payroll_dashboard",
        section=section,
    )

    try:
        if action == "add_shift":
            data = parse_add_shift(request.form)

            if data["employee_id"] != employee_id:
                abort(400)

            day = data["start"].astimezone(
                ZoneInfo("America/Los_Angeles")
            ).date().isoformat()

            destination = url_for(
                "inventory.attendance_payroll_dashboard",
                section="timesheets",
                **{"from": day, "to": day}
            )

            add_completed_shift(
                actor=current_user,
                **data
            )

            message = "Employee shift added."

        elif action == "clock_in":
            reason = one(request.form, "reason")

            clock_in(
                actor=current_user,
                employee_id=employee_id,
                reason=reason,
            )

            message = "Employee clocked in."

        else:
            reason = one(request.form, "reason")

            expected_shift_id = positive_id(
                one(request.form, "expected_shift_id")
            )

            clock_out(
                actor=current_user,
                employee_id=employee_id,
                expected_shift_id=expected_shift_id,
                reason=reason,
            )

            message = "Employee clocked out."

        flash(message, "success")

    except PermissionError:
        db.session.rollback()
        abort(403)

    except (AdminShiftError, ValueError) as exc:
        db.session.rollback()
        flash(str(exc), "danger")

    except Exception:
        db.session.rollback()

        current_app.logger.exception(
            "Administrative attendance operation failed: %s",
            action,
        )

        flash(
            "Attendance operation failed. Check application logs.",
            "danger",
        )

    return redirect(destination, code=303)


@inventory_bp.route(
    "/attendance-payroll/admin/add-shift",
    methods=["POST"],
)
@login_required
def attendance_admin_add_shift_v1():
    return _attendance_admin_dispatch_v1("add_shift")


@inventory_bp.route(
    "/attendance-payroll/admin/clock-in",
    methods=["POST"],
)
@login_required
def attendance_admin_clock_in_v1():
    return _attendance_admin_dispatch_v1("clock_in")


@inventory_bp.route(
    "/attendance-payroll/admin/clock-out",
    methods=["POST"],
)
@login_required
def attendance_admin_clock_out_v1():
    return _attendance_admin_dispatch_v1("clock_out")



# WCCR_EMPLOYEE_SETTINGS_ROLE_V1
@inventory_bp.route(
    "/attendance-payroll/employee-settings/<int:user_id>/role",
    methods=["POST"],
)
@login_required
def attendance_employee_role_v1(user_id):
    from flask import abort, flash, redirect, url_for, current_app
    from services.employee_time_settings import verify_csrf_token
    from services.user_atomic_role_assignment_v1 import assign_role

    if (
        not current_user.is_authenticated
        or not current_user.is_active
        or (current_user.role or "").lower() != "superadmin"
    ):
        abort(403)

    actor_id = int(current_user.id)

    if user_id <= 0 or user_id == actor_id:
        abort(403)

    tokens = request.form.getlist("employee_time_csrf")
    roles = request.form.getlist("role")
    previous = request.form.getlist("expected_role")

    if not (len(tokens) == len(roles) == len(previous) == 1):
        abort(400)

    if not verify_csrf_token(tokens[0], actor_id, user_id):
        abort(403)

    destination = url_for(
        "inventory.attendance_employee_settings_v1"
    )

    try:
        response = assign_role(
            actor_id=actor_id,
            target_id=user_id,
            new_role=roles[0],
            expected_role=previous[0],
            source="employee_settings",
        )

    except PermissionError:
        abort(403)

    except LookupError:
        abort(404)

    except ValueError as error:
        flash(str(error), "warning")
        return redirect(destination, code=303)

    except Exception:
        current_app.logger.exception(
            "Atomic employee role assignment failed"
        )
        flash("Unable to change employee role.", "danger")
        return redirect(destination, code=303)

    if response["changed"]:
        flash(
            "Employee role updated to "
            + roles[0].title() + ".",
            "success",
        )

    return redirect(destination, code=303)




# WCCR_ROLE_ASSIGNMENT_AUDIT_HTTP_V1

@inventory_bp.route(
    "/users/role-assignment-history",
    methods=["GET"]
)
@login_required
def user_role_assignment_history_v1():
    from flask import (
        request, abort, render_template,
        url_for, make_response
    )

    from services.user_role_audit_presentation_v1 import (
        load_audit_page,
        parse_filters,
    )

    if not (
        current_user.is_authenticated
        and current_user.is_active
        and current_user.role == "superadmin"
    ):
        abort(403)

    allowed_arguments = {"scope", "before_id"}

    if set(request.args) - allowed_arguments:
        abort(400)

    for name in allowed_arguments:
        if len(request.args.getlist(name)) > 1:
            abort(400)

    scope = request.args.get("scope")
    before_id = request.args.get("before_id")

    try:
        parse_filters(scope, before_id)
    except ValueError:
        abort(400)

    try:
        page = load_audit_page(
            db.session,
            actor=current_user,
            scope=scope,
            before_id=before_id,
        )
    except PermissionError:
        abort(403)

    endpoint = (
        "inventory.user_role_assignment_history_v1"
    )

    delegated_url = url_for(
        endpoint,
        scope="delegated",
    )

    all_url = url_for(
        endpoint,
        scope="all",
    )

    next_url = None

    if page["next_before_id"] is not None:
        next_url = url_for(
            endpoint,
            scope=page["scope"],
            before_id=page["next_before_id"],
        )

    response = make_response(
        render_template(
            "user_role_assignment_audit_v1.html",
            rows=page["rows"],
            delegated_only=page["delegated_only"],
            delegated_url=delegated_url,
            all_url=all_url,
            next_url=next_url,
        )
    )

    response.headers["Cache-Control"] = (
        "no-store, private, max-age=0"
    )

    response.headers["Pragma"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"

    return response




# WCCR_MANAGE_USERS_ROLE_ASSIGNMENT_V1
@inventory_bp.route(
    "/users/<int:user_id>/assign-role",
    methods=["POST"],
)
@login_required
def manage_users_role_assignment_v1(user_id):
    from flask import (
        abort,
        flash,
        redirect,
        url_for,
        current_app,
        request,
    )
    from services.employee_time_settings import (
        verify_csrf_token,
    )
    from services.user_atomic_role_assignment_v1 import (
        assign_role,
    )
    from services.primary_superadmin_v1 import (
        can_enter_user_management,
    )

    if not can_enter_user_management(current_user):
        abort(403)

    # Admin delegation remains disabled until certified.
    if (current_user.role or "").lower() != "superadmin":
        abort(403)

    actor_id = int(current_user.id)

    if user_id <= 0 or user_id == actor_id:
        abort(403)

    tokens = request.form.getlist("employee_time_csrf")
    roles = request.form.getlist("role")
    expected_roles = request.form.getlist("expected_role")

    if not (
        len(tokens) == 1
        and len(roles) == 1
        and len(expected_roles) == 1
    ):
        abort(400)

    if not verify_csrf_token(
        tokens[0],
        actor_id,
        user_id,
    ):
        abort(403)

    destination = url_for("inventory.users")

    try:
        response = assign_role(
            actor_id=actor_id,
            target_id=user_id,
            new_role=roles[0],
            expected_role=expected_roles[0],
            source="manage_users",
        )

    except PermissionError:
        abort(403)

    except LookupError:
        abort(404)

    except ValueError as error:
        flash(str(error), "warning")
        return redirect(destination, code=303)

    except Exception:
        current_app.logger.exception(
            "Manage Users role assignment failed"
        )
        flash(
            "Role assignment failed. No changes were saved.",
            "danger",
        )
        return redirect(destination, code=303)

    if response["changed"]:
        flash(
            "Employee role updated successfully.",
            "success",
        )
    else:
        flash(
            "Employee role is unchanged.",
            "info",
        )

    return redirect(destination, code=303)


# WCCR_SHARED_ROLE_UI_CONTEXT_V1
def _wccr_role_ui_options_v1(actor, target):
    from services.primary_superadmin_v1 import (
        can_assign_role_boundary,
    )
    from services.user_role_policy_v1 import ROLE_OPTIONS

    if (
        not getattr(actor, "is_authenticated", False)
        or not getattr(actor, "is_active", False)
        or (actor.role or "").lower() != "superadmin"
    ):
        return ()

    return tuple(
        (value, caption)
        for value, caption in ROLE_OPTIONS
        if can_assign_role_boundary(
            actor, target, value
        )
    )


@inventory_bp.app_context_processor
def _wccr_role_ui_context_v1():
    from services.primary_superadmin_v1 import read_owner_id

    def role_owner_id():
        return read_owner_id()

    return {
        "wccr_role_ui_options": _wccr_role_ui_options_v1,
        "wccr_role_owner_id": role_owner_id,
    }


# WCCR_PAYROLL_PERIOD_MANAGEMENT_V3_BEGIN
@inventory_bp.route(
    "/attendance-payroll/payroll-periods",
    methods=["GET", "POST"],
)
@login_required
def attendance_payroll_periods_v3():
    from datetime import timedelta
    from flask import (
        abort, request, render_template,
        redirect, url_for, flash, current_app,
    )
    from flask_login import current_user
    from services.employee_time_settings import (
        make_csrf_token,
        verify_csrf_token,
    )
    from services.attendance_retro_lunch_http_v1 import (
        local_today,
        parse_date,
    )
    from services.attendance_payroll_period_guard_v3 import (
        record_period_state,
    )

    from services.attendance_lunch_access_v3 import (
        has_permission,
        can_view_settings,
        MANAGE_POLICY,
        RECALCULATE,
        MANAGE_PERIODS,
    )
    from services.attendance_lunch_transaction_access_v3 import (
        has_transaction_permission,
    )

    if not has_permission(current_user, MANAGE_PERIODS):
        abort(403)

    actor_id = int(current_user.id)
    today = local_today()
    latest = today - timedelta(days=1)

    # Separate CSRF target for company-wide period controls.
    csrf_target = 0

    if request.method == "POST":
        fields = {
            "csrf_token", "first", "last",
            "state", "reason",
        }

        if set(request.form.keys()) != fields:
            abort(400)

        if any(
            len(request.form.getlist(key)) != 1
            for key in fields
        ):
            abort(400)

        if not verify_csrf_token(
            request.form["csrf_token"],
            actor_id,
            csrf_target,
        ):
            abort(400)

        try:
            first = parse_date(request.form["first"])
            last = parse_date(request.form["last"])
        except (TypeError, ValueError):
            abort(400)

        state = request.form["state"]
        reason = request.form["reason"].strip()

        if (
            first > last
            or last >= today
            or (last - first).days > 92
            or state not in ("open", "locked")
            or not 1 <= len(reason) <= 1000
        ):
            abort(400)

        try:
            conn = (
                db.session.connection()
                .connection.driver_connection
            )

            if conn.in_transaction:
                raise RuntimeError(
                    "Unexpected existing write transaction"
                )

            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA recursive_triggers=ON")
            conn.execute("BEGIN IMMEDIATE")

            # Recheck the actor against authoritative DB state.
            if not has_transaction_permission(conn, actor_id, MANAGE_PERIODS):
                raise PermissionError(
                    "Superadmin authorization required"
                )

            record_period_state(
                conn,
                first=first.isoformat(),
                last=last.isoformat(),
                state=state,
                actor_id=actor_id,
                reason=reason,
                today=today,
                verified_authorized=True,
            )

            db.session.commit()

        except PermissionError:
            db.session.rollback()
            abort(403)

        except Exception:
            db.session.rollback()
            current_app.logger.exception(
                "Payroll period state update failed"
            )
            flash(
                "Payroll period was not changed.",
                "danger",
            )

        else:
            flash(
                "Payroll period state saved.",
                "success",
            )

        return redirect(url_for(
            "inventory.attendance_payroll_periods_v3"
        ))

    conn = (
        db.session.connection()
        .connection.driver_connection
    )

    cursor = conn.execute(
        "SELECT * "
        "FROM employee_time_payroll_period_guard_v3 "
        "ORDER BY id DESC LIMIT 100"
    )

    columns = [item[0] for item in cursor.description]

    history = [
        dict(zip(columns, row))
        for row in cursor.fetchall()
    ]

    return render_template(
        "attendance_payroll_periods_v3.html",
        csrf_token=make_csrf_token(
            actor_id, csrf_target
        ),
        latest=latest.isoformat(),
        history=history,
        history_columns=columns,
    )
# WCCR_PAYROLL_PERIOD_MANAGEMENT_V3_END


# WCCR_AUTO_LUNCH_POLICY_PREVIEW_V3_BEGIN
@inventory_bp.route(
    "/attendance-payroll/auto-lunch-policy",
    methods=["GET", "POST"],
)
@login_required
def attendance_auto_lunch_policy_v3():
    from datetime import datetime, timedelta, timezone
    from flask import abort, request, render_template
    from flask_login import current_user
    from dataclasses import asdict

    from services.employee_time_settings import (
        make_csrf_token,
        verify_csrf_token,
    )
    from services.employee_time_policy import load_policy
    from services.attendance_retro_lunch_http_v1 import (
        local_today,
        historical_period_guard,
    )
    from services.auto_lunch_policy_storage_v3 import (
        load_current,
    )
    from services.auto_lunch_policy_request_v3 import (
        parse_policy_request,
    )
    from services.attendance_retro_lunch_apply_v1 import (
        load_rows,
        load_protected_ids,
        reject_unresolved_waivers,
    )
    from services.attendance_retro_lunch_shared_v1 import (
        load_revision_context,
        load_pending_corrections,
        PENDING_KEY,
    )
    from services.attendance_report_daily_v2 import (
        calculate_daily_report,
    )
    from services.attendance_lunch_projection_v3 import (
        build_lunch_projection,
    )

    from services.attendance_lunch_access_v3 import (
        has_permission,
        can_view_settings,
        MANAGE_POLICY,
        RECALCULATE,
        MANAGE_PERIODS,
    )
    from services.attendance_lunch_transaction_access_v3 import (
        has_transaction_permission,
    )

    if not can_view_settings(current_user):
        abort(403)

    actor_id = int(current_user.id)
    csrf_target = -301
    today = local_today()
    latest = today - timedelta(days=1)

    if request.method == "POST":
        tokens = request.form.getlist("csrf_token")

        if len(tokens) != 1 or not verify_csrf_token(
            tokens[0], actor_id, csrf_target
        ):
            abort(400)

    paid_break_minutes = load_policy()["paid_break_minutes"]

    conn = (
        db.session.connection()
        .connection.driver_connection
    )

    # WCCR_AUTO_LUNCH_HTTP409_FIX
    # Authentication and request hooks may already
    # have opened a SQLite transaction.
    # Preview is read-only; never flush pending changes.

    if (
        db.session.new
        or db.session.dirty
        or db.session.deleted
    ):
        abort(409)

    if not conn.in_transaction:
        conn.execute("BEGIN")

    try:
        if not (
                    has_transaction_permission(
                        conn, actor_id, MANAGE_POLICY
                    )
                    or has_transaction_permission(
                        conn, actor_id, RECALCULATE
                    )
                ):
            abort(403)

        current = load_current(conn)

        employees = [
            {"id": row[0], "name": row[1]}
            for row in conn.execute(
                "\n                SELECT id, username\n                FROM user\n                WHERE employee_auto_lunch_enabled=1 AND employee_time_tracking_enabled=1\n                  AND lower(trim(coalesce(role,''))) != 'technician'\n                ORDER BY username, id\n                "
            ).fetchall()
        ]

        eligible = {item["id"] for item in employees}

        context = {
            "lunch_policy_ui_enabled": True,
            "lunch_policy_version": current["id"],
            "lunch_policy": asdict(current["policy"]),
            "lunch_policy_csrf": make_csrf_token(
                actor_id, csrf_target
            ),
            "lunch_policy_preview_url": url_for(
                "inventory.attendance_auto_lunch_policy_v3"
            ),
            "lunch_latest_date": latest.isoformat(),
            "lunch_default_first": (
                latest - timedelta(days=13)
            ).isoformat(),
            "lunch_default_last": latest.isoformat(),
            "lunch_employees": employees,
        }

        # WCCR_DIRECT_LUNCH_PREVIEW_V3
        direct_form = None

        if request.method == "GET":
            direct_uid = request.args.get("employee_id")
            direct_day = request.args.get("work_date")

            if direct_uid is None and direct_day is None:
                return render_template(
                    "attendance_auto_lunch_policy_page_v3.html",
                    **context
                )

            from datetime import date
            from werkzeug.datastructures import MultiDict

            if not has_transaction_permission(
                conn, actor_id, RECALCULATE
            ):
                abort(403)

            if (
                not direct_uid
                or not direct_uid.isdigit()
                or not direct_day
            ):
                abort(400)

            uid = int(direct_uid)

            try:
                day = date.fromisoformat(direct_day)
            except ValueError:
                abort(400)

            if (
                uid not in eligible
                or day.isoformat() != direct_day
                or day >= today
            ):
                abort(400)

            policy_values = asdict(current["policy"])

            direct_form = MultiDict([
                ("csrf_token", context["lunch_policy_csrf"]),
                ("expected_version_id", str(current["id"])),
                ("apply_mode", "period"),
                ("first", direct_day),
                ("last", direct_day),
                ("employee_scope", "selected"),
                ("employee_ids", str(uid)),
                ("reason", "Daily Auto Lunch recalculation"),
            ] + [
                (key, str(value))
                for key, value in policy_values.items()
            ])

        try:
            parsed = parse_policy_request(
                direct_form if direct_form is not None
                else request.form,
                today=today,
                eligible_employee_ids=eligible,
                verified_authorized=True,
                verified_csrf=True,
            )
        except (TypeError, ValueError):
            abort(400)

        if parsed["expected_version_id"] != current["id"]:
            abort(409)

        # WCCR_SETTINGS_ROUTE_ACCESS_V3
        policy_changed = (
            parsed["policy"] != current["policy"]
        )

        if parsed["apply_mode"] == "future":
            if not has_transaction_permission(
                conn, actor_id, MANAGE_POLICY
            ):
                abort(403)

        elif parsed["apply_mode"] == "period":
            if not has_transaction_permission(
                conn, actor_id, RECALCULATE
            ):
                abort(403)

            if policy_changed and not has_transaction_permission(
                conn, actor_id, MANAGE_POLICY
            ):
                abort(403)

        else:
            abort(400)

        previews = []
        selected = set(parsed["employee_ids"])

        if parsed["apply_mode"] == "period":
            rows = load_rows(
                db,
                conn,
                first=parsed["first"],
                last=parsed["last"],
                now=datetime.now(timezone.utc),
                paid_break_minutes=paid_break_minutes,
            )

            rows = [
                row for row in rows
                if row["user_id"] in selected
            ]

            load_revision_context(conn, rows)
            load_pending_corrections(conn, rows)

            protected = {
                uid: load_protected_ids(conn, uid)
                for uid in selected
            }

            names = {
                item["id"]: item["name"]
                for item in employees
            }

            for row in rows:
                uid = row["user_id"]
                day = row["date"]

                item = {'employee': names[uid], 'date': day, 'old_lunch': None, 'new_lunch': None, 'old_worked': None, 'new_worked': None, 'recorded_worked': None, 'status': 'Review required', 'editable': historical_period_guard(conn, uid, day), 'user_id': uid}

                previews.append(item)

                daily = calculate_daily_report(
                    row, today=today
                )

                item["old_lunch"] = daily["auto_lunch_seconds"]
                item["old_worked"] = daily["worked_seconds"]
                item["recorded_worked"] = daily[
                    "recorded_worked_seconds"
                ]

                if set(daily["accepted_shift_ids"]) & protected[uid]:
                    item["status"] = "Protected manual correction"
                    continue

                try:
                    reject_unresolved_waivers(conn, uid, day)

                    projection = build_lunch_projection(
                        row,
                        daily,
                        policy=parsed["policy"],
                        enabled=True,
                        today=today,
                        waivers_resolved=True,
                        no_pending_correction=(
                            row.get(PENDING_KEY) is False
                        ),
                    )

                except (ValueError, RuntimeError):
                    item["status"] = "Review required"
                    continue

                if projection["payroll_approved"] is not False:
                    raise RuntimeError(
                        "Unsafe preview approval state"
                    )

                item["new_lunch"] = projection[
                    "proposed_lunch_seconds"
                ]

                item["new_worked"] = projection[
                    "estimated_worked_seconds"
                ]

                item["status"] = (
                    "Estimate only"
                    if item["editable"]
                    else "Locked period - preview only"
                )

        previews.sort(
            key=lambda item: (
                item["employee"],
                item["date"],
            )
        )

        preview_token = None

        if parsed["apply_mode"] == "future":
            from flask import current_app
            from itsdangerous import URLSafeTimedSerializer

            serializer = URLSafeTimedSerializer(
                current_app.secret_key,
                salt="wccr-auto-lunch-preview-v3",
            )

            preview_token = serializer.dumps({
                "actor_id": actor_id,
                "version_id": current["id"],
                "policy": asdict(parsed["policy"]),
                "reason": parsed["reason"],
                "mode": "future",
            })


        historical_token = None
        historical_prepared = None

        if parsed["apply_mode"] == "period":
            from services.attendance_lunch_http_v3 import (
                make_apply_token,
            )
            from services.auto_lunch_policy_v3 import (
                calculate_lunch_estimate,
            )

            try:
                historical_token, historical_prepared = make_apply_token(
                    db,
                    conn,
                    parsed=parsed,
                    uid=actor_id,
                    today=today,
                    paid_break_minutes=paid_break_minutes,
                )
            except PermissionError:
                abort(403)
            except (RuntimeError, ValueError):
                abort(409)

            # Display amounts derived from the same
            # prepared records used by the signed token.
            prepared_days = {
                (item["user_id"], item["work_date"]): item
                for item in historical_prepared["days"]
            }


            for item in previews:
                uid = item["user_id"]
                key = (uid, str(item["date"]))
                prepared_day = prepared_days.get(key)

                if prepared_day is None:
                    continue

                estimate = calculate_lunch_estimate(
                    worked_seconds=prepared_day[
                        "recorded_worked_seconds"
                    ],
                    recorded_lunch_seconds=prepared_day[
                        "recorded_lunch_seconds"
                    ],
                    enabled=True,
                    policy=parsed["policy"],
                )

                item["old_lunch"] = prepared_day[
                    "previous_estimate_seconds"
                ]

                item["old_worked"] = (
                    prepared_day["recorded_worked_seconds"]
                    - prepared_day["previous_estimate_seconds"]
                )

                item["new_lunch"] = estimate[
                    "proposed_lunch_seconds"
                ]

                item["new_worked"] = estimate[
                    "estimated_worked_seconds"
                ]

                item["status"] = "Estimate only"

        return render_template('attendance_auto_lunch_preview_v3.html', preview_token=preview_token, save_csrf_token=context['lunch_policy_csrf'], current_policy=asdict(current['policy']), proposed_policy=asdict(parsed['policy']), apply_mode=parsed['apply_mode'], first=parsed['first'], last=parsed['last'], previews=previews, policy_version=current['id'], reason=parsed['reason'], historical_token=historical_token, historical_prepared=historical_prepared)

    finally:
        db.session.rollback()

# WCCR_AUTO_LUNCH_POLICY_PREVIEW_V3_END


# WCCR_AUTO_LUNCH_POLICY_SAVE_V3_BEGIN
@inventory_bp.route(
    "/attendance-payroll/auto-lunch-policy/save",
    methods=["POST"],
)
@login_required
def attendance_auto_lunch_policy_save_v3():
    from flask import (
        abort, request, redirect, url_for,
        flash, current_app,
    )
    from flask_login import current_user
    from itsdangerous import (
        URLSafeTimedSerializer, BadData,
    )
    from services.employee_time_settings import (
        verify_csrf_token,
    )
    from services.auto_lunch_policy_v3 import (
        AutoLunchPolicy,
    )
    from services.auto_lunch_policy_storage_v3 import (
        load_current, save_version,
    )

    from services.attendance_lunch_access_v3 import (
        has_permission,
        can_view_settings,
        MANAGE_POLICY,
        RECALCULATE,
        MANAGE_PERIODS,
    )
    from services.attendance_lunch_transaction_access_v3 import (
        has_transaction_permission,
    )

    if not has_permission(current_user, MANAGE_POLICY):
        abort(403)

    actor_id = int(current_user.id)

    if set(request.form.keys()) != {
        "csrf_token", "preview_token"
    }:
        abort(400)

    if any(
        len(request.form.getlist(key)) != 1
        for key in request.form.keys()
    ):
        abort(400)

    if not verify_csrf_token(
        request.form["csrf_token"],
        actor_id,
        -301,
    ):
        abort(400)

    serializer = URLSafeTimedSerializer(
        current_app.secret_key,
        salt="wccr-auto-lunch-preview-v3",
    )

    try:
        payload = serializer.loads(
            request.form["preview_token"],
            max_age=900,
        )

        if set(payload) != {
            "actor_id", "version_id",
            "policy", "reason", "mode",
        }:
            abort(400)

        if (
            payload["actor_id"] != actor_id
            or payload["mode"] != "future"
        ):
            abort(403)

        policy = AutoLunchPolicy(**payload["policy"])

        expected_version = payload["version_id"]
        reason = payload["reason"]

        if (
            type(expected_version) is not int
            or expected_version <= 0
            or not isinstance(reason, str)
            or not 1 <= len(reason.strip()) <= 1000
        ):
            abort(400)

    except (BadData, TypeError, ValueError, KeyError):
        abort(400)

    try:
        conn = (
            db.session.connection()
            .connection.driver_connection
        )

        if conn.in_transaction:
            raise RuntimeError(
                "Unexpected existing transaction"
            )

        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA recursive_triggers=ON")
        conn.execute("BEGIN IMMEDIATE")

        if not has_transaction_permission(conn, actor_id, MANAGE_POLICY):
            db.session.rollback()
            abort(403)

        current = load_current(conn)

        if current["id"] != expected_version:
            db.session.rollback()
            abort(409)

        saved = save_version(
            conn,
            policy=policy,
            actor_id=actor_id,
            expected_version_id=expected_version,
            reason=reason,
            verified_authorized=True,
        )

        db.session.commit()

    except Exception as error:
        db.session.rollback()

        from werkzeug.exceptions import HTTPException

        if isinstance(error, HTTPException):
            raise

        current_app.logger.exception(
            "Auto Lunch policy save failed"
        )

        abort(500)

    flash(
        "Policy version %s saved. "
        "V3 calculator activation is pending."
        % saved["id"],
        "success",
    )

    return redirect(url_for(
        "inventory.attendance_auto_lunch_policy_v3"
    ))

# WCCR_AUTO_LUNCH_POLICY_SAVE_V3_END


# WCCR_HISTORICAL_HTTP_ROUTES_V3_BEGIN

@inventory_bp.route(
    "/attendance-payroll/auto-lunch-policy/apply",
    methods=["POST"],
)
@login_required
def attendance_lunch_apply_v3():
    from flask import flash, redirect, url_for
    from services.attendance_lunch_http_v3 import apply_request

    result = apply_request(db)

    flash(
        "Lunch estimates saved. Recorded work time "
        "and payroll approval remain unchanged.",
        "success",
    )

    return redirect(url_for(
        "inventory.attendance_lunch_history_v3"
    ))


@inventory_bp.route(
    "/attendance-payroll/auto-lunch-policy/undo",
    methods=["POST"],
)
@login_required
def attendance_lunch_undo_v3():
    from flask import flash, redirect, url_for
    from services.attendance_lunch_http_v3 import undo_request

    result = undo_request(db)

    flash(
        "Lunch recalculation undone. "
        "The current global policy was not changed.",
        "success",
    )

    return redirect(url_for(
        "inventory.attendance_lunch_history_v3"
    ))


@inventory_bp.route(
    "/attendance-payroll/auto-lunch-policy/history",
    methods=["GET"],
)
@login_required
def attendance_lunch_history_v3():
    from flask import render_template, abort
    from services.attendance_lunch_http_v3 import actor_id
    from services.employee_time_settings import make_csrf_token
    from services.attendance_lunch_transaction_access_v3 import (
        has_transaction_permission,
    )
    from services.attendance_lunch_access_v3 import RECALCULATE

    uid = actor_id()

    conn = (
        db.session.connection()
        .connection.driver_connection
    )

    if conn.in_transaction:
        abort(409)

    conn.execute("BEGIN")

    try:
        if not has_transaction_permission(
            conn, uid, RECALCULATE
        ):
            abort(403)

        cursor = conn.execute(
            """
            SELECT
                batch_id,
                policy_version_id,
                actor_id,
                MIN(work_date) AS first_date,
                MAX(work_date) AS last_date,
                COUNT(*) AS day_count,
                SUM(
                    CASE WHEN undone_at IS NULL
                    THEN 1 ELSE 0 END
                ) AS active_count,
                MIN(created_at) AS created_at,
                MIN(reason) AS reason
            FROM employee_time_lunch_recalculation_v3
            GROUP BY batch_id, policy_version_id, actor_id
            ORDER BY MAX(id) DESC
            LIMIT 100
            """
        )

        columns = [
            item[0] for item in cursor.description
        ]

        history = [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]

        return render_template(
            "attendance_lunch_history_v3.html",
            history=history,
            csrf_token=make_csrf_token(uid, -301),
        )

    finally:
        db.session.rollback()

# WCCR_HISTORICAL_HTTP_ROUTES_V3_END
