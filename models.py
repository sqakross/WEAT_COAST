# models.py (Ð³Ð¾Ñ‚Ð¾Ð²Ñ‹Ð¹ Ñ„Ð°Ð¹Ð»)
from __future__ import annotations

from datetime import datetime, date, timezone
from zoneinfo import ZoneInfo

from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy.orm import relationship, validates
from sqlalchemy.ext.hybrid import hybrid_property
from sqlalchemy import CheckConstraint, UniqueConstraint, func
from extensions import db
import re

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")


def utc_to_local(dt: datetime | None) -> datetime | None:
    """
    DB Ñ…Ñ€Ð°Ð½Ð¸Ñ‚ naive UTC (datetime.utcnow()).
    Ð”Ð»Ñ UI Ð¿ÐµÑ€ÐµÐ²Ð¾Ð´Ð¸Ð¼ Ð² America/Los_Angeles.
    """
    if not dt:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(PACIFIC_TZ)


# --------------------------------
# User roles
# --------------------------------
ROLE_SUPERADMIN = 'superadmin'
ROLE_MANAGER    = 'manager'
ROLE_ADMIN      = 'admin'
ROLE_USER       = 'user'
ROLE_VIEWER     = 'viewer'
ROLE_TECHNICIAN = 'technician'
ROLE_ACCOUNTING = "accounting"

ROLE_DELIVERY = "delivery"
ALLOWED_ROLES = {
    ROLE_SUPERADMIN,
    ROLE_MANAGER,
    ROLE_ADMIN,
    ROLE_TECHNICIAN,
    ROLE_USER, ROLE_DELIVERY,
    ROLE_VIEWER,
    ROLE_ACCOUNTING,
}

ROLE_ALIASES = {
    'tech': ROLE_TECHNICIAN,
    'technician': ROLE_TECHNICIAN,
    'super': ROLE_SUPERADMIN,
    'sa': ROLE_SUPERADMIN,
    'manager': ROLE_MANAGER,
    'mgr': ROLE_MANAGER,
    'admin': ROLE_ADMIN,
    'administrator': ROLE_ADMIN,
    'viewer': ROLE_VIEWER,
    'read_only': ROLE_VIEWER,
    'user': ROLE_USER,
    'employee': ROLE_USER,
    "accounting": ROLE_ACCOUNTING,
}


# --------------------------------
# Users
# --------------------------------
class User(UserMixin, db.Model):
    __tablename__ = "user"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    role = db.Column(db.String(20), nullable=False, default=ROLE_TECHNICIAN)
    # WCCR_AUTO_LUNCH_SETTING_V1
    employee_auto_lunch_enabled = db.Column(
        db.Boolean,
        nullable=False,
        default=False,
        server_default=db.text('0'),
    )
    employee_time_tracking_enabled = db.Column(db.Boolean, nullable=False, default=False, server_default=db.text('0'))
    # WCCR_CLOCK_V66C_V2
    employee_time_tracking_mode = db.Column(db.String(16), nullable=False, default='automatic', server_default=db.text("'automatic'"))

    @validates("role")
    def _validate_role(self, key, value: str | None):
        v = (value or "").strip().lower()
        v = ROLE_ALIASES.get(v, v)
        return v if v in ALLOWED_ROLES else ROLE_TECHNICIAN

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    @property
    def password(self):
        raise AttributeError('password is not a readable attribute')

    @password.setter
    def password(self, password):
        self.set_password(password)


# ============================================================
# Access Control Foundation
# Warehouse scope + granular permissions
# ============================================================

class Warehouse(db.Model):
    __tablename__ = "warehouse"
    __table_args__ = (
        db.UniqueConstraint("code", name="uq_warehouse_code"),
        db.UniqueConstraint("name", name="uq_warehouse_name"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    code = db.Column(
        db.String(40),
        nullable=False,
        unique=True,
        index=True,
    )

    name = db.Column(
        db.String(120),
        nullable=False,
        unique=True,
        index=True,
    )

    description = db.Column(
        db.String(255),
        nullable=True,
    )

    is_active = db.Column(
        db.Boolean,
        nullable=False,
        default=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    updated_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    updated_by = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="select",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    def __repr__(self):
        return (
            f"<Warehouse id={self.id} "
            f"code={self.code!r} "
            f"name={self.name!r} "
            f"active={self.is_active}>"
        )


class UserWarehouseAccess(db.Model):
    __tablename__ = "user_warehouse_access"
    __table_args__ = (
        db.UniqueConstraint(
            "user_id",
            "warehouse_id",
            name="uq_user_warehouse_access_user_warehouse",
        ),
        db.Index(
            "ix_user_warehouse_access_user_active",
            "user_id",
            "is_active",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey("warehouse.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    is_default = db.Column(
        db.Boolean,
        nullable=False,
        default=False,
    )

    is_active = db.Column(
        db.Boolean,
        nullable=False,
        default=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    user = db.relationship(
        "User",
        foreign_keys=[user_id],
        lazy="select",
        backref=db.backref(
            "warehouse_accesses",
            lazy="select",
            cascade="all, delete-orphan",
        ),
    )

    warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[warehouse_id],
        lazy="select",
        backref=db.backref(
            "user_accesses",
            lazy="select",
        ),
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    def __repr__(self):
        return (
            f"<UserWarehouseAccess "
            f"user_id={self.user_id} "
            f"warehouse_id={self.warehouse_id} "
            f"default={self.is_default} "
            f"active={self.is_active}>"
        )


class Permission(db.Model):
    __tablename__ = "permission"
    __table_args__ = (
        db.UniqueConstraint("code", name="uq_permission_code"),
        db.Index(
            "ix_permission_group_active",
            "group_name",
            "is_active",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    code = db.Column(
        db.String(120),
        nullable=False,
        unique=True,
        index=True,
    )

    name = db.Column(
        db.String(120),
        nullable=False,
    )

    description = db.Column(
        db.String(500),
        nullable=True,
    )

    group_name = db.Column(
        db.String(80),
        nullable=False,
        default="general",
        index=True,
    )

    is_active = db.Column(
        db.Boolean,
        nullable=False,
        default=True,
        index=True,
    )

    sort_order = db.Column(
        db.Integer,
        nullable=False,
        default=100,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    def __repr__(self):
        return (
            f"<Permission id={self.id} "
            f"code={self.code!r} "
            f"group={self.group_name!r}>"
        )


class UserPermission(db.Model):
    __tablename__ = "user_permission"
    __table_args__ = (
        db.UniqueConstraint(
            "user_id",
            "permission_id",
            name="uq_user_permission_user_permission",
        ),
        db.Index(
            "ix_user_permission_user",
            "user_id",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    permission_id = db.Column(
        db.Integer,
        db.ForeignKey("permission.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    granted_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    granted_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    user = db.relationship(
        "User",
        foreign_keys=[user_id],
        lazy="select",
        backref=db.backref(
            "permission_grants",
            lazy="select",
            cascade="all, delete-orphan",
        ),
    )

    permission = db.relationship(
        "Permission",
        foreign_keys=[permission_id],
        lazy="select",
        backref=db.backref(
            "user_grants",
            lazy="select",
        ),
    )

    granted_by = db.relationship(
        "User",
        foreign_keys=[granted_by_id],
        lazy="select",
    )

    @property
    def granted_at_local(self):
        return utc_to_local(self.granted_at)

    def __repr__(self):
        return (
            f"<UserPermission "
            f"user_id={self.user_id} "
            f"permission_id={self.permission_id}>"
        )


class UserPermissionAudit(db.Model):
    __tablename__ = "user_permission_audit"
    __table_args__ = (
        db.Index(
            "ix_user_permission_audit_target_date",
            "target_user_id",
            "created_at",
        ),
        db.Index(
            "ix_user_permission_audit_actor_date",
            "actor_user_id",
            "created_at",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    target_user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    action = db.Column(
        db.String(60),
        nullable=False,
        index=True,
    )

    permission_code = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey("warehouse.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    old_value = db.Column(
        db.String(255),
        nullable=True,
    )

    new_value = db.Column(
        db.String(255),
        nullable=True,
    )

    actor_user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    actor_username = db.Column(
        db.String(64),
        nullable=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    target_user = db.relationship(
        "User",
        foreign_keys=[target_user_id],
        lazy="select",
    )

    actor_user = db.relationship(
        "User",
        foreign_keys=[actor_user_id],
        lazy="select",
    )

    warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[warehouse_id],
        lazy="select",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    def __repr__(self):
        return (
            f"<UserPermissionAudit id={self.id} "
            f"target={self.target_user_id} "
            f"action={self.action!r} "
            f"by={self.actor_username!r}>"
        )



# ============================================================
# ERP Access Overrides
# ============================================================
#
# Separate from UserPermission.
#
# UserPermission:
#     Appliance / warehouse explicit grants
#
# ErpAccessOverride:
#     compatibility overrides for existing ERP authorization
#
# no row = DEFAULT
# ALLOW  = explicitly allow
# DENY   = explicitly deny
#
# ============================================================

class ErpAccessOverride(db.Model):

    __tablename__ = "erp_access_override"

    __table_args__ = (

        db.UniqueConstraint(
            "user_id",
            "permission_code",
            name="uq_erp_access_override_user_permission",
        ),

        db.Index(
            "ix_erp_access_override_user",
            "user_id",
        ),

        db.Index(
            "ix_erp_access_override_permission",
            "permission_code",
        ),

        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    permission_code = db.Column(
        db.String(120),
        nullable=False,
        index=True,
    )

    effect = db.Column(
        db.String(10),
        nullable=False,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    updated_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    user = db.relationship(
        "User",
        foreign_keys=[user_id],
        lazy="select",
        backref=db.backref(
            "erp_access_overrides",
            lazy="select",
            cascade="all, delete-orphan",
        ),
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    updated_by = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="select",
    )

    @validates("effect")
    def _validate_effect(
        self,
        key,
        value,
    ):

        effect = (
            value or ""
        ).strip().upper()

        if effect not in {
            "ALLOW",
            "DENY",
        }:
            raise ValueError(
                "ERP override must be ALLOW or DENY."
            )

        return effect

    def __repr__(self):

        return (
            f"<ErpAccessOverride "
            f"user_id={self.user_id} "
            f"permission={self.permission_code!r} "
            f"effect={self.effect!r}>"
        )

class JobReservation(db.Model):
    __tablename__ = "job_reservation"
    __table_args__ = (
        db.UniqueConstraint("job_token", name="uq_job_reservation_token"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    job_token = db.Column(
        db.String(64),
        nullable=False,
        index=True
    )

    holder_user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=True,
        index=True
    )

    holder_username = db.Column(
        db.String(64),
        nullable=True,
        index=True
    )

    expires_at = db.Column(
        db.DateTime,
        nullable=False,
        index=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True
    )

    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
        index=True
    )

    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey("work_orders.id"),
        nullable=True,
        index=True
    )

    holder = db.relationship(
        "User",
        foreign_keys=[holder_user_id],
        lazy="select",
    )

class WorkOrderEditSession(db.Model):
    """
    Temporary edit lock for an existing Work Order.

    Only one active editor may own a Work Order at a time.
    last_seen_at is refreshed by browser heartbeat.
    Stale sessions are treated as expired by application logic.
    """
    __tablename__ = "work_order_edit_session"
    __table_args__ = (
        db.UniqueConstraint(
            "work_order_id",
            name="uq_work_order_edit_session_work_order_id",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "work_orders.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    username = db.Column(
        db.String(64),
        nullable=False,
    )

    opened_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    last_seen_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )


    def __repr__(self):
        return (
            f"<WorkOrderEditSession "
            f"wo={self.work_order_id} "
            f"user={self.username!r} "
            f"last_seen={self.last_seen_at}>"
        )

# --------------------------------
# Work Orders
# --------------------------------
class WorkOrder(db.Model):
    __tablename__ = "work_orders"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)

    # --- FK to User (TECH) ---
    technician_id = db.Column(db.Integer, db.ForeignKey("user.id"), index=True, nullable=True)
    technician = db.relationship(
        "User",
        foreign_keys=[technician_id],
        lazy="joined",
        backref=db.backref("work_orders_as_technician", lazy="selectin"),
    )

    units = db.relationship(
        "WorkUnit",
        backref="work_order",
        cascade="all, delete-orphan",
        lazy="selectin",
        overlaps="parts,work_order",
    )

    parts = db.relationship(
        "WorkOrderPart",
        backref="work_order",
        primaryjoin="WorkOrder.id==WorkOrderPart.work_order_id",
        cascade="all, delete-orphan",
        lazy="selectin",
        overlaps="unit,parts,work_order",
    )

    technician_name = db.Column(db.String(80), nullable=False)
    job_numbers     = db.Column(db.String(120), nullable=False)
    brand           = db.Column(db.String(40))
    model           = db.Column(db.String(25))
    serial          = db.Column(db.String(25))
    job_type        = db.Column(db.String(16), default="BASE")
    delivery_fee    = db.Column(db.Float, default=0.0)
    markup_percent  = db.Column(db.Float, default=0.0)
    status          = db.Column(db.String(20), default="search_ordered")

    created_at      = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at      = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # --- audit users (created/updated by) ---
    created_by_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    updated_by_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)

    created_by_user = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="joined",
        backref=db.backref("work_orders_created", lazy="selectin"),
    )
    updated_by_user = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="joined",
        backref=db.backref("work_orders_updated", lazy="selectin"),
    )

    ordered_date = db.Column(db.Date, nullable=True)
    customer_po  = db.Column(db.String(64), nullable=True, index=True)
    note = db.Column(db.Text, nullable=True)

    # ---------- timezone helpers for UI ----------
    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    # ---------- helpers ----------
    @property
    def canonical_job(self) -> str:
        s = (self.job_numbers or "").strip()
        nums = re.findall(r"\d+", s)
        if nums:
            try:
                return str(max(int(x) for x in nums))
            except Exception:
                pass
        words = re.findall(r"[A-Za-z0-9]+", s)
        return words[0] if words else ""

    @property
    def technician_username(self) -> str:
        if self.technician and self.technician.username:
            return self.technician.username
        return self.technician_name or ""

    def set_technician(self, user: "User"):
        self.technician = user
        self.technician_id = user.id
        self.technician_name = user.username

    @property
    def created_by_username(self) -> str:
        return (self.created_by_user.username if self.created_by_user else "") or ""

    @property
    def updated_by_username(self) -> str:
        return (self.updated_by_user.username if self.updated_by_user else "") or ""


class WorkUnit(db.Model):
    __tablename__ = "work_units"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    work_order_id = db.Column(db.Integer, db.ForeignKey("work_orders.id"), nullable=False, index=True)
    brand  = db.Column(db.String(80))
    model  = db.Column(db.String(25))
    serial = db.Column(db.String(25))

    parts = db.relationship(
        "WorkOrderPart",
        backref="unit",
        primaryjoin="WorkUnit.id==WorkOrderPart.unit_id",
        cascade="all, delete-orphan",
        lazy="selectin",
        overlaps="parts,work_order",
    )


class WorkOrderPart(db.Model):
    __tablename__ = "work_order_parts"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    work_order_id = db.Column(db.Integer, db.ForeignKey("work_orders.id"), nullable=False, index=True)
    unit_id = db.Column(db.Integer, db.ForeignKey("work_units.id"), nullable=True, index=True)

    part_number = db.Column(db.String(80), nullable=False)
    part_name   = db.Column(db.String(120))
    quantity    = db.Column(db.Integer, default=1)

    alt_part_numbers = db.Column(db.String(200))
    alt_numbers      = db.Column(db.String(200))

    supplier       = db.Column(db.String(80))
    backorder_flag = db.Column(db.Boolean, default=False)

    status      = db.Column(db.String(32), default="search_ordered")
    line_status = db.Column(db.String(32), default="search_ordered")

    unit_price_base  = db.Column(db.Float)
    unit_price_final = db.Column(db.Float)

    unit_cost        = db.Column(db.Float, nullable=True, default=None)
    issued_qty       = db.Column(db.Integer, nullable=False, default=0)
    last_issued_at   = db.Column(db.DateTime, nullable=True)

    warehouse  = db.Column(db.String(120), nullable=True)
    unit_label = db.Column(db.String(120), nullable=True)
    stock_hint = db.Column(db.String(120))

    ordered_flag = db.Column(db.Boolean, default=False, index=True)
    ordered_date = db.Column(db.Date, nullable=True)
    eta_date = db.Column(db.Date, nullable=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    is_insurance_supplied = db.Column(db.Boolean, nullable=False, default=False, index=True)
    invoice_number = db.Column(db.String(32), nullable=True, index=True)

    item_type = db.Column(
        db.String(20),
        nullable=False,
        default="part",
        index=True,
    )

    tool_asset_id = db.Column(
        db.Integer,
        db.ForeignKey("tool_assets.id"),
        nullable=True,
        index=True,
    )

    tool_asset = db.relationship(
        "ToolAsset",
        foreign_keys=[tool_asset_id],
        lazy="joined",
    )


    @property
    def warehouse_or_label(self) -> str:
        return self.warehouse or self.unit_label or ""

    @property
    def is_ordered(self) -> bool:
        st = (self.status or "").strip().lower()
        ls = (self.line_status or "").strip().lower()
        return bool(self.ordered_flag) or st == "ordered" or ls == "ordered"

    def mark_ordered(self, when: date | None = None):
        self.ordered_flag = True
        self.ordered_date = when or date.today()
        if (self.status or "").lower() != "ordered":
            self.status = "ordered"
        if (self.line_status or "").lower() != "ordered":
            self.line_status = "ordered"

    def clear_ordered(self):
        self.ordered_flag = False
        self.ordered_date = None

    def __repr__(self):
        return f"<WOP id={self.id} pn={self.part_number} ordered={self.ordered_flag} on={self.ordered_date}>"

class ToolAsset(db.Model):
    """
    Master record of a reusable company asset.

    The database table name remains tool_assets for backward compatibility,
    but the model supports all reusable assets, not only technician tools.
    """
    __tablename__ = "tool_assets"
    __table_args__ = (
        db.Index("ix_tool_assets_status_holder", "status", "current_holder_id"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    # Existing public identifier. Keep the column name for compatibility.
    tool_number = db.Column(
        db.String(80),
        nullable=False,
        unique=True,
        index=True,
    )

    name = db.Column(db.String(120), nullable=False)

    # TOOL / TEST_EQUIPMENT / PHONE / LAPTOP / VEHICLE / OTHER
    asset_type = db.Column(
        db.String(40),
        nullable=False,
        default="TOOL",
        index=True,
    )

    quantity = db.Column(
        db.Integer,
        nullable=False,
        default=1,
    )

    serial_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    # available / assigned / maintenance / lost / retired
    status = db.Column(
        db.String(30),
        nullable=False,
        default="available",
        index=True,
    )

    condition = db.Column(
        db.String(40),
        nullable=False,
        default="good",
    )

    location = db.Column(
        db.String(80),
        nullable=False,
        default="TOOLS",
    )

    # ------------------------------------------------------------------
    # New universal holder fields
    # ------------------------------------------------------------------
    current_holder_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    current_holder_name = db.Column(
        db.String(80),
        nullable=True,
        index=True,
    )

    current_holder = db.relationship(
        "User",
        foreign_keys=[current_holder_id],
        lazy="joined",
    )

    current_work_order_id = db.Column(
        db.Integer,
        db.ForeignKey("work_orders.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    current_work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[current_work_order_id],
        lazy="joined",
    )

    # ------------------------------------------------------------------
    # Legacy fields
    #
    # Do not remove yet. Existing routes/templates may still use them.
    # New assignment service will synchronize both old and new fields.
    # ------------------------------------------------------------------
    current_technician_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    current_technician_name = db.Column(
        db.String(80),
        nullable=True,
        index=True,
    )

    current_technician = db.relationship(
        "User",
        foreign_keys=[current_technician_id],
        lazy="joined",
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    @property
    def asset_number(self) -> str:
        """Universal alias while keeping tool_number in the database."""
        return self.tool_number or ""

    @property
    def holder_name(self) -> str:
        """
        Prefer the universal holder fields, but support existing records
        that still contain only current_technician_name.
        """
        if self.current_holder and self.current_holder.username:
            return self.current_holder.username

        if self.current_holder_name:
            return self.current_holder_name

        if self.current_technician and self.current_technician.username:
            return self.current_technician.username

        return self.current_technician_name or ""

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    def __repr__(self):
        return (
            f"<ToolAsset id={self.id} "
            f"number={self.tool_number!r} "
            f"status={self.status!r}>"
        )


class ToolMovement(db.Model):
    __tablename__ = "tool_movements"

    id = db.Column(db.Integer, primary_key=True)

    tool_id = db.Column(db.Integer, db.ForeignKey("tool_assets.id"), nullable=False, index=True)
    work_order_id = db.Column(db.Integer, db.ForeignKey("work_orders.id"), nullable=True, index=True)

    assignment_id = db.Column(
        db.Integer,
        db.ForeignKey("asset_assignments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    receipt_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "asset_assignment_receipts.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    technician_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    technician_name = db.Column(db.String(80), nullable=True, index=True)

    action = db.Column(db.String(30), nullable=False, index=True)
    quantity = db.Column(db.Integer, nullable=False, default=1)

    from_status = db.Column(db.String(30), nullable=True)
    to_status = db.Column(db.String(30), nullable=True)
    note = db.Column(db.Text, nullable=True)

    actor_user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    actor_username = db.Column(db.String(80), nullable=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    tool = db.relationship("ToolAsset", foreign_keys=[tool_id], lazy="joined")

    assignment = db.relationship(
        "AssetAssignment",
        foreign_keys=[assignment_id],
        lazy="joined",
    )

    receipt = db.relationship(
        "AssetAssignmentReceipt",
        foreign_keys=[receipt_id],
        lazy="joined",
    )

class AssetAssignmentReceipt(db.Model):
    """
    Header of a signable asset assignment document.

    One receipt may contain multiple AssetAssignment rows, but every
    assignment in the receipt belongs to the same recipient.
    """
    __tablename__ = "asset_assignment_receipts"
    __table_args__ = (
        db.Index(
            "ix_asset_receipt_holder_date",
            "assigned_to_id",
            "assigned_at",
        ),
        db.Index(
            "ix_asset_receipt_wo_status",
            "work_order_id",
            "status",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    receipt_number = db.Column(
        db.String(30),
        nullable=False,
        unique=True,
        index=True,
    )

    assigned_to_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    # Snapshot protects historical documents if username later changes.
    assigned_to_name = db.Column(
        db.String(120),
        nullable=False,
        index=True,
    )

    issued_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    issued_by_name = db.Column(
        db.String(120),
        nullable=False,
    )

    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey("work_orders.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    assigned_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    # open / acknowledged / closed / voided
    status = db.Column(
        db.String(30),
        nullable=False,
        default="open",
        index=True,
    )

    note = db.Column(
        db.Text,
        nullable=True,
    )

    acknowledged_at = db.Column(
        db.DateTime,
        nullable=True,
    )

    acknowledged_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
    )

    acknowledged_by_name = db.Column(
        db.String(120),
        nullable=True,
    )

    signature_name = db.Column(
        db.String(200),
        nullable=True,
    )

    # Reserved for a future drawn signature or encoded signature payload.
    signature_data = db.Column(
        db.Text,
        nullable=True,
    )

    voided_at = db.Column(
        db.DateTime,
        nullable=True,
    )

    voided_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
    )

    voided_by_name = db.Column(
        db.String(120),
        nullable=True,
    )

    void_reason = db.Column(
        db.String(500),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    assigned_to = db.relationship(
        "User",
        foreign_keys=[assigned_to_id],
        lazy="joined",
    )

    issued_by = db.relationship(
        "User",
        foreign_keys=[issued_by_id],
        lazy="joined",
    )

    acknowledged_by = db.relationship(
        "User",
        foreign_keys=[acknowledged_by_id],
        lazy="joined",
    )

    voided_by = db.relationship(
        "User",
        foreign_keys=[voided_by_id],
        lazy="joined",
    )

    work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[work_order_id],
        lazy="joined",
    )

    assignments = db.relationship(
        "AssetAssignment",
        back_populates="receipt",
        lazy="selectin",
        cascade="all, delete-orphan",
    )

    @property
    def assigned_at_local(self):
        return utc_to_local(self.assigned_at)

    @property
    def acknowledged_at_local(self):
        return utc_to_local(self.acknowledged_at)

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def active_assignments(self):
        return [
            assignment
            for assignment in (self.assignments or [])
            if assignment.status == "assigned"
        ]

    def __repr__(self):
        return (
            f"<AssetAssignmentReceipt id={self.id} "
            f"number={self.receipt_number!r} "
            f"status={self.status!r}>"
        )

class AssetAssignment(db.Model):
    """
    Source of truth for an asset custody period.

    A row is never deleted after issue. It is closed as returned or marked
    voided so the custody history remains auditable.
    """
    __tablename__ = "asset_assignments"
    __table_args__ = (
        db.Index(
            "ix_asset_assignment_asset_status",
            "asset_id",
            "status",
        ),
        db.Index(
            "ix_asset_assignment_holder_status",
            "assigned_to_id",
            "status",
        ),
        db.Index(
            "ix_asset_assignment_wo_status",
            "work_order_id",
            "status",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    receipt_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "asset_assignment_receipts.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    asset_id = db.Column(
        db.Integer,
        db.ForeignKey("tool_assets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    assigned_to_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    # Historical snapshot.
    assigned_to_name = db.Column(
        db.String(120),
        nullable=False,
        index=True,
    )

    assigned_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
    )

    assigned_by_name = db.Column(
        db.String(120),
        nullable=False,
    )

    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey("work_orders.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    work_unit_id = db.Column(
        db.Integer,
        db.ForeignKey("work_units.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    quantity = db.Column(
        db.Integer,
        nullable=False,
        default=1,
    )

    assigned_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    # assigned / returned / transferred / voided
    status = db.Column(
        db.String(30),
        nullable=False,
        default="assigned",
        index=True,
    )

    assignment_note = db.Column(
        db.Text,
        nullable=True,
    )

    returned_at = db.Column(
        db.DateTime,
        nullable=True,
        index=True,
    )

    returned_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
    )

    returned_by_name = db.Column(
        db.String(120),
        nullable=True,
    )

    return_condition = db.Column(
        db.String(40),
        nullable=True,
    )

    return_note = db.Column(
        db.Text,
        nullable=True,
    )

    voided_at = db.Column(
        db.DateTime,
        nullable=True,
    )

    voided_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
    )

    voided_by_name = db.Column(
        db.String(120),
        nullable=True,
    )

    void_reason = db.Column(
        db.String(500),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    receipt = db.relationship(
        "AssetAssignmentReceipt",
        back_populates="assignments",
        lazy="joined",
    )

    asset = db.relationship(
        "ToolAsset",
        foreign_keys=[asset_id],
        lazy="joined",
        backref=db.backref(
            "assignments",
            lazy="selectin",
        ),
    )

    assigned_to = db.relationship(
        "User",
        foreign_keys=[assigned_to_id],
        lazy="joined",
    )

    assigned_by = db.relationship(
        "User",
        foreign_keys=[assigned_by_id],
        lazy="joined",
    )

    returned_by = db.relationship(
        "User",
        foreign_keys=[returned_by_id],
        lazy="joined",
    )

    voided_by = db.relationship(
        "User",
        foreign_keys=[voided_by_id],
        lazy="joined",
    )

    work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[work_order_id],
        lazy="joined",
    )

    work_unit = db.relationship(
        "WorkUnit",
        foreign_keys=[work_unit_id],
        lazy="joined",
    )

    @property
    def assigned_at_local(self):
        return utc_to_local(self.assigned_at)

    @property
    def returned_at_local(self):
        return utc_to_local(self.returned_at)

    @property
    def is_active(self) -> bool:
        return self.status == "assigned" and self.returned_at is None

    @property
    def document_number(self) -> str:
        return self.receipt.receipt_number if self.receipt else ""

    def __repr__(self):
        return (
            f"<AssetAssignment id={self.id} "
            f"asset={self.asset_id} "
            f"receipt={self.receipt_id} "
            f"status={self.status!r}>"
        )

# --------------------------------
# Tech receive log
# --------------------------------
class TechReceiveLog(db.Model):
    __tablename__ = "tech_receive_log"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    work_order_id = db.Column(db.Integer, db.ForeignKey("work_orders.id"), nullable=False, index=True)
    work_order_part_id = db.Column(db.Integer, db.ForeignKey("work_order_parts.id"), nullable=False, index=True)
    qty_received = db.Column(db.Integer, default=0)
    received_by  = db.Column(db.String(80))
    received_at  = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def received_at_local(self):
        return utc_to_local(self.received_at)


# --------------------------------
# Work Order Activity Log (audit trail)
# --------------------------------
class WorkOrderAudit(db.Model):
    __tablename__ = "work_order_audit"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)

    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey("work_orders.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # e.g.: created, updated, issued, confirm, delete, note
    action = db.Column(db.String(40), nullable=False, index=True)

    # human-readable short text
    message = db.Column(db.String(255), nullable=False)

    # optional JSON for details
    meta_json = db.Column(db.Text, nullable=True)

    actor_user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    actor_username = db.Column(db.String(64), nullable=True, index=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)

    # relationships (optional, safe)
    actor = db.relationship("User", foreign_keys=[actor_user_id], lazy="joined")

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    def __repr__(self):
        return f"<WorkOrderAudit id={self.id} wo={self.work_order_id} action={self.action} by={self.actor_username}>"

class EmailOutbox(db.Model):
    __tablename__ = "email_outbox"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)

    kind = db.Column(db.String(50), nullable=False)
    unique_key = db.Column(db.String(120), nullable=False, unique=True, index=True)

    to_email = db.Column(db.String(255), nullable=False)
    subject = db.Column(db.String(255), nullable=False)
    body = db.Column(db.Text, nullable=False)

    status = db.Column(db.String(20), nullable=False, default="pending", index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    sent_at = db.Column(db.DateTime, nullable=True)
    error = db.Column(db.Text, nullable=True)

    attempt_count = db.Column(db.Integer, nullable=False, default=0)
    last_attempt_at = db.Column(db.DateTime, nullable=True)
    next_retry_at = db.Column(db.DateTime, nullable=True)

    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey("work_orders.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    batch_id = db.Column(
        db.Integer,
        db.ForeignKey("issued_batch.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def sent_at_local(self):
        return utc_to_local(self.sent_at)

    def __repr__(self):
        return f"<EmailOutbox id={self.id} kind={self.kind} status={self.status}>"

# --------------------------------
# Inventory Part
# --------------------------------
class Part(db.Model):
    __tablename__ = "part"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    part_number = db.Column(db.String(100), unique=True, nullable=False, index=True)
    quantity = db.Column(db.Integer, default=0)
    unit_cost = db.Column(db.Float, nullable=False)
    location = db.Column(db.String(100))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)


class Recipient(db.Model):
    __tablename__ = "recipient"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)


# --------------------------------
# Issued parts
# --------------------------------
class IssuedPartRecord(db.Model):
    __tablename__ = 'issued_part_record'
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    part_id = db.Column(db.Integer, db.ForeignKey('part.id'), nullable=False, index=True)
    quantity = db.Column(db.Integer, nullable=False)

    issued_to = db.Column(db.String(255), nullable=False, index=True)
    issued_by = db.Column(db.String(255), nullable=False)
    reference_job = db.Column(db.String(255), index=True)

    issue_date = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    unit_cost_at_issue = db.Column(db.Float, nullable=False)

    confirmed_by_tech = db.Column(db.Boolean, default=False, nullable=False)
    confirmed_at = db.Column(db.DateTime)
    confirmed_by = db.Column(db.String(64))

    invoice_number = db.Column(db.Integer, index=True)
    location = db.Column(db.String(120), index=True)

    batch_id = db.Column(db.Integer, db.ForeignKey('issued_batch.id', ondelete='SET NULL'), index=True)
    batch = db.relationship("IssuedBatch", back_populates="parts", lazy="joined")

    part = db.relationship('Part', backref=db.backref('issued_records', lazy=True))

    is_insurance_supplied = db.Column(db.Boolean, nullable=False, default=False, index=True)

    consumed_qty  = db.Column(db.Integer, nullable=True)
    consumed_flag = db.Column(db.Boolean, nullable=False, default=False)
    consumed_at   = db.Column(db.DateTime, nullable=True)
    consumed_by   = db.Column(db.String(120), nullable=True)
    consumed_note = db.Column(db.String(500), nullable=True)

    inv_ref = db.Column(db.String(32), nullable=True, index=True)

    # --- Cost provenance (link issued line -> receipt line that defined the cost) ---
    source_receipt_line_id = db.Column(
        db.Integer,
        db.ForeignKey("goods_receipt_lines.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    cost_source = db.Column(db.String(32), nullable=True, index=True)
    # examples:
    #   "receipt_inv_match"
    #   "receipt_latest_fallback"
    #   "fallback_part_unit_cost"

    source_receipt_line = db.relationship(
        "GoodsReceiptLine",
        lazy="joined",
        foreign_keys=[source_receipt_line_id],
    )


    consumed_job_ref = db.Column(db.String(64), nullable=True, index=True)
    consumption_logs = db.relationship(
        "IssuedConsumptionLog",
        back_populates="issued_part",
        lazy="select",
        cascade="all, delete-orphan",
    )

    # --- Return Destination meta (for accounting) ---
    return_to = db.Column(db.String(16), nullable=True, index=True)  # STOCK | VENDOR
    return_destination_id = db.Column(
        db.Integer,
        db.ForeignKey("return_destination.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    return_destination = db.relationship(
        "ReturnDestination",
        lazy="joined",
    )


    @property
    def issue_date_local(self):
        return utc_to_local(self.issue_date)

    @property
    def confirmed_at_local(self):
        return utc_to_local(self.confirmed_at)

    @property
    def remaining_qty(self) -> int:
        q = int(self.quantity or 0)
        used = int(self.consumed_qty or 0)
        return max(0, q - used)

    @property
    def status_tuple(self) -> tuple[str, int, int]:
        q = int(self.quantity or 0)
        used = int(self.consumed_qty or 0)
        if used <= 0:
            return ("OPEN", 0, q)
        if used >= q and q > 0:
            return ("CONSUMED", q, q)
        return ("PARTIAL", used, q)

    @property
    def status_label(self) -> str:
        kind, used, q = self.status_tuple
        if kind == "OPEN":
            return "OPEN"
        if kind == "CONSUMED":
            return f"CONSUMED {q}/{q}"
        return f"PARTIAL {used}/{q}"

    def _sync_flag(self):
        q = int(self.quantity or 0)
        used = int(self.consumed_qty or 0)
        self.consumed_flag = (q > 0 and used >= q)

    def apply_consume(self, delta: int, user: str | None = None, note: str | None = None) -> bool:
        d = int(delta or 0)
        if d <= 0:
            return False
        q = int(self.quantity or 0)
        used = int(self.consumed_qty or 0)
        new_used = min(q, used + d)
        if new_used == used:
            return False
        self.consumed_qty = new_used
        self.consumed_at = datetime.utcnow()
        if user:
            self.consumed_by = (user or "").strip()[:120]
        if note:
            self.consumed_note = (note or "").strip()[:500]
        self._sync_flag()
        return True

    def unconsume_all(self) -> bool:
        changed = bool(
            self.consumed_qty
            or self.consumed_flag
            or self.consumed_at
            or self.consumed_by
            or self.consumed_note
            or (self.consumption_logs and len(self.consumption_logs) > 0)
        )
        self.consumed_qty = None
        self.consumed_flag = False
        self.consumed_at = None
        self.consumed_by = None
        self.consumed_note = None
        self.consumption_logs.clear()
        return changed

    def __repr__(self):
        return f"<IssuedPartRecord id={self.id} inv={self.invoice_number} batch={self.batch_id}>"


class IssuedConsumptionLog(db.Model):
    __tablename__ = "issued_consumption_log"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)

    issued_part_id = db.Column(
        db.Integer,
        db.ForeignKey("issued_part_record.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    qty = db.Column(db.Integer, nullable=False)
    job_ref = db.Column(db.String(64), nullable=True, index=True)

    consumed_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    consumed_by = db.Column(db.String(120), nullable=True)
    note = db.Column(db.String(500), nullable=True)

    issued_part = db.relationship(
        "IssuedPartRecord",
        back_populates="consumption_logs",
        lazy="joined",
    )

    @property
    def consumed_at_local(self):
        return utc_to_local(self.consumed_at)

    def __repr__(self):
        return f"<IssuedConsumptionLog id={self.id} part_id={self.issued_part_id} qty={self.qty} job={self.job_ref}>"


# --------------------------------
# External Order tracking
# --------------------------------
class OrderItem(db.Model):
    __tablename__ = "order_items"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    order_number = db.Column(db.String(64), index=True, nullable=False)
    technician   = db.Column(db.String(128), index=True, nullable=False)
    supplier     = db.Column(db.String(128))
    part_number  = db.Column(db.String(128), index=True, nullable=False)
    part_name    = db.Column(db.String(256))
    qty_ordered  = db.Column(db.Integer, default=1, nullable=False)
    unit_cost    = db.Column(db.Float)
    location     = db.Column(db.String(100), index=True)
    status       = db.Column(db.String(32), index=True, default="ordered")
    date_ordered = db.Column(db.DateTime, default=datetime.utcnow)
    date_received= db.Column(db.DateTime)
    notes        = db.Column(db.Text)
    row_key      = db.Column(db.String(512), unique=True)

    @property
    def date_ordered_local(self):
        return utc_to_local(self.date_ordered)

    @property
    def date_received_local(self):
        return utc_to_local(self.date_received)


# --------------------------------
# IssuedBatch
# --------------------------------
class IssuedBatch(db.Model):
    __tablename__ = "issued_batch"
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)
    invoice_number = db.Column(db.Integer, unique=True, index=True, nullable=False)
    issued_to = db.Column(db.String(255), nullable=False)
    issued_by = db.Column(db.String(255), nullable=False)
    reference_job = db.Column(db.String(255))
    issue_date = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    location = db.Column(db.String(120))
    first_confirm_email_sent_at = db.Column(db.DateTime, nullable=True)

    parts = db.relationship("IssuedPartRecord", back_populates="batch", lazy="selectin")

    is_stock      = db.Column(db.Boolean, nullable=False, default=False)
    consumed_flag = db.Column(db.Boolean, nullable=False, default=False)
    consumed_at   = db.Column(db.DateTime, nullable=True)
    consumed_by   = db.Column(db.String(120), nullable=True)
    consumed_note = db.Column(db.String(500), nullable=True)

    work_order_id = db.Column(db.Integer, db.ForeignKey("work_orders.id"), nullable=True, index=True)

    @property
    def issue_date_local(self):
        return utc_to_local(self.issue_date)

    @property
    def consumed_at_local(self):
        return utc_to_local(self.consumed_at)

    @property
    def is_stock_inferred(self) -> bool:
        ref = (self.reference_job or "").strip().lower()
        return bool(self.is_stock or ref.startswith("stock"))

    @property
    def aggregate_consumption(self) -> dict:
        q_total = sum(int(r.quantity or 0) for r in (self.parts or []))
        used_total = sum(int(r.consumed_qty or 0) for r in (self.parts or []))
        rem_total = max(0, q_total - used_total)
        return {"qty_total": q_total, "used_total": used_total, "remaining_total": rem_total}

    @property
    def status_label(self) -> str:
        agg = self.aggregate_consumption
        q, used = agg["qty_total"], agg["used_total"]
        if q <= 0 or used <= 0:
            return "OPEN"
        if used >= q:
            return "CONSUMED"
        return f"PARTIAL {used}/{q}"

    def _sync_flag(self):
        agg = self.aggregate_consumption
        self.consumed_flag = (agg["qty_total"] > 0 and agg["used_total"] >= agg["qty_total"])

    def mark_consumed_meta(self, user: str | None = None, note: str | None = None):
        self.consumed_at = datetime.utcnow()
        if user:
            self.consumed_by = (user or "").strip()[:120]
        if note:
            self.consumed_note = (note or "").strip()[:500]
        self._sync_flag()

    def __repr__(self):
        return f"<IssuedBatch id={self.id} invoice={self.invoice_number} to={self.issued_to}>"


# --------------------------------
# Goods Receipts (Ð¿Ñ€Ð¸Ñ…Ð¾Ð´)
# --------------------------------
# WCCR RECEIVING KEY NORMALIZATION
def _wccr_upper_key(value):
    """
    Normalize receiving identifiers.
    Descriptive fields such as part_name and notes are intentionally
    NOT passed through this function.
    """
    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    return value.upper()


class GoodsReceipt(db.Model):
    __tablename__ = "goods_receipts"
    __table_args__ = (
        db.Index("ix_gr_supplier_invoice", "supplier_name", "invoice_number"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)
    supplier_name = db.Column(db.String(200), nullable=False, index=True)
    invoice_number = db.Column(db.String(64))
    invoice_date = db.Column(db.Date)
    currency = db.Column(db.String(8), default="USD")
    notes = db.Column(db.Text)
    status = db.Column(db.String(16), default="draft", nullable=False)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by = db.Column(db.Integer, nullable=True, index=True)

    updated_at = db.Column(db.DateTime, nullable=True, index=True)
    updated_by = db.Column(db.Integer, nullable=True, index=True)

    posted_at = db.Column(db.DateTime)
    posted_by = db.Column(db.Integer)

    attachment_path = db.Column(db.String(512))
    extra_expenses = db.Column(db.Float, default=0.0)

    @property
    def items(self):
        return self.lines

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    @property
    def posted_at_local(self):
        return utc_to_local(self.posted_at)

    @hybrid_property
    def total_cost(self) -> float:
        try:
            lines = getattr(self, "lines", None) or []
            return float(sum(
                (getattr(it, "quantity", 0) or 0) * (getattr(it, "unit_cost", 0.0) or 0.0)
                for it in lines
            ))
        except Exception:
            return 0.0


class GoodsReceiptLine(db.Model):
    __tablename__ = "goods_receipt_lines"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    goods_receipt_id = db.Column(
        db.Integer,
        db.ForeignKey("goods_receipts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    line_no     = db.Column(db.Integer, default=1)
    part_number = db.Column(db.String(120), nullable=False, index=True)
    part_name   = db.Column(db.String(255))
    quantity    = db.Column(db.Integer, default=1, nullable=False)
    unit_cost   = db.Column(db.Float, default=0.0)
    # --- LOT pricing (safe, optional) ---
    base_unit_cost = db.Column(db.Float, nullable=True, default=None)     # cost from invoice (no extras)
    extra_alloc_per_unit = db.Column(db.Float, nullable=True, default=0.0) # allocated extra per unit
    actual_unit_cost = db.Column(db.Float, nullable=True, default=None)   # base + extra

    location    = db.Column(db.String(64))

    applied_qty = db.Column(db.Integer, default=0, nullable=False)

    goods_receipt = db.relationship(
        "GoodsReceipt",
        backref=db.backref("lines", cascade="all, delete-orphan")
    )

    @hybrid_property
    def line_total(self) -> float:
        try:
            return float((self.quantity or 0) * (self.unit_cost or 0.0))
        except Exception:
            return 0.0

    @property
    def effective_base_cost(self) -> float:
        try:
            if self.base_unit_cost is not None:
                return float(self.base_unit_cost or 0.0)
            return float(self.unit_cost or 0.0)
        except Exception:
            return 0.0

    @property
    def effective_actual_cost(self) -> float:
        try:
            if self.actual_unit_cost is not None:
                return float(self.actual_unit_cost or 0.0)
            return float(self.unit_cost or 0.0)
        except Exception:
            return 0.0

# --------------------------------
# Supplier Returns
# --------------------------------
# ---------------------------------------------------------
# WCCR: normalize Receiving identifiers before DB write
# ---------------------------------------------------------

@db.event.listens_for(GoodsReceipt, "before_insert")
@db.event.listens_for(GoodsReceipt, "before_update")
def _normalize_goods_receipt_keys(mapper, connection, target):
    target.supplier_name = (
        _wccr_upper_key(target.supplier_name) or "UNKNOWN"
    )

    target.invoice_number = _wccr_upper_key(
        target.invoice_number
    )

    if target.currency:
        target.currency = (
            str(target.currency).strip().upper()[:8]
            or "USD"
        )


@db.event.listens_for(GoodsReceiptLine, "before_insert")
@db.event.listens_for(GoodsReceiptLine, "before_update")
def _normalize_goods_receipt_line_keys(mapper, connection, target):
    target.part_number = (
        _wccr_upper_key(target.part_number) or ""
    )

    target.location = _wccr_upper_key(
        target.location
    )


class SupplierReturnBatch(db.Model):
    __tablename__ = "supplier_return_batch"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)

    supplier_name = db.Column(db.String(200), index=True)
    reference_receiving_id = db.Column(db.Integer)

    status = db.Column(db.String(20), nullable=False, default="draft")
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    created_by = db.Column(db.String(120))
    posted_at = db.Column(db.DateTime)
    posted_by = db.Column(db.String(120))
    tech_note = db.Column(db.String(255))

    total_items = db.Column(db.Integer, nullable=False, default=0)
    total_value = db.Column(db.Float, nullable=False, default=0.0)

    source_kind = db.Column(db.String(32), nullable=True, index=True)
    source_return_record_id = db.Column(db.Integer, nullable=True, index=True)

    # Supplier credit information (filled after statement reconciliation)

    supplier_credit_document = db.Column(
        db.String(64),
        nullable=True,
        index=True,
    )

    supplier_credit_date = db.Column(
        db.Date,
        nullable=True,
    )

    reconciled_at = db.Column(
        db.DateTime,
        nullable=True,
    )

    reconciled_by = db.Column(
        db.Integer,
        nullable=True,
        index=True,
    )

    items = db.relationship(
        "SupplierReturnItem",
        back_populates="batch",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def posted_at_local(self):
        return utc_to_local(self.posted_at)

    def __repr__(self):
        return f"<SupplierReturnBatch id={self.id} status={self.status} supplier={self.supplier_name!r}>"


class SupplierReturnItem(db.Model):
    __tablename__ = "supplier_return_item"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)

    batch_id = db.Column(
        db.Integer,
        db.ForeignKey("supplier_return_batch.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    part_number = db.Column(db.String(120), nullable=False, index=True)
    part_name   = db.Column(db.String(255))
    location    = db.Column(db.String(120), index=True)

    qty_returned = db.Column(db.Integer, nullable=False, default=0)
    unit_cost    = db.Column(db.Float, nullable=False, default=0.0)
    total_cost   = db.Column(db.Float, nullable=False, default=0.0)
    tech_note    = db.Column(db.String(255))

    batch = db.relationship("SupplierReturnBatch", back_populates="items", lazy="joined")

    # Link back to original issued part (for accounting reconciliation)
    issued_part_record_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "issued_part_record.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    issued_part_record = db.relationship(
        "IssuedPartRecord",
        lazy="joined",
    )

    def __repr__(self):
        return f"<SupplierReturnItem id={self.id} pn={self.part_number!r} qty={self.qty_returned} loc={self.location!r}>"

class ReturnDestination(db.Model):
    __tablename__ = "return_destination"
    __table_args__ = {"extend_existing": True}

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False, index=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self):
        return f"<ReturnDestination id={self.id} name={self.name!r} active={self.is_active}>"

# --------------------------------
# Accounting: Supplier Statements
# --------------------------------
class SupplierStatement(db.Model):
    __tablename__ = "supplier_statement"
    __table_args__ = (
        db.Index("ix_statement_supplier_period", "supplier_name", "statement_period"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    supplier_name = db.Column(db.String(200), nullable=False, index=True)
    statement_period = db.Column(db.Date, nullable=False, index=True)

    account_number = db.Column(db.String(64), nullable=True)
    balance_due = db.Column(db.Float, nullable=False, default=0.0)

    source_file = db.Column(db.String(512), nullable=True)
    status = db.Column(db.String(20), nullable=False, default="draft", index=True)

    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    created_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)

    lines = db.relationship(
        "SupplierStatementLine",
        back_populates="statement",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

class SupplierStatementLine(db.Model):
    __tablename__ = "supplier_statement_line"
    __table_args__ = (
        db.Index(
            "ix_ssl_supplier_doc",
            "supplier_name",
            "document_number",
        ),
        db.Index(
            "ix_ssl_type_date",
            "line_type",
            "document_date",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    statement_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "supplier_statement.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    supplier_name = db.Column(
        db.String(200),
        nullable=False,
        index=True,
    )

    line_type = db.Column(
        db.String(20),
        nullable=False,
        index=True,
    )
    # invoice / credit / payment / return

    document_number = db.Column(
        db.String(64),
        nullable=False,
        index=True,
    )

    document_date = db.Column(
        db.Date,
        nullable=True,
        index=True,
    )

    due_date = db.Column(
        db.Date,
        nullable=True,
    )

    description = db.Column(
        db.String(255),
        nullable=True,
    )

    invoice_amount = db.Column(
        db.Float,
        nullable=False,
        default=0.0,
    )

    credit_amount = db.Column(
        db.Float,
        nullable=False,
        default=0.0,
    )

    open_balance = db.Column(
        db.Float,
        nullable=False,
        default=0.0,
    )

    raw_text = db.Column(
        db.Text,
        nullable=True,
    )

    statement = db.relationship(
        "SupplierStatement",
        back_populates="lines",
        lazy="joined",
    )

    # Manual return/credit split components.
    components = db.relationship(
        "SupplierStatementLineComponent",
        back_populates="statement_line",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    # Manual open-invoice match components.
    invoice_components = db.relationship(
        "SupplierStatementInvoiceComponent",
        back_populates="statement_line",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    @property
    def signed_amount(self) -> float:
        if (self.line_type or "").lower() in {
            "credit",
            "payment",
            "return",
        }:
            return -abs(
                float(
                    self.credit_amount or 0.0
                )
            )

        return float(
            self.invoice_amount or 0.0
        )


class SupplierStatementCreditInvoiceLink(db.Model):
    """
    Explicit link from a supplier CREDIT statement line
    to the supplier INVOICE statement line receiving
    that credit.
    """

    __tablename__ = (
        "supplier_statement_credit_invoice_link"
    )

    __table_args__ = (
        db.Index(
            "ix_sscil_credit_line_id",
            "credit_line_id",
        ),
        db.Index(
            "ix_sscil_invoice_line_id",
            "invoice_line_id",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    credit_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "supplier_statement_line.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    invoice_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "supplier_statement_line.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    amount = db.Column(
        db.Float,
        nullable=False,
        default=0.0,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by = db.Column(
        db.Integer,
        nullable=True,
        index=True,
    )

    credit_line = db.relationship(
        "SupplierStatementLine",
        foreign_keys=[credit_line_id],
        lazy="joined",
    )

    invoice_line = db.relationship(
        "SupplierStatementLine",
        foreign_keys=[invoice_line_id],
        lazy="joined",
    )


class SupplierStatementLineComponent(db.Model):
    """
    Manual matching component for a supplier credit or return.
    """

    __tablename__ = (
        "supplier_statement_line_component"
    )

    __table_args__ = (
        db.Index(
            "ix_sslc_statement_line_id",
            "statement_line_id",
        ),
        db.Index(
            "ix_sslc_matched_record_id",
            "matched_issued_part_record_id",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    statement_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "supplier_statement_line.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    amount = db.Column(
        db.Float,
        nullable=False,
        default=0.0,
    )

    component_type = db.Column(
        db.String(20),
        nullable=False,
        default="RETURN",
        server_default="RETURN",
    )

    matched_issued_part_record_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "issued_part_record.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    note = db.Column(
        db.String(255),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by = db.Column(
        db.Integer,
        nullable=True,
        index=True,
    )

    statement_line = db.relationship(
        "SupplierStatementLine",
        back_populates="components",
        lazy="joined",
    )

    matched_record = db.relationship(
        "IssuedPartRecord",
        lazy="joined",
        foreign_keys=[
            matched_issued_part_record_id
        ],
    )

    @property
    def display_match(self) -> str:
        component_type = (
            self.component_type or "RETURN"
        ).strip().upper()

        if component_type == "FEE":
            return (
                f"RETURN FEE • "
                f"${float(self.amount or 0):,.2f}"
            )

        record = self.matched_record

        if record is None:
            return (
                f"RETURN \u2022 "
                f"${float(self.amount or 0):,.2f}"
            )

        technician = (
            record.issued_to or ""
        ).strip()

        job_number = (
            record.reference_job or ""
        ).strip()

        if job_number.upper().startswith(
            "RETURN "
        ):
            job_number = job_number[7:].strip()

        label = (
            f"RETURN \u2022 "
            f"${float(self.amount or 0):,.2f}"
        )

        if technician and job_number:
            return (
                f"{label} - "
                f"{technician} / {job_number}"
            )

        if technician:
            return (
                f"{label} - {technician}"
            )

        if job_number:
            return (
                f"{label} - {job_number}"
            )

        return label


class SupplierStatementInvoiceComponent(db.Model):
    """
    Manual matching component for an OPEN INVOICE statement line.

    A statement invoice can be manually split into one or more
    amounts. Each amount may be linked to a GoodsReceiptLine.
    """

    __tablename__ = (
        "supplier_statement_invoice_component"
    )

    __table_args__ = (
        db.Index(
            "ix_ssic_statement_line_id",
            "statement_line_id",
        ),
        db.Index(
            "ix_ssic_receipt_line_id",
            "matched_goods_receipt_line_id",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    statement_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "supplier_statement_line.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    amount = db.Column(
        db.Float,
        nullable=False,
        default=0.0,
    )

    matched_goods_receipt_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "goods_receipt_lines.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    note = db.Column(
        db.String(500),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    statement_line = db.relationship(
        "SupplierStatementLine",
        back_populates="invoice_components",
        lazy="joined",
    )

    matched_receipt_line = db.relationship(
        "GoodsReceiptLine",
        foreign_keys=[
            matched_goods_receipt_line_id
        ],
        lazy="joined",
    )

    creator = db.relationship(
        "User",
        foreign_keys=[created_by],
        lazy="joined",
    )

    @property
    def matched_receipt(self):
        receipt_line = (
            self.matched_receipt_line
        )

        if receipt_line is None:
            return None

        return receipt_line.goods_receipt

    @property
    def receipt_line_amount(self) -> float:
        receipt_line = (
            self.matched_receipt_line
        )

        if receipt_line is None:
            return 0.0

        quantity = abs(
            float(
                receipt_line.quantity or 0
            )
        )

        if (
            receipt_line.actual_unit_cost
            is not None
        ):
            unit_cost = (
                receipt_line.actual_unit_cost
            )
        else:
            unit_cost = (
                receipt_line.unit_cost
            )

        return round(
            quantity
            * abs(
                float(
                    unit_cost or 0.0
                )
            ),
            2,
        )

    @property
    def display_match(self) -> str:
        receipt_line = (
            self.matched_receipt_line
        )

        label = (
            f"INVOICE \u2022 "
            f"${float(self.amount or 0):,.2f}"
        )

        if receipt_line is None:
            return label

        receipt = (
            receipt_line.goods_receipt
        )

        invoice_number = ""

        if receipt is not None:
            invoice_number = str(
                receipt.invoice_number or ""
            ).strip()

        part_number = (
            receipt_line.part_number or ""
        ).strip()

        details = []

        if invoice_number:
            details.append(
                f"INV {invoice_number}"
            )

        if part_number:
            details.append(
                part_number
            )

        if details:
            return (
                f"{label} - "
                + " / ".join(details)
            )

        return label

# --------------------------------
# Accounting: Technician Ledger
# --------------------------------
class TechnicianLedgerEntry(db.Model):
    __tablename__ = "technician_ledger_entry"
    __table_args__ = (
        db.Index("ix_tle_tech_date", "technician_name", "entry_date"),
        db.Index("ix_tle_tech_status", "technician_name", "status"),
        db.Index("ix_tle_supplier_invoice", "supplier_name", "supplier_invoice"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    technician_name = db.Column(db.String(120), nullable=False, index=True)
    entry_date = db.Column(db.Date, nullable=False, index=True)

    entry_type = db.Column(db.String(20), nullable=False, index=True)
    # OPENING / CHARGE / RETURN / ADJUSTMENT

    status = db.Column(db.String(20), nullable=False, default="open", index=True)
    # open / partial / paid / void

    amount = db.Column(db.Float, nullable=False, default=0.0)
    paid_amount = db.Column(db.Float, nullable=False, default=0.0)
    remaining_amount = db.Column(db.Float, nullable=False, default=0.0)

    supplier_name = db.Column(db.String(200), nullable=True, index=True)
    supplier_invoice = db.Column(db.String(64), nullable=True, index=True)
    job_number = db.Column(db.String(120), nullable=True, index=True)

    adjustment_reason = db.Column(db.String(255), nullable=True)

    voided = db.Column(db.Boolean, nullable=False, default=False, index=True)
    voided_at = db.Column(db.DateTime, nullable=True)
    voided_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    void_reason = db.Column(db.String(255), nullable=True)

    issued_part_record_id = db.Column(
        db.Integer,
        db.ForeignKey("issued_part_record.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    reference_type = db.Column(db.String(40), nullable=True, index=True)
    reference_id = db.Column(db.Integer, nullable=True, index=True)

    note = db.Column(db.String(500), nullable=True)

    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    created_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)


class TechnicianPayment(db.Model):
    __tablename__ = "technician_payment"
    __table_args__ = (
        db.Index("ix_tp_tech_date", "technician_name", "payment_date"),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    technician_name = db.Column(db.String(120), nullable=False, index=True)
    payment_date = db.Column(db.Date, nullable=False, index=True)

    amount = db.Column(db.Float, nullable=False)
    unapplied_amount = db.Column(db.Float, nullable=False, default=0.0)

    method = db.Column(db.String(40), nullable=True)
    # cash / zelle / check / payroll / other

    reference = db.Column(db.String(120), nullable=True)
    note = db.Column(db.String(500), nullable=True)

    status = db.Column(db.String(20), nullable=False, default="posted", index=True)
    # draft / posted / void

    posted_at = db.Column(db.DateTime, nullable=True, index=True)
    posted_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)

    voided = db.Column(db.Boolean, nullable=False, default=False, index=True)
    voided_at = db.Column(db.DateTime, nullable=True)
    voided_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    void_reason = db.Column(db.String(255), nullable=True)

    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    created_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)

    allocations = db.relationship(
        "TechnicianPaymentAllocation",
        back_populates="payment",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class TechnicianPaymentAllocation(db.Model):
    __tablename__ = "technician_payment_allocation"
    __table_args__ = (
        db.UniqueConstraint(
            "payment_id",
            "ledger_entry_id",
            name="uq_payment_ledger_allocation",
        ),
        {"extend_existing": True},
    )

    id = db.Column(db.Integer, primary_key=True)

    payment_id = db.Column(
        db.Integer,
        db.ForeignKey("technician_payment.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    ledger_entry_id = db.Column(
        db.Integer,
        db.ForeignKey("technician_ledger_entry.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    amount = db.Column(db.Float, nullable=False)

    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)

    payment = db.relationship(
        "TechnicianPayment",
        back_populates="allocations",
        lazy="joined",
    )

    ledger_entry = db.relationship(
        "TechnicianLedgerEntry",
        lazy="joined",
    )



# --- Backwards-compatible aliases ---
ReceivingBatch = GoodsReceipt
ReceivingItem  = GoodsReceiptLine






# ============================================================
# Appliance Inventory Core
# Separate serialized appliance inventory.
# Existing Parts / GoodsReceipt flow remains unchanged.
# ============================================================

class ApplianceCategory(db.Model):
    __tablename__ = "appliance_category"
    __table_args__ = (
        db.UniqueConstraint(
            "code",
            name="uq_appliance_category_code",
        ),
        db.UniqueConstraint(
            "name",
            name="uq_appliance_category_name",
        ),
        db.Index(
            "ix_appliance_category_active_sort",
            "is_active",
            "sort_order",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    code = db.Column(
        db.String(40),
        nullable=False,
        unique=True,
        index=True,
    )

    name = db.Column(
        db.String(120),
        nullable=False,
        unique=True,
        index=True,
    )

    description = db.Column(
        db.String(500),
        nullable=True,
    )

    sort_order = db.Column(
        db.Integer,
        nullable=False,
        default=100,
    )

    is_active = db.Column(
        db.Boolean,
        nullable=False,
        default=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    updated_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    updated_by = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="select",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    def __repr__(self):
        return (
            f"<ApplianceCategory id={self.id} "
            f"code={self.code!r} "
            f"name={self.name!r}>"
        )


class ApplianceReceiving(db.Model):
    """
    Header of an appliance receiving document.

    Warehouse staff records only appliances physically received.
    Manager may later complete missing prices in this same receiving.

    Status:
        draft  - warehouse is still entering received units
        posted - receiving is finalized into appliance stock
        voided - posted receiving was formally reversed

    Pricing completion is intentionally separate from posting.
    A posted receiving may still contain units whose cost is NULL.
    """

    __tablename__ = "appliance_receiving"
    __table_args__ = (
        db.Index(
            "ix_appliance_receiving_warehouse_status",
            "warehouse_id",
            "status",
        ),
        db.Index(
            "ix_appliance_receiving_supplier_invoice",
            "supplier_name",
            "invoice_number",
        ),
        db.Index(
            "ix_appliance_receiving_received_at",
            "received_at",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    receiving_number = db.Column(
        db.String(30),
        nullable=False,
        unique=True,
        index=True,
    )

    warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "warehouse.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    supplier_name = db.Column(
        db.String(200),
        nullable=True,
        index=True,
    )

    invoice_number = db.Column(
        db.String(80),
        nullable=True,
        index=True,
    )

    invoice_date = db.Column(
        db.Date,
        nullable=True,
        index=True,
    )

    received_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    status = db.Column(
        db.String(20),
        nullable=False,
        default="draft",
        index=True,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    attachment_path = db.Column(
        db.String(512),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    updated_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    posted_at = db.Column(
        db.DateTime,
        nullable=True,
        index=True,
    )

    posted_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    voided_at = db.Column(
        db.DateTime,
        nullable=True,
        index=True,
    )

    voided_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    void_reason = db.Column(
        db.Text,
        nullable=True,
    )

    warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[warehouse_id],
        lazy="joined",
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    updated_by = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="select",
    )

    posted_by = db.relationship(
        "User",
        foreign_keys=[posted_by_id],
        lazy="select",
    )

    voided_by = db.relationship(
        "User",
        foreign_keys=[voided_by_id],
        lazy="select",
    )

    lines = db.relationship(
        "ApplianceReceivingLine",
        back_populates="receiving",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="ApplianceReceivingLine.line_no",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    @property
    def received_at_local(self):
        return utc_to_local(self.received_at)

    @property
    def posted_at_local(self):
        return utc_to_local(self.posted_at)

    @property
    def voided_at_local(self):
        return utc_to_local(self.voided_at)

    @property
    def unit_count(self) -> int:
        return len(self.lines or [])

    @property
    def missing_price_count(self) -> int:
        return sum(
            1
            for line in (self.lines or [])
            if line.unit_cost is None
        )

    @property
    def pricing_complete(self) -> bool:
        return (
            self.unit_count > 0
            and self.missing_price_count == 0
        )

    def __repr__(self):
        return (
            f"<ApplianceReceiving id={self.id} "
            f"number={self.receiving_number!r} "
            f"status={self.status!r}>"
        )


class ApplianceReceivingLine(db.Model):
    """
    One physical appliance actually received.

    Quantity is intentionally NOT stored here.
    One row = one physical appliance.

    unit_cost is nullable intentionally:
        NULL = manager still needs to enter price
        0.00 = real zero cost, if that is ever intentional
    """

    __tablename__ = "appliance_receiving_line"
    __table_args__ = (
        db.UniqueConstraint(
            "receiving_id",
            "line_no",
            name="uq_appliance_receiving_line_number",
        ),
        db.Index(
            "ix_appliance_receiving_line_category",
            "category_id",
        ),
        db.Index(
            "ix_appliance_receiving_line_model",
            "model_number",
        ),
        db.Index(
            "ix_appliance_receiving_line_serial",
            "serial_number",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    receiving_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_receiving.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    line_no = db.Column(
        db.Integer,
        nullable=False,
    )

    category_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_category.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    # Re-receive support:
    # This line represents a new physical receipt of an
    # ApplianceUnit that already exists in inventory history.
    #
    # ApplianceUnit.receiving_line_id remains the ORIGINAL
    # receiving line that created the physical appliance identity.
    existing_appliance_unit_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_unit.id",
            ondelete="RESTRICT",
        ),
        nullable=True,
        index=True,
    )

    brand = db.Column(
        db.String(100),
        nullable=True,
        index=True,
    )

    model_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    serial_number = db.Column(
        db.String(160),
        nullable=True,
        index=True,
    )

    description = db.Column(
        db.String(500),
        nullable=True,
    )

    size_value = db.Column(
        db.Float,
        nullable=True,
        index=True,
    )

    size_unit = db.Column(
        db.String(20),
        nullable=True,
    )

    color = db.Column(
        db.String(80),
        nullable=True,
    )

    condition = db.Column(
        db.String(40),
        nullable=False,
        default="new",
        index=True,
    )

    unit_cost = db.Column(
        db.Float,
        nullable=True,
        default=None,
        index=True,
    )

    selling_price = db.Column(
        db.Float,
        nullable=True,
        default=None,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    updated_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    receiving = db.relationship(
        "ApplianceReceiving",
        back_populates="lines",
        lazy="joined",
    )

    category = db.relationship(
        "ApplianceCategory",
        foreign_keys=[category_id],
        lazy="joined",
    )

    # Existing physical appliance referenced by a RE-RECEIVE line.
    # This does NOT replace ApplianceUnit.receiving_line_id.
    existing_appliance_unit = db.relationship(
        "ApplianceUnit",
        foreign_keys=[existing_appliance_unit_id],
        lazy="select",
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    updated_by = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="select",
    )

    @property
    def has_price(self) -> bool:
        return self.unit_cost is not None

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    def __repr__(self):
        return (
            f"<ApplianceReceivingLine id={self.id} "
            f"receiving={self.receiving_id} "
            f"line={self.line_no} "
            f"serial={self.serial_number!r}>"
        )


# ============================================================
# Appliance Model Specs Catalog
#
# One row = one confirmed Brand + Model specification.
#
# This is NOT a physical appliance.
# It is reusable model knowledge for all ApplianceUnit rows
# with the same normalized Brand + Model.
#
# AI/web research is NOT written here automatically.
# A result becomes catalog data only after user confirmation.
# ============================================================

class ApplianceModelSpec(db.Model):
    __tablename__ = "appliance_model_spec"

    __table_args__ = (
        db.UniqueConstraint(
            "normalized_brand",
            "normalized_model",
            name="uq_appliance_model_spec_brand_model",
        ),
        db.Index(
            "ix_appliance_model_spec_brand_model",
            "normalized_brand",
            "normalized_model",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    # --------------------------------------------------------
    # Display/original normalized identifiers
    # --------------------------------------------------------

    brand = db.Column(
        db.String(120),
        nullable=False,
    )

    model_number = db.Column(
        db.String(120),
        nullable=False,
    )

    # --------------------------------------------------------
    # Lookup key
    #
    # Stored uppercase/trimmed so:
    #   "GE" + "GNE25..."
    # and
    #   " ge " + "gne25..."
    # resolve to the same catalog record.
    # --------------------------------------------------------

    normalized_brand = db.Column(
        db.String(120),
        nullable=False,
    )

    normalized_model = db.Column(
        db.String(120),
        nullable=False,
    )

    # --------------------------------------------------------
    # Structured ERP fields
    # --------------------------------------------------------

    size_value = db.Column(
        db.Float,
        nullable=True,
    )

    size_unit = db.Column(
        db.String(20),
        nullable=True,
    )

    color = db.Column(
        db.String(80),
        nullable=True,
    )

    # Only the reusable [MODEL SPECS] block.
    # Human/unit-specific notes never belong here.
    notes_block = db.Column(
        db.Text,
        nullable=True,
    )

    # --------------------------------------------------------
    # Model verification / preview metadata
    # --------------------------------------------------------

    exact_model_confirmed = db.Column(
        db.Boolean,
        nullable=False,
        default=False,
    )

    confirmed_model = db.Column(
        db.String(120),
        nullable=True,
    )

    suggested_model = db.Column(
        db.String(120),
        nullable=True,
    )

    appliance_type = db.Column(
        db.String(160),
        nullable=True,
    )

    match_notes = db.Column(
        db.String(500),
        nullable=True,
    )

    confidence = db.Column(
        db.String(20),
        nullable=False,
        default="low",
    )

    # --------------------------------------------------------
    # Source information
    # --------------------------------------------------------

    source_name = db.Column(
        db.String(250),
        nullable=True,
    )

    source_url = db.Column(
        db.String(2000),
        nullable=True,
    )

    # JSON list:
    # [
    #   {"name": "...", "url": "..."},
    #   ...
    # ]
    sources_json = db.Column(
        db.Text,
        nullable=True,
    )

    # --------------------------------------------------------
    # Confirmation / audit
    # --------------------------------------------------------

    confirmed_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    confirmed_at = db.Column(
        db.DateTime,
        nullable=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    confirmed_by = db.relationship(
        "User",
        foreign_keys=[confirmed_by_id],
        lazy="select",
    )

    def __repr__(self):
        return (
            f"<ApplianceModelSpec id={self.id} "
            f"brand={self.brand!r} "
            f"model={self.model_number!r}>"
        )


class ApplianceUnit(db.Model):
    """
    Current physical appliance inventory.

    One row = one physical appliance.

    A unit is created from an ApplianceReceivingLine when receiving
    is posted. Historical receiving data remains in the receiving tables.

    Status examples:
        available
        reserved
        issued
        transferred
        vendor_return
        sold
        written_off
    """

    __tablename__ = "appliance_unit"
    __table_args__ = (
        db.Index(
            "ix_appliance_unit_warehouse_status",
            "warehouse_id",
            "status",
        ),
        db.Index(
            "ix_appliance_unit_category_status",
            "category_id",
            "status",
        ),
        db.Index(
            "ix_appliance_unit_category_size_status",
            "category_id",
            "size_value",
            "status",
        ),
        db.Index(
            "ix_appliance_unit_brand_model",
            "brand",
            "model_number",
        ),
        db.Index(
            "ix_appliance_unit_stock_class_status",
            "stock_class",
            "status",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    inventory_number = db.Column(
        db.String(40),
        nullable=False,
        unique=True,
        index=True,
    )

    category_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_category.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "warehouse.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    receiving_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_receiving_line.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        unique=True,
        index=True,
    )

    brand = db.Column(
        db.String(100),
        nullable=True,
        index=True,
    )

    model_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    serial_number = db.Column(
        db.String(160),
        nullable=True,
        index=True,
    )

    description = db.Column(
        db.String(500),
        nullable=True,
    )

    size_value = db.Column(
        db.Float,
        nullable=True,
        index=True,
    )

    size_unit = db.Column(
        db.String(20),
        nullable=True,
    )

    color = db.Column(
        db.String(80),
        nullable=True,
    )

    condition = db.Column(
        db.String(40),
        nullable=False,
        default="new",
        index=True,
    )

    # Inventory purpose/classification:
    #
    # new     - normal new-stock inventory
    # loaner  - replacement / temporary-use pool
    # retail  - inventory approved for retail sale
    #
    # This is intentionally separate from:
    #   condition -> physical condition
    #   status    -> current operational state
    stock_class = db.Column(
        db.String(30),
        nullable=False,
        default="new",
        server_default="new",
        index=True,
    )

    status = db.Column(
        db.String(30),
        nullable=False,
        default="available",
        index=True,
    )

    unit_cost = db.Column(
        db.Float,
        nullable=True,
        default=None,
    )

    selling_price = db.Column(
        db.Float,
        nullable=True,
        default=None,
    )

    current_work_order_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "work_orders.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    # Warehouse-side W/O reference.
    # Independent from the main WorkOrder module.
    current_work_order_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    updated_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    category = db.relationship(
        "ApplianceCategory",
        foreign_keys=[category_id],
        lazy="joined",
    )

    warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[warehouse_id],
        lazy="joined",
    )

    receiving_line = db.relationship(
        "ApplianceReceivingLine",
        foreign_keys=[receiving_line_id],
        lazy="joined",
    )

    current_work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[current_work_order_id],
        lazy="select",
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[created_by_id],
        lazy="select",
    )

    updated_by = db.relationship(
        "User",
        foreign_keys=[updated_by_id],
        lazy="select",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    @property
    def has_price(self) -> bool:
        return self.unit_cost is not None

    def __repr__(self):
        return (
            f"<ApplianceUnit id={self.id} "
            f"number={self.inventory_number!r} "
            f"serial={self.serial_number!r} "
            f"status={self.status!r}>"
        )


# ============================================================
# Appliance Repair Order
#
# One row = one repair cycle for one physical appliance.
#
# Internal WCCR repair document:
#   REP-000001, REP-000002, ...
#
# Repair is performed by EXACTLY ONE of:
#
#   vendor   -> external vendor/company
#   internal -> specific internal User/Technician
#
# ApplianceMovement remains the immutable movement ledger.
# This table is the repair business document/state.
#
# One physical appliance may have multiple repair orders
# during its lifetime.
# ============================================================

class ApplianceRepairOrder(db.Model):
    __tablename__ = "appliance_repair_order"

    __table_args__ = (
        db.UniqueConstraint(
            "repair_number",
            name="uq_appliance_repair_order_number",
        ),
        db.Index(
            "ix_appliance_repair_order_unit_status",
            "appliance_unit_id",
            "status",
        ),
        db.Index(
            "ix_appliance_repair_order_warehouse_status",
            "warehouse_id",
            "status",
        ),
        db.Index(
            "ix_appliance_repair_order_type_status",
            "repair_type",
            "status",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    # Internal WCCR repair number.
    repair_number = db.Column(
        db.String(40),
        nullable=False,
        unique=True,
        index=True,
    )

    appliance_unit_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_unit.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "warehouse.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    # Who performs the repair:
    #
    # vendor   = external company/vendor
    # internal = specific internal technician
    repair_type = db.Column(
        db.String(20),
        nullable=False,
        index=True,
    )

    # Used only when repair_type == "vendor".
    repair_vendor = db.Column(
        db.String(160),
        nullable=True,
        index=True,
    )

    # Used only when repair_type == "internal".
    #
    # This references a real WCCR User rather than storing
    # the technician name as free text.
    repair_technician_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    # Optional external vendor ticket / W/O / RMA.
    #
    # This is separate from our internal REP-xxxxxx number.
    provider_reference = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    # Repair lifecycle:
    #
    # open
    # completed
    # vendor_return
    # scrapped
    # cancelled
    status = db.Column(
        db.String(30),
        nullable=False,
        default="open",
        server_default="open",
        index=True,
    )

    reason_code = db.Column(
        db.String(80),
        nullable=True,
        index=True,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    sent_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    sent_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    completed_at = db.Column(
        db.DateTime,
        nullable=True,
        index=True,
    )

    completed_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    # Final result of this repair cycle.
    #
    # Exact allowed outcomes will be controlled by the
    # Repair service when completion workflows are connected.
    outcome = db.Column(
        db.String(50),
        nullable=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    appliance_unit = db.relationship(
        "ApplianceUnit",
        foreign_keys=[appliance_unit_id],
        lazy="joined",
    )

    warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[warehouse_id],
        lazy="joined",
    )

    repair_technician = db.relationship(
        "User",
        foreign_keys=[repair_technician_id],
        lazy="select",
    )

    sent_by = db.relationship(
        "User",
        foreign_keys=[sent_by_id],
        lazy="select",
    )

    completed_by = db.relationship(
        "User",
        foreign_keys=[completed_by_id],
        lazy="select",
    )

    @property
    def sent_at_local(self):
        return utc_to_local(self.sent_at)

    @property
    def completed_at_local(self):
        return utc_to_local(self.completed_at)

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    def __repr__(self):
        return (
            f"<ApplianceRepairOrder id={self.id} "
            f"number={self.repair_number!r} "
            f"unit_id={self.appliance_unit_id} "
            f"type={self.repair_type!r} "
            f"status={self.status!r}>"
        )


# ============================================================
# Appliance Issue
# Warehouse issue document / technician issue slip
#
# One ApplianceIssue = one AIS document.
# One document may contain many physical appliances.
#
# IMPORTANT:
#   This is NOT a customer financial invoice.
#   Warehouse users do not work with pricing here.
# ============================================================

class ApplianceIssue(db.Model):
    __tablename__ = "appliance_issue"

    __table_args__ = (
        db.UniqueConstraint(
            "issue_number",
            name="uq_appliance_issue_number",
        ),
        db.Index(
            "ix_appliance_issue_warehouse_status",
            "warehouse_id",
            "status",
        ),
        db.Index(
            "ix_appliance_issue_technician_date",
            "technician_id",
            "issued_at",
        ),
        db.Index(
            "ix_appliance_issue_work_order",
            "work_order_id",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    # Human-readable warehouse document number:
    # AIS-000001, AIS-000002, ...
    issue_number = db.Column(
        db.String(40),
        nullable=False,
        unique=True,
        index=True,
    )

    # Warehouse from which the appliances were issued.
    warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "warehouse.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    # Technician / employee receiving the appliances.
    technician_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    # Original W/O selected when the issue document is created.
    #
    # Individual appliances may later move to another W/O.
    # That current per-appliance W/O is stored in
    # ApplianceIssueLine.current_work_order_id.
    work_order_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "work_orders.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    # Warehouse W/O number entered manually by warehouse staff.
    # This is the authoritative W/O reference for Appliance Issue.
    work_order_number = db.Column(
        db.String(120),
        nullable=False,
        index=True,
    )

    # Document status.
    #
    # issued = normal posted warehouse issue
    # void   = reserved for future controlled void workflow
    status = db.Column(
        db.String(30),
        nullable=False,
        default="issued",
        index=True,
    )

    issued_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    issued_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[warehouse_id],
        lazy="joined",
    )

    technician = db.relationship(
        "User",
        foreign_keys=[technician_id],
        lazy="joined",
    )

    work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[work_order_id],
        lazy="joined",
    )

    issued_by = db.relationship(
        "User",
        foreign_keys=[issued_by_id],
        lazy="joined",
    )

    lines = db.relationship(
        "ApplianceIssueLine",
        back_populates="issue",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="ApplianceIssueLine.line_no",
    )

    @property
    def issued_at_local(self):
        return utc_to_local(self.issued_at)

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    @property
    def appliance_count(self) -> int:
        return len(self.lines or [])

    @property
    def technician_username(self) -> str:
        if self.technician and self.technician.username:
            return self.technician.username

        return ""

    def __repr__(self):
        return (
            f"<ApplianceIssue id={self.id} "
            f"number={self.issue_number!r} "
            f"status={self.status!r}>"
        )


# ============================================================
# Appliance Issue Line
#
# One row = one physical appliance on an Issue Slip.
#
# IMPORTANT:
# Snapshot fields intentionally duplicate appliance data.
# If Model/Serial/etc. is corrected later, an old printed
# warehouse document still represents what was issued then.
# ============================================================

class ApplianceIssueLine(db.Model):
    __tablename__ = "appliance_issue_line"

    __table_args__ = (
        db.UniqueConstraint(
            "issue_id",
            "line_no",
            name="uq_appliance_issue_line_number",
        ),
        db.UniqueConstraint(
            "issue_id",
            "appliance_unit_id",
            name="uq_appliance_issue_line_unit",
        ),
        db.Index(
            "ix_appliance_issue_line_unit_status",
            "appliance_unit_id",
            "status",
        ),
        db.Index(
            "ix_appliance_issue_line_work_order_status",
            "current_work_order_id",
            "status",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    issue_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_issue.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    line_no = db.Column(
        db.Integer,
        nullable=False,
    )

    appliance_unit_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_unit.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    # Current W/O for THIS physical appliance.
    #
    # Initially equals ApplianceIssue.work_order_id.
    # CHANGE W/O updates this value, while Movement preserves
    # the previous W/O in immutable history.
    current_work_order_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "work_orders.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    current_work_order_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    # Operational state of this specific issued appliance:
    #
    # issued
    # installed
    # returned
    # replaced
    # customer_exchange
    #
    # This is NOT financial invoice/payment status.
    status = db.Column(
        db.String(40),
        nullable=False,
        default="issued",
        index=True,
    )

    installed_at = db.Column(
        db.DateTime,
        nullable=True,
        index=True,
    )

    resolved_at = db.Column(
        db.DateTime,
        nullable=True,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    # --------------------------------------------------------
    # Historical snapshot for the warehouse Issue Slip.
    # No prices are stored here.
    # --------------------------------------------------------

    inventory_number_snapshot = db.Column(
        db.String(40),
        nullable=False,
    )

    appliance_type_snapshot = db.Column(
        db.String(120),
        nullable=True,
    )

    brand_snapshot = db.Column(
        db.String(100),
        nullable=True,
    )

    model_number_snapshot = db.Column(
        db.String(120),
        nullable=True,
    )

    serial_number_snapshot = db.Column(
        db.String(160),
        nullable=True,
    )

    size_value_snapshot = db.Column(
        db.Float,
        nullable=True,
    )

    size_unit_snapshot = db.Column(
        db.String(20),
        nullable=True,
    )

    condition_snapshot = db.Column(
        db.String(40),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    issue = db.relationship(
        "ApplianceIssue",
        foreign_keys=[issue_id],
        back_populates="lines",
    )

    appliance_unit = db.relationship(
        "ApplianceUnit",
        foreign_keys=[appliance_unit_id],
        lazy="joined",
    )

    current_work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[current_work_order_id],
        lazy="joined",
    )

    @property
    def installed_at_local(self):
        return utc_to_local(self.installed_at)

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    @property
    def updated_at_local(self):
        return utc_to_local(self.updated_at)

    def __repr__(self):
        return (
            f"<ApplianceIssueLine id={self.id} "
            f"issue_id={self.issue_id} "
            f"unit_id={self.appliance_unit_id} "
            f"status={self.status!r}>"
        )


# ============================================================
# Appliance Movement
#
# Immutable operational history for one physical appliance.
#
# We DO NOT rewrite old movement rows.
#
# Expected movement types include:
#
#   RECEIVING
#   ISSUE
#   INSTALLED
#   WORK_ORDER_CHANGE
#   RETURN_TO_STOCK
#   REPLACEMENT_OUT
#   REPLACEMENT_IN
#   CUSTOMER_EXCHANGE_OUT
#   CUSTOMER_EXCHANGE_IN
#   TRANSFER
#   VENDOR_RETURN
#   SOLD
#   WRITE_OFF
#   SERIAL_CORRECTION
# ============================================================



# ============================================================
# APPLIANCE PHOTOS V1 - MODEL
#
# One physical ApplianceUnit may have multiple photos.
# Photos are linked by ApplianceUnit.id.
# ============================================================

class AppliancePhoto(db.Model):

    __tablename__ = "appliance_photo"

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    appliance_unit_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_unit.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    stored_filename = db.Column(
        db.String(255),
        nullable=False,
        unique=True,
    )

    original_filename = db.Column(
        db.String(255),
        nullable=True,
    )

    mime_type = db.Column(
        db.String(80),
        nullable=False,
    )

    file_size = db.Column(
        db.Integer,
        nullable=False,
        default=0,
    )

    caption = db.Column(
        db.String(255),
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    unit = db.relationship(
        "ApplianceUnit",
        foreign_keys=[
            appliance_unit_id
        ],
        backref=db.backref(
            "photos",
            lazy="select",
            cascade="all, delete-orphan",
            order_by="AppliancePhoto.created_at",
        ),
    )

    created_by = db.relationship(
        "User",
        foreign_keys=[
            created_by_id
        ],
        lazy="select",
    )


class ApplianceMovement(db.Model):
    __tablename__ = "appliance_movement"

    __table_args__ = (
        db.Index(
            "ix_appliance_movement_unit_created",
            "appliance_unit_id",
            "created_at",
        ),
        db.Index(
            "ix_appliance_movement_issue_created",
            "issue_id",
            "created_at",
        ),
        db.Index(
            "ix_appliance_movement_type_created",
            "movement_type",
            "created_at",
        ),
        {"extend_existing": True},
    )

    id = db.Column(
        db.Integer,
        primary_key=True,
    )

    appliance_unit_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_unit.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    movement_type = db.Column(
        db.String(50),
        nullable=False,
        index=True,
    )

    issue_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_issue.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    issue_line_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_issue_line.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    from_warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "warehouse.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    to_warehouse_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "warehouse.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    from_work_order_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "work_orders.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    to_work_order_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "work_orders.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    from_work_order_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    to_work_order_number = db.Column(
        db.String(120),
        nullable=True,
        index=True,
    )

    technician_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    # Used for REPLACE / CUSTOMER EXCHANGE:
    # old AP <-> new AP.
    related_appliance_unit_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "appliance_unit.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    reason_code = db.Column(
        db.String(80),
        nullable=True,
        index=True,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )

    # Optional structured audit details.
    # Keep as text JSON to remain SQLite-friendly.
    meta_json = db.Column(
        db.Text,
        nullable=True,
    )

    actor_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "user.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    appliance_unit = db.relationship(
        "ApplianceUnit",
        foreign_keys=[appliance_unit_id],
        lazy="joined",
    )

    related_appliance_unit = db.relationship(
        "ApplianceUnit",
        foreign_keys=[related_appliance_unit_id],
        lazy="select",
    )

    issue = db.relationship(
        "ApplianceIssue",
        foreign_keys=[issue_id],
        lazy="select",
    )

    issue_line = db.relationship(
        "ApplianceIssueLine",
        foreign_keys=[issue_line_id],
        lazy="select",
    )

    from_warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[from_warehouse_id],
        lazy="select",
    )

    to_warehouse = db.relationship(
        "Warehouse",
        foreign_keys=[to_warehouse_id],
        lazy="select",
    )

    from_work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[from_work_order_id],
        lazy="select",
    )

    to_work_order = db.relationship(
        "WorkOrder",
        foreign_keys=[to_work_order_id],
        lazy="select",
    )

    technician = db.relationship(
        "User",
        foreign_keys=[technician_id],
        lazy="select",
    )

    actor = db.relationship(
        "User",
        foreign_keys=[actor_id],
        lazy="select",
    )

    @property
    def created_at_local(self):
        return utc_to_local(self.created_at)

    def __repr__(self):
        return (
            f"<ApplianceMovement id={self.id} "
            f"unit_id={self.appliance_unit_id} "
            f"type={self.movement_type!r}>"
        )


# WCCR_PAYROLL_SETTINGS_V10A
# Effective-dated employee compensation history.
# Payroll calculations must select the rate by work date.
class EmployeePayRate(db.Model):
    __tablename__ = "employee_pay_rate"

    __table_args__ = (
        # WCCR_PAYROLL_SAFETY_V10C8C4
        db.CheckConstraint(
            "pay_type IN ('hourly', 'salary')",
            name="ck_employee_pay_rate_type",
        ),
        db.CheckConstraint(
            "classification IN ('non_exempt', 'exempt')",
            name="ck_employee_pay_rate_classification",
        ),
        db.CheckConstraint(
            "amount > 0",
            name="ck_employee_pay_rate_positive",
        ),
        db.CheckConstraint(
            "(pay_type = 'hourly' AND salary_frequency IS NULL) OR "
            "(pay_type = 'salary' AND salary_frequency IS NOT NULL)",
            name="ck_employee_pay_rate_frequency",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    pay_type = db.Column(db.String(12), nullable=False)
    classification = db.Column(db.String(16), nullable=False)
    amount = db.Column(db.Numeric(12, 2), nullable=False)
    salary_frequency = db.Column(db.String(20), nullable=True)
    effective_date = db.Column(db.Date, nullable=False, index=True)

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
    )

    __mapper_args__ = {"confirm_deleted_rows": True}


    # WCCR_PAYROLL_CANCEL_V10C8A
    cancelled_at = db.Column(db.DateTime, nullable=True)
    cancelled_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=True,
    )
    cancellation_reason = db.Column(
        db.Text,
        nullable=True,
    )


    # WCCR_PAYROLL_CORRECTIONS_V10C8C1
    corrects_id = db.Column(
        db.Integer,
        db.ForeignKey("employee_pay_rate.id", ondelete="RESTRICT"),
        nullable=True,
    )
    correction_reason = db.Column(
        db.Text,
        nullable=True,
    )




# WCCR_PAYROLL_STATUS_V10C1
class EmployeePayrollStatus(db.Model):
    __tablename__ = "employee_payroll_status"

    __table_args__ = (
        # WCCR_PAYROLL_SAFETY_V10C8C4
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    enabled = db.Column(db.Boolean, nullable=False)
    effective_date = db.Column(
        db.Date, nullable=False, index=True,
    )
    created_at = db.Column(
        db.DateTime, nullable=False, default=datetime.utcnow,
    )
    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
    )


    # WCCR_PAYROLL_CANCEL_V10C8A
    cancelled_at = db.Column(db.DateTime, nullable=True)
    cancelled_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=True,
    )
    cancellation_reason = db.Column(
        db.Text,
        nullable=True,
    )


    # WCCR_PAYROLL_CORRECTIONS_V10C8C1
    corrects_id = db.Column(
        db.Integer,
        db.ForeignKey("employee_payroll_status.id", ondelete="RESTRICT"),
        nullable=True,
    )
    correction_reason = db.Column(
        db.Text,
        nullable=True,
    )



# WCCR_CALIFORNIA_RULES_V1B_MODEL
# Effective-dated employee California payroll configuration.
# Configuration does NOT establish legal eligibility for waivers.
class EmployeeCaliforniaPayrollRule(db.Model):
    __tablename__ = "employee_california_payroll_rule"

    __table_args__ = (
        db.CheckConstraint(
            "wage_order IN (" +
            ", ".join("'" + str(n) + "'" for n in range(1, 18)) +
            ")",
            name="ck_employee_ca_rule_wage_order",
        ),
        db.CheckConstraint(
            "first_meal_waiver IN "
            "('none', 'documented_pending_review', "
            "'verified_by_authorized_reviewer')",
            name="ck_employee_ca_rule_first_waiver",
        ),
        db.CheckConstraint(
            "second_meal_waiver IN "
            "('none', 'documented_pending_review', "
            "'verified_by_authorized_reviewer')",
            name="ck_employee_ca_rule_second_waiver",
        ),
        db.Index(
            "uq_employee_ca_rule_active_date",
            "user_id",
            "effective_date",
            unique=True,
            sqlite_where=db.text("cancelled_at IS NULL"),
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    effective_date = db.Column(
        db.Date, nullable=False, index=True,
    )
    wage_order = db.Column(db.String(2), nullable=False)

    first_meal_waiver = db.Column(
        db.String(40), nullable=False, default="none",
    )
    second_meal_waiver = db.Column(
        db.String(40), nullable=False, default="none",
    )
    notes = db.Column(db.Text, nullable=False, default="")

    created_at = db.Column(
        db.DateTime, nullable=False, default=datetime.utcnow,
    )
    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=False,
    )

    cancelled_at = db.Column(db.DateTime, nullable=True)
    cancelled_by_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id", ondelete="RESTRICT"),
        nullable=True,
    )
    cancellation_reason = db.Column(db.Text, nullable=True)

    corrects_id = db.Column(
        db.Integer,
        db.ForeignKey(
            "employee_california_payroll_rule.id",
            ondelete="RESTRICT",
        ),
        nullable=True,
    )
    correction_reason = db.Column(db.Text, nullable=True)

    __mapper_args__ = {"confirm_deleted_rows": True}



