"""WCCR V37 administrative geofence configuration."""
import json
import os
import secrets
import hmac
import hashlib
import msvcrt
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from flask import (
    abort, current_app, flash, redirect,
    render_template, request, session, url_for,
)
from flask_login import current_user, login_required
from itsdangerous import URLSafeTimedSerializer, BadSignature

from mobile_api.geofence_policy_v37 import (
    load_policy, save_policy, validate_policy, GeofencePolicyError,
)
from services.erp_access_service import ErpAccessService

PERMISSION = "erp.time_tracking.manage_geofence"
_LOCK = RLock()

# WCCR_V37_STEP332D
def _revision(policy):
    payload = json.dumps(
        policy, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@contextmanager
def _process_lock():
    path = Path(current_app.instance_path) / "mobile_geofence_admin_v37.lock"
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()

        deadline = time.monotonic() + 10.0
        acquired = False

        while time.monotonic() < deadline:
            try:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
                break
            except OSError:
                time.sleep(0.05)

        if not acquired:
            raise TimeoutError("Geofence settings are busy")

        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)



def _authorized():
    return ErpAccessService.is_allowed(
        current_user, PERMISSION, default_allowed=False
    )


def _nonce():
    value = session.get("wccr_geofence_csrf_nonce")
    if not isinstance(value, str) or len(value) < 32:
        value = secrets.token_urlsafe(32)
        session["wccr_geofence_csrf_nonce"] = value
    return value


def _serializer():
    return URLSafeTimedSerializer(
        current_app.secret_key,
        salt="wccr-v37-geofence-admin-csrf",
    )


def _csrf():
    return _serializer().dumps({
        "uid": current_user.id,
        "nonce": _nonce(),
        "purpose": "manage_geofence",
    })


def _verify_csrf(token):
    try:
        data = _serializer().loads(token, max_age=1800)
        nonce = session.get("wccr_geofence_csrf_nonce")
        return (
            isinstance(data, dict)
            and data.get("uid") == current_user.id
            and data.get("purpose") == "manage_geofence"
            and isinstance(nonce, str)
            and len(nonce) >= 32
            and isinstance(data.get("nonce"), str)
            and hmac.compare_digest(data["nonce"], nonce)
        )
    except (BadSignature, ValueError, TypeError):
        return False


def _coordinate(value):
    value = value.strip()
    if not value:
        return None
    return float(value)


def _form_policy():
    allowed = {
        "csrf_token", "policy_revision", "enabled", "latitude", "longitude",
        "radius_m", "accuracy_max_m",
    }
    if set(request.form.keys()) - allowed:
        raise ValueError("Unexpected form fields")
    if len(request.form) != len(set(request.form.keys())):
        raise ValueError("Duplicate form fields")

    return validate_policy({
        "version": 1,
        "enabled": request.form.get("enabled") == "on",
        "latitude": _coordinate(request.form.get("latitude", "")),
        "longitude": _coordinate(request.form.get("longitude", "")),
        "radius_m": int(request.form.get("radius_m", "")),
        "accuracy_max_m": int(request.form.get("accuracy_max_m", "")),
    })


def _audit(old, new):
    path = Path(current_app.instance_path) / "mobile_geofence_audit_v37.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "actor_user_id": current_user.id,
        "actor_username": str(getattr(current_user, "username", "")),
        "action": "GEOFENCE_POLICY_UPDATED",
        "old": old,
        "new": new,
    }
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def register_geofence_admin_v37(blueprint):
    @blueprint.route(
        "/time-tracking/mobile-geofence",
        methods=["GET", "POST"],
        endpoint="mobile_geofence_settings_v37",
    )
    @login_required
    def mobile_geofence_settings_v37():
        if not _authorized():
            abort(403)

        if request.method == "POST":
            if not _verify_csrf(request.form.get("csrf_token", "")):
                abort(403)

            try:
                candidate = _form_policy()
            except (ValueError, TypeError, GeofencePolicyError) as exc:
                flash("Geofence not saved: " + str(exc), "danger")
                return redirect(url_for("auth.mobile_geofence_settings_v37"))

            with _LOCK, _process_lock():
                old = load_policy()
                submitted_revision = request.form.get("policy_revision", "")
                if not hmac.compare_digest(
                    submitted_revision, _revision(old)
                ):
                    flash(
                        "Geofence settings changed. Reload and try again.",
                        "warning",
                    )
                    return redirect(
                        url_for("auth.mobile_geofence_settings_v37")
                    )
                if candidate != old:
                    policy_path = (
                        Path(current_app.instance_path)
                        / "mobile_geofence_policy_v37.json"
                    )
                    previous_bytes = (
                        policy_path.read_bytes() if policy_path.exists() else None
                    )
                    try:
                        save_policy(candidate)
                        _audit(old, candidate)
                    except Exception:
                        if previous_bytes is None:
                            if policy_path.exists():
                                policy_path.unlink()
                        else:
                            temporary = policy_path.with_suffix(".rollback.tmp")
                            temporary.write_bytes(previous_bytes)
                            os.replace(temporary, policy_path)
                        current_app.logger.exception(
                            "Geofence save/audit failed; policy restored"
                        )
                        abort(500)
                flash("Mobile geofence settings saved.", "success")

            return redirect(url_for("auth.mobile_geofence_settings_v37"))

        return render_template(
            "mobile_geofence_settings_v37.html",
            policy=load_policy(),
            csrf_token=_csrf(),
            policy_revision=_revision(load_policy()),
        )
