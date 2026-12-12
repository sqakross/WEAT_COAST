from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user

from services.erp_access_service import ErpAccessService

accounting_bp = Blueprint(
    "accounting",
    __name__,
    url_prefix="/accounting",
)


# ERP ACCESS ACCOUNTING STEP 1 - BACKEND

_ACCOUNTING_READ_ONLY_ENDPOINTS = {
    "accounting.technician_balances",
    "accounting.technician_ledger",
    "accounting.supplier_statements",
    "accounting.statement_view",
}


def _accounting_legacy_allowed():
    role = (
        getattr(current_user, "role", "")
        or ""
    ).strip().lower()

    return role in (
        "admin",
        "superadmin",
    )


def _accounting_access_required():
    return ErpAccessService.is_allowed(
        current_user,
        "erp.accounting.access",
        default_allowed=_accounting_legacy_allowed(),
    )


def _accounting_manage_required():
    if not _accounting_access_required():
        return False

    return ErpAccessService.is_allowed(
        current_user,
        "erp.accounting.manage",
        default_allowed=_accounting_legacy_allowed(),
    )


@accounting_bp.before_request
def _erp_accounting_manage_gate():
    """
    ERP top-level Accounting authorization.

    All Accounting routes require module access through their
    existing _accounting_access_required() checks.

    Confirmed read-only endpoints need ACCESS only.
    Every other Accounting endpoint is an administrative
    workflow and additionally requires MANAGE.

    This preserves legacy admin/superadmin behavior when
    overrides are DEFAULT.
    """

    endpoint = (
        request.endpoint
        or ""
    )

    if not endpoint.startswith(
        "accounting."
    ):
        return None

    if endpoint in _ACCOUNTING_READ_ONLY_ENDPOINTS:
        return None

    if _accounting_manage_required():
        return None

    flash(
        "Access denied: Accounting management is disabled.",
        "danger",
    )

    return redirect(
        url_for(
            "accounting.technician_balances"
        )
    )


@accounting_bp.get("/technicians")
@login_required
def technician_balances():
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from services.accounting_service import get_technician_balances

    q = (request.args.get("q") or "").strip().lower()
    sort = (request.args.get("sort") or "remaining_desc").strip()

    rows = get_technician_balances()

    if q:
        rows = [
            r for r in rows
            if q in (r.technician or "").lower()
        ]

    if sort == "tech_asc":
        rows = sorted(rows, key=lambda r: (r.technician or "").lower())
    elif sort == "invoices_desc":
        rows = sorted(rows, key=lambda r: r.open_count, reverse=True)
    else:
        rows = sorted(rows, key=lambda r: r.remaining_amount, reverse=True)

    return render_template(
        "accounting/technician_balances.html",
        rows=rows,
        filters={
            "q": request.args.get("q", ""),
            "sort": sort,
        },
    )

@accounting_bp.get("/technicians/<technician_name>")
@login_required
def technician_ledger(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from services.accounting_service import (
        get_technician_ledger,
        get_technician_summary,
        get_technician_payments,
    )

    show_paid = (
        request.args.get("show_paid") or ""
    ).strip().lower() in {"1", "true", "yes", "on"}

    all_rows = get_technician_ledger(technician_name)
    payments = get_technician_payments(technician_name)
    summary = get_technician_summary(technician_name)

    if show_paid:
        rows = all_rows
    else:
        rows = [
            row
            for row in all_rows
            if (row.status or "").strip().lower()
            in {"open", "partial"}
        ]

    payment_total = round(
        sum(
            float(payment.amount or 0.0)
            for payment in payments
            if (payment.status or "").lower() == "posted"
        ),
        2,
    )

    payment_applied = round(
        sum(
            float(payment.applied_amount or 0.0)
            for payment in payments
            if (payment.status or "").lower() == "posted"
        ),
        2,
    )

    payment_unapplied = round(
        sum(
            float(payment.unapplied_amount or 0.0)
            for payment in payments
            if (payment.status or "").lower() == "posted"
        ),
        2,
    )

    return render_template(
        "accounting/technician_ledger.html",
        technician_name=technician_name,
        rows=rows,
        payments=payments,
        summary=summary,
        show_paid=show_paid,
        payment_total=payment_total,
        payment_applied=payment_applied,
        payment_unapplied=payment_unapplied,
    )
@accounting_bp.route(
    "/technicians/<technician_name>/payment/new",
    methods=["GET", "POST"],
)
@login_required
def payment_new(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from datetime import date
    from services.accounting_service import preview_technician_payment_fifo

    amount_raw = (request.form.get("amount") or request.args.get("amount") or "").strip()

    preview = None
    error = None

    if amount_raw:
        try:
            preview = preview_technician_payment_fifo(
                technician_name=technician_name,
                amount=float(amount_raw),
            )
        except Exception as e:
            error = str(e)

    return render_template(
        "accounting/payment_new.html",
        technician_name=technician_name,
        today=date.today().isoformat(),
        amount_raw=amount_raw,
        preview=preview,
        error=error,
    )

@accounting_bp.post("/technicians/<technician_name>/payment")
@login_required
def payment_create(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from datetime import datetime
    from services.accounting_service import create_technician_payment_fifo
    from extensions import db
    from services.statement_matching_helper import (
        find_return_candidates,
        validate_component_total,
    )

    try:
        amount = float(request.form.get("amount") or 0)
        payment_date_raw = request.form.get("payment_date") or ""
        payment_date = datetime.strptime(payment_date_raw, "%Y-%m-%d").date()

        payment = create_technician_payment_fifo(
            technician_name=technician_name,
            amount=amount,
            payment_date=payment_date,
            method=request.form.get("method"),
            reference=request.form.get("reference"),
            note=request.form.get("note"),
            created_by=getattr(current_user, "id", None),
        )

        flash(f"Payment #{payment.id} posted successfully.", "success")
        return redirect(url_for(
            "accounting.technician_ledger",
            technician_name=technician_name,
        ))

    except Exception as e:
        db.session.rollback()
        flash(str(e), "danger")
        return redirect(url_for(
            "accounting.payment_new",
            technician_name=technician_name,
        ))

@accounting_bp.get("/technicians/<technician_name>/adjustment/new")
@login_required
def adjustment_new(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from services.accounting_service import get_technician_summary

    summary = get_technician_summary(technician_name)

    return render_template(
        "accounting/adjustment_new.html",
        technician_name=technician_name,
        summary=summary,
    )

@accounting_bp.post("/technicians/<technician_name>/adjustment")
@login_required
def adjustment_create(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from extensions import db
    from services.accounting_service import create_technician_adjustment

    try:
        adjustment_type = (
            request.form.get("adjustment_type") or ""
        ).strip().upper()

        amount = float(request.form.get("amount") or 0)
        reason = (request.form.get("reason") or "").strip()

        if not reason:
            raise ValueError("Adjustment reason is required")

        entry = create_technician_adjustment(
            technician_name=technician_name,
            amount=amount,
            adjustment_type=adjustment_type,
            reason=reason,
            created_by=getattr(current_user, "id", None),
        )

        flash(
            f"Adjustment #{entry.id} posted successfully.",
            "success",
        )

        return redirect(url_for(
            "accounting.technician_ledger",
            technician_name=technician_name,
        ))

    except Exception as e:
        db.session.rollback()
        flash(str(e) or "Adjustment failed.", "danger")

        return redirect(url_for(
            "accounting.adjustment_new",
            technician_name=technician_name,
        ))


@accounting_bp.get(
    "/technicians/<technician_name>/opening-balance/new"
)
@login_required
def opening_balance_new(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from datetime import date
    from models import TechnicianLedgerEntry

    tech = (technician_name or "").strip()

    existing = (
        TechnicianLedgerEntry.query
        .filter(
            TechnicianLedgerEntry.technician_name == tech,
            TechnicianLedgerEntry.entry_type == "OPENING_BALANCE",
            TechnicianLedgerEntry.voided == False,
        )
        .first()
    )

    return render_template(
        "accounting/opening_balance_new.html",
        technician_name=tech,
        today=date.today().isoformat(),
        existing=existing,
    )


@accounting_bp.post(
    "/technicians/<technician_name>/opening-balance"
)
@login_required
def opening_balance_create(technician_name):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from datetime import datetime
    from extensions import db
    from services.accounting_service import (
        create_technician_opening_balance,
    )

    try:
        amount_raw = (request.form.get("amount") or "").strip()
        date_raw = (
                request.form.get("opening_date") or ""
        ).strip()

        if not amount_raw:
            raise ValueError("Opening balance amount is required")

        if not date_raw:
            raise ValueError("Opening balance date is required")

        amount = float(amount_raw)

        opening_date = datetime.strptime(
            date_raw,
            "%Y-%m-%d",
        ).date()

        entry = create_technician_opening_balance(
            technician_name=technician_name,
            amount=amount,
            opening_date=opening_date,
            note=request.form.get("note"),
            created_by=getattr(current_user, "id", None),
        )

        flash(
            f"Opening balance #{entry.id} posted successfully.",
            "success",
        )

        return redirect(url_for(
            "accounting.technician_ledger",
            technician_name=technician_name,
        ))

    except Exception as e:
        db.session.rollback()

        flash(
            str(e) or "Opening balance failed.",
            "danger",
        )

        return redirect(url_for(
            "accounting.opening_balance_new",
            technician_name=technician_name,
        ))

@accounting_bp.post("/payments/<int:payment_id>/void")
@login_required
def payment_void(payment_id):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from extensions import db
    from services.accounting_service import (
        void_technician_payment,
    )

    technician_name = (
        request.form.get("technician_name") or ""
    ).strip()

    try:
        reason = (
            request.form.get("void_reason") or ""
        ).strip()

        payment = void_technician_payment(
            payment_id=payment_id,
            void_reason=reason,
            voided_by=getattr(current_user, "id", None),
        )

        flash(
            f"Payment #{payment.id} was voided successfully. "
            "All invoice allocations were reversed.",
            "success",
        )

    except Exception as e:
        db.session.rollback()

        flash(
            str(e) or "Payment void failed.",
            "danger",
        )

    if technician_name:
        return redirect(url_for(
            "accounting.technician_ledger",
            technician_name=technician_name,
        ))

    return redirect(url_for(
        "accounting.technician_balances",
    ))

@accounting_bp.get("/statements")
@login_required
def supplier_statements():
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from models import SupplierStatement

    rows = (
        SupplierStatement.query
        .order_by(
            SupplierStatement.statement_period.desc(),
            SupplierStatement.created_at.desc(),
        )
        .all()
    )

    return render_template(
        "accounting/supplier_statements.html",
        rows=rows,
    )


@accounting_bp.get("/statements/<int:statement_id>")
@login_required
def statement_view(statement_id):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    from models import SupplierStatement

    from services.statement_matching_service import (
        build_statement_view,
    )

    view = build_statement_view(statement_id)

    return render_template(
        "accounting/statement_view.html",
        view=view,
    )

@accounting_bp.route(
    "/statements/upload",
    methods=["GET", "POST"],
)
@login_required
def statement_upload():
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(url_for("inventory.wo_list"))

    if request.method == "GET":
        return render_template(
            "accounting/statement_upload.html",
        )

    import os
    import tempfile

    from extensions import db
    from services.statement_reconciliation_service import (
        parse_statement_pdf,
        save_parsed_statement,
    )

    uploaded_file = request.files.get("statement_file")

    if uploaded_file is None or not uploaded_file.filename:
        flash("Please select a statement PDF.", "danger")
        return redirect(url_for("accounting.statement_upload"))

    original_filename = uploaded_file.filename.strip()

    if not original_filename.lower().endswith(".pdf"):
        flash("Only PDF statements are supported.", "danger")
        return redirect(url_for("accounting.statement_upload"))

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            prefix="supplier_statement_",
            suffix=".pdf",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            uploaded_file.save(temporary_path)

        parsed_statement = parse_statement_pdf(
            temporary_path
        )

        from sqlalchemy import func
        from models import SupplierStatement

        supplier_name = (
                parsed_statement.supplier_name or ""
        ).strip().lower()

        account_number = (
                parsed_statement.account_number or ""
        ).strip()

        balance_due = round(
            float(parsed_statement.balance_due or 0.0),
            2,
        )

        existing = (
            SupplierStatement.query
            .filter(
                func.lower(
                    func.trim(
                        SupplierStatement.supplier_name
                    )
                ) == supplier_name,

                SupplierStatement.statement_period
                == parsed_statement.statement_period,

                func.coalesce(
                    SupplierStatement.account_number,
                    "",
                ) == account_number,

                func.abs(
                    SupplierStatement.balance_due - balance_due
                ) <= 0.01,
            )
            .first()
        )

        if existing:
            flash(
                f"This supplier statement is already imported "
                f"(Statement #{existing.id}).",
                "warning",
            )

            return redirect(
                url_for(
                    "accounting.statement_view",
                    statement_id=existing.id,
                )
            )

        statement = save_parsed_statement(
            parsed_statement,
            source_file=original_filename,
            created_by=getattr(current_user, "id", None),
        )

        flash(
            f"{statement.supplier_name} statement imported successfully. "
            f"{len(statement.lines)} credit lines were saved.",
            "success",
        )

        return redirect(url_for(
            "accounting.statement_view",
            statement_id=statement.id,
        ))

    except Exception as exc:
        db.session.rollback()

        flash(
            str(exc) or "Statement import failed.",
            "danger",
        )

        return redirect(url_for(
            "accounting.statement_upload",
        ))

    finally:
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass

@accounting_bp.route(
    "/statements/line/<int:line_id>/split",
    methods=["GET", "POST"],
)
@login_required
def statement_line_split(line_id):
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(
            url_for("inventory.wo_list")
        )

    from extensions import db

    from models import (
        SupplierStatementLine,
        SupplierStatementLineComponent,
    )

    from services.statement_matching_helper import (
        find_return_candidates,
    )

    line = (
        SupplierStatementLine.query
        .get_or_404(line_id)
    )

    supplier_name = (
        line.supplier_name
        or line.statement.supplier_name
        or ""
    ).strip().lower()

    supplier_lookup_name = supplier_name

    if supplier_name in {
        "reliable parts",
        "reliable parts inc",
        "reliable",
        "rel",
    }:
        supplier_lookup_name = "reliable"

    elif supplier_name in {
        "marcone",
        "mar",
    }:
        supplier_lookup_name = "marcone"

    # ========================================================
    # GET
    # ========================================================
    if request.method == "GET":

        used_by_other_lines = {
            int(record_id)
            for (record_id,) in (
                db.session.query(
                    SupplierStatementLineComponent
                    .matched_issued_part_record_id
                )
                .filter(
                    SupplierStatementLineComponent
                    .matched_issued_part_record_id
                    .isnot(None),

                    SupplierStatementLineComponent
                    .statement_line_id
                    != line.id,
                )
                .all()
            )
            if record_id is not None
        }

        candidate_map = {}

        for component in line.components or []:

            component_type = (
                component.component_type
                or "RETURN"
            ).strip().upper()

            if component_type == "FEE":
                candidate_map[component.id] = []
                continue

            candidate_results = (
                find_return_candidates(
                    supplier_name=supplier_lookup_name,
                    amount=float(
                        component.amount or 0.0
                    ),
                    excluded_ids=used_by_other_lines,
                )
            )

            candidate_map[component.id] = [
                candidate.record
                for candidate in candidate_results
            ]

        return render_template(
            "accounting/statement_line_split.html",
            line=line,
            candidate_map=candidate_map,
        )

    # ========================================================
    # POST
    # ========================================================
    amount_values = request.form.getlist(
        "component_amount"
    )

    type_values = request.form.getlist(
        "component_type"
    )

    selected_record_values = request.form.getlist(
        "component_record_id"
    )

    try:
        while len(type_values) < len(amount_values):
            type_values.append("RETURN")

        while (
            len(selected_record_values)
            < len(amount_values)
        ):
            selected_record_values.append("")

        entries = []

        for index, raw_value in enumerate(
            amount_values
        ):
            value = (
                raw_value or ""
            ).strip()

            if not value:
                continue

            amount = round(
                float(value),
                2,
            )

            if amount <= 0:
                raise ValueError(
                    "Every component amount must be "
                    "greater than zero."
                )

            component_type = (
                type_values[index]
                or "RETURN"
            ).strip().upper()

            if component_type not in {
                "RETURN",
                "FEE",
            }:
                raise ValueError(
                    "Invalid split component type."
                )

            selected_raw = (
                selected_record_values[index]
                or ""
            ).strip()

            entries.append(
                (
                    component_type,
                    amount,
                    selected_raw,
                )
            )

        if not entries:
            raise ValueError(
                "Add at least one return or fee amount."
            )

        statement_amount = round(
            abs(
                float(
                    line.credit_amount or 0.0
                )
            ),
            2,
        )

        signed_total = round(
            sum(
                amount
                if component_type == "RETURN"
                else -amount
                for (
                    component_type,
                    amount,
                    selected_raw,
                ) in entries
            ),
            2,
        )

        difference = round(
            statement_amount - signed_total,
            2,
        )

        if abs(difference) > 0.009:
            raise ValueError(
                "Split amounts do not match the "
                f"statement credit. Difference "
                f"${difference:,.2f}."
            )

        used_by_other_lines = {
            int(record_id)
            for (record_id,) in (
                db.session.query(
                    SupplierStatementLineComponent
                    .matched_issued_part_record_id
                )
                .filter(
                    SupplierStatementLineComponent
                    .matched_issued_part_record_id
                    .isnot(None),

                    SupplierStatementLineComponent
                    .statement_line_id
                    != line.id,
                )
                .all()
            )
            if record_id is not None
        }

        for component in list(
            line.components or []
        ):
            db.session.delete(component)

        db.session.flush()

        selected_in_current_split: set[int] = set()

        for (
            component_type,
            amount,
            selected_raw,
        ) in entries:

            matched_record_id = None
            note = None

            if component_type == "FEE":
                note = (
                    "Supplier return fee / deduction."
                )

            else:
                excluded_ids = (
                    used_by_other_lines
                    | selected_in_current_split
                )

                candidate_results = (
                    find_return_candidates(
                        supplier_name=(
                            supplier_lookup_name
                        ),
                        amount=amount,
                        excluded_ids=excluded_ids,
                    )
                )

                candidate_ids = {
                    candidate.record.id
                    for candidate in candidate_results
                }

                if selected_raw:
                    selected_id = int(
                        selected_raw
                    )

                    if selected_id not in candidate_ids:
                        raise ValueError(
                            "The selected return for "
                            f"${amount:,.2f} is no "
                            "longer available."
                        )

                    matched_record_id = selected_id

                    selected_in_current_split.add(
                        selected_id
                    )

                elif len(candidate_results) == 1:
                    matched_record_id = (
                        candidate_results[0]
                        .record
                        .id
                    )

                    selected_in_current_split.add(
                        matched_record_id
                    )

                elif len(candidate_results) == 0:
                    note = (
                        "No matching supplier return "
                        "was found."
                    )

                else:
                    note = (
                        f"{len(candidate_results)} "
                        "possible supplier returns "
                        f"were found for "
                        f"${amount:,.2f}. "
                        "Select the correct return."
                    )

            db.session.add(
                SupplierStatementLineComponent(
                    statement_line_id=line.id,
                    component_type=component_type,
                    amount=amount,
                    matched_issued_part_record_id=(
                        matched_record_id
                    ),
                    note=note,
                    created_by=getattr(
                        current_user,
                        "id",
                        None,
                    ),
                )
            )

        db.session.commit()

        db.session.refresh(line)

        saved_components = list(
            line.components or []
        )

        resolved_count = sum(
            1
            for component in saved_components
            if (
                (
                    component.component_type
                    or "RETURN"
                ).strip().upper()
                == "FEE"
                or component
                .matched_issued_part_record_id
            )
        )

        total_count = len(
            saved_components
        )

        if (
            total_count > 0
            and resolved_count == total_count
        ):
            flash(
                "Split saved. All components "
                "were matched.",
                "success",
            )

        else:
            flash(
                f"Split saved. {resolved_count} of "
                f"{total_count} components were "
                "resolved. Select candidates for "
                "the remaining returns.",
                "warning",
            )

        return redirect(
            url_for(
                "accounting.statement_line_split",
                line_id=line.id,
            )
        )

    except Exception as exc:
        db.session.rollback()

        flash(
            str(exc)
            or "Could not save split credit.",
            "danger",
        )

        return redirect(
            url_for(
                "accounting.statement_line_split",
                line_id=line.id,
            )
        )


@accounting_bp.route(
    "/statements/line/<int:line_id>/credit-invoice-match",
    methods=["GET", "POST"],
)
@login_required
def statement_credit_invoice_match(line_id):

    if not _accounting_access_required():
        flash(
            "Access denied",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_list"
            )
        )

    from extensions import db

    from models import (
        SupplierStatementLine,
        SupplierStatementCreditInvoiceLink,
        SupplierStatementLineComponent,
        SupplierStatementInvoiceComponent,
    )

    line = (
        SupplierStatementLine.query
        .get_or_404(line_id)
    )

    line_type = (
        line.line_type or ""
    ).strip().lower()

    if line_type != "credit":
        flash(
            "This page is only for supplier credits.",
            "danger",
        )
        return redirect(
            url_for(
                "accounting.statement_view",
                statement_id=line.statement_id,
            )
        )

    # Only invoices from the same supplier statement.
    invoice_lines = (
        SupplierStatementLine.query
        .filter(
            SupplierStatementLine.statement_id
            == line.statement_id,

            SupplierStatementLine.line_type
            == "invoice",

            SupplierStatementLine.id
            != line.id,
        )
        .order_by(
            SupplierStatementLine.document_date.desc(),
            SupplierStatementLine.id.desc(),
        )
        .all()
    )

    existing_link = (
        SupplierStatementCreditInvoiceLink.query
        .filter_by(
            credit_line_id=line.id
        )
        .first()
    )

    if request.method == "POST":

        try:
            raw_invoice_id = (
                request.form.get(
                    "invoice_line_id"
                )
                or ""
            ).strip()

            if not raw_invoice_id:
                raise ValueError(
                    "Select the invoice for this credit."
                )

            invoice_line = (
                SupplierStatementLine.query
                .filter(
                    SupplierStatementLine.id
                    == int(raw_invoice_id),

                    SupplierStatementLine.statement_id
                    == line.statement_id,

                    SupplierStatementLine.line_type
                    == "invoice",
                )
                .first()
            )

            if invoice_line is None:
                raise ValueError(
                    "Selected invoice is not available "
                    "in this supplier statement."
                )

            credit_amount = round(
                abs(
                    float(
                        line.credit_amount
                        or line.open_balance
                        or 0.0
                    )
                ),
                2,
            )

            invoice_amount = round(
                abs(
                    float(
                        invoice_line.invoice_amount
                        or invoice_line.open_balance
                        or 0.0
                    )
                ),
                2,
            )

            # For now this workflow represents a full invoice credit.
            if abs(
                credit_amount
                - invoice_amount
            ) > 0.009:
                raise ValueError(
                    f"Credit ${credit_amount:,.2f} does not "
                    f"equal invoice "
                    f"{invoice_line.document_number} "
                    f"${invoice_amount:,.2f}. "
                    f"Use Split for a partial/multi-invoice credit."
                )

            # Credit cannot simultaneously be a return split.
            SupplierStatementLineComponent.query.filter(
                SupplierStatementLineComponent.statement_line_id
                == line.id
            ).delete(
                synchronize_session=False
            )

            # Remove accidental GoodsReceipt-style invoice components
            # from this credit line, if any were created earlier.
            SupplierStatementInvoiceComponent.query.filter(
                SupplierStatementInvoiceComponent.statement_line_id
                == line.id
            ).delete(
                synchronize_session=False
            )

            if existing_link is None:
                existing_link = (
                    SupplierStatementCreditInvoiceLink(
                        credit_line_id=line.id,
                        invoice_line_id=invoice_line.id,
                        amount=credit_amount,
                        created_by=getattr(
                            current_user,
                            "id",
                            None,
                        ),
                    )
                )
                db.session.add(
                    existing_link
                )
            else:
                existing_link.invoice_line_id = (
                    invoice_line.id
                )
                existing_link.amount = (
                    credit_amount
                )
                existing_link.created_by = getattr(
                    current_user,
                    "id",
                    None,
                )

            db.session.commit()

            flash(
                f"Credit {line.document_number} "
                f"matched to invoice "
                f"{invoice_line.document_number}.",
                "success",
            )

            return redirect(
                url_for(
                    "accounting.statement_view",
                    statement_id=line.statement_id,
                )
            )

        except Exception as exc:
            db.session.rollback()

            flash(
                str(exc)
                or "Could not save invoice credit.",
                "danger",
            )

            return redirect(
                url_for(
                    "accounting.statement_credit_invoice_match",
                    line_id=line.id,
                )
            )

    return render_template(
        "accounting/statement_credit_invoice_match.html",
        line=line,
        invoice_lines=invoice_lines,
        existing_link=existing_link,
    )


@accounting_bp.post(
    "/statements/line/<int:line_id>/invoice-credit"
)
@login_required
def statement_line_invoice_credit(line_id):
    """
    Switch a supplier CREDIT line from RETURN/FEE matching
    to the existing invoice-matching workflow.

    This removes only SupplierStatementLineComponent rows
    for this statement line. It does not modify issued returns,
    receiving records, inventory, or supplier invoices.
    """
    if not _accounting_access_required():
        flash("Access denied", "danger")
        return redirect(
            url_for("inventory.wo_list")
        )

    from extensions import db

    from models import (
        SupplierStatementLine,
        SupplierStatementLineComponent,
    )

    line = (
        SupplierStatementLine.query
        .get_or_404(line_id)
    )

    line_type = (
        line.line_type or ""
    ).strip().lower()

    if line_type != "credit":
        flash(
            "Invoice Credit mode is available only "
            "for supplier credit lines.",
            "danger",
        )
        return redirect(
            url_for(
                "accounting.statement_line_split",
                line_id=line.id,
            )
        )

    try:
        deleted_count = (
            SupplierStatementLineComponent.query
            .filter(
                SupplierStatementLineComponent
                .statement_line_id == line.id
            )
            .delete(
                synchronize_session=False
            )
        )

        db.session.commit()

        flash(
            f"Invoice Credit mode selected. "
            f"{deleted_count} Return/Fee split "
            f"component(s) cleared. "
            f"Now match this credit to the invoice.",
            "success",
        )

    except Exception as exc:
        db.session.rollback()

        flash(
            str(exc)
            or "Could not switch to Invoice Credit mode.",
            "danger",
        )

        return redirect(
            url_for(
                "accounting.statement_line_split",
                line_id=line.id,
            )
        )

    return redirect(
        url_for(
            "accounting.statement_credit_invoice_match",
            line_id=line.id,
        )
    )


@accounting_bp.route(
    "/statements/line/<int:line_id>/invoice-match",
    methods=["GET", "POST"],
)
@login_required
def statement_line_invoice_match(
    line_id,
):
    if not _accounting_access_required():
        flash(
            "Access denied",
            "danger",
        )
        return redirect(
            url_for(
                "inventory.wo_list"
            )
        )

    from services.statement_invoice_matching_service import (
        load_page,
        save_components,
    )

    if request.method == "POST":

        try:

            save_components(
                line_id=line_id,
                form=request.form,
                current_user=current_user,
            )

        except Exception as exc:

            flash(
                str(exc),
                "danger",
            )

        return redirect(
            url_for(
                "accounting.statement_line_invoice_match",
                line_id=line_id,
            )
        )

    view = load_page(
        line_id=line_id,
    )

    return render_template(
        "accounting/statement_line_invoice_match.html",
        view=view,
    )




# WCCR_DYNAMIC_INVOICE_MATCH_V1
@accounting_bp.get(
    "/statements/line/<int:line_id>/invoice-candidates"
)
@login_required
def statement_invoice_candidates_live(line_id):
    from decimal import Decimal, InvalidOperation
    from flask import jsonify, abort, request
    from models import SupplierStatementLine
    from services.statement_matching_helper import (
        find_invoice_candidates,
    )
    from services.statement_invoice_matching_service import (
        _used_receipt_lines,
    )

    if not _accounting_access_required():
        abort(403)

    line = SupplierStatementLine.query.get_or_404(
        line_id
    )

    if (line.line_type or "").strip().lower() != "invoice":
        abort(400)

    raw = request.args.get("amount", "").strip()

    if not raw or len(raw) > 20:
        return jsonify({"candidates": []}), 400

    try:
        amount = Decimal(raw)

        if (
            not amount.is_finite()
            or amount <= 0
            or amount > Decimal("10000000")
            or amount != amount.quantize(
                Decimal("0.01")
            )
        ):
            raise ValueError("Invalid amount")

    except (InvalidOperation, ValueError):
        return jsonify({"candidates": []}), 400

    supplier = (
        line.supplier_name
        or line.statement.supplier_name
        or ""
    ).strip()

    if not supplier:
        return jsonify({"candidates": []}), 400

    candidates = find_invoice_candidates(
        supplier_name=supplier,
        amount=float(amount),
        excluded_receipt_lines=_used_receipt_lines(
            line.id
        ),
    )

    result = []

    for candidate in candidates:
        if (
            Decimal(str(candidate.amount))
            .quantize(Decimal("0.01"))
            != amount
        ):
            continue

        result.append({
            "id": candidate.receipt_line.id,
            "amount": candidate.amount,
            "technician": candidate.technician,
            "job": candidate.job,
            "invoice_number": candidate.invoice_number,
            "label": candidate.label,
        })

    response = jsonify({"candidates": result})
    response.headers["Cache-Control"] = "no-store"

    return response


# WCCR_ACCOUNTING_PRINT_V1
@accounting_bp.get("/statements/<int:statement_id>/print/<kind>")
@login_required
def statement_print_detail(statement_id, kind):
    from flask import abort
    from services.statement_matching_service import build_statement_view

    if not _accounting_access_required():
        abort(403)

    kind = (kind or "").strip().lower()
    if kind not in ("credits", "invoices"):
        abort(404)

    view = build_statement_view(statement_id)

    selected = []
    for row in view.rows:
        line = row.statement_line
        line_type = (line.line_type or "").strip().lower()

        if kind == "credits":
            if line_type not in ("credit", "return"):
                continue
            amount = abs(float(line.credit_amount or 0))
            detail = row.technician_job or row.match_label or ""
        else:
            if line_type != "invoice":
                continue
            amount = abs(float(line.invoice_amount or 0))
            detail = row.match_label or row.technician_job or ""

        detail_lines = [
            value.strip()
            for value in str(detail).splitlines()
            if value.strip()
        ]

        selected.append({
            "line": line,
            "amount": round(amount, 2),
            "system_amount": round(
                float(row.system_amount or 0), 2
            ),
            "difference": round(
                float(row.difference or 0), 2
            ),
            "status": str(row.status or "UNMATCHED"),
            "details": detail_lines,
        })

    total = round(
        sum(item["amount"] for item in selected), 2
    )
    system_total = round(
        sum(item["system_amount"] for item in selected), 2
    )
    difference_total = round(
        sum(item["difference"] for item in selected), 2
    )

    return render_template(
        "accounting/statement_print_detail.html",
        view=view,
        kind=kind,
        rows=selected,
        total=total,
        system_total=system_total,
        difference_total=difference_total,
    )

