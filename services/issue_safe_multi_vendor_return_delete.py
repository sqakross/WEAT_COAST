"""WCCR V3.1 - atomic multi-line VENDOR return deletion."""

import json
from datetime import datetime, timezone
from collections import Counter

from sqlalchemy import text
from extensions import db
from models import (
    IssuedPartRecord,
    IssuedBatch,
    SupplierReturnBatch,
    SupplierReturnItem,
)



# WCCR_LINKED_RETURN_DELETE_V1
def _wccr_verified_return_sources(record, batch):
    raw_invoice = str(record.inv_ref or "").strip()

    if (
        not raw_invoice
        or not raw_invoice.isascii()
        or not raw_invoice.isdigit()
    ):
        return []

    invoice = int(raw_invoice)

    if invoice <= 0:
        return []

    if not record.issue_date:
        return []

    sources = IssuedPartRecord.query.filter_by(
        invoice_number=invoice,
        part_id=record.part_id,
        issued_to=record.issued_to,
    ).all()

    sources = [
        src for src in sources
        if int(src.quantity or 0) > 0
        and src.id < record.id
        and src.issue_date is not None
        and src.issue_date <= record.issue_date
    ]

    if record.source_receipt_line_id is not None:
        sources = [
            src for src in sources
            if src.source_receipt_line_id
            == record.source_receipt_line_id
        ]

    if not sources:
        return []

    for src in sources:
        if src.batch_id is None:
            return []

        original_batch = db.session.get(
            IssuedBatch, src.batch_id
        )

        if original_batch is None:
            return []

        if original_batch.id == batch.id:
            return []

        if original_batch.work_order_id != batch.work_order_id:
            return []

    if sum(
        int(src.quantity or 0)
        for src in sources
    ) < abs(int(record.quantity or 0)):
        return []

    return sources


def safe_delete_multi_vendor_return(invoice_number, actor):
    def reject(message):
        db.session.rollback()
        return False, message

    def snapshot(obj):
        return {
            column.name: getattr(obj, column.name)
            for column in obj.__table__.columns
        }

    try:
        invoice_number = int(invoice_number)
        if invoice_number <= 0:
            return reject("Invalid invoice number.")

        records = (
            IssuedPartRecord.query
            .filter_by(invoice_number=invoice_number)
            .order_by(IssuedPartRecord.id)
            .all()
        )

        if len(records) < 2:
            return reject("Multi-line VENDOR invoice required.")

        record_ids = {r.id for r in records}
        batch_ids = {r.batch_id for r in records}

        if None in batch_ids or len(batch_ids) != 1:
            return reject("Return issue batch identity mismatch.")

        batch = db.session.get(IssuedBatch, next(iter(batch_ids)))

        if (
            batch is None
            or batch.invoice_number != invoice_number
        ):
            return reject("Issue batch mismatch.")

        if any((
            batch.consumed_flag,
            batch.consumed_at,
            batch.consumed_by,
            batch.consumed_note,
            batch.first_confirm_email_sent_at,
        )):
            return reject("Issue batch has protected history.")

        batch_record_ids = {
            r.id
            for r in IssuedPartRecord.query.filter_by(
                batch_id=batch.id
            ).all()
        }

        if batch_record_ids != record_ids:
            return reject("Issue batch contains unrelated records.")

        for r in records:
            if (
                int(r.quantity or 0) >= 0
                or (r.return_to or "").strip().upper() != "VENDOR"
                or not (r.reference_job or "").strip()
                    .upper().startswith("RETURN ")
            ):
                return reject(f"Invalid VENDOR return row {r.id}.")

            if batch.work_order_id is not None:
                if not _wccr_verified_return_sources(r, batch):
                    return reject(
                        f"Original issue ownership mismatch: {r.id}."
                    )

            if r.part is None:
                return reject(f"Missing inventory part for row {r.id}.")

            if any((
                r.consumed_flag,
                r.consumed_at,
                r.consumed_by,
                r.consumed_note,
                r.consumed_job_ref,
                int(r.consumed_qty or 0) != 0,
            )):
                return reject(f"Protected usage history: {r.id}.")

        audit_exists = db.session.execute(text("""
            SELECT 1 FROM sqlite_master
            WHERE type='table'
              AND name='issue_cancellation_audit'
        """)).first()

        if not audit_exists:
            return reject("Cancellation audit table is missing.")

        for r in records:
            old_audits = db.session.execute(text("""
                SELECT original_record_json
                FROM issue_cancellation_audit
                WHERE original_record_id=:rid
            """), {"rid": r.id}).scalars().all()

            for raw in old_audits:
                try:
                    old = json.loads(raw)
                    if not isinstance(old, dict):
                        raise ValueError("Invalid audit JSON")
                except (ValueError, TypeError):
                    return reject("Invalid existing audit history.")

                if (
                    str(old.get("invoice_number"))
                    == str(invoice_number)
                    and str(old.get("issue_date"))
                    == str(r.issue_date)
                    and str(old.get("batch_id"))
                    == str(r.batch_id)
                ):
                    return reject(
                        f"Return row {r.id} already cancelled."
                    )

        supplier_batches = SupplierReturnBatch.query.filter(
            SupplierReturnBatch.source_return_record_id.in_(
                record_ids
            )
        ).all()

        if not supplier_batches:
            return reject("Linked Supplier Returns missing.")

        supplier_ids = {s.id for s in supplier_batches}
        all_items = []

        for s in supplier_batches:
            if (
                (s.source_kind or "").strip().lower()
                != "reports_return"
                or s.source_return_record_id not in record_ids
            ):
                return reject("Unexpected Supplier Return link.")

            if (s.status or "").strip().lower() != "posted":
                return reject("Supplier Return must be posted.")

            if any((
                s.supplier_credit_document,
                s.supplier_credit_date,
                s.reconciled_at,
                s.reconciled_by,
            )):
                return reject(
                    "Supplier credit or reconciliation exists."
                )

            items = SupplierReturnItem.query.filter_by(
                batch_id=s.id
            ).all()

            if not items:
                return reject(f"Supplier batch {s.id} is empty.")

            all_items.extend(items)

        # Each return record must match exactly one supplier item.
        if len(all_items) != len(records):
            return reject("Supplier Return item count mismatch.")

        by_id = {r.id: r for r in records}
        mapped_ids = set()

        for item in all_items:
            rid = item.issued_part_record_id

            if rid not in by_id or rid in mapped_ids:
                return reject("Invalid or duplicate supplier item link.")

            mapped_ids.add(rid)
            record = by_id[rid]

            if (
                (item.part_number or "").strip().upper()
                != (record.part.part_number or "").strip().upper()
            ):
                return reject(f"Supplier part mismatch: {rid}.")

            if int(item.qty_returned or 0) != abs(
                int(record.quantity)
            ):
                return reject(f"Supplier quantity mismatch: {rid}.")

        if mapped_ids != record_ids:
            return reject("Incomplete Supplier Return linkage.")

        other_items = SupplierReturnItem.query.filter(
            SupplierReturnItem.issued_part_record_id.in_(
                record_ids
            )
        ).all()

        if {i.id for i in other_items} != {
            i.id for i in all_items
        }:
            return reject("External Supplier Return dependency.")

        stock_before = {
            r.part_id: int(r.part.quantity or 0)
            for r in records
        }

        supplier_snapshots = {
            s.id: snapshot(s) for s in supplier_batches
        }
        item_snapshots = {
            i.id: snapshot(i) for i in all_items
        }

        now = datetime.now(timezone.utc).isoformat()

        for record in records:
            data = snapshot(record)
            data["_wccr_work_order_id"] = batch.work_order_id

            linked_items = [
                i for i in all_items
                if i.issued_part_record_id == record.id
            ]

            linked_supplier_ids = {
                i.batch_id for i in linked_items
            }

            data["_wccr_v3_supplier_batches"] = [
                supplier_snapshots[sid]
                for sid in sorted(linked_supplier_ids)
            ]
            data["_wccr_v3_supplier_items"] = [
                item_snapshots[i.id]
                for i in linked_items
            ]

            before = stock_before[record.part_id]

            db.session.execute(text("""
                INSERT INTO issue_cancellation_audit (
                    original_record_id,
                    invoice_number,
                    part_id,
                    quantity,
                    original_record_json,
                    canceled_by,
                    canceled_at,
                    stock_before,
                    stock_after,
                    reason
                ) VALUES (
                    :rid, :invoice, :part, :qty,
                    :snapshot, :actor, :at,
                    :before, :after, :reason
                )
            """), {
                "rid": record.id,
                "invoice": invoice_number,
                "part": record.part_id,
                "qty": int(record.quantity),
                "snapshot": json.dumps(
                    data, ensure_ascii=False, default=str
                ),
                "actor": str(actor),
                "at": now,
                "before": before,
                "after": before,
                "reason": (
                    "WCCR V3.1 - Atomic multi-line "
                    "VENDOR return cancellation"
                ),
            })

        db.session.flush()

        for item in all_items:
            db.session.delete(item)
        db.session.flush()

        for supplier in supplier_batches:
            db.session.delete(supplier)
        db.session.flush()

        for record in records:
            db.session.delete(record)
        db.session.flush()

        db.session.delete(batch)
        db.session.flush()

        for part_id, before in stock_before.items():
            actual = db.session.execute(text("""
                SELECT quantity
                FROM part
                WHERE id=:part_id
            """), {"part_id": part_id}).scalar_one()

            if int(actual) != before:
                raise RuntimeError(
                    "Inventory quantity changed unexpectedly."
                )

        db.session.commit()

        return True, (
            f"VENDOR return #{invoice_number} deleted. "
            f"Lines: {len(records)}. "
            f"Supplier batches: {len(supplier_batches)}. "
            "Inventory unchanged. Audit saved."
        )

    except Exception as exc:
        db.session.rollback()
        return False, (
            "Safe multi-line VENDOR delete failed: "
            + type(exc).__name__
            + ": "
            + str(exc)[:200]
        )
