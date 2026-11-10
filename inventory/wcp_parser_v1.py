"""WCCR West Coast Parts Distributing parser V1.3."""
import re
from decimal import Decimal
from datetime import datetime
import fitz
import pandas as pd

ROW = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+"
    r"([A-Z0-9][A-Z0-9./-]*)\s+(.+?)\s+"
    r"([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s*$",
    re.I
)

def is_wcp_pdf(path):
    if not str(path).lower().endswith(".pdf"):
        return False
    with fitz.open(path) as doc:
        if not doc.page_count:
            return False
        text = doc[0].get_text()
    return bool(
        re.search(r"wcpdistributing\.com", text, re.I)
        and re.search(r"Invoice\s+Number", text, re.I)
    )

def parse_wcp_pdf(path):
    with fitz.open(path) as doc:
        raw = "\n".join(p.get_text() for p in doc)
        sorted_text = "\n".join(p.get_text(sort=True) for p in doc)
        pages = list(doc)

        m = re.search(
            r"(?im)^\s*Invoice\s+Number\s*$\s*(\d{4,})\b",
            raw
        )
        if not m:
            raise ValueError("WCP invoice number not found")
        invoice = m.group(1)

        # Read totals by PDF coordinates, not text order.
        amounts = {}
        labels = ("Sub Total", "Tax", "Shipping", "Total")
        for page in pages:
            words = page.get_text("words")
            for label in labels:
                if label in amounts:
                    continue
                for w in words:
                    if w[4].lower() != label.split()[0].lower():
                        continue

                    # WCCR_WCP_V14_TOTAL_FIX
                    # Ignore 'Total' when it belongs to 'Sub Total'.
                    if label == "Total":
                        is_subtotal = any(
                            x[4].lower() == "sub"
                            and abs(x[1] - w[1]) < 5
                            and 0 <= w[0] - x[2] < 15
                            for x in words
                        )
                        if is_subtotal:
                            continue
                    if label == "Sub Total":
                        next_words = [
                            x for x in words
                            if abs(x[1]-w[1]) < 5
                            and x[0] > w[2]
                            and x[0] < w[2]+65
                            and x[4].lower() == "total"
                        ]
                        if not next_words:
                            continue
                        label_end = next_words[0][2]
                    else:
                        label_end = w[2]

                    same_row = [
                        x for x in words
                        if abs(x[1]-w[1]) < 5
                        and x[0] > label_end
                        and x[0] < label_end+170
                    ]
                    for x in sorted(same_row, key=lambda z:z[0]):
                        mm = re.match(
                            r"^\$?([\d,]+\.\d{2})(?!\d)", x[4]
                        )
                        if mm:
                            amounts[label] = Decimal(
                                mm.group(1).replace(",", "")
                            )
                            break
                    if label in amounts:
                        break

    missing = [x for x in labels if x not in amounts]
    if missing:
        raise ValueError("WCP totals missing: " + ", ".join(missing))

    subtotal = amounts["Sub Total"]
    tax = amounts["Tax"]
    shipping = amounts["Shipping"]
    total = amounts["Total"]

    if subtotal + tax + shipping != total:
        raise ValueError("WCP totals do not reconcile")
    if tax != 0:
        raise ValueError("WCP nonzero tax requires manual review")

    dm = re.search(
        r"(?s)Invoice\s+Date.*?(\d{1,2}/\d{1,2}/\d{4})",
        sorted_text
    )
    date = (
        datetime.strptime(dm.group(1), "%m/%d/%Y").date().isoformat()
        if dm else ""
    )

    rows = []
    seen = set()
    for line in sorted_text.splitlines():
        match = ROW.match(line)
        if not match:
            continue
        shipped, bo, pn, desc, unit, ext = match.groups()
        shipped, bo = int(shipped), int(bo)
        unit = Decimal(unit.replace(",", ""))
        ext = Decimal(ext.replace(",", ""))

        if shipped < 0 or bo < 0 or unit < 0 or ext < 0:
            raise ValueError("WCP invalid quantity or price: " + pn)
        if unit * shipped != ext:
            raise ValueError("WCP line total mismatch: " + pn)
        if pn.upper() in seen:
            raise ValueError("WCP duplicate part: " + pn)
        seen.add(pn.upper())

        if shipped == 0:
            continue
        rows.append({
            "part_number": pn.upper(),
            "part_name": desc.strip(),
            "quantity": shipped,
            "unit_cost": float(unit),
            "unit_cost_base": float(unit),
            "supplier": "West Coast Parts Distributing",
            "location": "WCP",
            "order_no": invoice,
            "invoice_no": invoice,
            "date": date,
            "source_file": str(path),
        })

    if not rows:
        raise ValueError("WCP no shipped parts recognized")

    calculated = sum(
        Decimal(str(r["unit_cost"])) * r["quantity"]
        for r in rows
    )
    if calculated != subtotal:
        raise ValueError("WCP subtotal mismatch")

    return pd.DataFrame(rows), invoice, float(shipping)
