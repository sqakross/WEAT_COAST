
"""WCCR SupplyHouse invoice PDF parser V1."""
import re
from decimal import Decimal
from pathlib import Path

import fitz
import pandas as pd

MONEY = r"\$?\s*([\d,]+\.\d{2})"
INVOICE_RX = re.compile(
    r"\bInvoice\s*#\s*:\s*(\d+-INV\d+)\b", re.I
)
ROW_RX = re.compile(
    r"^([A-Z0-9][A-Z0-9./-]*)\s+(.+?)\s+"
    r"\$?\s*([\d,]+\.\d{2})\s+"
    r"(\d+)\s+\$?\s*([\d,]+\.\d{2})$",
    re.I
)

def read_pdf(path):
    with fitz.open(str(path)) as doc:
        if not doc.page_count:
            raise ValueError("Empty SupplyHouse PDF")
        return "\n".join(
            page.get_text(sort=True) for page in doc
        )

def is_supplyhouse_pdf(path):
    if Path(path).suffix.lower() != ".pdf":
        return False
    try:
        text = read_pdf(path)
        return bool(
            re.search(r"SupplyHouse\.com", text, re.I)
            and INVOICE_RX.search(text)
        )
    except Exception:
        return False

def parse_supplyhouse_text(text, source_file=""):
    if not re.search(r"SupplyHouse\.com", text, re.I):
        raise ValueError("Not a SupplyHouse document")

    invoices = set(INVOICE_RX.findall(text))
    if len(invoices) != 1:
        raise ValueError(
            "SupplyHouse invoice missing or ambiguous"
        )
    invoice = next(iter(invoices))

    order_match = re.search(
        r"\bORDER\s*#\s*:\s*(\d+)", text, re.I
    )
    order = order_match.group(1) if order_match else invoice

    def amount(label, required=False):
        matches = re.findall(
            rf"(?im)^\s*{label}\s*:?\s*{MONEY}\s*$",
            text
        )
        values = {
            Decimal(v.replace(",", "")) for v in matches
        }
        if len(values) > 1:
            raise ValueError(
                "Conflicting SupplyHouse amount: " + label
            )
        if not values:
            if required:
                raise ValueError(
                    "Missing SupplyHouse amount: " + label
                )
            return None
        return values.pop()

    subtotal = amount(r"Items\s+Sub\s*Total", True)

    # Match the invoice's grand total, not Total Payments.
    total = amount(r"Total", True)

    if subtotal < 0 or total < 0:
        raise ValueError("Negative SupplyHouse total")

    lines = [
        re.sub(r"\s+", " ", x).strip()
        for x in text.splitlines()
        if x.strip()
    ]

    rows = []
    seen = set()

    for line in lines:
        m = ROW_RX.match(line)
        if not m:
            continue

        pn, desc, price, qty, extended = m.groups()
        pn = pn.upper()
        unit = Decimal(price.replace(",", ""))
        ext = Decimal(extended.replace(",", ""))
        quantity = int(qty)

        if quantity <= 0 or unit < 0:
            raise ValueError("Invalid quantity or price: " + pn)

        if unit * quantity != ext:
            raise ValueError(
                "SupplyHouse line total mismatch: " + pn
            )

        if pn in seen:
            raise ValueError(
                "Duplicate SupplyHouse part: " + pn
            )
        seen.add(pn)

        rows.append({
            "part_number": pn,
            "part_name": desc.strip(),
            "quantity": quantity,
            "unit_cost_base": float(unit),
            "unit_cost": float(unit),
            "supplier": "SupplyHouse.com",
            "location": "SUPPLYHOUSE",
            "order_no": order,
            "invoice_no": invoice,
            "date": "",
            "source_file": str(source_file),
        })

    if not rows:
        raise ValueError(
            "SupplyHouse item rows not recognized"
        )

    calculated = sum(
        Decimal(str(r["unit_cost_base"])) * r["quantity"]
        for r in rows
    )

    if calculated != subtotal:
        raise ValueError(
            f"SupplyHouse subtotal mismatch: "
            f"{calculated} != {subtotal}"
        )

    extra = total - subtotal
    if extra < 0:
        raise ValueError(
            "SupplyHouse discount requires manual review"
        )

    # Only known charges may be distributed automatically.
    shipping = amount(
        r"(?:Shipping|Freight|Delivery)", False
    )
    tax = amount(
        r"(?:Sales\s+Tax|Estimated\s+Tax|Tax)", False
    )
    handling = amount(r"Handling", False)

    charges = [x for x in (shipping, tax, handling) if x is not None]
    if any(x < 0 for x in charges):
        raise ValueError("Negative SupplyHouse charge")

    if tax is not None and tax != 0:
        raise ValueError(
            "Nonzero SupplyHouse tax requires manual review"
        )

    if extra != sum(charges, Decimal("0.00")):
        raise ValueError(
            "SupplyHouse extra charges require manual review"
        )

    return pd.DataFrame(rows), invoice, float(extra)

def parse_supplyhouse_pdf(path):
    return parse_supplyhouse_text(
        read_pdf(path), str(path)
    )


# WCCR SUPPLYHOUSE MULTI-INVOICE V2

def parse_supplyhouse_multi_text(text, source_file=""):
    if not re.search(r"SupplyHouse\.com", text, re.I):
        raise ValueError("Not a SupplyHouse document")

    matches = list(INVOICE_RX.finditer(text))

    if not matches:
        raise ValueError("SupplyHouse invoice missing")

    invoices = [m.group(1).upper() for m in matches]

    if len(invoices) == 1:
        return [parse_supplyhouse_text(text, source_file)]

    if len(invoices) != len(set(invoices)):
        raise ValueError(
            "Repeated SupplyHouse invoice sections require review"
        )

    header = text[:matches[0].start()]
    results = []

    for index, match in enumerate(matches):
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        section = text[match.start():end]

        # Remove payment history, not invoice totals.
        section = re.split(
            r"(?im)^\s*DATE\s+PAYMENT\s+METHOD\b",
            section,
            maxsplit=1
        )[0]

        df, invoice, extra = parse_supplyhouse_text(
            header + "\n" + section,
            source_file
        )

        if invoice.upper() != invoices[index]:
            raise ValueError("SupplyHouse invoice identity mismatch")

        results.append((df, invoice, extra))

    return results


def parse_supplyhouse_multi_pdf(path):
    return parse_supplyhouse_multi_text(
        read_pdf(path), str(path)
    )
