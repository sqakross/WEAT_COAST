
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import fitz
import pandas as pd


MONEY = Decimal("0.01")


def money(value):
    return Decimal(
        str(value).replace(",", "").replace("$", "").strip()
    ).quantize(MONEY, rounding=ROUND_HALF_UP)


def read_pdf(path):
    with fitz.open(str(path)) as doc:
        if not doc.page_count:
            raise ValueError("Empty Miele PDF")
        return "\n".join(page.get_text(sort=True) for page in doc)


def is_miele_pdf(path):
    if Path(path).suffix.lower() != ".pdf":
        return False
    try:
        with fitz.open(str(path)) as doc:
            text = "\n".join(
                doc[i].get_text() for i in range(min(2, doc.page_count))
            )
        return bool(re.search(
            r"\bMiele\b", text, re.IGNORECASE
        )) and bool(re.search(
            r"\b(?:Invoice|Transport Fee|Customer Number)\b",
            text, re.IGNORECASE
        ))
    except Exception:
        return False


def extract_value(text, patterns, name, required=True):
    for pattern in patterns:
        matches = re.findall(
            pattern, text, flags=re.IGNORECASE | re.MULTILINE
        )
        if matches:
            return money(matches[-1])
    if required:
        raise ValueError(f"Miele {name} not recognized")
    return None


def parse_miele_text(text, source_file=""):
    if not re.search(r"\bMiele\b", text, re.I):
        raise ValueError("Not a Miele document")

    invoice_match = re.search(
        r"\bInvoice\s*(?:No\.?|Number|#)?\s*:?\s*(\d{8,12})\b",
        text, re.I
    )
    if not invoice_match:
        raise ValueError("Miele invoice number not recognized")

    invoice = invoice_match.group(1)

    freight = extract_value(text, [
        r"(?:Additional\s+)?Transport\s+Fee\s*:?\s*\$?\s*([\d,]+\.\d{2})",
    ], "transport fee", required=False)

    if freight is None:
        freight = Decimal("0.00")

    total = extract_value(text, [
        r"\bInvoice\s+Total\s*:?\s*\$?\s*([\d,]+\.\d{2})",
        r"\bTotal\s+Amount\s*:?\s*\$?\s*([\d,]+\.\d{2})",
    ], "invoice total")

    subtotal = extract_value(text, [
        r"\bSubtotal\s*(?:excl\.?\s*(?:tax|taxes))?\s*:?\s*\$?\s*([\d,]+\.\d{2})",
    ], "subtotal")

    tax = extract_value(text, [
        r"\b(?:Estimated\s+)?(?:Sales\s+)?Tax\s*:?\s*\$?\s*([\d,]+\.\d{2})",
    ], "tax", required=False)

    if tax is None:
        tax = Decimal("0.00")

    if tax != 0:
        raise ValueError(
            "Miele invoice has nonzero tax; manual review required"
        )

    lines = [
        line.strip() for line in text.splitlines()
        if line.strip()
    ]

    rows = []

    # Recognizes one-line item layout. Unknown layouts fail safely.
    item_pattern = re.compile(
        r"^(\d{6,12})\s+(.+?)\s+(\d+)\s+"
        r"([\d,]+\.\d{2})\s+([\d,]+\.\d{2})$"
    )

    for index, line in enumerate(lines):
        match = item_pattern.match(line)
        if not match:
            continue

        part, description, qty_text, price_text, extended_text = (
            match.groups()
        )

        quantity = int(qty_text)
        original = money(price_text)
        extended = money(extended_text)

        if quantity <= 0:
            raise ValueError("Invalid Miele quantity")

        if original * quantity != extended:
            raise ValueError(
                f"Miele extended price mismatch for {part}"
            )

        net = original

        for following in lines[index + 1:index + 5]:
            discount = re.search(
                r"On\s+Invoice\s+Discounts?\s+"
                r"([\d.]+)\s*%\s+from\s+"
                r"([\d,]+\.\d{2})",
                following, re.I
            )
            if discount:
                percent = Decimal(discount.group(1))
                base = money(discount.group(2))

                if base != original:
                    raise ValueError(
                        f"Miele discount mismatch for {part}"
                    )
                if not 0 <= percent <= 100:
                    raise ValueError("Invalid Miele discount")

                discount_value = (
                    original * percent / Decimal("100")
                ).quantize(MONEY, rounding=ROUND_HALF_UP)

                net = original - discount_value
                break

        rows.append({
            "part_number": part,
            "part_name": description,
            "quantity": quantity,
            "unit_cost": float(net),
            "unit_cost_base": float(net),
            "supplier": "Miele",
            "location": "MIELE",
            "order_no": invoice,
            "invoice_no": invoice,
            "date": "",
            "source_file": str(source_file),
        })

    if not rows:
        raise ValueError(
            "Miele item layout not recognized; import blocked"
        )

    calculated = sum(
        money(row["unit_cost_base"]) * row["quantity"]
        for row in rows
    )

    if calculated != subtotal:
        raise ValueError(
            f"Miele subtotal mismatch: "
            f"items={calculated}, invoice={subtotal}"
        )

    if subtotal + freight + tax != total:
        raise ValueError(
            f"Miele grand total mismatch: "
            f"calculated={subtotal + freight + tax}, "
            f"invoice={total}"
        )

    return pd.DataFrame(rows), invoice, float(freight)


def parse_miele_pdf(path):
    return parse_miele_text(read_pdf(path), str(path))
