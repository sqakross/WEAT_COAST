
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import fitz
import pandas as pd

CENT = Decimal("0.01")

def money(value):
    return Decimal(
        str(value).replace(",", "").replace("$", "").strip()
    ).quantize(CENT, rounding=ROUND_HALF_UP)

def read_pdf(path):
    with fitz.open(str(path)) as doc:
        if not doc.page_count:
            raise ValueError("Empty Miele PDF")
        return "\n".join(
            page.get_text(sort=True) for page in doc
        )

def is_miele_pdf(path):
    if Path(path).suffix.lower() != ".pdf":
        return False
    try:
        with fitz.open(str(path)) as doc:
            text = "\n".join(
                doc[i].get_text(sort=True)
                for i in range(min(2, len(doc)))
            )
        return (
            bool(re.search(r"\bMiele\b", text, re.I))
            and bool(re.search(
                r"\b(?:Invoice|Document No\.)\b",
                text, re.I
            ))
        )
    except Exception:
        return False

def parse_miele_text(text, source_file=""):
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not re.search(r"\bMiele\b", text, re.I):
        raise ValueError("Not a Miele document")

    # Miele header:
    # Customer Number Document No. Date
    # <customer> <invoice> <date> <customer name>
    invoice = None

    for i, line in enumerate(lines):
        if (
            "Customer Number" in line
            and re.search(r"Document\s+No\.?", line, re.I)
        ):
            for candidate in lines[i+1:i+4]:
                date = re.search(
                    r"\b\d{1,2}/\d{1,2}/\d{4}\b",
                    candidate
                )
                if not date:
                    continue

                before_date = candidate[:date.start()]
                numbers = re.findall(
                    r"\b\d{8,12}\b", before_date
                )

                if len(numbers) >= 2:
                    invoice = numbers[-1]
                    break

                # Also support a document number alone
                # immediately before the date.
                if len(numbers) == 1:
                    invoice = numbers[0]
                    break
            break

    if not invoice:
        raise ValueError(
            "Miele Document No. not recognized"
        )

    def field(label, required=True):
        values = []
        pattern = re.compile(
            label + r"\s*:?\s*(?:USD\s*)?"
            r"\$?\s*([\d,]+\.\d{2})\s*$",
            re.I
        )
        for line in lines:
            m = pattern.search(line)
            if m:
                values.append(money(m.group(1)))

        if not values:
            if required:
                raise ValueError(
                    "Miele amount not recognized: " + label
                )
            return Decimal("0.00")

        if len(set(values)) != 1:
            raise ValueError(
                "Conflicting Miele totals: " + label
            )
        return values[0]

    subtotal = field(
        r"Subtotal\s+excl\.?\s+tax(?:es)?"
    )
    freight = field(
        r"(?:Additional\s+)?Transport\s+Fee",
        required=False
    )
    tax = field(
        r"(?:Estimated\s+)?(?:Sales\s+)?Tax",
        required=False
    )
    total = field(
        r"(?:Total\s+amount|Invoice\s+Total)"
    )

    if tax != 0:
        raise ValueError(
            "Nonzero Miele tax requires manual review"
        )

    # Item line:
    # 5274752 Combi-dispenser 120V 60HZ 239.00
    item_pattern = re.compile(
        r"^(\d{6,12})\s+(.+?)\s+"
        r"([\d,]+\.\d{2})$"
    )

    # Discount line:
    # On Invoice Discounts 5 % from 239.00
    # 11.95 - 227.05 1 227.05
    discount_pattern = re.compile(
        r"On\s+Invoice\s+Discounts?\s+"
        r"([\d.]+)\s*%\s+from\s+"
        r"([\d,]+\.\d{2})\s+"
        r"([\d,]+\.\d{2})\s*-\s+"
        r"([\d,]+\.\d{2})\s+"
        r"(\d+)\s+"
        r"([\d,]+\.\d{2})",
        re.I
    )

    rows = []
    seen_item_indices = set()

    for i, line in enumerate(lines):
        match = item_pattern.match(line)
        if not match:
            continue

        part, description, original_text = match.groups()
        original = money(original_text)

        # Ignore numeric headings/other lines unless
        # a valid adjacent discount line follows.
        discount = None

        for j in range(i+1, min(i+6, len(lines))):
            if re.match(r"^\d{6,12}\s+", lines[j]):
                break
            d = discount_pattern.search(lines[j])
            if d:
                discount = d
                break

        if not discount:
            continue

        rate_text, base_text, discount_text, net_text, qty_text, extended_text = (
            discount.groups()
        )

        rate = Decimal(rate_text)
        base = money(base_text)
        discount_amount = money(discount_text)
        net = money(net_text)
        qty = int(qty_text)
        extended = money(extended_text)

        if not 0 <= rate <= 100 or qty <= 0:
            raise ValueError(
                "Invalid Miele discount or quantity"
            )

        expected_discount = (
            original * rate / Decimal("100")
        ).quantize(CENT, rounding=ROUND_HALF_UP)

        if base != original:
            raise ValueError(
                f"Original price mismatch: {part}"
            )

        if expected_discount != discount_amount:
            raise ValueError(
                f"Discount mismatch: {part}"
            )

        if original - discount_amount != net:
            raise ValueError(
                f"Net price mismatch: {part}"
            )

        if net * qty != extended:
            raise ValueError(
                f"Extended price mismatch: {part}"
            )

        if i in seen_item_indices:
            raise ValueError("Duplicate item extraction")

        seen_item_indices.add(i)

        rows.append({
            "part_number": part,
            "part_name": description,
            "quantity": qty,
            "unit_cost_base": float(net),
            "unit_cost": float(net),
            "supplier": "Miele",
            "location": "MIELE",
            "order_no": invoice,
            "invoice_no": invoice,
            "date": "",
            "source_file": str(source_file)
        })

    if not rows:
        raise ValueError(
            "Miele item rows not recognized"
        )

    calculated = sum(
        money(r["unit_cost_base"]) * r["quantity"]
        for r in rows
    )

    if calculated != subtotal:
        raise ValueError(
            f"Subtotal mismatch: {calculated} != {subtotal}"
        )

    if subtotal + freight + tax != total:
        raise ValueError(
            "Invoice total reconciliation failed"
        )

    return pd.DataFrame(rows), invoice, float(freight)

def parse_miele_pdf(path):
    return parse_miele_text(
        read_pdf(path), str(path)
    )
