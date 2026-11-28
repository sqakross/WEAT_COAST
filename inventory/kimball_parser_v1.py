"""WCCR Kimball Appliance Parts Parser V1.

Tax excluded from inventory import.
Extra expenses contain shipping only.
"""

import re
import pandas as pd
from decimal import Decimal
from datetime import datetime

from .supplyhouse_parser_v1 import read_pdf

SUPPLIER = "Kimball Appliance Parts"
LOCATION = "KIMBALL"

MONEY = r"\$[\d,]+\.\d{2}"

HEADER_RX = re.compile(
    r"Kimball\s+Appliance\s+Parts\s+"
    r"Invoice\s+for\s+Order\s*#\s*(\d+)",
    re.I
)

ROW_RX = re.compile(
    r"^\s*(\d+)\s+"
    r"([A-Za-z0-9][A-Za-z0-9._/-]*)\s+"
    r"(.+?)\s+"
    r"(" + MONEY + r")\s+"
    r"(" + MONEY + r")\s*$"
)

def _money(value):
    return Decimal(
        value.replace("$", "").replace(",", "").strip()
    )

def _amount(text, label, required=True):
    matches = re.findall(
        r"(?im)^\s*" + label +
        r"\s+(" + MONEY + r")\s*$",
        text
    )

    if not matches and not required:
        return Decimal("0.00")

    if len(matches) != 1:
        raise ValueError(
            "Kimball missing or ambiguous amount: " + label
        )

    return _money(matches[0])

def is_kimball_text(text):
    return bool(HEADER_RX.search(text))

def is_kimball_pdf(path):
    return is_kimball_text(read_pdf(path))

def parse_kimball_text(text, source_file=""):
    headers = HEADER_RX.findall(text)

    if len(set(headers)) != 1:
        raise ValueError(
            "Kimball invoice missing or ambiguous"
        )

    invoice = headers[0]

    order_matches = re.findall(
        r"(?im)^\s*Order:\s*#?\s*(\d+)",
        text
    )

    if order_matches and any(
        x != invoice for x in order_matches
    ):
        raise ValueError(
            "Kimball order number mismatch"
        )

    date_match = re.search(
        r"Order\s+Date:\s*"
        r"(\d{1,2})(?:st|nd|rd|th)?\s+"
        r"([A-Za-z]+)\s+(\d{4})",
        text,
        re.I
    )

    if not date_match:
        raise ValueError("Kimball order date missing")

    date_raw = " ".join(date_match.groups())

    try:
        invoice_date = datetime.strptime(
            date_raw, "%d %b %Y"
        ).strftime("%m/%d/%Y")
    except ValueError:
        invoice_date = datetime.strptime(
            date_raw, "%d %B %Y"
        ).strftime("%m/%d/%Y")

    subtotal = _amount(text, r"Subtotal")
    shipping = _amount(text, r"Shipping", False)

    # WCCR KIMBALL V1:
    # Tax and supplier Grand Total are not imported.
    # ERP total = merchandise subtotal + shipping.

    table = re.search(
        r"(?ims)^\s*Qty\s+Code/SKU\s+"
        r"Product\s+Name\s+Price\s+Total\s*$"
        r"(.*?)"
        r"^\s*Subtotal\s+",
        text
    )

    if not table:
        raise ValueError("Kimball item table missing")

    records = []
    calculated = Decimal("0.00")
    seen = set()

    for raw in table.group(1).splitlines():
        line = raw.strip()

        if not line:
            continue

        match = ROW_RX.fullmatch(line)

        if not match:
            raise ValueError(
                "Unrecognized Kimball item row: " + line
            )

        qty_raw, pn, description, price, total = (
            match.groups()
        )

        qty = int(qty_raw)
        pn = pn.upper()
        base = _money(price)
        line_total = _money(total)

        if qty <= 0:
            raise ValueError(
                "Kimball invalid quantity"
            )

        if base * qty != line_total:
            raise ValueError(
                "Kimball line total mismatch: " + pn
            )

        if pn in seen:
            raise ValueError(
                "Repeated Kimball SKU requires review: "
                + pn
            )

        seen.add(pn)

        description = re.sub(
            r"^" + re.escape(pn) + r"\s+",
            "",
            description.strip(),
            count=1,
            flags=re.I
        )

        if not description:
            raise ValueError(
                "Kimball description missing: " + pn
            )

        calculated += line_total

        records.append({
            "part_number": pn,
            "part_name": description,
            "quantity": qty,
            "unit_cost_base": float(base),
            "unit_cost": float(base),
            "supplier": SUPPLIER,
            "location": LOCATION,
            "order_no": invoice,
            "invoice_no": invoice,
            "date": invoice_date,
            "source_file": str(source_file),
        })

    if not records:
        raise ValueError(
            "Kimball invoice has no items"
        )

    if calculated != subtotal:
        raise ValueError(
            "Kimball subtotal mismatch"
        )

    return (
        pd.DataFrame(records),
        invoice,
        float(shipping)
    )

def parse_kimball_pdf(path):
    return parse_kimball_text(
        read_pdf(path), str(path)
    )
