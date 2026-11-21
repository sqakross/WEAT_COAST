
"""WCCR Coast invoice PDF parser V1."""
import re
from decimal import Decimal
import pandas as pd

INVOICE_RX = re.compile(
    r"Invoice\s*#\s*:\s*(\d{6,}-\d{2})", re.I
)

ROW_RX = re.compile(
    r"^\s*\d+\s+"
    r"([A-Z0-9][A-Z0-9./-]*)\s+"
    r"(.+?)\s+"
    r"(\d+)\s+(\d+)\s+(\d+)\s+"
    r"(?:each|ea)\s+"
    r"\$?([\d,]+\.\d{2})\s+"
    r"\$?([\d,]+\.\d{2})"
    r"(?:\s+Part(?:\s+Hist)?)?\s*$",
    re.I
)

def is_coast_pdf(path):
    if not str(path).lower().endswith(".pdf"):
        return False
    import fitz
    with fitz.open(path) as doc:
        head = doc[0].get_text() if doc.page_count else ""
    return bool(
        re.search(r"Coast\s+Appliance\s+Parts", head, re.I)
        and INVOICE_RX.search(head)
    )

def parse_coast_text(text, source_file=""):
    invoice_match = INVOICE_RX.search(text)
    if not invoice_match:
        raise ValueError("COAST invoice number missing")

    invoice = invoice_match.group(1)

    def read_amount(label):
        pattern = (
            r"(?im)^\s*" + label +
            r"\s*:\s*\$?([\d,]+\.\d{2})\s*$"
        )
        match = re.search(pattern, text)
        return (
            Decimal(match.group(1).replace(",", ""))
            if match else None
        )

    invoice_total = read_amount(r"INVOICE\s+TOTAL")
    subtotal = read_amount(r"TOTAL")
    freight = read_amount(r"Freight")

    if invoice_total is None:
        raise ValueError("COAST invoice total missing")

    lines = text.splitlines()
    rows = []
    seen = set()
    i = 0

    continuation_rx = re.compile(
        r"^\s{2,}([A-Z0-9][A-Z0-9./-]*)"
        r"(?:\s+(.+?))?"
        r"(?:\s{2,}Hist)?\s*$",
        re.I
    )

    description_rx = re.compile(
        r"^\s{15,}(.+?)(?:\s{2,}Hist)?\s*$",
        re.I
    )

    while i < len(lines):
        match = ROW_RX.match(lines[i])
        if not match:
            i += 1
            continue

        pn, desc, ordered, bo, shipped, price, ext = match.groups()
        ordered, bo, shipped = int(ordered), int(bo), int(shipped)
        price = Decimal(price.replace(",", ""))
        ext = Decimal(ext.replace(",", ""))

        if pn.endswith("-"):
            j = i + 1

            # Allow blank PDF extraction lines.
            while j < len(lines) and not lines[j].strip():
                j += 1

            if j >= len(lines):
                raise ValueError("COAST part continuation missing: " + pn)

            continuation = continuation_rx.match(lines[j])
            if not continuation:
                raise ValueError(
                    "COAST part continuation invalid: " + repr(lines[j])
                )

            pn += continuation.group(1)
            desc = (
                desc.strip() + " " +
                (continuation.group(2) or "").strip()
            )
            i = j

        # Collect description-only continuation lines.
        # Stop at the next invoice row or a non-description line.
        j = i + 1
        while j < len(lines):
            if not lines[j].strip():
                j += 1
                continue

            if ROW_RX.match(lines[j]):
                break

            candidate = lines[j]
            continuation = description_rx.match(candidate)

            if not continuation:
                break

            fragment = continuation.group(1).strip()

            if fragment.lower() in ("hist", "part hist"):
                j += 1
                continue

            if re.search(
                r"invoice|subtotal|freight|total|ship to|bill to",
                fragment, re.I
            ):
                break

            # Only accept a continuation aligned with the
            # description column, never the part-number column.
            if len(candidate) - len(candidate.lstrip()) < 20:
                break

            desc = desc.strip() + " " + fragment
            i = j
            j += 1

        pn = pn.upper()

        if (
            min(ordered, bo, shipped) < 0
            or shipped > ordered
            or bo > ordered
            or shipped + bo > ordered
        ):
            raise ValueError("COAST invalid quantities: " + pn)

        if price < 0 or ext < 0 or price * shipped != ext:
            raise ValueError("COAST extended price mismatch: " + pn)

        if pn in seen:
            raise ValueError("COAST duplicate part: " + pn)
        seen.add(pn)

        if shipped:
            rows.append({
                "part_number": pn,
                "part_name": desc.strip(),
                "quantity": shipped,
                "unit_cost": float(price),
                "supplier": "Coast Appliance Parts",
                "location": "COAST",
                "order_no": invoice,
                "invoice_no": invoice,
                "date": "",
                "source_file": source_file,
            })

        i += 1

    if not rows:
        raise ValueError("COAST no shipped parts recognized")

    calculated = sum(
        Decimal(str(r["unit_cost"])) * r["quantity"]
        for r in rows
    )

    if subtotal is not None and calculated != subtotal:
        raise ValueError("COAST parts subtotal mismatch")

    if freight is None:
        # No freight line: accept only exact reconciliation.
        if calculated != invoice_total:
            raise ValueError(
                "COAST freight unspecified; manual review required"
            )
        freight = Decimal("0.00")

    if calculated + freight != invoice_total:
        raise ValueError("COAST grand total mismatch")

    return pd.DataFrame(rows), invoice, float(freight)

def parse_coast_pdf(path):
    import fitz
    with fitz.open(path) as doc:
        text = "\n".join(
            page.get_text(sort=True) for page in doc
        )
    return parse_coast_text(text, str(path))
