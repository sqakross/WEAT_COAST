
"""WCCR Marcone invoice metadata parser V1."""
import re
from decimal import Decimal

MONEY = r"(-?\$?[\d,]+\.\d{2})"

def parse_marcone_metadata(path):
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    with pymupdf.open(path) as doc:
        text = "\n".join(page.get_text(sort=True) for page in doc)

    if not re.search(r"Marcone\s+(Supply|Appliance Parts)", text, re.I):
        raise ValueError("Not a Marcone PDF")

    invoice_matches = set(re.findall(
        r"(?im)^\s*Invoice:\s*(\d{6,})\b",
        text
    ))
    if len(invoice_matches) != 1:
        raise ValueError("Marcone invoice missing or ambiguous")

    def amount(label, required=True):
        matches = re.findall(
            rf"(?im)^\s*{label}\s*:\s*{MONEY}\s*$",
            text
        )
        values = {
            Decimal(x.replace("$", "").replace(",", ""))
            for x in matches
        }
        if len(values) > 1:
            raise ValueError(f"Conflicting Marcone {label}")
        if not values:
            if required:
                raise ValueError(f"Missing Marcone {label}")
            return Decimal("0.00")
        return values.pop()

    subtotal = amount("SubTotal")
    tax = amount("Sales Tax")
    delivery = amount("Delivery")
    handling = amount("Handling")
    cod = amount(r"C\.O\.D\.\s*Fee")
    total = amount("Invoice Total")

    if any(x < 0 for x in (
        subtotal, tax, delivery, handling, cod, total
    )):
        raise ValueError("Negative Marcone financial value")

    expected = subtotal + tax + delivery + handling + cod

    if expected != total:
        raise ValueError(
            f"Marcone reconciliation failed: "
            f"{expected} != {total}"
        )

    if tax != 0 or cod != 0:
        raise ValueError(
            "Marcone Sales Tax or C.O.D. Fee requires manual review"
        )

    return {
        "invoice": next(iter(invoice_matches)),
        "subtotal": subtotal,
        "delivery": delivery,
        "handling": handling,
        "tax": tax,
        "cod": cod,
        "total": total,
        "extra": delivery + handling,
    }
