
"""WCCR Reliable Parts PDF metadata parser V1."""
import re
from decimal import Decimal

MONEY = r"\$?([\d,]+\.\d{2})"

def parse_reliable_metadata(path):
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    with pymupdf.open(path) as doc:
        text = "\n".join(
            page.get_text(sort=True) for page in doc
        )

    if not re.search(r"RELIABLE\s+PARTS", text, re.I):
        raise ValueError("Not a Reliable Parts PDF")

    invoice_matches = re.findall(
        r"\bINVOICE\s+COPY\s+(\d{6,})\b",
        text, re.I
    )

    invoice_matches = list(dict.fromkeys(invoice_matches))

    if len(invoice_matches) != 1:
        raise ValueError(
            "Reliable invoice identity missing or ambiguous"
        )

    def amount(label, required=False):
        matches = re.findall(
            rf"(?im)^\s*{label}\s*:\s*{MONEY}\s*$",
            text
        )
        values = {
            Decimal(x.replace(",", ""))
            for x in matches
        }
        if len(values) > 1:
            raise ValueError(
                f"Conflicting Reliable {label} amounts"
            )
        if not values:
            if required:
                raise ValueError(
                    f"Reliable {label} missing"
                )
            return None
        return values.pop()

    subtotal = amount("Order line total", True)
    freight = amount("Freight")
    total = amount("Order total", True)

    if freight is None:
        freight = Decimal("0.00")

    if subtotal < 0 or freight < 0 or total < 0:
        raise ValueError("Negative Reliable amount")

    if subtotal + freight != total:
        raise ValueError(
            "Reliable financial reconciliation failed: "
            f"{subtotal} + {freight} != {total}"
        )

    return {
        "invoice": invoice_matches[0],
        "subtotal": subtotal,
        "freight": freight,
        "total": total,
    }
