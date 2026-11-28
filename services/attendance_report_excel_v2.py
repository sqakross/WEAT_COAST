from io import BytesIO
from datetime import date

from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side,
)
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins


DURATION_FORMAT = "[h]:mm:ss"

FIELDS = (
    ("Shift", "shift_seconds"),
    ("Recorded Lunch", "recorded_lunch_seconds"),
    ("Auto Lunch Est.", "auto_lunch_seconds"),
    ("Break", "break_seconds"),
    ("Recorded Worked", "recorded_worked_seconds"),
    ("Worked Estimate", "worked_seconds"),
    ("Regular", "regular_seconds"),
    ("OT 1.5X", "overtime_seconds"),
    ("DT 2X", "double_time_seconds"),
)

NAVY = "24364B"
LIGHT = "EDF2F7"
WHITE = "FFFFFF"
BORDER = "CDD5DF"
AMBER = "FFF0D6"


def _text(cell, value):
    cell.value = "" if value is None else str(value)
    cell.data_type = "s"


def _duration(cell, seconds):
    if seconds is None:
        cell.value = None
    else:
        if type(seconds) is not int or seconds < 0:
            raise ValueError("Invalid report duration")

        cell.value = seconds / 86400

    cell.number_format = DURATION_FORMAT
    cell.alignment = Alignment(horizontal="right")


def _header(ws, headers, row=5):
    for col, label in enumerate(headers, 1):
        cell = ws.cell(row, col)
        _text(cell, label)
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.font = Font(
            name="Calibri",
            bold=True,
            color=WHITE,
            size=10,
        )
        cell.alignment = Alignment(
            vertical="center",
            wrap_text=True,
        )

    ws.row_dimensions[row].height = 42


def _setup(ws, title, report, generated_at, headers, widths):
    count = len(headers)

    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 100

    ws.merge_cells(
        start_row=1,
        start_column=1,
        end_row=1,
        end_column=count,
    )

    _text(ws.cell(1, 1), title)

    ws.cell(1, 1).font = Font(
        name="Calibri",
        size=19,
        bold=True,
        color=WHITE,
    )

    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor=NAVY)

    ws.row_dimensions[1].height = 34

    metadata = (
        "Period: " + report["from"] + " to " + report["to"],
        "Generated: " + str(generated_at),
        "Preliminary attendance calculation - not payroll approval",
    )

    for index, value in enumerate(metadata, 2):
        ws.merge_cells(
            start_row=index,
            start_column=1,
            end_row=index,
            end_column=count,
        )
        _text(ws.cell(index, 1), value)

        ws.cell(index, 1).font = Font(
            name="Calibri",
            size=10,
            color="526070",
        )

    _header(ws, headers)

    for index, width in enumerate(widths, 1):
        ws.column_dimensions[
            get_column_letter(index)
        ].width = width

    ws.freeze_panes = "C6"

    ws.sheet_properties.pageSetUpPr.fitToPage = True

    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_LETTER
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    ws.page_margins = PageMargins(
        left=0.25,
        right=0.25,
        top=0.4,
        bottom=0.4,
        header=0.15,
        footer=0.15,
    )

    ws.print_title_rows = "1:5"

    ws.oddFooter.center.text = "WCCR Attendance Report"
    ws.oddFooter.right.text = "Page &P of &N"


def _style_row(ws, row, count, warning=False, total=False):
    for col in range(1, count + 1):
        cell = ws.cell(row, col)

        color = (
            NAVY if total else
            AMBER if warning else
            LIGHT if row % 2 == 0 else WHITE
        )

        cell.fill = PatternFill("solid", fgColor=color)

        cell.font = Font(
            name="Calibri",
            size=10,
            bold=total,
            color=WHITE if total else NAVY,
        )

        cell.border = Border(
            bottom=Side(
                style="thin",
                color=BORDER,
            )
        )

        cell.alignment = Alignment(
            vertical="center",
            horizontal=(
                "right"
                if cell.number_format == DURATION_FORMAT
                else "left"
            ),
            wrap_text=True,
        )

    ws.row_dimensions[row].height = (
        30 if warning else 23
    )



# WCCR_REPORT_DECIMAL_HOURS_V82
DECIMAL_FIELDS_V82 = (
    ("Worked Estimate", "worked_seconds"),
    ("Regular", "regular_seconds"),
    ("OT 1.5X", "overtime_seconds"),
    ("DT 2X", "double_time_seconds"),
    ("Lunch Estimate", "lunch_seconds"),
)


def _decimal_value_v82(cell, seconds):
    if seconds is None:
        cell.value = None
    else:
        if type(seconds) is not int or seconds < 0:
            raise ValueError("Invalid decimal duration")
        cell.value = seconds / 3600

    cell.number_format = "0.00"
    cell.alignment = Alignment(
        horizontal="right",
        vertical="center",
    )


def _overtime_color_v82(cell, key, total=False):
    if key not in ("overtime_seconds", "double_time_seconds"):
        return

    is_ot = key == "overtime_seconds"

    cell.fill = PatternFill(
        "solid",
        fgColor="FFF0D6" if is_ot else "FCE4E4",
    )

    cell.font = Font(
        name="Calibri",
        size=10,
        bold=True,
        color="9A5700" if is_ot else "A51D25",
    )


def _enhance_report_v82(summary, daily, report):
    # Preserve existing duration tables and filters.
    for row, item in enumerate(report["employees"], 6):
        for col, (_, key) in enumerate(FIELDS, 4):
            _overtime_color_v82(summary.cell(row, col), key)

    grand_row = 6 + len(report["employees"])

    for col, (_, key) in enumerate(FIELDS, 4):
        _overtime_color_v82(
            summary.cell(grand_row, col),
            key,
            total=True,
        )

    for row, item in enumerate(report["daily"], 6):
        for col, (_, key) in enumerate(FIELDS, 6):
            _overtime_color_v82(daily.cell(row, col), key)

    # Separate numeric decimal-hours summary.
    title_row = grand_row + 3
    header_row = title_row + 2

    summary.merge_cells(
        start_row=title_row,
        start_column=1,
        end_row=title_row,
        end_column=6,
    )

    title = summary.cell(title_row, 1)
    _text(title, "DECIMAL HOURS | 60 minutes = 1.00 hour")
    title.font = Font(
        name="Calibri",
        size=14,
        bold=True,
        color=WHITE,
    )

    for col in range(1, 7):
        summary.cell(title_row, col).fill = PatternFill(
            "solid", fgColor=NAVY
        )

    summary.row_dimensions[title_row].height = 28

    summary.merge_cells(
        start_row=title_row + 1,
        start_column=1,
        end_row=title_row + 1,
        end_column=6,
    )

    _text(
        summary.cell(title_row + 1, 1),
        "Preliminary estimates. Full precision retained.",
    )

    _header(
        summary,
        ["Employee"] + [
            label for label, key in DECIMAL_FIELDS_V82
        ],
        row=header_row,
    )

    rows = list(report["employees"]) + [report["grand_total"]]

    for offset, item in enumerate(rows, 1):
        row = header_row + offset
        total = offset == len(rows)

        _text(
            summary.cell(row, 1),
            "TOTAL ALL EMPLOYEES"
            if total else item["employee_name"],
        )

        _style_row(
            summary,
            row,
            6,
            warning=item["partial"],
            total=total,
        )

        for col, (_, key) in enumerate(DECIMAL_FIELDS_V82, 2):
            cell = summary.cell(row, col)

            _decimal_value_v82(
                cell,
                item[key] if item["available"] else None,
            )

            _overtime_color_v82(cell, key, total=total)

    summary.print_area = (
        "A1:"
        + get_column_letter(summary.max_column)
        + str(header_row + len(rows))
    )


def build_attendance_xlsx(report, *, generated_at):
    if report.get("payroll_approved") is not False:
        raise ValueError("Unexpected payroll approval state")

    if report.get("calculation_only") is not True:
        raise ValueError("Unexpected report calculation state")

    wb = Workbook()

    summary = wb.active
    summary.title = "Employee Summary"

    daily = wb.create_sheet("Daily Attendance")
    info = wb.create_sheet("Report Information")

    wb.properties.creator = "WCCR"
    wb.properties.title = "Employee Attendance Report"
    wb.properties.subject = "Preliminary attendance calculations"

    summary_headers = [
        "Employee",
        "Days Included",
        "Days Total",
    ] + [
        label for label, key in FIELDS
    ] + ["Status"]

    _setup(
        summary,
        "WCCR | Employee Summary",
        report,
        generated_at,
        summary_headers,
        [30, 17, 15] + [20] * len(FIELDS) + [38],
    )

    def summary_row(index, item, grand=False):
        _text(
            summary.cell(index, 1),
            "TOTAL ALL EMPLOYEES"
            if grand else item["employee_name"],
        )

        summary.cell(index, 2, item["days_included"])
        summary.cell(index, 3, item["days_total"])

        for col, (_, key) in enumerate(FIELDS, 4):
            _duration(
                summary.cell(index, col),
                item[key] if item["available"] else None,
            )

        _text(
            summary.cell(index, len(summary_headers)),
            item["status"],
        )

        _style_row(
            summary,
            index,
            len(summary_headers),
            warning=item["partial"],
            total=grand,
        )

    index = 6

    for item in report["employees"]:
        summary_row(index, item)
        index += 1

    if index > 6:
        summary.auto_filter.ref = (
            "A5:"
            + get_column_letter(len(summary_headers))
            + str(index - 1)
        )

    summary_row(
        index,
        report["grand_total"],
        grand=True,
    )

    summary.print_area = (
        "A1:"
        + get_column_letter(len(summary_headers))
        + str(index)
    )

    daily_headers = [
        "Employee",
        "Date",
        "Clock In",
        "Clock Out",
        "Segments",
    ] + [
        label for label, key in FIELDS
    ] + [
        "Included in Totals",
        "Excluded Segments",
        "Status",
    ]

    _setup(
        daily,
        "WCCR | Daily Attendance",
        report,
        generated_at,
        daily_headers,
        [30, 15, 16, 16, 14]
        + [20] * len(FIELDS)
        + [20, 20, 42],
    )

    for index, item in enumerate(report["daily"], 6):
        _text(daily.cell(index, 1), item["employee_name"])

        cell = daily.cell(
            index,
            2,
            date.fromisoformat(item["date"]),
        )

        cell.number_format = "mm/dd/yyyy"

        _text(daily.cell(index, 3), item["started"])
        _text(daily.cell(index, 4), item["ended"])

        daily.cell(index, 5, item["segments"])

        for col, (_, key) in enumerate(FIELDS, 6):
            _duration(
                daily.cell(index, col),
                item[key],
            )

        col = 6 + len(FIELDS)

        _text(
            daily.cell(index, col),
            "YES" if item["included"] else "NO",
        )

        daily.cell(
            index,
            col + 1,
            len(item["excluded_shift_ids"]),
        )

        status = item["status"]

        if item["weekly_context_partial"]:
            status += " | Weekly review"

        if not item["included"]:
            status += " | Excluded"

        _text(daily.cell(index, col + 2), status)

        _style_row(
            daily,
            index,
            len(daily_headers),
            warning=(
                not item["included"]
                or item["partial"]
                or item["weekly_context_partial"]
            ),
        )

    last_daily = max(5, 5 + len(report["daily"]))

    if last_daily > 5:
        daily.auto_filter.ref = (
            "A5:"
            + get_column_letter(len(daily_headers))
            + str(last_daily)
        )

    daily.print_area = (
        "A1:"
        + get_column_letter(len(daily_headers))
        + str(last_daily)
    )

    _setup(
        info,
        "WCCR | Report Information",
        report,
        generated_at,
        ["Property", "Description"],
        [31, 110],
    )

    g = report["grand_total"]

    notes = [
        ("Period start", report["from"]),
        ("Period end", report["to"]),
        ("Workweek", "Monday - Sunday"),
        ("Report status", g["status"]),
        ("Employees", str(g["employees"])),
        (
            "Open shifts",
            "Included as preliminary hours"
            if report["include_open"]
            else "Open workdays excluded from totals",
        ),
        (
            "Auto Lunch",
            "Estimated meal time; not confirmation of an actual unpaid break.",
        ),
        (
            "Recorded Worked",
            "Worked time before any additional Auto Lunch estimate.",
        ),
        (
            "Worked Estimate",
            "Recorded Worked less the additional Auto Lunch estimate.",
        ),
        (
            "Regular / OT / DT",
            "Server-calculated preliminary hour categories.",
        ),
        (
            "Partial attendance",
            "Excluded records may change weekly overtime after review.",
        ),
        (
            "Excluded daily rows",
            "Visible for review but not included in employee or grand totals.",
        ),
        (
            "Time format",
            "Numeric durations in [h]:mm:ss. Decimal Hours are numeric seconds / 3600, displayed to two decimal places.",
        ),
        (
            "Clock In / Out",
            "Daily attendance span may include excluded segments.",
        ),
        (
            "Payroll approval",
            "NO. Not authorization to deduct unconfirmed meal periods or approve payroll.",
        ),
    ]

    for index, (label, value) in enumerate(notes, 6):
        _text(info.cell(index, 1), label)
        _text(info.cell(index, 2), value)
        _style_row(info, index, 2)
        info.row_dimensions[index].height = 32

    info.print_area = "A1:B" + str(5 + len(notes))

    _enhance_report_v82(summary, daily, report)

    output = BytesIO()
    wb.save(output)
    wb.close()

    output.seek(0)

    return output
