"""
excel_dashboard_generator.py
-------------------------------
Builds a formula-driven Excel dashboard (.xlsx) from a cleaned DataFrame:

    - "Raw Data"    - the full dataset as a native Excel Table
    - "KPI Summary" - SUM/AVERAGE/MIN/MAX for every numeric column, written
                       as formulas referencing the Raw Data table (not
                       hardcoded Python-computed numbers), so the dashboard
                       recalculates if the underlying rows are edited
    - "Breakdown"   - a SUMIF table + bar chart of each numeric column
                       grouped by a chosen (or auto-detected) category column
    - "Trend"       - a SUMIF table + line chart of each numeric column
                       aggregated by month, if a date-like column is found

All of this is deterministic (no LLM involved) so it's fast and reliable —
the chat agent's job is only to help the person decide which category/date
column to focus on before this runs.
"""

from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

FONT_NAME = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name=FONT_NAME, bold=True, color="FFFFFF")
TITLE_FONT = Font(name=FONT_NAME, bold=True, size=14)
BODY_FONT = Font(name=FONT_NAME)
CURRENCY_HINTS = ("revenue", "cost", "profit", "price", "amount", "sales", "margin", "total", "value")


class DashboardError(Exception):
    """Raised when a dashboard can't be built from the given DataFrame/columns."""


def _is_currency(col_name: str) -> bool:
    lname = col_name.lower()
    return any(h in lname for h in CURRENCY_HINTS)


def _style_header_row(ws, row_idx: int, n_cols: int) -> None:
    for c in range(1, n_cols + 1):
        cell = ws.cell(row=row_idx, column=c)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")


def _detect_category_column(df: pd.DataFrame, non_numeric_cols: list[str]) -> str | None:
    candidates = [c for c in non_numeric_cols if 1 < df[c].nunique() <= 20]
    return candidates[0] if candidates else None


def _detect_date_column(df: pd.DataFrame, non_numeric_cols: list[str]) -> str | None:
    for c in non_numeric_cols:
        try:
            parsed = pd.to_datetime(df[c], errors="raise")
        except Exception:
            continue
        if parsed.notna().all():
            return c
    return None


def build_excel_dashboard(
    df: pd.DataFrame,
    output_path: str,
    category_column: str | None = None,
    date_column: str | None = None,
) -> dict:
    """
    Builds a multi-sheet Excel dashboard from df and saves it to output_path.
    Pass category_column / date_column explicitly to control the Breakdown
    and Trend sheets; leave as None to auto-detect a sensible column.
    Returns a dict describing what was included, for a confirmation message.
    """
    if df.empty:
        raise DashboardError("The dataset is empty — nothing to build a dashboard from.")

    columns = list(df.columns)
    numeric_cols = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric_cols = [c for c in columns if c not in numeric_cols]

    if category_column and category_column not in columns:
        raise DashboardError(f"Unknown column '{category_column}'.")
    if date_column and date_column not in columns:
        raise DashboardError(f"Unknown column '{date_column}'.")

    wb = Workbook()
    raw_ws = wb.active
    raw_ws.title = "Raw Data"

    # ---- Raw Data sheet as a native Excel Table -----------------------------
    raw_ws.append(columns)
    for row in df.itertuples(index=False):
        raw_ws.append(list(row))

    n_rows = len(df) + 1
    n_cols = len(columns)

    for c in range(1, n_cols + 1):
        raw_ws.cell(row=1, column=c).font = HEADER_FONT
        raw_ws.cell(row=1, column=c).fill = HEADER_FILL
        raw_ws.column_dimensions[get_column_letter(c)].width = 16

    for c_idx, col in enumerate(columns, start=1):
        if col in numeric_cols:
            fmt = "$#,##0.00" if _is_currency(col) else "#,##0.00"
            for r in range(2, n_rows + 1):
                raw_ws.cell(row=r, column=c_idx).number_format = fmt

    included: dict = {"raw_data_rows": len(df), "kpi_summary": bool(numeric_cols), "breakdown": None, "trend": None}

    # ---- auto-detect category & date columns if not provided ---------------
    if category_column is None:
        category_column = _detect_category_column(df, non_numeric_cols)
    if date_column is None:
        date_column = _detect_date_column(df, non_numeric_cols)

    # The Raw Data table may grow a helper "YearMonth" column below if a
    # trend sheet is built, so finalize+register the table only after that.
    final_col_count = n_cols

    # ---- Trend sheet needs a helper column added to Raw Data first ----------
    if date_column and numeric_cols:
        helper_col_idx = n_cols + 1
        helper_letter = get_column_letter(helper_col_idx)
        raw_ws.cell(row=1, column=helper_col_idx, value="YearMonth").font = HEADER_FONT
        raw_ws.cell(row=1, column=helper_col_idx).fill = HEADER_FILL
        raw_ws.column_dimensions[helper_letter].width = 12
        date_letter = get_column_letter(columns.index(date_column) + 1)
        for r in range(2, n_rows + 1):
            raw_ws.cell(row=r, column=helper_col_idx, value=f'=TEXT({date_letter}{r},"YYYY-MM")')
        final_col_count = helper_col_idx

    last_col_letter = get_column_letter(final_col_count)
    table_ref = f"A1:{last_col_letter}{n_rows}"
    table = Table(displayName="RawData", ref=table_ref)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True, showFirstColumn=False)
    raw_ws.add_table(table)

    # ---- KPI Summary sheet ---------------------------------------------------
    if numeric_cols:
        kpi_ws = wb.create_sheet("KPI Summary")
        kpi_ws["A1"] = "KPI Summary"
        kpi_ws["A1"].font = TITLE_FONT
        header_row = 3
        headers = ["Metric", "Total", "Average", "Min", "Max"]
        for c_idx, h in enumerate(headers, start=1):
            kpi_ws.cell(row=header_row, column=c_idx, value=h)
        _style_header_row(kpi_ws, header_row, len(headers))

        for i, col in enumerate(numeric_cols, start=header_row + 1):
            fmt = "$#,##0.00" if _is_currency(col) else "#,##0.00"
            kpi_ws.cell(row=i, column=1, value=col).font = BODY_FONT
            kpi_ws.cell(row=i, column=2, value=f"=SUM(RawData[{col}])").number_format = fmt
            kpi_ws.cell(row=i, column=3, value=f"=AVERAGE(RawData[{col}])").number_format = fmt
            kpi_ws.cell(row=i, column=4, value=f"=MIN(RawData[{col}])").number_format = fmt
            kpi_ws.cell(row=i, column=5, value=f"=MAX(RawData[{col}])").number_format = fmt
        for c in range(1, 6):
            kpi_ws.column_dimensions[get_column_letter(c)].width = 18

    # ---- Category Breakdown sheet --------------------------------------------
    if category_column and numeric_cols:
        cat_ws = wb.create_sheet("Breakdown")
        cat_ws["A1"] = f"Breakdown by {category_column}"
        cat_ws["A1"].font = TITLE_FONT

        categories = sorted(df[category_column].dropna().astype(str).unique().tolist())
        header_row = 3
        headers = [category_column] + numeric_cols
        for c_idx, h in enumerate(headers, start=1):
            cat_ws.cell(row=header_row, column=c_idx, value=h)
        _style_header_row(cat_ws, header_row, len(headers))

        for r_offset, cat_value in enumerate(categories, start=1):
            row = header_row + r_offset
            cat_ws.cell(row=row, column=1, value=cat_value).font = BODY_FONT
            for c_offset, num_col in enumerate(numeric_cols, start=2):
                fmt = "$#,##0.00" if _is_currency(num_col) else "#,##0.00"
                formula = f"=SUMIF(RawData[{category_column}],A{row},RawData[{num_col}])"
                cat_ws.cell(row=row, column=c_offset, value=formula).number_format = fmt

        for c in range(1, len(headers) + 1):
            cat_ws.column_dimensions[get_column_letter(c)].width = 18

        chart = BarChart()
        chart.title = f"{numeric_cols[0]} by {category_column}"
        chart.style = 10
        chart.y_axis.title = numeric_cols[0]
        chart.x_axis.title = category_column
        data_ref = Reference(cat_ws, min_col=2, min_row=header_row, max_row=header_row + len(categories))
        cats_ref = Reference(cat_ws, min_col=1, min_row=header_row + 1, max_row=header_row + len(categories))
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.width = 18
        chart.height = 10
        cat_ws.add_chart(chart, f"{get_column_letter(len(headers) + 2)}3")

        included["breakdown"] = category_column

    # ---- Trend sheet -----------------------------------------------------------
    if date_column and numeric_cols:
        months = sorted(pd.to_datetime(df[date_column]).dt.to_period("M").astype(str).unique().tolist())

        trend_ws = wb.create_sheet("Trend")
        trend_ws["A1"] = "Monthly Trend"
        trend_ws["A1"].font = TITLE_FONT
        header_row = 3
        headers = ["Month"] + numeric_cols
        for c_idx, h in enumerate(headers, start=1):
            trend_ws.cell(row=header_row, column=c_idx, value=h)
        _style_header_row(trend_ws, header_row, len(headers))

        for r_offset, month in enumerate(months, start=1):
            row = header_row + r_offset
            trend_ws.cell(row=row, column=1, value=month).font = BODY_FONT
            for c_offset, num_col in enumerate(numeric_cols, start=2):
                fmt = "$#,##0.00" if _is_currency(num_col) else "#,##0.00"
                formula = f"=SUMIF(RawData[YearMonth],A{row},RawData[{num_col}])"
                trend_ws.cell(row=row, column=c_offset, value=formula).number_format = fmt

        for c in range(1, len(headers) + 1):
            trend_ws.column_dimensions[get_column_letter(c)].width = 16

        chart = LineChart()
        chart.title = f"{numeric_cols[0]} Over Time"
        chart.style = 12
        chart.y_axis.title = numeric_cols[0]
        chart.x_axis.title = "Month"
        data_ref = Reference(trend_ws, min_col=2, min_row=header_row, max_row=header_row + len(months))
        cats_ref = Reference(trend_ws, min_col=1, min_row=header_row + 1, max_row=header_row + len(months))
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.width = 18
        chart.height = 10
        trend_ws.add_chart(chart, f"{get_column_letter(len(headers) + 2)}3")

        included["trend"] = date_column

    wb.save(output_path)
    return included
