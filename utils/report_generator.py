"""
report_generator.py
----------------------
Phase 3 - Professional Report.

Assembles everything produced by Phase 1 (KPIs, charts, cleaning notes)
and Phase 2 (insights, recommendations, executive summary) into a single
polished .docx business report.
"""

from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

_ACCENT = RGBColor(0x25, 0x63, 0xEB)  # matches the blue used in chart_generator.py
_DARK = RGBColor(0x1F, 0x29, 0x37)
_MUTED = RGBColor(0x6B, 0x72, 0x80)


def _shade_cell(cell, hex_color: str):
    """Apply solid background shading to a table cell (docx has no shortcut for this)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): hex_color})
    tc_pr.append(shd)


def _add_title_page(doc: Document, source_file: str):
    doc.add_paragraph()  # top spacing
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Business Analysis Report")
    run.font.size = Pt(30)
    run.font.bold = True
    run.font.color.rgb = _DARK

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle.add_run(f"Source dataset: {source_file}")
    sub_run.font.size = Pt(13)
    sub_run.font.color.rgb = _MUTED

    date_para = doc.add_paragraph()
    date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date_run = date_para.add_run(date.today().strftime("%B %d, %Y"))
    date_run.font.size = Pt(11)
    date_run.font.color.rgb = _MUTED

    doc.add_page_break()


def _add_executive_summary(doc: Document, summary_text: str):
    doc.add_heading("Executive Summary", level=1)
    p = doc.add_paragraph(summary_text)
    p.paragraph_format.space_after = Pt(12)


def _add_kpi_table(doc: Document, kpis: dict):
    doc.add_heading("Key Performance Indicators", level=1)
    metrics = kpis.get("metrics", {})
    if not metrics:
        doc.add_paragraph("No KPIs could be confidently detected from the column names in this dataset.")
        return

    # flatten simple scalar metrics into a 2-col table; nested dicts (e.g. top products) get their own mini-table after
    scalar_items = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    nested_items = {k: v for k, v in metrics.items() if isinstance(v, dict)}

    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.columns[0].width = Inches(3.2)
    table.columns[1].width = Inches(2.8)
    hdr = table.rows[0].cells
    hdr[0].text, hdr[1].text = "Metric", "Value"
    for cell in hdr:
        _shade_cell(cell, "2563EB")
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            run.font.bold = True

    for label, value in scalar_items.items():
        row = table.add_row().cells
        row[0].text = label.replace("_", " ").title()
        row[1].text = f"{value:,.2f}" if isinstance(value, (int, float)) else str(value)

    for label, sub_dict in nested_items.items():
        doc.add_paragraph()
        doc.add_heading(label.replace("_", " ").title(), level=3)
        sub_table = doc.add_table(rows=1, cols=2)
        sub_hdr = sub_table.rows[0].cells
        sub_hdr[0].text, sub_hdr[1].text = "Item", "Value"
        for cell in sub_hdr:
            _shade_cell(cell, "E5E7EB")
            for run in cell.paragraphs[0].runs:
                run.font.bold = True
        for k, v in sub_dict.items():
            row = sub_table.add_row().cells
            row[0].text = str(k)
            row[1].text = f"{v:,.2f}" if isinstance(v, (int, float)) else str(v)


def _add_charts(doc: Document, chart_paths: list[str]):
    if not chart_paths:
        return
    doc.add_page_break()
    doc.add_heading("Charts", level=1)
    for path in chart_paths:
        p = Path(path)
        if not p.exists():
            continue
        title = p.stem.replace("_", " ").title()
        doc.add_heading(title, level=3)
        doc.add_picture(str(p), width=Inches(6.0))
        doc.add_paragraph()


def _add_insights(doc: Document, insights: dict):
    doc.add_page_break()
    doc.add_heading("Key Insights", level=1)

    for item in insights.get("key_insights", []):
        doc.add_paragraph(item, style="List Bullet")

    patterns = insights.get("notable_patterns", [])
    if patterns:
        doc.add_heading("Notable Patterns", level=2)
        for item in patterns:
            doc.add_paragraph(item, style="List Bullet")

    risks = insights.get("risks", [])
    if risks:
        doc.add_heading("Risks", level=2)
        for item in risks:
            doc.add_paragraph(item, style="List Bullet")


def _add_recommendations(doc: Document, recommendations: dict):
    doc.add_heading("Recommendations", level=1)
    recs = recommendations.get("recommendations", [])
    if not recs:
        doc.add_paragraph("No recommendations were generated.")
        return

    priority_colors = {"high": "FCA5A5", "medium": "FDE68A", "low": "BBF7D0"}

    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    hdr[0].text, hdr[1].text, hdr[2].text = "Recommendation", "Rationale / Expected Impact", "Priority"
    for cell in hdr:
        _shade_cell(cell, "2563EB")
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            run.font.bold = True

    for rec in recs:
        row = table.add_row().cells
        row[0].text = rec.get("title", "")
        rationale = rec.get("rationale", "")
        impact = rec.get("expected_impact", "")
        row[1].text = f"{rationale}\nExpected impact: {impact}" if impact else rationale
        priority = str(rec.get("priority", "medium")).lower()
        row[2].text = priority.title()
        _shade_cell(row[2], priority_colors.get(priority, "E5E7EB"))


def _add_appendix(doc: Document, cleaning_report: dict):
    doc.add_page_break()
    doc.add_heading("Appendix: Data Cleaning Log", level=1)
    for step in cleaning_report.get("cleaning_steps", []):
        doc.add_paragraph(step, style="List Bullet")


def build_report(
    source_file: str,
    kpis: dict,
    analysis: dict,
    cleaning_report: dict,
    chart_paths: list[str],
    insights: dict,
    recommendations: dict,
    executive_summary: str,
    output_path: str,
) -> str:
    """Builds the full report and saves it to output_path. Returns the path."""
    doc = Document()

    _add_title_page(doc, source_file)
    _add_executive_summary(doc, executive_summary)
    _add_kpi_table(doc, kpis)
    _add_charts(doc, chart_paths)
    _add_insights(doc, insights)
    doc.add_page_break()
    _add_recommendations(doc, recommendations)
    _add_appendix(doc, cleaning_report)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return str(out)
