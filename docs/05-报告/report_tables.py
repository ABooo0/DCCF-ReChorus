"""Write three-line Word tables and bind each number to a results CSV field."""

from pathlib import Path
import sys

from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/tools"))
from audit_course_report import NUMERIC_CELL, format_binding


def word_element(tag, **attrs):
    element = OxmlElement(f"w:{tag}")
    for key, value in attrs.items():
        element.set(qn(f"w:{key}"), str(value))
    return element


def add_three_line_table(document, caption, headers, rows, widths, results_dir, bindings, *,
                         note=None, keep_together=False):
    if not headers or len(headers) != len(widths) or any(width <= 0 for width in widths):
        raise ValueError("Each report column requires a positive width")
    rows = list(rows)
    if not rows or any(len(row) != len(headers) for row in rows):
        raise ValueError("Each report row must match the table header")
    index = len(document.tables) + 1
    resolved = []
    sources = []
    cached = {}
    results_dir = results_dir.resolve()
    for y, row in enumerate(rows, 2):
        formatted = []
        for x, cell in enumerate(row, 1):
            if isinstance(cell, dict):
                binding = {**cell, "table": index, "row": y, "column": x}
                formatted.append(format_binding(binding, results_dir, cached))
                sources.append(binding)
            else:
                cell = str(cell)
                if NUMERIC_CELL.fullmatch(cell.strip()):
                    raise ValueError(f"Numeric Word cell {(index, y, x)} has no results binding")
                formatted.append(cell)
        resolved.append(formatted)

    title = document.add_paragraph(style="Course Note")
    title.add_run(caption).bold = True
    title.paragraph_format.keep_with_next = True
    title.paragraph_format.space_before = Pt(4)
    title.paragraph_format.space_after = Pt(4)
    table = document.add_table(rows=len(resolved) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    properties = table._tbl.tblPr
    borders = word_element("tblBorders")
    for edge in ("top", "bottom"):
        borders.append(word_element(edge, val="single", sz=8, color="3A4147"))
    for edge in ("left", "right", "insideH", "insideV"):
        borders.append(word_element(edge, val="nil"))
    properties.append(borders)
    margins = word_element("tblCellMar")
    for side, width in (("top", 58), ("bottom", 58), ("left", 85), ("right", 85)):
        margins.append(word_element(side, w=width, type="dxa"))
    properties.append(margins)

    section = document.sections[-1]
    available = section.page_width - section.left_margin - section.right_margin
    column_widths = [Emu(round(available * width / sum(widths))) for width in widths]
    for column, width in zip(table.columns, column_widths, strict=True):
        column.width = width
    for y, (row, values) in enumerate(zip(table.rows, (headers, *resolved), strict=True)):
        header = y == 0
        keep_with_next = header or (keep_together and (y < len(resolved) or note is not None))
        row._tr.get_or_add_trPr().append(word_element("cantSplit"))
        if header:
            row._tr.get_or_add_trPr().append(word_element("tblHeader", val="true"))
        for x, (cell, width, value) in enumerate(zip(row.cells, column_widths, values, strict=True)):
            cell.width = width
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if header:
                line = word_element("tcBorders")
                line.append(word_element("bottom", val="single", sz=5, color="3A4147"))
                cell._tc.get_or_add_tcPr().append(line)
            paragraph = cell.paragraphs[0]
            paragraph.style = document.styles["Course Cell"]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if x == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            paragraph.paragraph_format.keep_with_next = keep_with_next
            paragraph.add_run(value).bold = header
    if note:
        foot = document.add_paragraph(note, style="Course Note")
        foot.paragraph_format.space_before = Pt(4)
    bindings.extend(sources)
    return table
