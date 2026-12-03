"""docx styling helpers shared by the report sections."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

SONG = "宋体"
HEI = "黑体"
TIMES = "Times New Roman"
MONO = "Consolas"


def set_run_font(run, name: str = SONG, size: float = 12, bold: bool = False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), TIMES if name == SONG else name)
    rfonts.set(qn("w:hAnsi"), TIMES if name == SONG else name)
    rfonts.set(qn("w:eastAsia"), name)


def add_field(paragraph, field: str):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr, sep, text, end):
        run._r.append(node)


def shade_cell(cell, hex_color: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def fmt(value, digits: int = 1) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v:,.{digits}f}" if np.isfinite(v) else "—"


def fmt_pm(mean, std, digits: int = 1) -> str:
    try:
        m = float(mean)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(m):
        return "—"
    try:
        s = float(std)
        s = s if np.isfinite(s) else 0.0
    except (TypeError, ValueError):
        s = 0.0
    return f"{m:,.{digits}f} ± {s:,.{digits}f}"


def pct(value, base) -> str:
    try:
        v, b = float(value), float(base)
    except (TypeError, ValueError):
        return "—"
    if not (np.isfinite(v) and np.isfinite(b)) or b == 0:
        return "—"
    return f"{(v - b) / abs(b) * 100:+.1f}%"


class Report:
    """Keeps chapter/figure/table/equation numbering and typography consistent."""

    def __init__(self, doc, eq_dir: Path):
        self.doc = doc
        self.eq_dir = Path(eq_dir)
        self.chapter = 0
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0

    def new_chapter(self, title: str, page_break_before: bool = False):
        self.chapter += 1
        self.fig_no = 0
        self.tab_no = 0
        heading = self.doc.add_heading(level=1)
        if page_break_before:
            heading.paragraph_format.page_break_before = True
        heading.paragraph_format.space_before = Pt(18)
        heading.paragraph_format.space_after = Pt(10)
        set_run_font(heading.add_run(f"{self.chapter}  {title}"), HEI, 16, bold=True, color=(0, 0, 0))

    def h2(self, title: str):
        heading = self.doc.add_heading(level=2)
        heading.paragraph_format.space_before = Pt(12)
        heading.paragraph_format.space_after = Pt(6)
        set_run_font(heading.add_run(title), HEI, 13.5, bold=True, color=(0, 0, 0))

    def h3(self, title: str):
        heading = self.doc.add_heading(level=3)
        heading.paragraph_format.space_before = Pt(8)
        heading.paragraph_format.space_after = Pt(4)
        set_run_font(heading.add_run(title), HEI, 12, bold=True, color=(0, 0, 0))

    def p(self, text: str, indent: bool = True, size: float = 12, space_after: float = 6,
          align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold: bool = False, line_spacing: float = 1.5):
        para = self.doc.add_paragraph()
        para.paragraph_format.line_spacing = line_spacing
        para.paragraph_format.space_after = Pt(space_after)
        para.alignment = align
        if indent:
            para.paragraph_format.first_line_indent = Pt(size * 2)
        set_run_font(para.add_run(text), SONG, size, bold=bold)
        return para

    def bullets(self, items: list[str], size: float = 12):
        for item in items:
            para = self.doc.add_paragraph(style="List Bullet")
            para.paragraph_format.line_spacing = 1.5
            para.paragraph_format.space_after = Pt(3)
            set_run_font(para.add_run(item), SONG, size)

    def code(self, text: str, size: float = 8.5):
        for line in text.rstrip("\n").split("\n"):
            para = self.doc.add_paragraph()
            para.paragraph_format.line_spacing = 1.0
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.left_indent = Cm(0.6)
            run = para.add_run(line if line else " ")
            set_run_font(run, MONO, size)
            run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    def figure(self, path, caption: str, width_cm: float = 15.0):
        name = Path(str(path)).name if path else ""
        resolved = Path(str(path)) if path else None
        if resolved is None or not resolved.is_file():
            self.p(f"[缺失图片：{name or '未生成'}]", indent=False)
            return
        self.fig_no += 1
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.keep_with_next = True  # keep the image with its caption
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        set_run_font(cap.add_run(f"图 {self.chapter}-{self.fig_no}  {caption}"), SONG, 10.5)

    def table(self, header: list[str], rows: list[list[str]], caption: str,
              col_widths: list[float] | None = None, font_size: float = 9.5, first_col_left: bool = True):
        self.tab_no += 1
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.keep_with_next = True
        set_run_font(cap.add_run(f"表 {self.chapter}-{self.tab_no}  {caption}"), SONG, 10.5, bold=True)

        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = table.rows[0].cells
        for i, text in enumerate(header):
            hdr[i].text = ""
            para = hdr[i].paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_run_font(para.add_run(str(text)), HEI, font_size, bold=True)
            shade_cell(hdr[i], "E8EEF4")
        for row in rows:
            cells = table.add_row().cells
            for i, text in enumerate(row):
                cells[i].text = ""
                para = cells[i].paragraphs[0]
                para.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
                set_run_font(para.add_run(str(text)), SONG, font_size)
        if col_widths:
            for row in table.rows:
                for i, width in enumerate(col_widths):
                    row.cells[i].width = Cm(width)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(6)
        return table

    def equation(self, latex: str):
        self.eq_no += 1
        self.eq_dir.mkdir(parents=True, exist_ok=True)
        png = self.eq_dir / f"eq_{self.chapter:02d}_{self.eq_no:02d}.png"
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${latex}$", fontsize=15)
        fig.savefig(png, bbox_inches="tight", pad_inches=0.08, dpi=320, facecolor="white")
        plt.close(fig)

        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(4)
        para.paragraph_format.space_after = Pt(4)
        para.add_run().add_picture(str(png), height=Cm(0.95))
        set_run_font(para.add_run(f"\u3000\u3000({self.chapter}-{self.eq_no})"), SONG, 10.5)

    def new_appendix(self, letter: str, title: str):
        """Appendix headings use letters so captions read "表 A-1"."""
        self.chapter = letter
        self.fig_no = 0
        self.tab_no = 0
        heading = self.doc.add_heading(level=1)
        heading.paragraph_format.space_before = Pt(18)
        heading.paragraph_format.space_after = Pt(10)
        set_run_font(heading.add_run(f"附录 {letter}  {title}"), HEI, 16, bold=True, color=(0, 0, 0))

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
