"""Build the course paper DOCX from the course template layout and saved results.

Usage:
    python scripts/build_paper.py
Outputs:
    paper/PamojaRAG_课程论文_黄思桦.docx
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
RESULTS_DIR = ROOT / "results"
PROCESSED_STATS = ROOT / "data" / "processed" / "stats.json"
OUT_DOCX = PAPER_DIR / "PamojaRAG_课程论文_黄思桦.docx"
LOGO = FIG_DIR / "scau_logo.png"

GITHUB_URL = "https://github.com/May712-hzx/pamoja-rag"
TITLE = "PamojaRAG：面向低资源语言的检索增强推理系统"
SUBTITLE = "——融合少样本特征校准与 A*/MCTS 路径搜索"

BENCHMARKS = ("tydi_sw", "afriqa_sw")
BENCH_LABELS = {"tydi_sw": "TyDiQA-SW", "afriqa_sw": "AfriQA-SW"}
CONFIG_ORDER = [
    "bm25", "dense", "hybrid", "pamoja_zeroshot", "pamoja_no_path", "pamoja_astar",
    "pamoja_mcts", "pamoja_no_fusion", "pamoja_no_metric", "pamoja_whitening",
    "pamoja_heuristic_reader", "pamoja_full",
]
CONFIG_LABELS = {
    "bm25": "BM25 + 启发式",
    "dense": "Dense E5 + 启发式",
    "hybrid": "Hybrid RRF + 启发式",
    "pamoja_zeroshot": "PamojaRAG 零样本（k=0）",
    "pamoja_no_path": "− 路径搜索",
    "pamoja_astar": "仅 A* 路径搜索",
    "pamoja_mcts": "仅 PUCT-MCTS",
    "pamoja_no_fusion": "− 融合校准",
    "pamoja_no_metric": "− 度量校准",
    "pamoja_whitening": "阻尼白化嵌入",
    "pamoja_heuristic_reader": "− 读者校准",
    "pamoja_full": "PamojaRAG（完整）",
}
ABLATION_ORDER = [
    "pamoja_zeroshot", "pamoja_no_path", "pamoja_astar", "pamoja_mcts", "pamoja_no_fusion",
    "pamoja_no_metric", "pamoja_whitening", "pamoja_heuristic_reader",
]
ABLATION_LABELS = {
    "pamoja_zeroshot": "零样本（k=0）",
    "pamoja_no_path": "去掉路径搜索",
    "pamoja_astar": "只用 A*",
    "pamoja_mcts": "只用 MCTS",
    "pamoja_no_fusion": "去掉融合校准",
    "pamoja_no_metric": "去掉度量校准",
    "pamoja_whitening": "改用阻尼白化",
    "pamoja_heuristic_reader": "改用启发式读者",
    "bm25": "BM25",
    "dense": "Dense E5",
    "hybrid": "Hybrid RRF",
}


# ----------------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------------
def _load_json(path: Path, default=None):
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


MAIN = _load_json(RESULTS_DIR / "main_results.json", {"benchmarks": {}, "meta": {}})
COMPS = _load_json(RESULTS_DIR / "comparisons.json", {})
KS = _load_json(RESULTS_DIR / "k_sensitivity.json", {})
REL = _load_json(RESULTS_DIR / "reliability.json", {})
STATS = _load_json(PROCESSED_STATS, {})
HUMAN = _load_json(RESULTS_DIR / "human_eval" / "summary.json", {})


def mval(bench: str, cid: str, key: str, default=float("nan")) -> float:
    return MAIN.get("benchmarks", {}).get(bench, {}).get(cid, {}).get("metrics", {}).get(key, default)


def entry(bench: str, cid: str) -> dict:
    return MAIN.get("benchmarks", {}).get(bench, {}).get(cid, {})


def _fmt(x, spec: str) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return format(v, spec)


def f3(x) -> str:
    return _fmt(x, ".3f")


def f1d(x) -> str:
    return _fmt(x, ".1f")


def f2(x) -> str:
    return _fmt(x, ".2f")


def sgn(x, digits: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0
    return f"{v:+.{digits}f}"


def pval(p) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def sig_mark(p) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def comp(bench: str, cid: str, metric: str) -> dict:
    return COMPS.get(bench, {}).get(cid, {}).get(metric, {})


# ----------------------------------------------------------------------------
# python-docx helpers
# ----------------------------------------------------------------------------
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Emu, Inches, Pt, RGBColor  # noqa: E402

BLACK = RGBColor(0, 0, 0)
DARK = RGBColor(0x22, 0x2A, 0x33)
GRAY = RGBColor(0x55, 0x5F, 0x6B)
SONG = "宋体"
HEI = "黑体"
KAI = "楷体"
TNR = "Times New Roman"


def set_run_font(run, size: float | None = None, bold: bool | None = None, italic: bool | None = None,
                 ea: str = SONG, ascii_font: str = TNR, color: RGBColor = BLACK,
                 underline: bool | None = None) -> None:
    run.font.name = ascii_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), ea)
    rfonts.set(qn("w:cs"), ascii_font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if underline is not None:
        run.font.underline = underline
    run.font.color.rgb = color


_RICH_RE = re.compile(r"(\*\*.+?\*\*|_\{[^}]*\}|\^\{[^}]*\})")


def add_runs(paragraph, text: str, *, size: float = 10.5, ea: str = SONG, ascii_font: str = TNR,
             bold: bool | None = None, italic: bool | None = None, color: RGBColor = BLACK) -> None:
    text = text.replace("p=<0.001", "p<0.001")
    for part in _RICH_RE.split(text):
        if not part:
            continue
        sub = sup = False
        is_bold = bold
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part = part[2:-2]
            is_bold = True
        elif part.startswith("_{") and part.endswith("}"):
            part = part[2:-1]
            sub = True
        elif part.startswith("^{") and part.endswith("}"):
            part = part[2:-1]
            sup = True
        run = paragraph.add_run(part)
        set_run_font(run, size=size, bold=is_bold, italic=italic, ea=ea, ascii_font=ascii_font, color=color)
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True


def setup_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Emu(7560310)
    sec.page_height = Emu(10692130)
    sec.left_margin = Emu(1143000)
    sec.right_margin = Emu(1143000)
    sec.top_margin = Emu(914400)
    sec.bottom_margin = Emu(914400)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = TNR
    normal.font.size = Pt(10.5)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), TNR)
    rfonts.set(qn("w:hAnsi"), TNR)
    rfonts.set(qn("w:eastAsia"), SONG)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(3)
    for name, size, before, after in [("Heading 1", 14, 15, 6), ("Heading 2", 11.5, 9, 4),
                                      ("Heading 3", 10.5, 6, 3)]:
        st = styles[name]
        st.font.name = TNR
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.italic = False
        st.font.color.rgb = BLACK
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:ascii"), TNR)
        rfonts.set(qn("w:hAnsi"), TNR)
        rfonts.set(qn("w:eastAsia"), HEI)
        pf = st.paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = 1.2
        pf.keep_with_next = True
        pf.first_line_indent = Pt(0)
        pf.left_indent = Pt(0)
    return doc


def heading(doc, text: str, level: int = 1):
    p = doc.add_paragraph(style=f"Heading {level}")
    size = {1: 14, 2: 11.5, 3: 10.5}[level]
    add_runs(p, text, size=size, ea=HEI, ascii_font=TNR, bold=True, color=BLACK)
    return p


def body(doc, text: str = "", *, indent: bool = True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size: float = 10.5,
         space_after: float = 3, space_before: float = 0, line_spacing: float = 1.32,
         first_line: float = 21.0, ea: str = SONG, color: RGBColor = BLACK, left_indent: float = 0.0,
         keep_with_next: bool = False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    p.alignment = align
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.first_line_indent = Pt(first_line) if indent else Pt(0)
    pf.left_indent = Pt(left_indent)
    pf.widow_control = True
    pf.keep_with_next = keep_with_next
    if text:
        add_runs(p, text, size=size, ea=ea, color=color)
    return p


def equation(doc, text: str, *, size: float = 10.5, space: float = 3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing = 1.2
    pf.space_before = Pt(space)
    pf.space_after = Pt(space)
    add_runs(p, text, size=size, ea=SONG, ascii_font=TNR, italic=False)
    return p


def bullet(doc, text: str, *, size: float = 10.5, label: str | None = None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 1.3
    pf.space_after = Pt(2)
    pf.left_indent = Pt(24)
    pf.first_line_indent = Pt(-12)
    if label:
        add_runs(p, f"**{label}**", size=size)
    add_runs(p, text, size=size)
    return p


def _set_cell_margins(table, top=30, bottom=30, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def _cell_shade(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _cell_bottom_border(cell, sz: int = 6):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), "333333")
    borders.append(bottom)


def add_table(doc, caption: str, headers: list[str], rows: list[list[str]], widths: list[float],
              *, font_size: float = 8.5, note: str | None = None, first_col_left: bool = True,
              header_size: float | None = None, align_first_row: list[str] | None = None,
              bold_rows: set[int] | None = None, shade_rows: dict[int, str] | None = None):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = cap.paragraph_format
    pf.space_before = Pt(7)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    pf.line_spacing = 1.15
    add_runs(cap, caption, size=9.5)
    n_cols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    # reset borders: three-line academic style
    old_borders = tblPr.find(qn("w:tblBorders"))
    if old_borders is not None:
        tblPr.remove(old_borders)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        if edge in ("top", "bottom"):
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "12")
            el.set(qn("w:color"), "222222")
        else:
            el.set(qn("w:val"), "none")
            el.set(qn("w:sz"), "0")
        el.set(qn("w:space"), "0")
        borders.append(el)
    tblPr.append(borders)
    _set_cell_margins(table)
    # layout fixed
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    hsize = header_size or font_size
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.width = Inches(widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _cell_shade(cell, "F2F4F7")
        _cell_bottom_border(cell, 6)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        add_runs(p, h, size=hsize, bold=True)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if shade_rows and i in shade_rows:
                _cell_shade(cell, shade_rows[i])
            p = cell.paragraphs[0]
            left = first_col_left and j == 0
            if align_first_row:
                left = left or (j == 0 and align_first_row[i] == "left")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            is_bold = bold_rows is not None and i in bold_rows
            add_runs(p, str(val), size=font_size, bold=True if is_bold else None)
    if note:
        np_ = doc.add_paragraph()
        np_.paragraph_format.space_before = Pt(2)
        np_.paragraph_format.space_after = Pt(7)
        np_.paragraph_format.line_spacing = 1.15
        add_runs(np_, note, size=8.3, color=GRAY)
    else:
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(2)
        spacer.paragraph_format.line_spacing = 0.6
    return table


def add_figure(doc, path: Path, caption: str, *, width_in: float = 5.65):
    if not path.exists():
        raise FileNotFoundError(f"Missing figure: {path}. Run `python -m pamoja_rag.cli figures` first.")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    pf.line_spacing = 1.0
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    cap.paragraph_format.line_spacing = 1.15
    add_runs(cap, caption, size=9.5)
    return p


def add_page_number_footer(section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, size=9, ea=SONG, ascii_font=TNR, color=GRAY)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    for el in (fld_begin, instr, fld_sep, txt, fld_end):
        run._r.append(el)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:start"), "1")
    section._sectPr.append(pg_num)


# ----------------------------------------------------------------------------
# cover page
# ----------------------------------------------------------------------------
def build_cover(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(LOGO), width=Emu(4357370))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.3
    r = p.add_run("《人工智能》期末课程论文")
    set_run_font(r, size=24, bold=True, ea=SONG, ascii_font=TNR)

    blank = doc.add_paragraph()
    blank.paragraph_format.line_spacing = 1.5
    blank.paragraph_format.space_after = Pt(0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.45
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(TITLE)
    set_run_font(r, size=18, bold=True, ea=HEI, ascii_font=TNR)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.45
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(SUBTITLE)
    set_run_font(r, size=13.5, bold=True, ea=HEI, ascii_font=TNR)

    for _ in range(2):
        sp = doc.add_paragraph()
        sp.paragraph_format.line_spacing = 1.0
        sp.paragraph_format.space_after = Pt(0)

    def field_line(parts: list[tuple[str, bool, float]]):
        fp = doc.add_paragraph()
        fp.paragraph_format.first_line_indent = Cm(2.15)
        fp.paragraph_format.line_spacing = Pt(35)
        fp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        fp.paragraph_format.space_after = Pt(0)
        fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for text, underline, fsize in parts:
            rr = fp.add_run(text)
            set_run_font(rr, size=fsize, bold=True, ea=SONG, ascii_font=TNR, underline=underline)
        return fp

    label = 15.0
    value = 15.0
    field_line([("学    院： ", False, label), ("  数学与信息学院（软件学院）  ", True, value)])
    field_line([("专    业： ", False, label), ("　　　　　　　　　　　　　", True, value)])
    field_line([("姓    名： ", False, label), ("  黄思桦  ", True, value)])
    field_line([("学    号： ", False, label), ("　　　　　　　　　　　　　", True, value)])
    field_line([("指导教师： ", False, label), ("  王美华  ", True, value), ("　职称：", False, value),
                ("  副教授  ", True, value)])
    field_line([("Github网址： ", False, label), (f" {GITHUB_URL} ", True, 10.5)])
    field_line([("拟投期刊： ", False, label), ("  无（课程论文）  ", True, value)])
    field_line([("提交日期： ", False, label), ("  2026  ", True, value), ("年 ", False, label),
                (" 12 ", True, value), ("月 ", False, label), (" 17 ", True, value), ("日", False, label)])


# ----------------------------------------------------------------------------
# front matter and Section 1-3
# ----------------------------------------------------------------------------
def build_front_matter(doc) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.25
    add_runs(p, TITLE, size=18, ea=HEI, ascii_font=TNR, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.2
    add_runs(p, SUBTITLE, size=12.5, ea=HEI, ascii_font=TNR, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.2
    add_runs(p, "黄思桦　　指导教师：王美华　　华南农业大学 数学与信息学院（软件学院）", size=10.5)

    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    para.paragraph_format.line_spacing = 1.25
    para.paragraph_format.space_after = Pt(4)
    r = para.add_run("摘　要：")
    set_run_font(r, size=10, bold=True, ea=HEI, ascii_font=TNR)
    def _sig(bench: str, cid: str, m: str) -> str:
        c = comp(bench, cid, m)
        return f"{sgn(c.get('diff'))}（p={pval(c.get('p_value'))}）" if c else "—"

    k_parts, rel_parts = [], []
    for b in BENCHMARKS:
        rows = KS.get(b, {})
        if "0" in rows and "8" in rows and "32" in rows:
            k_parts.append(f"{BENCH_LABELS[b]} 的 F1 由 {f3(rows['0']['metrics'].get('f1'))} 升至 "
                           f"{f3(rows['8']['metrics'].get('f1'))}（K=8）与 {f3(rows['32']['metrics'].get('f1'))}（K=32）")
        r = REL.get(b) or {}
        if r.get("status") == "platt_fitted":
            rel_parts.append(f"{f3((r.get('naive_sigmoid_margin') or {}).get('ece'))}→"
                             f"{f3((r.get('platt') or {}).get('ece'))}")
    extra = ""
    if k_parts:
        extra += "K 敏感性实验显示少量校准样本即可获得大部分答案质量收益，但 F1 随 K 非单调（" + "；".join(k_parts) + "）。"
    if rel_parts:
        extra += ("置信度可靠性实验中，Platt 校准把 ECE 从 " + "、".join(rel_parts) + "（未校准→Platt，两基准）"
                  "大幅降低，但校准后的概率高度集中于基础正确率附近，其改善主要来自纠正过度自信。")

    abstract = (
        "针对低资源语言缺乏标注数据、通常只能在无 GPU 环境下部署检索增强问答（RAG）的问题，本文提出并实现了 "
        "PamojaRAG——一个面向斯瓦希里语的 CPU 端检索增强推理系统。系统以多语言 E5 的 ONNX 版本为稠密编码器，"
        "将 BM25 稀疏检索与稠密检索通过 z-score 与倒数排名融合（RRF）组成四通道，并利用 32 条按问句类型分层、"
        "且在标题与段落层面与测试集严格隔离的校准样本，学习融合通道权重与对角度量；随后在段落证据图上联合执行"
        "加权 A* 与 PUCT-MCTS 路径搜索，将多跳路径证据转化为段落重排先验；最后由包含 34 维特征、经少样本列表"
        "排序校准的抽取式读者给出答案片段。系统在 TyDiQA-SW（同语种抽取式）与 AfriQA-SW（跨语种开放检索）两个"
        "真实基准上，与 BM25、稠密检索、混合检索及 8 组消融配置进行了对比，并报告了配对自助法显著性检验、k 值"
        "敏感性、置信度校准与分题型分析。实验表明：完整系统在两项基准上均显著优于 BM25、混合检索与零样本版本；"
        f"相对稠密基线，F1 差值在 TyDiQA-SW 上为 {_sig('tydi_sw', 'dense', 'f1')}、在 AfriQA-SW 上为 "
        f"{_sig('afriqa_sw', 'dense', 'f1')}，EM 差值为 {_sig('tydi_sw', 'dense', 'em')} 与 "
        f"{_sig('afriqa_sw', 'dense', 'em')}；消融显示，读者校准带来的 F1 差值在 TyDiQA-SW 上为 "
        f"{_sig('tydi_sw', 'pamoja_heuristic_reader', 'f1')}，在 AfriQA-SW 上为 "
        f"{_sig('afriqa_sw', 'pamoja_heuristic_reader', 'f1')}；度量校准对 AfriQA-SW 的检索与 F1 "
        f"有显著帮助（R@1 差值 {_sig('afriqa_sw', 'pamoja_no_metric', 'recall@1')}），而 A*/MCTS 路径搜索只在 "
        f"TyDiQA-SW 的 R@5、MRR 与 NDCG 上带来显著检索增益（R@5 差值 {_sig('tydi_sw', 'pamoja_no_path', 'recall@5')}），"
        "对两项基准的答案 F1 均无显著影响，融合校准的增益在两项基准上均不显著。" + extra +
        "全部嵌入经验证具有批次不变性，实验可复现。本文同时提供了人工盲评协议与本地标注工具，"
        "并如实说明目前尚未收集到独立标注者评分这一局限。"
    )
    add_runs(para, abstract, size=10)
    kw = doc.add_paragraph()
    kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    kw.paragraph_format.line_spacing = 1.25
    kw.paragraph_format.space_after = Pt(8)
    r = kw.add_run("关键字：")
    set_run_font(r, size=10, bold=True, ea=HEI, ascii_font=TNR)
    add_runs(kw, "低资源语言；斯瓦希里语；检索增强生成；少样本校准；A* 搜索；蒙特卡洛树搜索；证据路径", size=10)


def build_section1(doc) -> None:
    heading(doc, "一、背景与目标", 1)
    heading(doc, "1.1 研究背景", 2)
    body(doc, "检索增强生成（Retrieval-Augmented Generation, RAG）把参数化生成模型与非参数化检索器结合起来，使模型在"
              "回答问题时能够引用外部证据，从而缓解大语言模型知识陈旧与事实幻觉的问题[1]。在开放域问答（Open-Domain QA）"
              "中，一条成熟的技术路线是“先检索、后阅读”：稀疏检索 BM25[3] 以词项匹配见长，稠密检索 DPR[2] 与 E5[7] 则以"
              "语义向量相似度弥补词汇鸿沟；二者通过倒数排名融合（RRF）[4] 等无监督或轻量级方法组合，通常能为下游阅读器"
              "提供更稳健的候选段落。")
    body(doc, "然而，上述方法主要面向英语等高资源语言。对于斯瓦希里语这样的低资源语言，数字文本与人工标注数据都明显不足，"
              "问题更加突出：一方面，可直接用于训练检索器或阅读器的大规模标注数据稀缺，系统必须依靠极少量的标注样本完成"
              "适配；另一方面，跨语种开放检索场景（如用户用斯瓦希里语提问、证据却分布在对齐的英语维基百科中）要求检索器"
              "在多语言向量空间中工作，而仅依赖单一语言的词项匹配会严重失效。多语言预训练模型[8,9,10]为跨语种迁移提供了"
              "基础，但在真实课程与科研环境中，如何在没有 GPU 的普通计算机上，用少量标注完成检索融合、证据推理与答案抽取"
              "的系统级校准，仍是一个兼具研究价值与工程挑战的问题。")
    body(doc, "本文选择两个互补的真实基准开展验证。TyDiQA-GoldP 斯瓦希里语子集（TyDiQA-SW）[5] 提供同语种的抽取式问答："
              "问题与证据段落均为斯瓦希里语，正确答案是段落中的连续片段；AfriQA-SW[6] 则提供跨语种开放检索问答：问题为"
              "斯瓦希里语，需要从英语维基百科段落中检索并抽取英文答案，且更加贴近低资源语言“母语提问、跨语种找答案”的"
              "真实信息需求。两个基准在语言匹配方式、语料规模和答案形态上均有差异，能够检验同一套方法在不同低资源问答"
              "设定下的有效性。")

    heading(doc, "1.2 核心挑战", 2)
    body(doc, "围绕“面向低资源语言的检索增强推理系统”这一主线，本文将问题归纳为以下五个相互关联的挑战：")
    bullet(doc, "仅有几十条标注样本时，如何让 BM25 与稠密检索的分数尺度、融合权重以及嵌入各维度的可靠性自动适配当前基准，"
                "而不是依赖手工调参？", label="（1）少样本校准。")
    bullet(doc, "单一最优段落往往并不包含完整答案，或答案线索分布在若干关联段落中；如何在段落图上构造可解释的证据路径，"
                "并把路径证据反馈给重排，是提升召回与推理透明度的关键。", label="（2）多跳证据推理。")
    bullet(doc, "抽取式答案对片段边界十分敏感：年份、日期、人名、地点与数量等在斯瓦希里语问句中有不同的句法与线索；"
                "仅靠手工规则难以稳定权衡语义相似度、问句类型线索和段落先验。", label="（3）片段级答案选择。")
    bullet(doc, "在无 GPU 的条件下，嵌入编码、图构建、路径搜索与阅读器推理必须在可接受的时延内完成；同时，模型推理"
                "必须可复现，不能用“缓存副作用”或批次相关的数值差异污染实验结论。", label="（4）CPU 效率与可复现性。")
    bullet(doc, "系统给出的置信度是否可靠、对比提升是否具有统计显著性、人工评价是否真实完成，都需要严格定义并如实报告，"
                "避免夸大结论。", label="（5）可信评估。")

    heading(doc, "1.3 研究目标与主要工作", 2)
    body(doc, "本文的总体目标是：在完全 CPU-only 的条件下，实现一个面向低资源语言（斯瓦希里语）的检索增强推理系统 "
              "PamojaRAG，集成 A*/MCTS 路径搜索与少样本特征校准模块，在两个真实数据集上完成统一的“问题—方法—验证”闭环"
              "对比实验，并提供可复现的代码、数据划分、实验脚本与人工盲评工具。主要工作如下：")
    bullet(doc, "构建了可复现的双基准实验平台：清洗并去重 TyDiQA-SW 与 AfriQA-SW，构造标题与段落均与测试集不重叠的校准集"
                "和 1000 篇域内/随机干扰段落，所有划分与统计结果均由脚本生成并可一键复现。", label="（1）数据与评测平台。")
    bullet(doc, "提出少样本特征校准模块：按问句类型分层选取 K 条校准样本，以列表交叉熵分别学习四通道融合权重与嵌入各维度"
                "的对角度量权重，并保留正则先验，兼顾适配能力与小样本稳定性。", label="（2）检索校准。")
    bullet(doc, "设计段落证据图与加权 A*、PUCT-MCTS 联合路径搜索：边权融合 TF-IDF 词法相似度、专有名词 Jaccard 重叠与"
                "稠密相似度；路径评分综合锚点相关性、末端相关性、路径连贯度与查询词覆盖，搜索得到的路径先验以残差方式"
                "融入段落重排。", label="（3）证据路径搜索。")
    bullet(doc, "实现 34 维特征、列表排序损失训练的抽取式读者，使用“强制金段落 + 中性上下文”策略避免少样本下上下文特征"
                "的伪相关；并由校准集留出样本拟合 Platt 置信度校准器。", label="（4）校准式阅读器与置信度。")
    bullet(doc, "在两个基准上完成 12 组配置的主对比、8 组消融、配对自助法显著性检验、K 敏感性、置信度可靠性与分题型分析，"
                "并开源实现与中文盲评界面；对人工评估，本文如实报告当前完成状态而不编造评分。", label="（5）系统实验与可信评估。")


def build_section2(doc) -> None:
    heading(doc, "二、相关技术与工具准备", 1)
    heading(doc, "2.1 编程语言与运行环境", 2)
    body(doc, "本项目的全部代码采用 Python 实现，并在无 GPU 的 x64 计算机（Windows 11，CPU 8 逻辑线程）上完成训练、"
              "校准与评测。主要依赖包括：NumPy、SciPy 与 scikit-learn[22]（数值计算、TF-IDF 向量化、优化与评估）、"
              "tokenizers 与 onnxruntime（多语言 E5 的 CPU 推理）、Flask（人工盲评本地服务）、Matplotlib（论文图表）"
              "以及 python-docx（论文排版自动化）。所有依赖在 requirements.txt 与 pyproject.toml 中固定版本范围，"
              "并支持通过 pip 一键安装。")
    body(doc, "为便于复现，实验采用固定随机种子（SEED = 2026）贯穿数据划分、校准样本分层抽取、A*/MCTS 的平局打破、"
              "自助法重采样与 Platt 校准。校准与测试样本的选择、模型推理与结果汇总均由命令行入口 "
              "python -m pamoja_rag.cli 驱动，避免手工操作引入的不确定性。")

    heading(doc, "2.2 多语言嵌入模型与 ONNX 推理", 2)
    body(doc, "系统使用 intfloat/multilingual-e5-small[8,24] 作为稠密编码器。该模型基于多语言 MiniLM 架构，输出 384 维"
              "句向量，在超过 100 种语言的弱监督对比预训练[7]基础上进一步优化，能够把斯瓦希里语问句与英语或斯瓦希里语"
              "段落映射到同一向量空间。输入按 E5 约定添加“query:”或“passage:”前缀，经分词、截断（最大长度 256）、"
              "Transformer 编码、注意力掩码均值池化与 L2 归一化后得到句向量；两个向量的内积即为余弦相似度。")
    body(doc, "为了在 CPU 上高效运行，模型通过 ONNX Runtime[23] 加载官方导出的 ONNX 权重，而不依赖 PyTorch。调试过程中"
              "我们发现，官方 int8 量化权重（model_qint8_avx512_vnni.onnx）存在批次相关的数值不确定性：同一文本单独编码"
              "与成批编码的结果余弦差异可达 0.011–0.015，等长批次之间也有约 0.011 的差异，导致不同运行顺序下缓存结果"
              "不一致、实验不可复现。为此，本文改用批次不变的 model_O4.onnx（约 235 MB）：实测同一文本在不同批次组合下"
              "的输出差异为 0.0；代价是推理速度约慢一倍（批大小 64 时约 161 ms/批，而 int8 约 81 ms/批）。同时，嵌入缓存"
              "键纳入模型文件名，切换权重后自动失效旧缓存。该工程决策以少量时延换取了实验结论的可复现性。")

    heading(doc, "2.3 核心算法组件与工具", 2)
    body(doc, "系统涉及的核心算法组件及其来源如下：")
    bullet(doc, "稀疏检索采用 Okapi BM25[3]（k_{1}=1.5，b=0.75），在斯瓦希里语词项上统计词频与逆文档频率，擅长人名、"
                "地名、数字等精确匹配；稠密检索采用多语言 E5 余弦相似度；二者通过行内 z-score 标准化与 RRF[4]（平滑常数"
                "k=60）组成四个可融合通道。", label="（1）稀疏与稠密检索。")
    bullet(doc, "在段落图上分别使用加权 A*[11] 与 PUCT-MCTS[12,13] 搜索证据路径。A* 以路径得分为代价、结合可采纳"
                "启发式的加权上界优先扩展；MCTS 以 PUCT 公式平衡先验探索与回报利用，并采用 A* 的较优路径热启动。"
                "图上的推理路径检索思想与 Asai 等[14]、Sun 等[15]及多跳检索工作[16]一脉相承，但本文使用轻量级段落图与"
                "无监督边权，无需额外训练图检索器。", label="（2）路径搜索。")
    bullet(doc, "融合校准与读者排序均采用带 L2 正则的列表级 softmax 交叉熵（ListNet 风格[17]），以 L-BFGS-B 优化；"
                "置信度校准采用 Platt 缩放[18]，并以期望校准误差（ECE）与 Brier 分数[19,25]评估。", label="（3）列表排序与校准。")
    bullet(doc, "检索指标包括 Recall@1/5/10、MRR@10 与 NDCG@10[20]；问答指标包括精确匹配（EM）与词级 F1；统计显著性"
                "采用配对自助法[21]（1000 次重采样、双侧 p 值）。scikit-learn[22] 用于 TF-IDF 向量化与优化器底层；"
                "Flask 用于构建本地匿名 A/B 盲评界面。", label="（4）评价与统计工具。")

    heading(doc, "2.4 数据集来源与划分", 2)
    st_t = STATS.get("tydi_sw", {})
    st_a = STATS.get("afriqa_sw", {})
    body(doc, f"本文使用两个公开的斯瓦希里语问答基准，原始数据均通过脚本从官方发布地址下载并保留在 data/raw 目录中：")
    bullet(doc, "TyDiQA-GoldP[5] 斯瓦希里语训练集与开发集。开发集中的每个问题对应一个金段落，本文按规范化段落文本去重，"
                f"得到 {st_t.get('corpus_by_split', {}).get('test', 357)} 篇测试金段落，覆盖 {st_t.get('test_questions', 499)} 个"
                "测试问题；原始答案偏移为 UTF-8 字节偏移，预处理时转换为字符偏移并核验对齐。校准段落取自训练集中标题"
                f"从未出现在开发集的文档，共 {st_t.get('corpus_by_split', {}).get('calibration', 240)} 篇、对应 "
                f"{st_t.get('calibration_questions', 426)} 个校准问题；再从其余标题隔离的训练段落中随机抽取 1000 篇域内"
                "干扰段落。测试、校准、干扰三部分在标题与段落文本上均严格不重叠（重叠统计均为 0）。",
           label="（1）TyDiQA-SW（同语种抽取式）。")
    bullet(doc, "AfriQA[6] 斯瓦希里语—英语金段落文件（gold_span_passages.afriqa.swa.en.test.json）。问题为斯瓦希里语，"
                f"金段落为英语维基百科段落；按标题分组划分出 {st_a.get('calibration_questions', 80)} 个校准问题"
                f"（其中 {st_a.get('calibration_span_eval_questions', 72)} 个具备可对齐的英文答案片段）与 "
                f"{st_a.get('test_questions', 215)} 个测试问题（其中 {st_a.get('test_span_eval_questions', 183)} 个具备"
                f"可对齐片段）；去重后共有 {st_a.get('corpus_by_split', {}).get('gold', 289)} 篇金段落。此外，"
                "通过 Wikimedia API 随机抽取 1000 篇英语维基百科条目摘要作为开放域干扰段落。校准集与测试集在标题、"
                "段落上均无重叠。需要说明的是：AfriQA-SW 的检索指标在全部 215 个测试问题上计算，而 EM/F1 仅在 183 个"
                "答案片段经过核验对齐的问题上计算；测试题以英文枢轴答案作为金标准，与原始数据集设定一致。",
           label="（2）AfriQA-SW（跨语种开放检索）。")
    add_table(
        doc,
        "表 1　两个基准的数据划分统计（测试、校准、干扰三部分标题与段落均不重叠）",
        ["基准", "语料总量", "测试段落", "校准段落", "干扰段落", "测试题", "校准题", "答案评测题"],
        [
            ["TyDiQA-SW", str(st_t.get("corpus_total", 1597)),
             str(st_t.get("corpus_by_split", {}).get("test", 357)),
             str(st_t.get("corpus_by_split", {}).get("calibration", 240)), "1000",
             str(st_t.get("test_questions", 499)), str(st_t.get("calibration_questions", 426)),
             str(st_t.get("test_questions", 499))],
            ["AfriQA-SW", str(st_a.get("corpus_total", 1289)),
             str(st_a.get("corpus_by_split", {}).get("gold", 289)), "—", "1000",
             str(st_a.get("test_questions", 215)), str(st_a.get("calibration_questions", 80)),
             str(st_a.get("test_span_eval_questions", 183))],
        ],
        [0.95, 0.72, 0.68, 0.68, 0.68, 0.62, 0.62, 0.72],
        note="注：AfriQA-SW 的金段落由校准集与测试集共享同一去重语料，二者在标题与段落层面均不重叠（0 重叠）；"
             "其校准/测试段落列不在同一语料划分口径下，故以“—”表示。TyDiQA-SW 测试 Qtype 分布为 when 190、what 170、"
             "where 50、count 44、who 44、why 1；AfriQA-SW 为 what 81、who 50、when 46、count 23、where 14、how 1。",
    )


def build_section3(doc) -> None:
    heading(doc, "三、算法设计与实现", 1)
    heading(doc, "3.1 系统总览", 2)
    body(doc, "PamojaRAG 的整体结构如图 1 所示，可分为四个阶段：双通道检索与少样本校准、段落证据图与路径搜索、"
              "路径感知重排、校准式抽取阅读与置信度估计。系统对同一基准只使用 32 条校准样本拟合少数参数"
              "（4 个融合权重、384 个对角度量权重与 34 个读者特征权重；置信度用的 3 维 Platt 校准器另行使用未参与训练的"
              "留出校准样本拟合），所有测试问题均以零样本方式推理；除稀疏/稠密编码外，校准过程仅依赖校准集的段落"
              "相关性标签与答案片段标签。")
    add_figure(doc, FIG_DIR / "fig0_architecture.png",
               "图 1　PamojaRAG 系统总览：双通道检索、少样本校准、证据图 A*/MCTS 搜索、路径重排与校准式读者", width_in=5.7)

    heading(doc, "3.2 双通道检索与少样本特征校准", 2)
    body(doc, "给定问题 q 与语料段落 d，系统首先计算两路基础分数：BM25(q, d) 与 E5 稠密余弦相似度 "
              "s_{dense}(q, d)。直接相加不同尺度的分数并不可靠，因此对每个问题在全部段落上分别做行内 z-score "
              "标准化，并构造两路倒数排名融合特征，得到四个通道：z_{BM25}、z_{dense}、rrf_{BM25}、rrf_{dense}。"
              "其中 RRF 通道定义为 rrf(d) = 1/(k + rank(d))，k=60。融合分数为四通道的加权和：")
    equation(doc, "S_{fuse}(q, d) = Σ_{c=1}^{4} w_{c} · f_{c}(q, d)")
    body(doc, "权重 w 的先验设为 (0.10, 0.90, 0.05, 0.20)，在 K 条校准问题上以列表交叉熵学习，并使用 L2 正则把权重"
              "拉向该先验，避免 32 条样本过拟合：")
    equation(doc, "L_{w} = − (1/K) Σ_{i=1}^{K} log [ exp(τ · f(q_{i}, d_{i}^{+})ᵀw) / Σ_{d∈C_i} exp(τ · f(q_{i}, d)ᵀw) ] "
                  "+ λ_{w} ‖w − w_{prior}‖²")
    body(doc, "其中 C_{i} 由金段落与 16 个按当前分数挖掘的困难负段落组成（硬负样本）；温度 τ=2.0，λ_{w}=0.35，"
              "权重约束在 [0, 3]。L-BFGS-B 从先验权重出发优化。融合校准决定“如何在 BM25 与稠密分数之间分配信任”。")
    body(doc, "在此基础上，系统还引入对角度量校准，学习 384 维嵌入空间中每个维度在相似度计算中的可靠性。令对角权重为 "
              "w_{d} = exp(θ_{d})，对查询与段落向量做逐维缩放后重新 L2 归一化，再计算内积 s_{dense}^{θ}(q, d)；"
              "目标函数为在相同困难负样本上的列表交叉熵加上高斯先验 λ_{θ}‖θ‖²，并用 θ_{d} ∈ [−1.25, 1.25] 限制"
              "调整幅度（温度 0.08，λ_{θ}=0.08）：")
    equation(doc, "L_{θ} = − (1/K) Σ_{i=1}^{K} log softmax_{d∈C_i} ( s_{dense}^{θ}(q_{i}, d) / T_{θ} ) + λ_{θ} ‖θ‖²")
    body(doc, "默认情况下，度量校准直接在原始 E5 嵌入空间中进行；作为对照，白化变体先对语料嵌入做主成分白化（保留 90% "
              "方差、ε=10^{−2}），把查询与段落向量投影到白化空间后再学习对角度量权重，以检验“先去相关、再校准”与"
              "“直接在原空间校准”两种策略的差异。若关闭度量校准（pamoja_no_metric），稠密通道退回原始 E5 余弦相似度。"
              "融合后得到校准相关性向量 r，归一化到 [0,1] 作为后续路径搜索的锚点相关性。")

    heading(doc, "3.3 段落证据图与 A*/MCTS 路径搜索", 2)
    body(doc, "为了在段落层面进行可解释的多跳推理，系统在全部语料段落上构建无向加权图 G=(V, E)。每个段落为一个节点；"
              "两个节点 i、j 的边权由三部分加权：")
    equation(doc, "a_{ij} = 0.45 · cos_{TF-IDF}(i, j) + 0.25 · Jaccard(E_{i}, E_{j}) + 0.30 · cos_{dense}(i, j)")
    body(doc, "其中 TF-IDF 余弦采用 sublinear_tf 词袋表示；E_{i} 为启发式抽取的专有名词集合（标题中的实词，以及正文中"
              "位于句首之外的 capitalized 词），并仅对文档频率不超过 200 的实体计算共现重叠，以抑制高频词导致的稠密假边；"
              "cos_{dense} 直接使用多语言 E5 向量内积。每个节点保留边权最高的 8 个邻居（top-8），图规模在千级节点上"
              "可一次构建并复用。")
    body(doc, "在图上，从校准后的相关度向量 r 中选取前 8 个段落作为锚点，搜索节点数不超过 3 的简单路径 p=(v_{0}, …, v_{L})"
              "（|p|≤3，即最多包含两条边）。路径评分综合四类信号：锚点相关性、末端相关性、路径平均边权（连贯度）以及"
              "查询内容词在路径节点中的覆盖比例，并减去长度惩罚：")
    equation(doc, "Score(p) = 0.35·r(v_{0}) + 0.25·r(v_{L}) + 0.20·mean_{t} a(v_{t}, v_{t+1}) + 0.20·cov(p, q) − 0.05·(|p|−1)")
    body(doc, "**加权 A* 搜索。** 搜索以单节点锚点路径为初始堆元素，按 f(p)=Score(p)+0.85·h(p) 的最大堆展开，其中启发式 "
              "h(p) 取当前末端所有可行扩展的最大边际收益：末端相关性增量、0.5 倍边权连贯度项与查询词覆盖增量之和减去"
              "长度惩罚；若已到达最大深度则 h(p)=0。每个查询最多展开 96 次，并限制入堆规模；相同路径仅入堆一次，"
              "以查询标识派生稳定种子打破平局，保证结果可复现。A* 输出按路径得分排序的候选路径。")
    body(doc, "**PUCT-MCTS 搜索。** 搜索树以空路径为根，根节点的子节点为全部锚点，先验正比于锚点相关度；其余节点的动作"
              "为末端节点的未访问邻居，先验正比于边权与 (0.25+末端相关度) 的乘积。每次模拟按 PUCT 准则选择子节点：")
    equation(doc, "π(s, a) = Q(s, a) + c_{puct} · P(s, a) · √(N(s)) / (1 + N(s, a)),　c_{puct} = 1.25")
    body(doc, "其中 Q 为归一化回报均值（将路径分数线性映射到 [0,1]），P 为先验，N 为访问计数。新扩展节点通过带偏随机游走"
              "完成 rollout，回报为 rollout 路径的归一化得分，并沿搜索路径回传。MCTS 执行 64 次模拟，并使用 A* 的前 4 条"
              "路径进行热启动（把对应树节点的访问计数与价值预置为热启动路径的回报）。合并 A* 与 MCTS 的全部候选路径、"
              "按节点序列去重后，按得分取前 12 条路径；若其中多跳路径少于 4 条，则保留得分最高的多跳路径补足。"
              "随后将每条路径的归一化得分按位置以 0.55^{pos} 衰减（锚点位置权重最大，后续支撑节点递减），并以逐节点"
              "取最大值的方式聚合成路径先验 π_{path}(d)。最终用于阅读器的段落重排分数为：")
    equation(doc, "r̃(d) = r(d) + 0.50 · π_{path}(d),　随后对 r̃ 做行内 min-max 归一化")
    body(doc, "路径先验仅作为相关性分数的残差增强，不覆盖原始检索信号；这一设计既保留了检索器对单跳答案的排序能力，"
              "又让沿证据链可达、且与查询词覆盖更好的支撑段落获得更高权重。")

    heading(doc, "3.4 校准式抽取阅读器与置信度估计", 2)
    body(doc, "阅读器从重排后的前 5 个段落中切分句子并生成候选答案片段，候选包括专有名词短语、数字/年份/时间表达、"
              "数量词、人名与地名线索词之后的短语以及标题式短语等，并过滤纯停用词与过长片段。对每个候选片段 c，系统"
              "提取 34 维特征，对应代码中的五组：（i）片段形态特征（词数/字符长度对数、大写比例、是否含数字/年份/数词、"
              "首字母大写连续串）；（ii）语义相似度特征（片段与问题的 E5 余弦 q_span_cos、所在句子与问题的余弦 q_sent_cos，"
              "以及二者在当前问题候选列表内的 z-score）；（iii）词法与句法位置特征（问题内容词在片段/句中的覆盖率、"
              "Jaccard 系数、片段是否照抄问题、句子相对位置、片段占句比例、片段 IDF 统计、所在句是否为标题句）；"
              "（iv）问句类型线索特征（what/who/where/when/count/why 对应的线索词与实体形态匹配、大写人名线索后的词、"
              "介词后的位置短语）；（v）段落上下文特征（段落基础检索分归一化、段落排名先验、路径先验、段落重排归一化分）。")
    body(doc, "记候选特征向量为 x_{c}，其得分为线性函数 s_{c}=w^{T}z_{c}+b，其中 z_{c} 为按训练集均值方差标准化并"
              "截断到 [−4,4] 的特征。系统以人工设定的启发式权重 w_{prior} 作为先验，将问题视为“从同一问题的候选列表"
              "中选出所有正片段”的列表级多正例排序任务：正片段为与金答案完全对齐（规范化文本相等、偏移匹配或 token F1"
              " ≥ 0.9）且落在金段落内的候选，记其集合为 P_{i}。损失函数为：")
    equation(doc, "L_{w} = − (1/K) Σ_{i=1}^{K} log [ Σ_{c∈P_i} exp(s_{c}) / Σ_{c∈C_i} exp(s_{c}) ] + λ_{r} ‖w − w_{prior}‖²")
    body(doc, "其中 λ_{r}=4.0，温度固定为 1.0，由 L-BFGS-B 从先验权重出发优化。K=32 的校准样本中若前 5 个阅读器段落"
              "未召回金段落，系统会把金段落追加到候选列表用于训练，但将该样本的四个段落上下文特征（段落基础分、重排分、"
              "路径先验、段落排名）强制置零（neutral context），以免模型错误学到“路径先验天然为负”的伪相关；这是本项目"
              "在调试中修正读者校准性能倒退的关键实现。推理时取得分最高的候选作为答案，其得分记为 reader_{score}；"
              "答案置信度由校准集留出的样本（训练读者所用的 32 条之外的同分布校准问题）拟合 Platt 校准器得到：")
    equation(doc, "p(correct | c) = σ( w_{cal}^{T} [s_{1}, s_{2}, s_{1}−s_{2}] + b_{cal} ),　"
                  "其中 s_{1}, s_{2} 为前两名候选得分")
    body(doc, "将 Platt 校准器与未经校准的朴素基线 σ(s_{1}−s_{2}) 在测试集上比较 ECE 与 Brier 分数，以检验"
              "“模型自信程度是否与答对概率一致”。")

    heading(doc, "3.5 复杂度、缓存与可复现性设计", 2)
    body(doc, "在 CPU-only 约束下，系统的主要开销来自三处：语料与问句的 E5 编码、段落图构建以及阅读器对候选片段的"
              "嵌入编码。为此，本文实现了多层复用：（i）语料、校准问句、测试问句与候选片段的 E5 嵌入均按键值缓存，"
              "缓存键包含 ONNX 模型文件名、最大长度、前缀标记与文本内容，切换模型或修改文本会自动失效；（ii）BM25 倒排表、"
              "段落图、TF-IDF 矩阵与白化投影在基准加载阶段一次构建，供全部 12 组配置与 K 敏感性实验共享；（iii）校准阶段"
              "只需优化低维参数（4+384+34 维），每次配置的拟合时间在秒级，测试阶段每查询时延主要取决于阅读器候选规模"
              "与段落数量。批次不变模型、固定随机种子与逐配置结果文件（JSONL 记录 + JSON 汇总）共同保证了从原始数据到"
              "论文图表的端到端可复现。")


# ----------------------------------------------------------------------------
# Section 4: results and analysis
# ----------------------------------------------------------------------------
MAIN_METRICS = [("recall@1", "R@1"), ("recall@5", "R@5"), ("mrr@10", "MRR@10"),
                ("ndcg@10", "NDCG@10"), ("em", "EM"), ("f1", "F1")]
ABL_METRICS = [("recall@1", "ΔR@1"), ("mrr@10", "ΔMRR"), ("f1", "ΔF1"), ("em", "ΔEM")]
CONFIG_TABLE_ROWS = [
    ("bm25", "BM25 稀疏", "—", "启发式", "0", "稀疏词项检索基线"),
    ("dense", "E5 稠密", "—", "启发式", "0", "稠密语义检索基线"),
    ("hybrid", "RRF（BM25+E5）", "—", "启发式", "0", "无校准的等权混合基线"),
    ("pamoja_zeroshot", "校准检索（先验权重）", "A*+MCTS", "启发式", "0", "零样本：不使用任何少样本校准"),
    ("pamoja_no_path", "校准检索", "—", "校准读者", "32", "消融：去掉路径搜索"),
    ("pamoja_astar", "校准检索", "仅 A*", "校准读者", "32", "消融：仅保留 A* 搜索"),
    ("pamoja_mcts", "校准检索", "仅 MCTS", "校准读者", "32", "消融：仅保留 PUCT-MCTS 搜索"),
    ("pamoja_no_fusion", "仅度量校准（dense 通道）", "A*+MCTS", "校准读者", "32", "消融：去掉四通道融合校准"),
    ("pamoja_no_metric", "仅融合校准", "A*+MCTS", "校准读者", "32", "消融：去掉对角度量校准"),
    ("pamoja_whitening", "白化空间校准检索", "A*+MCTS", "校准读者", "32", "变体：度量校准在阻尼白化空间进行"),
    ("pamoja_heuristic_reader", "校准检索", "A*+MCTS", "启发式", "32", "消融：去掉读者校准"),
    ("pamoja_full", "校准检索", "A*+MCTS", "校准读者", "32", "完整模型 PamojaRAG"),
]


def _pct(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return f"{100.0 * v:.1f}%"


def _rel(a, b, up="高于", down="低于", eq="持平于", tol=0.0005) -> str:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return "—"
    if not (math.isfinite(a) and math.isfinite(b)):
        return "—"
    if abs(a - b) < tol:
        return eq
    return up if a > b else down


def _has(bench: str, cids=("bm25", "dense", "hybrid", "pamoja_zeroshot", "pamoja_full")) -> bool:
    return all(c in MAIN.get("benchmarks", {}).get(bench, {}) for c in cids)


def _table_configs(doc) -> None:
    rows = [[cid, ret, search, reader, k, purpose] for cid, ret, search, reader, k, purpose in CONFIG_TABLE_ROWS]
    add_table(
        doc,
        "表 2　对比实验的 12 组配置（全部配置共享同一语料、图、嵌入与随机种子）",
        ["配置 ID", "检索", "路径搜索", "阅读器", "校准 k", "说明"],
        rows, [1.42, 1.08, 0.62, 0.66, 0.46, 1.42],
        font_size=8.0,
        note="注：所有“校准检索”配置均以 K=32 条按问句类型分层抽取的校准问题拟合融合权重与（或）对角度量；"
             "pamoja_zeroshot 的融合权重取先验值且不拟合度量校准。",
    )


def _main_table(doc, bench: str, caption: str) -> None:
    rows, bold = [], set()
    for cid in CONFIG_ORDER:
        e = entry(bench, cid)
        if not e:
            continue
        m = e.get("metrics", {})
        lat = e.get("latency", {}) or {}
        rows.append([CONFIG_LABELS[cid]] + [f3(m.get(k)) for k, _ in MAIN_METRICS] + [f1d(lat.get("avg_total_ms"))])
        if cid == "pamoja_full":
            bold.add(len(rows) - 1)
    if not rows:
        return
    add_table(
        doc, caption,
        ["配置"] + [lab for _, lab in MAIN_METRICS] + ["ms/q"],
        rows, [1.62, 0.52, 0.52, 0.58, 0.66, 0.5, 0.5, 0.52],
        font_size=8.2, bold_rows=bold, shade_rows={i: "EEF3FB" for i in bold},
        note="注：加粗并浅底纹的行为完整模型 PamojaRAG。检索指标在全部测试问题上计算；EM/F1 仅在答案可评测子集上计算"
             "（TyDiQA-SW 499 题，AfriQA-SW 183 题）；ms/q 为热缓存条件下的平均每查询耗时（含路径搜索与阅读器），"
             "首组配置承担冷缓存构建，因此时延只作量级参考。",
    )


def _main_analysis(bench: str) -> list[str]:
    lab = BENCH_LABELS[bench]
    if not _has(bench):
        return [f"{lab} 的主对比实验尚未全部完成，暂不作结果分析。"]
    g = lambda cid, k: mval(bench, cid, k)
    out = []
    out.append(
        f"在 {lab} 上，稠密检索 dense 的检索与问答表现{_rel(g('dense', 'recall@1'), g('bm25', 'recall@1'))} BM25："
        f"R@1 为 {f3(g('dense', 'recall@1'))} 对 {f3(g('bm25', 'recall@1'))}，MRR@10 为 {f3(g('dense', 'mrr@10'))} 对 "
        f"{f3(g('bm25', 'mrr@10'))}，F1 为 {f3(g('dense', 'f1'))} 对 {f3(g('bm25', 'f1'))}。无校准的 RRF 混合 hybrid "
        f"取得 R@1={f3(g('hybrid', 'recall@1'))}、MRR@10={f3(g('hybrid', 'mrr@10'))}、F1={f3(g('hybrid', 'f1'))}，"
        f"三项分别{_rel(g('hybrid', 'recall@1'), g('dense', 'recall@1'))}、{_rel(g('hybrid', 'mrr@10'), g('dense', 'mrr@10'))}、"
        f"{_rel(g('hybrid', 'f1'), g('dense', 'f1'))} dense。PamojaRAG 零样本（k=0，融合权重退化为先验、稠密通道不"
        f"校准、阅读器为启发式）取得 R@1={f3(g('pamoja_zeroshot', 'recall@1'))}、MRR@10={f3(g('pamoja_zeroshot', 'mrr@10'))}、"
        f"F1={f3(g('pamoja_zeroshot', 'f1'))}。"
    )
    out.append(
        f"完整模型 pamoja_full 的结果为 R@1={f3(g('pamoja_full', 'recall@1'))}、R@5={f3(g('pamoja_full', 'recall@5'))}、"
        f"MRR@10={f3(g('pamoja_full', 'mrr@10'))}、NDCG@10={f3(g('pamoja_full', 'ndcg@10'))}、EM={f3(g('pamoja_full', 'em'))}、"
        f"F1={f3(g('pamoja_full', 'f1'))}。"
    )
    best = {}
    for k, _ in MAIN_METRICS:
        cands = [(cid, mval(bench, cid, k)) for cid in CONFIG_ORDER if cid in MAIN.get("benchmarks", {}).get(bench, {})]
        cands = [(cid, v) for cid, v in cands if isinstance(v, (int, float)) and math.isfinite(float(v))]
        if cands:
            best[k] = max(cands, key=lambda kv: kv[1])[0]
    full_best = [labk for k, labk in MAIN_METRICS if best.get(k) == "pamoja_full"]
    if len(full_best) == len(MAIN_METRICS):
        out.append("在全部 6 项指标（R@1、R@5、MRR@10、NDCG@10、EM、F1）上，完整模型均位列 12 组配置第一。")
    elif full_best:
        others = "；".join(f"{labk}→{CONFIG_LABELS.get(best[k], best[k])}" for k, labk in MAIN_METRICS
                           if k in best and best[k] != "pamoja_full")
        out.append(f"完整模型在 {'、'.join(full_best)} 上位列 12 组配置第一；其余指标的最高配置为：{others}。")
    elif best:
        others = "；".join(f"{labk}→{CONFIG_LABELS.get(best[k], best[k])}" for k, labk in MAIN_METRICS if k in best)
        out.append(f"完整模型未在单项指标上居首，各指标最高配置为：{others}。")

    def cmp_part(ref: str, ref_lab: str) -> str:
        parts = []
        for k, labk in [("recall@1", "R@1"), ("mrr@10", "MRR@10"), ("em", "EM"), ("f1", "F1")]:
            c = comp(bench, ref, k)
            parts.append(f"{labk} Δ={sgn(c.get('diff'))}（p={pval(c.get('p_value'))}）")
        return f"相对 {ref_lab}：" + "，".join(parts)

    out.append("配对自助法检验（Δ=完整模型−对照，括号内为双侧 p 值）显示，"
               + cmp_part("dense", "dense") + "；" + cmp_part("hybrid", "hybrid") + "。")
    return out


def _fit_summary_text(bench: str) -> str:
    e = entry(bench, "pamoja_full")
    if not e:
        return ""
    fs = e.get("fit_summary", {}) or {}
    fw = fs.get("fusion_weights") or []
    met = fs.get("metric") or {}
    rd = fs.get("reader") or {}
    lab = BENCH_LABELS[bench]
    chunks = [f"{lab}："]
    if fw:
        chunks.append("融合权重 (bm25_z, dense_z, rrf_bm25, rrf_dense)=(" + ", ".join(f"{float(w):.3f}" for w in fw) + ")；")
    if met:
        chunks.append(
            f"对角度量校准有效维度 {met.get('effective_dims', '—')} 个（权重>1.1），权重范围 "
            f"[{f2(met.get('weight_min'))}, {f2(met.get('weight_max'))}]，校准损失由 {f3(met.get('initial_loss'))} "
            f"降至 {f3(met.get('final_loss'))}；"
        )
    if rd and rd.get("n_used_examples") is not None:
        chunks.append(
            f"读者校准实际使用 {rd.get('n_used_examples', '—')}/{rd.get('n_examples', '—')} 条样本，其中强制追加金段落 "
            f"{rd.get('n_forced_gold', '—')} 条，候选行中正例 {rd.get('n_positive_rows', '—')}、负例 "
            f"{rd.get('n_negative_rows', '—')}；"
        )
    fit_s = (e.get("latency", {}) or {}).get("fit_seconds")
    if fit_s is not None:
        chunks.append(f"整组拟合耗时 {f1d(fit_s)} 秒。")
    return "".join(chunks)


def _ablation_table(doc, bench: str, caption: str) -> None:
    if not entry(bench, "pamoja_full"):
        return
    ids = ["dense", "hybrid"] + ABLATION_ORDER
    rows = []
    for cid in ids:
        if not entry(bench, cid):
            continue
        row = [CONFIG_LABELS.get(cid, cid)]
        for k, _ in ABL_METRICS:
            c = comp(bench, cid, k)
            row.append(f"{sgn(c.get('diff'))}{sig_mark(c.get('p_value'))}")
            row.append(pval(c.get("p_value")))
        rows.append(row)
    if not rows:
        return
    headers = ["配置（对照）", "ΔR@1", "p", "ΔMRR", "p", "ΔF1", "p", "ΔEM", "p"]
    widths = [1.42, 0.52, 0.44, 0.52, 0.44, 0.52, 0.44, 0.52, 0.44]
    add_table(
        doc, caption, headers, rows, widths, font_size=7.8,
        note="注：Δ = PamojaRAG 完整模型 − 该配置（正值表示完整模型更优）；p 为配对自助法（1000 次重采样）双侧检验；"
             "差异格中的星号标记（1–3 个）分别表示 p<0.05、p<0.01、p<0.001，未标注表示不显著。前两行为无校准基线，"
             "其余为完整模型的单项消融或变体。",
    )


def _ablation_analysis(bench: str) -> list[str]:
    lab = BENCH_LABELS[bench]
    if not entry(bench, "pamoja_full") or any(not entry(bench, c) for c in ABLATION_ORDER):
        return [f"{lab} 的消融实验尚未全部完成，暂不作分析。"]
    out = []
    for metric, name in [("f1", "F1"), ("mrr@10", "MRR@10")]:
        rows = []
        for cid in ABLATION_ORDER:
            c = comp(bench, cid, metric)
            d, p = c.get("diff"), c.get("p_value")
            if isinstance(d, (int, float)) and math.isfinite(float(d)) and p is not None:
                rows.append((float(d), cid, float(p)))
        pos = sorted([r for r in rows if r[2] < 0.05 and r[0] > 0], key=lambda t: t[0], reverse=True)
        neg = sorted([r for r in rows if r[2] < 0.05 and r[0] < 0], key=lambda t: t[0])
        n_ns = len(rows) - len(pos) - len(neg)
        segs = []
        if pos:
            segs.append("完整模型显著领先：" + "；".join(
                f"{ABLATION_LABELS[cid]}（Δ{name}={sgn(d)}，p={pval(p)}）" for d, cid, p in pos[:5]))
        if neg:
            segs.append("完整模型显著落后：" + "；".join(
                f"{ABLATION_LABELS[cid]}（Δ{name}={sgn(d)}，p={pval(p)}）" for d, cid, p in neg))
        if n_ns:
            segs.append(f"其余 {n_ns} 项差异不显著（p≥0.05）")
        if segs:
            out.append(f"在 {lab} 上以 {name} 衡量（Δ=完整模型−消融配置）：" + "；".join(segs) + "。")
    return out


def _fit_summary_bullets() -> list[str]:
    return [t for t in (_fit_summary_text(b) for b in BENCHMARKS) if t]


def _k_table(doc) -> bool:
    rows = []
    for bench in BENCHMARKS:
        brows = KS.get(bench, {})
        for k in sorted(brows, key=lambda s: int(s)):
            e = brows[k]
            m = e.get("metrics", {})
            lat = e.get("latency", {}) or {}
            rows.append([BENCH_LABELS[bench], str(k), f3(m.get("recall@1")), f3(m.get("recall@5")),
                         f3(m.get("mrr@10")), f3(m.get("ndcg@10")), f3(m.get("em")), f3(m.get("f1")),
                         f1d(lat.get("fit_seconds")), f1d(lat.get("avg_total_ms"))])
    if not rows:
        return False
    add_table(
        doc, "表 7　少样本校准规模 K 的敏感性（完整模型配置，K=0 即零样本）",
        ["基准", "K", "R@1", "R@5", "MRR@10", "NDCG@10", "EM", "F1", "拟合 s", "ms/q"],
        rows, [0.78, 0.36, 0.44, 0.44, 0.5, 0.56, 0.42, 0.42, 0.48, 0.48],
        font_size=8.0,
        note="注：K 从校准集中按问句类型分层抽取（种子 2026）；主实验固定使用预先设定的 K=32，本表仅用于观察趋势，"
             "不依据测试集结果反向挑选 K。拟合 s 为该校准配置的整组拟合耗时（秒）。",
    )
    return True


def _k_analysis() -> list[str]:
    out = []
    for bench in BENCHMARKS:
        rows = KS.get(bench, {})
        if not rows:
            out.append(f"{BENCH_LABELS[bench]} 的 K 敏感性实验尚未完成。")
            continue
        keys = sorted(rows, key=lambda s: int(s))
        kv = lambda k, m: rows.get(str(k), {}).get("metrics", {}).get(m, float("nan"))
        lab = BENCH_LABELS[bench]
        if "0" in rows and "8" in rows and "32" in rows:
            out.append(
                f"{lab}：K 从 0 增至 32 时，R@1 由 {f3(kv(0, 'recall@1'))} 变为 {f3(kv(32, 'recall@1'))}，"
                f"MRR@10 由 {f3(kv(0, 'mrr@10'))} 变为 {f3(kv(32, 'mrr@10'))}，F1 由 {f3(kv(0, 'f1'))} 变为 "
                f"{f3(kv(32, 'f1'))}；K=8 时 F1 已达 {f3(kv(8, 'f1'))}，说明少量校准样本即可带来大部分答案质量收益。"
            )
        f1s = {k: float(kv(k, "f1")) for k in keys if math.isfinite(float(kv(k, "f1")))}
        mrrs = {k: float(kv(k, "mrr@10")) for k in keys if math.isfinite(float(kv(k, "mrr@10")))}
        if f1s and mrrs:
            best_f1 = max(f1s, key=lambda k: f1s[k])
            worst_f1 = min(f1s, key=lambda k: f1s[k])
            best_mrr = max(mrrs, key=lambda k: mrrs[k])
            out.append(
                f"在观测的 K 取值（{'、'.join(keys)}）中，F1 最高出现在 K={best_f1}（{f3(f1s[best_f1])}），最低出现在 "
                f"K={worst_f1}（{f3(f1s[worst_f1])}），随 K 的变化并不单调；MRR@10 最高出现在 K={best_mrr}"
                f"（{f3(mrrs[best_mrr])}），不同 K 之间的极差为 {f3(max(mrrs.values()) - min(mrrs.values()))}。"
            )
        fits = [float((rows[k].get("latency", {}) or {}).get("fit_seconds", float("nan"))) for k in keys]
        fits = [v for v in fits if math.isfinite(v)]
        ms = [float((rows[k].get("latency", {}) or {}).get("avg_total_ms", float("nan")))
              for k in keys if int(k) > 0]
        ms = [v for v in ms if math.isfinite(v)]
        if fits and ms:
            out.append(
                f"整组拟合耗时随 K 从 {f1d(fits[0])} s 增至 {f1d(fits[-1])} s，但拟合完成后的单查询平均时延保持在 "
                f"{f1d(min(ms))}–{f1d(max(ms))} ms（K≥8），K 的代价主要在一次性的校准拟合阶段。"
            )
    return out


def _reliability_table(doc) -> bool:
    rows = []
    for bench in BENCHMARKS:
        r = REL.get(bench)
        if not r:
            continue
        naive = r.get("naive_sigmoid_margin", {}) or {}
        platt = r.get("platt", {}) or {}
        rows.append([BENCH_LABELS[bench], "σ(s1−s2)（未校准）", f3(naive.get("ece")), f3(naive.get("brier")),
                     str(naive.get("n", r.get("test_valid_n", "—"))), "朴素边际置信度"])
        if r.get("status") == "platt_fitted":
            rows.append([BENCH_LABELS[bench], "Platt（3 维边际特征）", f3(platt.get("ece")), f3(platt.get("brier")),
                         str(platt.get("n", "—")),
                         f"留出校准样本拟合（有效 n={r.get('holdout_valid_n', '—')}）"])
        else:
            rows.append([BENCH_LABELS[bench], "Platt（3 维边际特征）", "—", "—", str(platt.get("n", "—")),
                         f"未拟合（状态：{r.get('status', '无数据')}）"])
    if not rows:
        return False
    add_table(
        doc, "表 8　答案置信度的可靠性比较（正确性定义为 token F1 ≥ 0.5）",
        ["基准", "置信度估计", "ECE↓", "Brier↓", "n", "说明"],
        rows, [0.75, 1.38, 0.5, 0.55, 0.42, 2.1],
        font_size=8.0,
        note="注：ECE 与 Brier 越低越好；n 为参与评估的测试题数（具备有效答案候选且答案可评测）。Platt 校准器仅使用"
             "训练读者所用的 32 条之外、未参与拟合的同分布校准问题（留出集）进行拟合，不接触测试集。",
    )
    return True


def _reliability_analysis() -> list[str]:
    out = []
    for bench in BENCHMARKS:
        r = REL.get(bench)
        lab = BENCH_LABELS[bench]
        if not r:
            out.append(f"{lab} 的置信度可靠性实验尚未完成。")
            continue
        naive = r.get("naive_sigmoid_margin", {}) or {}
        platt = r.get("platt", {}) or {}
        status = r.get("status", "")
        if status == "platt_fitted":
            e_naive, e_platt = float(naive.get("ece", float("nan"))), float(platt.get("ece", float("nan")))
            b_naive, b_platt = float(naive.get("brier", float("nan"))), float(platt.get("brier", float("nan")))
            verdict_e = "下降" if e_platt < e_naive else "未下降"
            verdict_b = "下降" if b_platt < b_naive else "未下降"
            n_test = max(int(r.get("test_valid_n", 0) or 0), 1)
            hc = int(r.get("holdout_correct_n", 0) or 0)
            nbins = [b for b in (r.get("bins_naive") or []) if b.get("n", 0) > 0]
            naive_extra = ""
            if nbins:
                nd = max(nbins, key=lambda b: b.get("n", 0))
                naive_extra = (f"（未校准分数在 {nd.get('n', 0)}/{n_test} 题上集中于 "
                               f"{f2(nd.get('lo', 0.0))}–{f2(nd.get('hi', 0.0))} 区间，平均输出 {f3(nd.get('conf'))}，"
                               f"实际正确率仅 {f3(nd.get('acc'))}）")
            out.append(
                f"{lab}（测试有效 n={r.get('test_valid_n', '—')}，按 F1≥0.5 的答对率为 "
                f"{f3(r.get('test_accuracy_f1_0.5'))}）：未校准的 σ(s1−s2) 的 ECE={f3(e_naive)}、Brier={f3(b_naive)}"
                f"{naive_extra}；用 {r.get('holdout_valid_n', '—')} 条留出校准样本（其中答对 {hc} 条）拟合的 Platt "
                f"校准器 ECE={f3(e_platt)}、Brier={f3(b_platt)}，ECE {verdict_e}、Brier {verdict_b}。"
            )
            bins = [b for b in (r.get("bins_platt") or []) if b.get("n", 0) > 0]
            if bins:
                dom = max(bins, key=lambda b: b.get("n", 0))
                hv = r.get("holdout_valid_n", "—")
                strength = "较弱" if hc < 10 else "有限"
                out.append(
                    f"分箱结果显示 Platt 输出的置信度高度集中：{lab} 有 {dom.get('n', 0)}/{n_test} 道测试题落在 "
                    f"{f2(dom.get('lo', 0.0))}–{f2(dom.get('hi', 0.0))} 区间（该箱平均置信 {f3(dom.get('conf'))}，实际正确率 "
                    f"{f3(dom.get('acc'))}）。这说明 ECE 与 Brier 的下降主要来自把过度自信的未校准分数校正到基础正确率"
                    f"附近，而非置信度获得了很强的逐题区分能力；留出校准集中答对样本为 {hc}/{hv} 条，拟合监督信号"
                    f"{strength}，应将其视为纠偏后的总体风险提示，而非精确的逐题答对概率预测。"
                )
        else:
            out.append(
                f"{lab}：留出校准样本中有效标签不足（有效 n={r.get('holdout_valid_n', '—')}），Platt 校准器未能拟合"
                f"（状态：{status or '无数据'}）；表 8 仅报告未校准基线的 ECE={f3(naive.get('ece'))}、"
                f"Brier={f3(naive.get('brier'))}，不对 Platt 效果作结论。"
            )
    return out


def _search_table(doc) -> bool:
    rows = []
    for bench in BENCHMARKS:
        for cid in ("pamoja_astar", "pamoja_mcts", "pamoja_full"):
            e = entry(bench, cid)
            if not e:
                continue
            s = e.get("search", {}) or {}
            rows.append([
                BENCH_LABELS[bench], CONFIG_LABELS.get(cid, cid),
                f2(s.get("avg_n_paths")), _pct(s.get("multihop_top_path_rate")),
                f2(s.get("avg_top_path_length")), f2(s.get("avg_top_path_coverage")),
                f3(s.get("avg_top_path_score")), f1d(s.get("avg_astar_expansions")),
                f1d(s.get("avg_mcts_tree_nodes")),
            ])
    if not rows:
        return False
    add_table(
        doc, "表 9　路径搜索行为统计（测试集逐查询平均）",
        ["基准", "配置", "候选路径数", "多跳占比", "路径节点数", "查询词覆盖", "路径得分", "A* 展开", "MCTS 树节点"],
        rows, [0.72, 1.05, 0.55, 0.55, 0.55, 0.6, 0.52, 0.52, 0.58],
        font_size=7.8,
        note="注：“多跳占比”指按得分排序的候选路径中存在多节点路径（节点数>1）的查询比例；“路径节点数”“查询词覆盖”"
             "“路径得分”统计最高分路径；A* 展开与 MCTS 树节点分别为平均展开次数与搜索树节点数，仅对应启用的搜索策略。",
    )
    return True


def _search_analysis() -> list[str]:
    out = []
    for bench in BENCHMARKS:
        lab = BENCH_LABELS[bench]
        if not all(c in entry(bench, c) for c in ("pamoja_no_path", "pamoja_full")):
            continue
        e = entry(bench, "pamoja_full")
        s = e.get("search", {}) or {}
        parts = []
        for cid, name in [("pamoja_no_path", "去掉路径搜索"), ("pamoja_astar", "仅 A*"), ("pamoja_mcts", "仅 MCTS")]:
            c1, c2, c3, c4 = (comp(bench, cid, "recall@1"), comp(bench, cid, "recall@5"),
                              comp(bench, cid, "mrr@10"), comp(bench, cid, "f1"))
            parts.append(
                f"{name}：ΔR@1={sgn(c1.get('diff'))}（p={pval(c1.get('p_value'))}）、"
                f"ΔR@5={sgn(c2.get('diff'))}（p={pval(c2.get('p_value'))}）、"
                f"ΔMRR={sgn(c3.get('diff'))}（p={pval(c3.get('p_value'))}）、"
                f"ΔF1={sgn(c4.get('diff'))}（p={pval(c4.get('p_value'))}）"
            )
        out.append(
            f"{lab}：完整模型平均返回 {f2(s.get('avg_n_paths'))} 条候选路径，多跳路径查询占比 {_pct(s.get('multihop_top_path_rate'))}，"
            f"最高分路径平均含 {f2(s.get('avg_top_path_length'))} 个节点、查询词覆盖 {f2(s.get('avg_top_path_coverage'))}、"
            f"路径得分 {f3(s.get('avg_top_path_score'))}；A* 平均展开 {f1d(s.get('avg_astar_expansions'))} 次，MCTS 搜索树"
            f"平均 {f1d(s.get('avg_mcts_tree_nodes'))} 个节点。相对完整模型的检索指标差值：{'；'.join(parts)}。"
        )
    return out


def _qtype_analysis() -> list[str]:
    out = []
    for bench in BENCHMARKS:
        e = entry(bench, "pamoja_full")
        d = entry(bench, "dense")
        if not e or not d:
            continue
        lab = BENCH_LABELS[bench]
        fq = e.get("qtypes", {}) or {}
        dq = d.get("qtypes", {}) or {}
        common = [qt for qt in fq if fq[qt].get("n", 0) >= 10 and qt in dq]
        if not common:
            continue
        best = max(common, key=lambda qt: float(fq[qt].get("f1", float("nan"))))
        worst = min(common, key=lambda qt: float(fq[qt].get("f1", float("nan"))))
        ups = [qt for qt in common if float(fq[qt].get("f1", 0)) > float(dq[qt].get("f1", 0)) + 1e-9]
        down = [qt for qt in common if float(fq[qt].get("f1", 0)) < float(dq[qt].get("f1", 0)) - 1e-9]
        out.append(
            f"{lab}（仅统计题量 n≥10 的题型）：完整模型 F1 最高的题型为 {best}（n={fq[best].get('n')}，"
            f"F1={f3(fq[best].get('f1'))}，EM={f3(fq[best].get('em'))}），最低的为 {worst}（n={fq[worst].get('n')}，"
            f"F1={f3(fq[worst].get('f1'))}）。与 dense 相比，完整模型在 {len(ups)} 个题型上 F1 更高、在 {len(down)} 个题型上"
            f"更低（{('、'.join(down)) if down else '无'}）。"
        )
    return out


def _overall_main_summary() -> list[str]:
    paras = []
    for bench in BENCHMARKS:
        if not _has(bench):
            continue
        lab = BENCH_LABELS[bench]
        base_ids = ["bm25", "dense", "hybrid"]
        f1_best = max(base_ids, key=lambda c: mval(bench, c, "f1"))
        r1_best = max(base_ids, key=lambda c: mval(bench, c, "recall@1"))
        cf, cr = comp(bench, f1_best, "f1"), comp(bench, r1_best, "recall@1")
        paras.append(
            f"{lab}：相对 F1 最高的无校准基线（{CONFIG_LABELS[f1_best]}），完整模型 F1 变化 {sgn(cf.get('diff'))}"
            f"（p={pval(cf.get('p_value'))}）；相对 R@1 最高的无校准基线（{CONFIG_LABELS[r1_best]}），R@1 变化 "
            f"{sgn(cr.get('diff'))}（p={pval(cr.get('p_value'))}）。"
        )
    return paras


def _record_f1(records: list[dict]) -> dict:
    from pamoja_rag.metrics import per_query_answers
    vals = per_query_answers(records)["f1"]
    return {r["qid"]: float(v) for r, v in zip(records, vals)}


def _pick_cases() -> list[dict]:
    cases = []
    for bench in BENCHMARKS:
        fp = RESULTS_DIR / bench / "pamoja_full_test_records.jsonl"
        dp = RESULTS_DIR / bench / "dense_test_records.jsonl"
        if not (fp.exists() and dp.exists()):
            continue
        full, dense = _read_jsonl(fp), _read_jsonl(dp)
        f1f, f1_b = _record_f1(full), _record_f1(dense)
        dm = {r["qid"]: r for r in dense}
        ok = None
        for r in full:
            q = r.get("question", "")
            if not r.get("span_eval") or r["qid"] not in dm:
                continue
            if (f1_b.get(r["qid"], float("nan")) < 0.5 and f1f.get(r["qid"], 0.0) >= 0.8
                    and 8 <= len(q) <= 110 and r.get("answer") and r.get("answers")):
                ok = r
                break
        if ok is not None:
            r = ok
            cases.append({
                "bench": bench, "kind": "success", "question": r["question"], "qtype": r.get("qtype", ""),
                "gold": " / ".join(list(r.get("answers", []))[:2]),
                "dense": dm[r["qid"]].get("answer", ""), "pamoja": r.get("answer", ""),
                "note": f"基线 F1={f3(f1_b.get(r['qid']))}，完整模型 F1={f3(f1f.get(r['qid']))}，命中金片段",
            })
        fail = None
        for r in full:
            q = r.get("question", "")
            if not r.get("span_eval") or f1f.get(r["qid"], 1.0) > 0.0:
                continue
            if 8 <= len(q) <= 110 and r.get("answers"):
                fail = r
                if r.get("has_gold_in_reader_passages"):
                    break
        if fail is not None:
            r = fail
            inwin = bool(r.get("has_gold_in_reader_passages"))
            rank = r.get("gold_rank")
            note = "金段落已进入阅读器前 5 段，但读者选错片段" if inwin else "金段落未进入阅读器前 5 段（检索/重排未召回）"
            if isinstance(rank, (int, float)) and rank > 0:
                note += f"；金段落重排排名第 {int(rank)}"
            note += f"；F1={f3(f1f.get(r['qid']))}"
            cases.append({
                "bench": bench, "kind": "failure", "question": r["question"], "qtype": r.get("qtype", ""),
                "gold": " / ".join(list(r.get("answers", []))[:2]),
                "dense": dm.get(r["qid"], {}).get("answer", ""), "pamoja": r.get("answer", ""), "note": note,
            })
    return cases


def build_section4(doc) -> None:
    heading(doc, "四、测试结果与分析", 1)
    heading(doc, "4.1 测试环境、对比配置与评价协议", 2)
    body(doc, "全部实验在同一台无 GPU 的 x64 计算机上完成：Windows 11 操作系统、8 个逻辑 CPU 线程、Python 3.13、"
              "onnxruntime 1.32 与 tokenizers 0.23。稠密编码器为批次不变的 model_O4.onnx（multilingual-e5-small，"
              "输出 384 维，最大长度 256，批大小 32）。路径搜索参数为：锚点数 8、邻居数 8、最大路径节点数 3、A* 展开上限 96、"
              "MCTS 模拟 64 次、c_puct=1.25、边衰减 0.55、路径先验融合系数 0.50；锚点、末端、连贯度、覆盖与长度惩罚权重为 "
              "(0.35, 0.25, 0.20, 0.20, 0.05)，启发式权重 0.85。读者考察重排后的前 5 个段落；校准样本量固定为 K=32"
              "（按问句类型分层、种子 2026 抽取）。表 2 汇总了 12 组对比配置，所有配置共享同一语料、证据图、嵌入与随机种子。")
    _table_configs(doc)
    body(doc, "评价指标分为检索与问答两类。检索指标 Recall@1/5/10、MRR@10 与 NDCG@10 在全部测试问题上计算，衡量金段落"
              "是否被排在前面；问答指标精确匹配（EM）与词级 F1 仅在答案可评测的测试子集上计算（TyDiQA-SW 为全部 499 题，"
              "AfriQA-SW 为 183 题），比较前按统一规则规范化大小写、标点与空白。诊断指标“金段落进入阅读器窗口率”"
              "（gold_in_reader_window_rate）指金段落进入读者前 5 段的查询比例，用于区分检索失误与片段选择失误。"
              "为判断差异是否超出随机波动，我们对完整模型与每个对照配置进行配对自助法检验：对逐题指标差的均值重采样 1000 次"
              "（种子 2026），取 2.5%/97.5% 分位数为 95% 置信区间，双侧 p 值取 min(1, 2×min(p_left, p_right))，其中 "
              "p_left、p_right 分别为重采样均值不大于 0 与不小于 0 的比例；EM/F1 比较时成对剔除不可评测的题目。"
              "需要说明的是，本文的显著性检验针对单项指标逐一进行，未作多重比较校正，因此表 5、表 6 的 p 值应视为探索性"
              "证据而非确证性结论。时延为测试阶段平均每查询耗时（含路径搜索与阅读器推理），由于嵌入缓存随首次运行预热，"
              "ms/q 仅用于量级参考，不作为优劣结论的主要依据。")

    heading(doc, "4.2 主对比实验", 2)
    body(doc, "表 3 与表 4 分别给出两个基准上 12 组配置的完整结果，图 2 进一步对比了 BM25、dense、hybrid、零样本与完整"
              "模型五组核心配置的检索与问答指标。")
    _main_table(doc, "tydi_sw", "表 3　TyDiQA-SW 测试集主对比结果（12 组配置，加粗为完整模型）")
    for s in _main_analysis("tydi_sw"):
        body(doc, s)
    _main_table(doc, "afriqa_sw", "表 4　AfriQA-SW 测试集主对比结果（12 组配置，加粗为完整模型）")
    for s in _main_analysis("afriqa_sw"):
        body(doc, s)
    fit_paras = _fit_summary_bullets()
    if fit_paras:
        body(doc, "为便于检查校准行为是否符合预期，这里报告完整模型的拟合结果（均仅来自 32 条校准样本）：" +
                  "；".join(t.rstrip("；。") for t in fit_paras) + "。")
    add_figure(doc, FIG_DIR / "fig1_main_comparison.png",
               "图 2　主对比结果（左：TyDiQA-SW，右：AfriQA-SW；展示 R@5、R@10、MRR@10、NDCG@10 与答案 F1）",
               width_in=5.75)
    for s in _overall_main_summary():
        body(doc, s)

    heading(doc, "4.3 消融实验与统计显著性", 2)
    body(doc, "表 5 与表 6 报告了完整模型相对各项消融配置及无校准基线的配对差值、95% 置信区间意义下的双侧 p 值与显著性"
              "标记；图 3 直观展示了 NDCG@10、MRR@10 与 F1 的差值方向。")
    _ablation_table(doc, "tydi_sw", "表 5　TyDiQA-SW 消融与配对显著性检验（Δ = 完整模型 − 对照配置）")
    _ablation_table(doc, "afriqa_sw", "表 6　AfriQA-SW 消融与配对显著性检验（Δ = 完整模型 − 对照配置）")
    for s in _ablation_analysis("tydi_sw"):
        body(doc, s)
    for s in _ablation_analysis("afriqa_sw"):
        body(doc, s)
    add_figure(doc, FIG_DIR / "fig2_ablation_deltas.png",
               "图 3　消融实验指标差值（完整模型 − 各消融配置；左：TyDiQA-SW，右：AfriQA-SW）", width_in=5.75)

    heading(doc, "4.4 少样本校准规模 K 的影响", 2)
    if _k_table(doc):
        for s in _k_analysis():
            body(doc, s)
        add_figure(doc, FIG_DIR / "fig3_k_sensitivity.png",
                   "图 4　少样本校准规模 K 的敏感性（左：TyDiQA-SW，右：AfriQA-SW）", width_in=5.75)
    else:
        body(doc, "K 敏感性实验尚未完成。")

    heading(doc, "4.5 置信度校准的可靠性", 2)
    body(doc, "判别式置信度未必等于真实正确率。本节检验完整模型给出的答案置信度是否经过校准：以 token F1 ≥ 0.5 作为"
              "“答对”的二元标签，比较未校准的边际 S 形变换 σ(s1−s2) 与在留出校准样本上拟合的三维边际 Platt 校准器。")
    if _reliability_table(doc):
        for s in _reliability_analysis():
            body(doc, s)
        add_figure(doc, FIG_DIR / "fig4_confidence_reliability.png",
                   "图 5　答案置信度可靠性曲线（左：TyDiQA-SW，右：AfriQA-SW；虚线为理想校准，点大小表示分箱样本数）",
                   width_in=5.75)
    else:
        body(doc, "置信度可靠性实验尚未完成。")

    heading(doc, "4.6 分题型分析与路径搜索行为", 2)
    body(doc, "图 6 按问句类型给出 dense、hybrid 与完整模型三者的答案 F1（仅展示两基准中题量不少于 10 的题型），"
              "表 9 汇总了路径搜索的运行统计。")
    add_figure(doc, FIG_DIR / "fig5_qtype_f1.png",
               "图 6　分题型答案 F1（左：TyDiQA-SW，右：AfriQA-SW；仅统计题量 n≥10 的题型）", width_in=5.85)
    for s in _qtype_analysis():
        body(doc, s)
    _search_table(doc)
    for s in _search_analysis():
        body(doc, s)

    heading(doc, "4.7 人工盲评：协议、工具与当前状态", 2)
    eval_dir = RESULTS_DIR / "human_eval"
    meta = _load_json(eval_dir / "meta.json", {})
    key = _load_json(eval_dir / "key.json", {})
    ann_path = eval_dir / "annotations.jsonl"
    anns = _read_jsonl(ann_path) if ann_path.exists() else []
    valid = [a for a in anns if str(a.get("item_id", "")) in key and a.get("choice") in ("A", "B", "tie", "both_wrong")]
    n_items = len(key) or int(meta.get("n_items", 0) or 0)
    body(doc, "为弥补自动指标只衡量与参考答案的字面重合、无法反映回答合理性与可读性的不足，本文设计了匿名 A/B 人工盲评"
              "协议并实现了本地标注工具，流程如下：")
    bullet(doc, f"从两个基准的测试预测中分别随机抽取 12 题（目标共 24 题，随机种子 2026），仅保留答案可评测且两个系统"
                f"均给出非空答案的题目；对照基线为稠密检索 dense，待评系统为完整模型 pamoja_full。", label="（1）抽样。")
    bullet(doc, "每题 A、B 两侧由随机数决定系统身份；呈现给标注者的 items.jsonl 不含任何系统标识，身份映射单独保存在 "
                "key.json 中，标注期间对标注者保密。", label="（2）盲化。")
    bullet(doc, "标注者看到问题、参考答案（AfriQA-SW 同时给出斯瓦希里语参考）与 A、B 两条回答，在不知道系统身份的前提下"
                "选择“A 更好 / B 更好 / 两者相当 / 两者都错误或无关”并可选填备注；标注可中断续标，结果逐行追加写入 "
                "annotations.jsonl，重复标注以最新一条为准。", label="（3）标注。")
    bullet(doc, "汇总时按 key.json 还原系统身份，分基准与总体统计胜、平、负与“两者都错”计数；胜率定义为（胜 + 0.5×平）/ "
                "（n − 两者都错），严格胜率为 胜/（n − 两者都错），同时报告原始计数以便核查。", label="（4）汇总。")
    if key and valid:
        summary = HUMAN if HUMAN.get("status") == "annotated" else _load_json(eval_dir / "summary.json", {})
        overall = summary.get("overall", {}) or {}
        body(doc, f"**当前完成状态。** 已收集到 {len(valid)} 条有效盲评（样本共 {n_items} 题）。总体计数：PamojaRAG 胜 "
                  f"{overall.get('pamoja_win', 0)}、基线胜 {overall.get('baseline_win', 0)}、平局 {overall.get('tie', 0)}、"
                  f"两者都错 {overall.get('both_wrong', 0)}，胜率 {f3(overall.get('win_rate'))}，严格胜率 "
                  f"{f3(overall.get('strict_win_rate'))}；分基准结果见 results/human_eval/summary.json。样本量与标注者"
                  f"人数有限，上述比例仅作描述性报告，不作统计推断。")
    elif key:
        body(doc, f"**当前完成状态。** 截至本文定稿，盲评样本已按上述协议全部生成（共 {n_items} 题，其中 TyDiQA-SW 12 题、"
                  "AfriQA-SW 12 题，侧别分配与 key.json 已固化在结果目录中），但尚未收集到独立标注者提交的评分（有效标注数 "
                  "= 0）。因此，本文不报告任何人工偏好比例或显著性结论，也不以自动指标冒称人工评价；人工盲评的真实评分"
                  "收集是本研究尚未完成的工作与明确局限。标注界面、盲评样本与汇总脚本均已随代码仓库提供（复现命令见"
                  "附录 A），补充真实标注后可直接生成汇总表、汇总 JSON 与对应图表。")
    else:
        body(doc, "**当前完成状态。** 截至本文定稿，盲评样本尚未生成，人工评价尚未开展；本文不报告任何人工评分结论，"
                  "并将其列为明确的局限。")

    heading(doc, "4.8 典型案例与错误分析", 2)
    cases = _pick_cases()
    if cases:
        rows = []
        for c in cases:
            rows.append([
                f"{BENCH_LABELS[c['bench']]} / {c['qtype']}",
                c["question"], c["gold"], c["dense"] or "（空）", c["pamoja"] or "（空）", c["note"],
            ])
        add_table(
            doc, "表 10　测试集典型案例（每基准各取一例成功与一例失败）",
            ["基准 / 题型", "问题（原文）", "参考答案", "dense 答案", "Pamoja 答案", "诊断"],
            rows, [0.66, 1.68, 0.64, 0.66, 0.68, 1.28], font_size=7.5, first_col_left=False,
            note="注：案例由脚本按固定规则从测试记录中确定性选取：成功例要求 dense 的 F1<0.5 且完整模型 F1≥0.8；"
                 "失败例要求完整模型 F1=0，并优先展示金段落已进入阅读器窗口但片段选择错误的情形。所有答案为模型原始输出，"
                 "未作修改。",
        )
        body(doc, _case_commentary(cases))
    else:
        body(doc, "测试记录尚未生成，暂无法给出案例分析。")


def _case_commentary(cases: list[dict]) -> str:
    n_ok = sum(1 for c in cases if c["kind"] == "success")
    n_fail = sum(1 for c in cases if c["kind"] == "failure")
    return (f"表 10 共列出 {n_ok} 例完整模型答对而基线答错的成功案例与 {n_fail} 例完整模型失败的案例。"
            "成功案例说明，少样本校准后的检索与读者能够把基线遗漏的正确片段排到前面并选中；失败案例则揭示了当前系统的"
            "两类主要错误来源：其一是金段落虽进入阅读器前 5 段，但候选生成或读者打分未能定位正确边界；其二是检索或重排"
            "未把金段落送入阅读器窗口，此时下游读者无法挽回。")


# ----------------------------------------------------------------------------
# Sections 5 and 6
# ----------------------------------------------------------------------------
def _bench_metric_sentence(bench: str, cid: str, ref: str, metrics=("recall@1", "mrr@10", "f1")) -> str:
    names = {"recall@1": "R@1", "recall@5": "R@5", "mrr@10": "MRR@10", "ndcg@10": "NDCG@10", "f1": "F1", "em": "EM"}
    parts = []
    for m in metrics:
        c = comp(bench, cid, m)
        parts.append(f"Δ{names[m]}={sgn(c.get('diff'))}（p={pval(c.get('p_value'))}）")
    return f"{BENCH_LABELS[bench]} 上相对{ref}：" + "、".join(parts)


def _reader_fix_evidence() -> str:
    parts = []
    for bench in BENCHMARKS:
        c = comp(bench, "pamoja_heuristic_reader", "f1")
        if c:
            parts.append(f"{BENCH_LABELS[bench]} 的 ΔF1={sgn(c.get('diff'))}（p={pval(c.get('p_value'))}）")
    return "，".join(parts)


def _cpu_meta_text() -> str:
    bits = []
    for bench in BENCHMARKS:
        e = entry(bench, "pamoja_full")
        if e:
            lat = e.get("latency", {}) or {}
            bits.append(f"{BENCH_LABELS[bench]} 测试集平均每查询 {f1d(lat.get('avg_total_ms'))} ms、整组拟合 "
                        f"{f1d(lat.get('fit_seconds'))} s")
    meta = MAIN.get("meta", {})
    cold = "；".join(
        f"{BENCH_LABELS[b]} 基准加载与嵌入 {f1d(meta.get(b, {}).get('embed_seconds'))} s、构图 "
        f"{f2(meta.get(b, {}).get('graph_seconds'))} s"
        for b in BENCHMARKS if b in meta
    )
    text = ""
    if bits:
        text += "在热缓存条件下，" + "；".join(bits) + "。"
    if cold:
        text += "冷启动一次性开销为：" + cold + "。"
    return text


def build_section5(doc) -> None:
    heading(doc, "五、问题与改进思路", 1)
    heading(doc, "5.1 实践中遇到的问题与解决", 2)
    body(doc, "从原型到可复现实验的过程中，本文遇到并解决了以下典型问题，它们也反过来塑造了系统的设计：")
    bullet(doc, "官方 int8 量化 ONNX 权重存在批次相关的数值不确定性：同一文本单独编码与成批编码的余弦差异可达 "
                "0.011–0.015，等长批次之间也有约 0.011 的差异，导致嵌入随批次组成变化，不同运行顺序下的缓存与指标不可"
                "复现。本文改用批次不变的 model_O4.onnx（同一文本在不同批次组合下差异为 0.0），并把模型文件名纳入嵌入缓存键，"
                "重新运行了全部主实验、消融与敏感性实验；代价是编码速度约慢一倍，这是为保证结论可信而接受的工程折中。",
           label="（1）量化权重的批次依赖与可复现性。")
    bullet(doc, "当校准样本的金段落未进入阅读器前 5 段时，系统会把金段落追加进候选列表用于训练；但被追加的金段落其段落"
                "基础分、重排分、路径先验与排名先验均为零或负值。如果不做处理，读者会把“上下文特征为负”误学为正面信号，"
                "导致校准读者反而退化。修正方法是对被追加金段落的样本将上述四个段落上下文特征置零（neutral context），"
                "让读者只从片段本身特征学习。修正后的消融结果验证了该策略：" + _reader_fix_evidence() + "。",
           label="（2）强制金段落带来的上下文伪相关。")
    bullet(doc, "为保证校准与测试之间不存在泄漏，TyDiQA-SW 的校准段落只取标题从未出现在测试集的训练文档，测试、校准与"
                "干扰三部分在标题和段落文本上去重后重叠数均为 0；AfriQA-SW 按标题分组划分校准与测试并核验零重叠。"
                "此外，TyDiQA 原始答案偏移为 UTF-8 字节偏移，预处理时统一转换为字符偏移并核验片段与参考答案对应；"
                "AfriQA 的答案片段需要在去重后的英文段落中重新定位，最终仅对经过对齐核验的测试题（183/215）计算 EM/F1，"
                "并在论文与代码中显式区分检索指标与问答指标的评测集合。",
           label="（3）数据隔离与答案偏移对齐。")
    bullet(doc, "为缩短实验周期，本文同时在两个进程中运行两个基准的主实验。两个进程会共享 main_results.json、"
                "comparisons.json 等汇总文件，最初的“启动时读取、结束时整体覆盖”写法会导致后写入者覆盖另一基准的结果。"
                "为此，本文用原子目录锁（mkdir 锁）+ 读改写合并的方式更新汇总 JSON，使并发运行不再丢失条目，"
                "所有逐配置记录仍分别写入各自基准目录的 JSONL 文件，便于逐题复核。",
           label="（4）并行实验的结果文件竞态。")
    bullet(doc, "CPU-only 条件下，系统通过“基准级共享缓存 + 低维校准”控制开销：语料、问句与候选片段的 E5 嵌入按内容"
                "缓存，BM25 倒排表、TF-IDF 矩阵、段落图与白化投影在基准加载时一次构建并被 12 组配置与 K 敏感性实验复用；"
                "需要拟合的参数只有 4+384+34 维。当前完整模型的资源开销实测为：" + _cpu_meta_text() +
                "整体在普通 CPU 上可在数分钟内完成一个基准的全部主实验。",
           label="（5）CPU 效率与缓存复用。")
    bullet(doc, "除点估计外，本文对完整模型与每个对照配置进行了配对自助法检验，报告差值、95% 置信区间端点意义下的 p 值，"
                "并将全部逐题输出保留为 JSONL，可复核任何一次显著性结论；同时明确声明未做多重比较校正，以及人工盲评"
                "尚未收集到真实评分的现状，避免把统计上不显著的差异或未完成的评估写成正面结论。",
           label="（6）统计检验与诚实报告的实践。")

    heading(doc, "5.2 不足与改进方向", 2)
    body(doc, "受课程周期、CPU 算力与数据条件限制，本文工作仍存在以下不足，也对应着可行的改进方向：")
    paths_note = ""
    cp_a = comp("afriqa_sw", "pamoja_no_path", "recall@1")
    cp_b = comp("tydi_sw", "pamoja_no_path", "recall@1")
    if cp_a or cp_b:
        segs = []
        if cp_b:
            segs.append(f"TyDiQA-SW 上去掉路径搜索后 R@1 变化 {sgn(cp_b.get('diff'))}（p={pval(cp_b.get('p_value'))}）")
        if cp_a:
            segs.append(f"AfriQA-SW 上 ΔR@1={sgn(cp_a.get('diff'))}（p={pval(cp_a.get('p_value'))}）")
        paths_note = "；路径搜索的增益具有明显的基准依赖性（" + "，".join(segs) + "）"
    bullet(doc, "系统采用抽取式读者，只能返回证据段落中的连续片段，无法生成自然语言回答，也不支持多片段聚合或对无答案"
                "问题的拒答；AfriQA-SW 以英文枢轴答案作为金标准，与斯瓦希里语原生回答之间存在语言落差。后续可接入轻量级"
                "多语言生成模型（如小参数量化 mT5/BLOOMZ）构建“抽取证据 + 生成答案 + 引用溯源”的阅读器，并单独评测"
                "斯瓦希里语回答质量。", label="（1）抽取式读者与生成式阅读。")
    bullet(doc, "段落图边权（TF-IDF 0.45、实体 Jaccard 0.25、稠密相似度 0.30）与路径评分权重均为手工设定，未随基准学习"
                "或校准；搜索仅基于稀疏词覆盖与检索相关度，难以识别需要真正多跳推理的问题" + paths_note + "。未来可把边权与"
                "路径评分纳入校准、使用跨编码器重排器对候选路径打分，或让模型先判断是否需要多跳检索再启用搜索，以降低"
                "无收益查询上的额外开销。", label="（2）图结构与路径搜索的可学习性。")
    bullet(doc, "K=32 是按标注预算预先设定的规模，并非 F1 的全局最优；K 敏感性实验表明指标随 K 的变化并不单调（"
                + "；".join(_k_analysis_short()) + "），说明小样本校准仍受抽样方差影响，主实验也没有依据测试集结果反向挑选 K。"
                "后续可采用交叉验证或层次先验选择 K、按不确定性主动挑选校准问题，并尝试对融合权重与对角度量施加更强的结构化先验。",
           label="（3）少样本校准的稳定性。")
    bullet(doc, "本文仅在斯瓦希里语的两个基准上验证，且 AfriQA-SW 的 BM25 R@1 仅 "
                f"{f3(mval('afriqa_sw', 'bm25', 'recall@1'))}、dense 为 {f3(mval('afriqa_sw', 'dense', 'recall@1'))}，"
                "说明跨语种检索高度依赖多语言嵌入质量；多语言 E5-small 容量有限，向其他非洲语言（如约鲁巴语、豪萨语）"
                "或更大编码器（multilingual-e5-large、BGE-M3）迁移时的收益与 CPU 时延需要重新评估。",
           label="（4）语言与模型规模的泛化。")
    rel_parts = []
    for b in BENCHMARKS:
        r = REL.get(b) or {}
        if r.get("status") == "platt_fitted":
            rel_parts.append(f"{BENCH_LABELS[b]} {r.get('holdout_correct_n', '—')}/{r.get('holdout_valid_n', '—')}")
    rel_note = ""
    if rel_parts:
        rel_note = ("置信度可靠性方面，Platt 校准器的留出监督正例有限（答对/有效：" + "，".join(rel_parts)
                    + "），且校准后的概率高度集中于基础正确率附近，因此只适合作为“低置信风险提示”，"
                      "不宜当作精确的逐题答对概率。")
    bullet(doc, "统计检验未做多重比较校正，部分题型（如 AfriQA-SW 的 where/how）题量过少，分题型结论稳定性有限；"
                "以 token F1 ≥ 0.5 定义二元正确性也较为粗略。" + rel_note + "后续将预注册主指标、使用 Holm 或 "
                "Benjamini–Hochberg 校正，并为每个指标报告自助法置信区间。", label="（5）统计与评价的严谨性。")
    bullet(doc, "人工盲评的样本（24 题）与本地标注工具已准备就绪，但截至定稿尚未收集到独立标注者的真实评分，"
                "因此本文没有报告任何人工偏好结论，这是当前最主要的外部效度局限。后续将邀请 2–3 名斯瓦希里语/英语"
                "双语标注者按同一盲评协议完成标注，并报告标注者间一致性（如 Cohen's κ 或 Krippendorff's α）与胜率置信区间。",
           label="（6）人工评价尚未完成。")


def _k_analysis_short() -> list[str]:
    out = []
    for bench in BENCHMARKS:
        rows = KS.get(bench, {})
        if not rows:
            continue
        keys = sorted(rows, key=lambda s: int(s))
        seq = "→".join(f3(rows[k].get("metrics", {}).get("f1")) for k in keys)
        out.append(f"{BENCH_LABELS[bench]} 的 F1 随 K（{'、'.join(keys)}）依次为 {seq}")
    return out or ["K 敏感性实验尚未完成"]


def build_section6(doc) -> None:
    heading(doc, "六、结论", 1)
    heading(doc, "6.1 主要结论", 2)
    body(doc, "本文面向低资源语言（斯瓦希里语）的检索增强问答，在无 GPU 的普通计算机上设计、实现并系统评测了 "
              "PamojaRAG。该系统把双通道检索与少样本特征校准、段落证据图上的 A*/MCTS 路径搜索、路径感知重排以及"
              "校准式抽取读者组合为一条可复现的 CPU 流水线，并在 TyDiQA-SW 与 AfriQA-SW 两个真实基准上完成了主对比、"
              "消融、显著性检验、K 敏感性、置信度可靠性与分题型分析。主要结论如下：")
    bullet(doc, "仅用 32 条分层校准样本，系统就能把通用多语言检索与阅读器适配到低资源问答任务。"
                + "；".join(_bench_metric_sentence(b, "pamoja_zeroshot", "零样本 PamojaRAG") for b in BENCHMARKS if _has(b))
                + "。这表明在标注稀缺场景下，少量分层校准是低成本且有效的适配手段（尽管检索与问答指标的受益程度因基准而异）。",
           label="（1）少样本校准有效，但受益程度因基准而异。")
    bullet(doc, "消融与配对检验表明，各项组件的贡献并不均等且因基准而异：去除读者校准在两项基准上均带来显著的 F1 "
                "下降；去除度量校准显著影响 AfriQA-SW 的检索与 F1，而对 TyDiQA-SW 的影响不显著；A*/MCTS 路径搜索只"
                "在 TyDiQA-SW 的部分检索指标上显著，融合校准在两项基准上均不显著（见 4.3 节与 4.6 节）。"
                "这说明“通用、全场景有效的单一组件”并不存在，系统级校准与按基准分析比堆叠模块更重要。",
           label="（2）组件贡献具有基准依赖性。")
    bullet(doc, "在 CPU-only 条件下，系统可在数分钟内完成一个基准的全部主实验，热缓存后完整模型的平均每查询时延为数十"
                "毫秒量级（含路径搜索与阅读器），无需任何 GPU 或外部 API；配合固定随机种子、批次不变的 ONNX 权重、内容"
                "寻址缓存与命令行脚本，论文中的全部表格与图形均可从原始数据端到端复现。",
           label="（3）CPU 端可复现流水线可行。")
    bullet(doc, "本文坚持把“未完成的评估”如实写出：自动指标、配对自助法检验、误差诊断与典型案例用于量化机器性能，"
                "而人工盲评只报告协议、工具与真实完成状态（当前有效人工标注为 0 条），不以自动指标替代人工评价。",
           label="（4）评估的可信边界。")

    heading(doc, "6.2 课程收获", 2)
    body(doc, "通过本课题，笔者把课程中学习的检索模型、预训练语言表示、图搜索（A*、蒙特卡洛树搜索）、排序学习、"
              "概率校准与统计检验等知识，第一次完整地串联进一个从数据准备、算法实现到论文写作的真实系统。印象最深的"
              "体会是：算法改进只是研究的一半，另一半是让实验站得住脚——例如发现 int8 权重的批次相关数值差异后，"
              "必须停下来更换权重并重跑全部实验；发现强制金段落导致特征伪相关后，要用消融结果验证修正；在报告任何提升之前，"
              "先用配对检验确认它是否超出随机波动。这些经历让我对“可复现”和“诚实报告”有了具体而深刻的理解。")

    heading(doc, "6.3 展望", 2)
    body(doc, "后续工作将沿三条主线展开：一是把抽取式读者升级为“抽取证据 + 多语言生成 + 引用”的阅读器，并补充斯瓦希里语"
              "原生回答的人工盲评；二是把段落图边权、路径奖励与融合权重统一纳入可学习的少样本校准框架，研究在哪些问题上"
              "多跳搜索真正优于直接检索；三是扩展到更多非洲语言与开放域语料，在保持 CPU 可部署的前提下探索更大模型、"
              "跨编码器重排与更高效的嵌入压缩方案。")


# ----------------------------------------------------------------------------
# references, appendix and document assembly
# ----------------------------------------------------------------------------
REFERENCES = [
    "Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020: 9459–9474.",
    "Karpukhin V, Oğuz B, Min S, et al. Dense passage retrieval for open-domain question answering[C]//Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2020: 6769–6781.",
    "Robertson S, Zaragoza H. The probabilistic relevance framework: BM25 and beyond[J]. Foundations and Trends in Information Retrieval, 2009, 3(4): 333–389.",
    "Cormack G V, Clarke C L A, Buettcher S. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods[C]//Proceedings of the 32nd International ACM SIGIR Conference. 2009: 758–759.",
    "Clark K, Choi E, Collins M, et al. TyDi QA: A benchmark for information-seeking question answering in typologically diverse languages[J]. Transactions of the Association for Computational Linguistics, 2020, 8: 454–470.",
    "Ogundepo O, Gwadabe T, Rivera C E, et al. AfriQA: Cross-lingual open-retrieval question answering for African languages[C]//Findings of the Association for Computational Linguistics: EMNLP 2023. 2023: 14957–14972.",
    "Wang L, Yang N, Huang X, et al. Text embeddings by weakly-supervised contrastive pre-training[J]. arXiv preprint arXiv:2212.03533, 2022.",
    "Wang L, Yang N, Huang X, et al. Multilingual E5 text embeddings: A technical report[J]. arXiv preprint arXiv:2402.05672, 2024.",
    "Conneau A, Khandelwal K, Goyal N, et al. Unsupervised cross-lingual representation learning at scale[C]//Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL). 2020: 8440–8451.",
    "Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of NAACL-HLT. 2019: 4171–4186.",
    "Hart P E, Nilsson N J, Raphael B. A formal basis for the heuristic determination of minimum cost paths[J]. IEEE Transactions on Systems Science and Cybernetics, 1968, 4(2): 100–107.",
    "Kocsis L, Szepesvári C. Bandit based Monte-Carlo planning[C]//Machine Learning: ECML 2006. Berlin: Springer, 2006: 282–293.",
    "Silver D, Schrittwieser J, Simonyan K, et al. Mastering the game of Go without human knowledge[J]. Nature, 2017, 550(7676): 354–359.",
    "Asai A, Hashimoto K, Hajishirzi H, et al. Learning to retrieve reasoning paths over Wikipedia graph for question answering[C]//International Conference on Learning Representations (ICLR). 2020.",
    "Sun H, Dhingra B, Zaheer M, et al. PullNet: Open domain question answering with iterative retrieval on knowledge bases and text[C]//Proceedings of EMNLP-IJCNLP. 2019: 2380–2390.",
    "Trivedi H, Balasubramanian N, Khot T, et al. Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions[C]//Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL). 2023: 10014–10037.",
    "Cao Z, Qin T, Liu T Y, et al. Learning to rank: From pairwise approach to listwise approach[C]//Proceedings of the 24th International Conference on Machine Learning (ICML). 2007: 129–136.",
    "Platt J C. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods[M]//Advances in Large Margin Classifiers. Cambridge, MA: MIT Press, 1999: 61–74.",
    "Guo C, Pleiss G, Sun Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning (ICML). 2017: 1321–1330.",
    "Järvelin K, Kekäläinen J. Cumulated gain-based evaluation of IR techniques[J]. ACM Transactions on Information Systems, 2002, 20(4): 422–446.",
    "Efron B, Tibshirani R J. An Introduction to the Bootstrap[M]. New York: Chapman & Hall, 1993.",
    "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
    "Microsoft. ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator[EB/OL]. https://onnxruntime.ai/, 2026-12-17.",
    "intfloat. multilingual-e5-small: Hugging Face model card[EB/OL]. https://huggingface.co/intfloat/multilingual-e5-small, 2026-12-17.",
    "Brier G W. Verification of forecasts expressed in terms of probability[J]. Monthly Weather Review, 1950, 78(1): 1–3.",
]


def build_references(doc) -> None:
    heading(doc, "参考文献", 1)
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.line_spacing = 1.18
        pf.space_after = Pt(1.5)
        pf.left_indent = Pt(24)
        pf.first_line_indent = Pt(-24)
        add_runs(p, f"[{i}] {ref}", size=9)


def _code_line(doc, text: str, *, size: float = 8.6, indent: float = 16.0, space_after: float = 0.5) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.12
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    pf.left_indent = Pt(indent)
    r = p.add_run(text)
    set_run_font(r, size=size, ea=SONG, ascii_font="Consolas", color=RGBColor(0x1F, 0x2A, 0x37))


def build_appendix(doc) -> None:
    heading(doc, "附录 A　项目结构、开源地址与复现命令", 1)
    body(doc, "本项目的源代码、处理后的数据划分、结果文件与论文图表统一托管在 GitHub 仓库（仓库名：pamoja-rag；"
              f"地址：{GITHUB_URL}；如地址有变更以 README.md 为准）。主要目录与文件如下：")
    tree = [
        "pamoja-rag/",
        "├─ src/pamoja_rag/            # 核心 Python 包",
        "│   ├─ retrieval.py           # BM25、z-score、RRF 与行内归一化",
        "│   ├─ embedder.py            # ONNX 多语言 E5 编码器（CPU）与嵌入缓存",
        "│   ├─ calibration.py         # 对角度量校准、融合校准、列表排序器与 Platt 校准",
        "│   ├─ graph.py               # 段落证据图（TF-IDF/实体/稠密边权，top-8 邻居）",
        "│   ├─ search.py              # 加权 A* 与 PUCT-MCTS 路径搜索及路径先验聚合",
        "│   ├─ reader.py              # 34 维特征候选生成与校准式抽取读者",
        "│   ├─ pipeline.py            # 基准数据加载、BenchmarkPipeline 拟合与推理",
        "│   ├─ metrics.py             # 检索/问答指标、配对自助法、ECE 与 Brier",
        "│   ├─ experiments.py         # 主实验、消融、K 敏感性、可靠性实验驱动",
        "│   ├─ human_eval.py          # 盲评样本构建、Flask 标注界面与汇总",
        "│   ├─ figures.py             # 论文插图绘制（fig0–fig6）",
        "│   ├─ data.py / text.py      # 原始数据预处理、清洗、去重与文本工具",
        "│   └─ config.py / cli.py     # 默认路径、参数与命令行入口",
        "├─ scripts/                   # 模型下载、干扰段落抓取、实验/绘图/论文构建脚本",
        "├─ tests/test_core.py         # 10 项单元测试（unittest）",
        "├─ data/raw/、data/processed/ # 原始数据与预处理后的基准划分及 stats.json",
        "├─ models/                    # 多语言 E5-small ONNX 模型（约 235 MB，可脚本下载）",
        "├─ results/                   # 主结果、对比检验、K 敏感性、可靠性、盲评与逐题 JSONL",
        "├─ paper/figures/             # 论文插图与校徽素材",
        "├─ requirements.txt / pyproject.toml / README.md",
    ]
    for line in tree:
        _code_line(doc, line, space_after=0.2)
    body(doc, "在 Windows / Linux / macOS 的 CPU 环境下，可按以下命令从零复现论文中的全部数据、实验、图表与本文档"
              "（示例使用 Git Bash；如未安装包，可先在仓库根目录执行 pip install -r requirements.txt 或 pip install -e .）：",
         space_before=4)
    commands = [
        "pip install -r requirements.txt",
        "python scripts/download_models.py          # 下载批次不变的 model_O4.onnx 及分词器",
        "python scripts/fetch_wiki_distractors.py   # 可选：重新抓取 1000 篇英文维基干扰段落",
        "export PYTHONPATH=src                      # Windows CMD 使用 set PYTHONPATH=src",
        "python -m pamoja_rag.cli prepare           # 下载/校验原始数据并生成可复现的划分与 stats.json",
        "python -m pamoja_rag.cli experiments --benchmark all --suite all   # 主实验+消融、K 敏感性、置信度可靠性",
        "python -m pamoja_rag.cli figures           # 生成 fig0–fig5（有人工标注后生成 fig6）",
        "python -m pamoja_rag.cli human-eval make   # 由测试预测生成 24 条匿名 A/B 盲评样本（items.jsonl/key.json）",
        "python -m pamoja_rag.cli human-eval serve  # 启动本地标注界面 http://127.0.0.1:5057/",
        "python -m pamoja_rag.cli human-eval summarize   # 汇总人工标注（无标注时如实返回 no_annotations）",
        "python -m unittest discover -s tests -v    # 运行单元测试",
        "python scripts/build_paper.py              # 重新生成本课程论文 DOCX（读取 results/ 与 data/processed/）",
    ]
    for line in commands:
        _code_line(doc, line, space_after=0.2)
    body(doc, "说明：主实验的 12 组配置按基准逐个运行，在 8 线程 CPU 上单基准全部主实验约需数分钟至十余分钟（主要耗时"
              "来自首次嵌入），之后运行 K 敏感性与置信度可靠性实验可直接复用嵌入缓存；如只重跑某一套件，可将 --suite 改为 "
              "main、k 或 reliability，并加 --force 忽略已有结果。", space_before=4, size=9.5)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    missing = []
    for b in BENCHMARKS:
        if not _has(b):
            missing.append(b)
    if missing:
        print("WARNING: main results incomplete for:", ", ".join(missing))
    doc = setup_document()
    build_cover(doc)
    body_section = doc.add_section(WD_SECTION.NEW_PAGE)
    body_section.page_width = Emu(7560310)
    body_section.page_height = Emu(10692130)
    body_section.left_margin = Emu(1143000)
    body_section.right_margin = Emu(1143000)
    body_section.top_margin = Emu(914400)
    body_section.bottom_margin = Emu(914400)
    add_page_number_footer(body_section)
    build_front_matter(doc)
    build_section1(doc)
    build_section2(doc)
    build_section3(doc)
    build_section4(doc)
    build_section5(doc)
    build_section6(doc)
    build_references(doc)
    build_appendix(doc)
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"paper saved -> {OUT_DOCX}")


if __name__ == "__main__":
    main()

