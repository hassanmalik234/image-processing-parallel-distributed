"""
docx_helpers.py – Strict black-and-white FYP Word formatting helpers for python-docx.

Enforces:
- A4 page setup (1.25" left binding margin, 1.0" top/bottom/right margins)
- Blank Page 1 with headers/footers suppressed (different_first_page_header_footer)
- Running header + "Page X of Y" footer starting Page 2
- Pure black (#000000) text, headings, captions, borders, headers, and footers
- No underline / bottom border under headings
- Plain white Table Grid tables with black borders and repeating headers
- Calibri 11pt, 1.15 line spacing, 100% justified body/bullet/table-cell paragraphs
- Native Word fields for TOC, List of Figures, List of Tables, SEQ Figure, SEQ Table
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

BLACK = RGBColor(0x00, 0x00, 0x00)
CAPTION_ALIGN = WD_ALIGN_PARAGRAPH.CENTER  # Deliberate exception for figure/table captions; switch to JUSTIFY if desired
HEADER_TEXT = "Image Processing Using Sequential, Parallel and Distributed Computing"

THEME_FONT_ATTRS = ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "csTheme", "cstheme")
THEME_COLOR_ATTRS = ("themeColor", "themeShade", "themeTint")


def _strip_theme_fonts(rpr: OxmlElement) -> None:
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Calibri")
    for attr in THEME_FONT_ATTRS:
        qn_attr = qn(f"w:{attr}")
        if qn_attr in rfonts.attrib:
            del rfonts.attrib[qn_attr]


def _force_black_color(rpr: OxmlElement) -> None:
    color = rpr.find(qn("w:color"))
    if color is None:
        color = OxmlElement("w:color")
        rpr.append(color)
    color.set(qn("w:val"), "000000")
    for attr in THEME_COLOR_ATTRS:
        qn_attr = qn(f"w:{attr}")
        if qn_attr in color.attrib:
            del color.attrib[qn_attr]


def _remove_p_borders(ppr: OxmlElement | None) -> None:
    if ppr is None:
        return
    for pbdr in list(ppr.findall(qn("w:pBdr"))):
        ppr.remove(pbdr)


def _configure_style(
    style: object,
    *,
    size_pt: float = 11,
    bold: bool | None = None,
    italic: bool | None = False,
    align: WD_ALIGN_PARAGRAPH | None = None,
    line_spacing: float | None = 1.15,
    space_before: float | None = None,
    space_after: float | None = None,
    keep_with_next: bool | None = None,
    page_break_before: bool | None = None,
) -> None:
    font = style.font
    font.name = "Calibri"
    font.size = Pt(size_pt)
    font.color.rgb = BLACK
    if bold is not None:
        font.bold = bold
    if italic is not None:
        font.italic = italic

    rpr = style.element.get_or_add_rPr()
    _strip_theme_fonts(rpr)
    _force_black_color(rpr)

    if hasattr(style, "paragraph_format"):
        pf = style.paragraph_format
        if align is not None:
            pf.alignment = align
        if line_spacing is not None:
            pf.line_spacing = line_spacing
        if space_before is not None:
            pf.space_before = Pt(space_before)
        if space_after is not None:
            pf.space_after = Pt(space_after)
        if keep_with_next is not None:
            pf.keep_with_next = keep_with_next
        if page_break_before is not None:
            pf.page_break_before = page_break_before
        _remove_p_borders(style.element.find(qn("w:pPr")))


def add_field(paragraph, instr_text: str, placeholder: str = "", *, bold: bool = False, size_pt: float = 11) -> None:
    """Insert a native Word complex field (begin -> instrText -> separate -> placeholder -> end)."""
    def _mk_run(text: str | None = None, fld_type: str | None = None, instr: str | None = None):
        r = paragraph.add_run()
        r.font.name = "Calibri"
        r.font.size = Pt(size_pt)
        r.font.color.rgb = BLACK
        r.bold = bold
        r.italic = False
        _strip_theme_fonts(r._r.get_or_add_rPr())
        _force_black_color(r._r.get_or_add_rPr())
        if fld_type:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), fld_type)
            r._r.append(fc)
        if instr:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = instr
            r._r.append(it)
        if text is not None:
            r.text = text
        return r

    _mk_run(fld_type="begin")
    _mk_run(instr=f" {instr_text} ")
    _mk_run(fld_type="separate")
    _mk_run(text=placeholder)
    _mk_run(fld_type="end")


def init_document() -> Document:
    """Create a fresh Document configured to strict A4 B&W FYP specifications."""
    doc = Document()

    # Configure A4 page setup & margins
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Inches(1.25)
    sec.right_margin = Inches(1.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.header_distance = Inches(0.5)
    sec.footer_distance = Inches(0.5)
    sec.different_first_page_header_footer = True

    # Ensure first page header & footer exist, unlinked, and strictly empty
    fph = sec.first_page_header
    fph.is_linked_to_previous = False
    for p in list(fph.paragraphs):
        p.text = ""
    fpf = sec.first_page_footer
    fpf.is_linked_to_previous = False
    for p in list(fpf.paragraphs):
        p.text = ""

    # Configure built-in styles
    styles = doc.styles
    _configure_style(
        styles["Normal"], size_pt=11, bold=False, italic=False,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.15, space_before=0, space_after=6
    )
    _configure_style(
        styles["Heading 1"], size_pt=16, bold=True, italic=False,
        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.15, space_before=0, space_after=10,
        keep_with_next=True, page_break_before=True
    )
    _configure_style(
        styles["Heading 2"], size_pt=13, bold=True, italic=False,
        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.15, space_before=12, space_after=4,
        keep_with_next=True, page_break_before=False
    )
    _configure_style(
        styles["Heading 3"], size_pt=12, bold=True, italic=False,
        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.15, space_before=8, space_after=3,
        keep_with_next=True, page_break_before=False
    )
    for sname in ("List Bullet", "List Number"):
        if sname in styles:
            _configure_style(
                styles[sname], size_pt=11, bold=False, italic=False,
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.15, space_before=0, space_after=3
            )
    for sname in ("Caption", "Header", "Footer", "Title", "Subtitle"):
        if sname in styles:
            _configure_style(
                styles[sname],
                size_pt=11 if sname != "Title" else 16,
                bold=(sname == "Title"),
                italic=False,
                align=CAPTION_ALIGN if sname == "Caption" else None,
                line_spacing=1.15,
            )

    # Custom FrontMatterHeading (looks like H1, excluded from outline/TOC)
    from docx.enum.style import WD_STYLE_TYPE
    fm_style = styles.add_style("FrontMatterHeading", WD_STYLE_TYPE.PARAGRAPH)
    fm_style.base_style = styles["Normal"]
    _configure_style(
        fm_style, size_pt=16, bold=True, italic=False,
        align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.15, space_before=0, space_after=10,
        keep_with_next=True, page_break_before=False
    )

    # Running header (Page 2+)
    hdr = sec.header
    hdr.is_linked_to_previous = False
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hp.paragraph_format.space_before = Pt(0)
    hp.paragraph_format.space_after = Pt(0)
    _remove_p_borders(hp._p.get_or_add_pPr())
    hrun = hp.add_run(HEADER_TEXT)
    hrun.font.name = "Calibri"
    hrun.font.size = Pt(11)
    hrun.font.color.rgb = BLACK
    _strip_theme_fonts(hrun._r.get_or_add_rPr())
    _force_black_color(hrun._r.get_or_add_rPr())

    # Running footer (Page 2+): "Page X of Y"
    ftr = sec.footer
    ftr.is_linked_to_previous = False
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    for txt_or_field in ("Page ", ("PAGE", "2"), " of ", ("NUMPAGES", "40")):
        if isinstance(txt_or_field, tuple):
            add_field(fp, txt_or_field[0], txt_or_field[1], bold=False, size_pt=11)
        else:
            r = fp.add_run(txt_or_field)
            r.font.name = "Calibri"
            r.font.size = Pt(11)
            r.font.color.rgb = BLACK
            _strip_theme_fonts(r._r.get_or_add_rPr())
            _force_black_color(r._r.get_or_add_rPr())

    # Blank Page 1: single empty paragraph containing an explicit page break
    p_blank = doc.add_paragraph()
    p_blank.paragraph_format.space_before = Pt(0)
    p_blank.paragraph_format.space_after = Pt(0)
    p_blank.add_run().add_break(WD_BREAK.PAGE)

    return doc


def add_front_matter(doc: Document) -> None:
    """Insert Table of Contents, List of Figures, and List of Tables on Page 2+."""
    # Page 2: Table of Contents
    p_toc_title = doc.add_paragraph("Table of Contents", style="FrontMatterHeading")
    p_toc_title.paragraph_format.keep_with_next = True
    p_toc = doc.add_paragraph()
    p_toc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', "Right-click -> Update Field to populate Table of Contents.")
    doc.add_page_break()

    # List of Figures
    p_lof_title = doc.add_paragraph("List of Figures", style="FrontMatterHeading")
    p_lof_title.paragraph_format.keep_with_next = True
    p_lof = doc.add_paragraph()
    p_lof.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(p_lof, 'TOC \\h \\z \\c "Figure"', "Right-click -> Update Field to populate List of Figures.")
    doc.add_page_break()

    # List of Tables
    p_lot_title = doc.add_paragraph("List of Tables", style="FrontMatterHeading")
    p_lot_title.paragraph_format.keep_with_next = True
    p_lot = doc.add_paragraph()
    p_lot.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(p_lot, 'TOC \\h \\z \\c "Table"', "Right-click -> Update Field to populate List of Tables.")


def add_h1(doc: Document, title: str, *, page_break: bool = True) -> None:
    p = doc.add_paragraph(title, style="Heading 1")
    p.paragraph_format.page_break_before = page_break
    _remove_p_borders(p._p.get_or_add_pPr())


def add_h2(doc: Document, title: str) -> None:
    p = doc.add_paragraph(title, style="Heading 2")
    _remove_p_borders(p._p.get_or_add_pPr())


def add_h3(doc: Document, title: str) -> None:
    p = doc.add_paragraph(title, style="Heading 3")
    _remove_p_borders(p._p.get_or_add_pPr())


def add_para(doc: Document, text: str, *, bold_prefix: str | None = None, space_after: float = 6.0) -> None:
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = BLACK


def add_bullet(doc: Document, lead: str | None, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    if lead:
        rb = p.add_run(lead)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = BLACK


def add_numbered(doc: Document, lead: str | None, text: str) -> None:
    p = doc.add_paragraph(style="List Number")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    if lead:
        rb = p.add_run(lead)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = BLACK


def add_equation(doc: Document, expr: str, eq_num: str) -> None:
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(f"{expr}        ({eq_num})")
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = BLACK


def add_figure(doc: Document, img_path: Path, caption_title: str, fig_num: int, width_in: float = 5.9) -> None:
    """Embed a centered figure with a native SEQ Figure caption underneath."""
    p_img = doc.add_paragraph()
    p_img.alignment = CAPTION_ALIGN
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph(style="Caption")
    p_cap.alignment = CAPTION_ALIGN
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r1 = p_cap.add_run("Figure ")
    r1.bold = True
    r1.italic = False
    r1.font.name = "Calibri"
    r1.font.size = Pt(11)
    r1.font.color.rgb = BLACK
    add_field(p_cap, "SEQ Figure \\* ARABIC", str(fig_num), bold=True, size_pt=11)
    r2 = p_cap.add_run(f": {caption_title}")
    r2.bold = False
    r2.italic = False
    r2.font.name = "Calibri"
    r2.font.size = Pt(11)
    r2.font.color.rgb = BLACK


def add_table(
    doc: Document,
    caption_title: str,
    table_num: int,
    headers: list[str],
    rows: Iterable[list[str]],
    col_widths_in: list[float],
) -> None:
    """Add a native SEQ Table caption above a plain white Table Grid table."""
    assert len(headers) <= 7, f"Table {table_num} exceeds 7 columns ({len(headers)})"
    assert sum(col_widths_in) <= 6.01, f"Table {table_num} width {sum(col_widths_in):.2f}in > 6.01in"

    p_cap = doc.add_paragraph(style="Caption")
    p_cap.alignment = CAPTION_ALIGN
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    r1 = p_cap.add_run("Table ")
    r1.bold = True
    r1.italic = False
    r1.font.name = "Calibri"
    r1.font.size = Pt(11)
    r1.font.color.rgb = BLACK
    add_field(p_cap, "SEQ Table \\* ARABIC", str(table_num), bold=True, size_pt=11)
    r2 = p_cap.add_run(f": {caption_title}")
    r2.bold = False
    r2.italic = False
    r2.font.name = "Calibri"
    r2.font.size = Pt(11)
    r2.font.color.rgb = BLACK

    rows_list = list(rows)
    tbl = doc.add_table(rows=1 + len(rows_list), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Enforce classic black Table Grid borders and zero shading on tblPr
    tbl_pr = tbl._tbl.tblPr
    for old_b in list(tbl_pr.findall(qn("w:tblBorders"))):
        tbl_pr.remove(old_b)
    borders_xml = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    tbl_pr.append(borders_xml)

    # Set tblLayout fixed
    for old_l in list(tbl_pr.findall(qn("w:tblLayout"))):
        tbl_pr.remove(old_l)
    tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    def _fill_row(row, values: list[str], *, is_header: bool) -> None:
        tr_pr = row._tr.get_or_add_trPr()
        if is_header:
            tr_pr.append(OxmlElement("w:tblHeader"))
        tr_pr.append(OxmlElement("w:cantSplit"))

        for c_idx, val in enumerate(values):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths_in[c_idx])
            tc_pr = cell._tc.get_or_add_tcPr()
            for shd in list(tc_pr.findall(qn("w:shd"))):
                tc_pr.remove(shd)
            cp = cell.paragraphs[0]
            cp.style = doc.styles["Normal"]
            cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            cp.paragraph_format.space_before = Pt(2)
            cp.paragraph_format.space_after = Pt(2)
            cp.paragraph_format.line_spacing = 1.15
            run = cp.add_run(str(val))
            run.bold = is_header
            run.font.name = "Calibri"
            run.font.size = Pt(11)
            run.font.color.rgb = BLACK

    _fill_row(tbl.rows[0], headers, is_header=True)
    for r_idx, r_vals in enumerate(rows_list):
        _fill_row(tbl.rows[r_idx + 1], r_vals, is_header=False)

    # Small spacer paragraph after table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def sanitize_document_xml(doc: Document) -> None:
    """
    Post-build XML sweep over styles.xml, document body, headers, and footers:
    - Force every w:color to 000000 and strip themeColor/themeShade/themeTint
    - Remove any w:shd fill that is not auto/FFFFFF/none
    - Remove any w:pBdr from paragraphs and styles
    - Strip *Theme attributes from all w:rFonts and force Calibri
    """
    roots: list[OxmlElement] = [doc.styles.element, doc.element.body]
    for sec in doc.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
            roots.append(hf._element)

    for root in roots:
        for color in root.iter(qn("w:color")):
            color.set(qn("w:val"), "000000")
            for attr in THEME_COLOR_ATTRS:
                qn_attr = qn(f"w:{attr}")
                if qn_attr in color.attrib:
                    del color.attrib[qn_attr]

        for rfonts in root.iter(qn("w:rFonts")):
            for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rfonts.set(qn(attr), "Calibri")
            for attr in THEME_FONT_ATTRS:
                qn_attr = qn(f"w:{attr}")
                if qn_attr in rfonts.attrib:
                    del rfonts.attrib[qn_attr]

        for shd in list(root.iter(qn("w:shd"))):
            fill = (shd.get(qn("w:fill")) or "").upper()
            if fill not in ("", "AUTO", "FFFFFF", "NONE"):
                shd.getparent().remove(shd)
            elif qn("w:themeFill") in shd.attrib:
                shd.getparent().remove(shd)

        for pbdr in list(root.iter(qn("w:pBdr"))):
            pbdr.getparent().remove(pbdr)
