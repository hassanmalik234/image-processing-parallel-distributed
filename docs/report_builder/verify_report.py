"""
verify_report.py – Programmatic OOXML verification of docs/PDC_Project_Report.docx
and PyMuPDF page rendering of scratch/report_preview.pdf for visual inspection.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCX_PATH = PROJECT_ROOT / "docs" / "PDC_Project_Report.docx"
SCRATCH_DIR = Path(
    r"C:\Users\Riphah\.gemini\antigravity\brain\1d308170-3a0d-4e11-a883-848633c01995\scratch"
)
PDF_PATH = SCRATCH_DIR / "report_preview.pdf"
PAGES_DIR = SCRATCH_DIR / "pdf_pages"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
HEADER_TEXT = "Image Processing Using Sequential, Parallel and Distributed Computing"


def verify_docx() -> bool:
    doc = Document(str(DOCX_PATH))
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. A4 size and margins
    sec = doc.sections[0]
    w_mm = sec.page_width.mm
    h_mm = sec.page_height.mm
    m_ok = (
        abs(w_mm - 210.0) < 0.5
        and abs(h_mm - 297.0) < 0.5
        and abs(sec.left_margin.inches - 1.25) < 0.02
        and abs(sec.right_margin.inches - 1.0) < 0.02
        and abs(sec.top_margin.inches - 1.0) < 0.02
        and abs(sec.bottom_margin.inches - 1.0) < 0.02
    )
    check(
        "1. A4 page & margins",
        m_ok,
        f"{w_mm:.1f}x{h_mm:.1f}mm, L={sec.left_margin.inches:.2f}, R/T/B={sec.right_margin.inches:.2f}/{sec.top_margin.inches:.2f}/{sec.bottom_margin.inches:.2f}in",
    )

    # 2. titlePg on; first-page header/footer empty
    fph_txt = "".join(p.text for p in sec.first_page_header.paragraphs).strip()
    fpf_txt = "".join(p.text for p in sec.first_page_footer.paragraphs).strip()
    check(
        "2. Blank Page 1 header/footer suppressed",
        bool(sec.different_first_page_header_footer) and fph_txt == "" and fpf_txt == "",
        f"titlePg={sec.different_first_page_header_footer}, fph={fph_txt!r}, fpf={fpf_txt!r}",
    )

    # 3. Default header & footer fields
    hdr_txt = " ".join(p.text for p in sec.header.paragraphs).strip()
    ftr_xml = sec.footer._element
    ftr_instrs = " ".join((el.text or "") for el in ftr_xml.iter(qn("w:instrText")))
    check(
        "3. Running header & Page X of Y footer",
        HEADER_TEXT in hdr_txt and "PAGE" in ftr_instrs and "NUMPAGES" in ftr_instrs,
        f"header={hdr_txt!r}, footer_instr={ftr_instrs.strip()!r}",
    )

    # 4. XML scan across styles, document, headers, footers
    bad_colors: list[str] = []
    bad_theme: list[str] = []
    bad_shd: list[str] = []
    bad_pbdr: list[str] = []
    with zipfile.ZipFile(DOCX_PATH, "r") as zf:
        for name in zf.namelist():
            if not (
                name in ("word/styles.xml", "word/document.xml")
                or name.startswith("word/header")
                or name.startswith("word/footer")
            ):
                continue
            root = ET.fromstring(zf.read(name))
            for el in root.iter(f"{{{W_NS}}}color"):
                val = (el.attrib.get(f"{{{W_NS}}}val") or "").upper()
                if val and val not in ("000000", "AUTO"):
                    bad_colors.append(f"{name}:{val}")
                if f"{{{W_NS}}}themeColor" in el.attrib:
                    bad_theme.append(f"{name}:{el.attrib[f'{{{W_NS}}}themeColor']}")
            for el in root.iter(f"{{{W_NS}}}shd"):
                fill = (el.attrib.get(f"{{{W_NS}}}fill") or "").upper()
                if fill and fill not in ("AUTO", "FFFFFF", "NONE"):
                    bad_shd.append(f"{name}:{fill}")
            for _ in root.iter(f"{{{W_NS}}}pBdr"):
                bad_pbdr.append(name)

    check(
        "4. Strict B&W colors, no shading, no heading borders",
        not bad_colors and not bad_theme and not bad_shd and not bad_pbdr,
        f"colors={bad_colors[:5]}, themes={bad_theme[:5]}, shd={bad_shd[:5]}, pBdr={bad_pbdr[:5]}",
    )

    # 5. Alignment of Normal / List Bullet / List Number paragraphs (resolve basedOn chain)
    def _effective_alignment(style_obj):
        seen = set()
        cur = style_obj
        while cur is not None and cur.name not in seen:
            seen.add(cur.name)
            if cur.paragraph_format.alignment is not None:
                return cur.paragraph_format.alignment
            cur = cur.base_style
        return None

    non_justified: list[str] = []
    for idx, p in enumerate(doc.paragraphs):
        sname = p.style.name if p.style else ""
        if sname not in ("Normal", "List Bullet", "List Number"):
            continue
        if not p.text.strip():
            continue
        # Allow centered figures/placeholders
        if p._element.xpath(".//w:drawing") or p._element.xpath(".//w:instrText[contains(., 'TOC')]"):
            continue
        eff_align = p.alignment if p.alignment is not None else _effective_alignment(p.style)
        if eff_align != WD_ALIGN_PARAGRAPH.JUSTIFY:
            non_justified.append(f"p#{idx}({sname}):{eff_align}")
    check("5. Body & bullet paragraphs justified", len(non_justified) == 0, f"violations={non_justified[:5]}")

    # 6. Tables Table Grid, 16 images, SEQ Figure & SEQ Table counts
    non_grid = [i for i, t in enumerate(doc.tables) if t.style.name != "Table Grid"]
    n_tables = len(doc.tables)
    n_images = len(doc.inline_shapes)
    body_instrs = [(el.text or "").strip() for el in doc.element.body.iter(qn("w:instrText"))]
    seq_fig = sum(1 for t in body_instrs if "SEQ Figure" in t)
    seq_tbl = sum(1 for t in body_instrs if "SEQ Table" in t)
    check(
        "6. Table Grid, 16 figures & matching SEQ captions",
        not non_grid and n_images == 16 and seq_fig == 16 and seq_tbl == n_tables,
        f"tables={n_tables} (non_grid={non_grid}), images={n_images}, SEQ_Fig={seq_fig}, SEQ_Tbl={seq_tbl}",
    )

    # 7. TOC, LOF, LOT fields exist and have non-placeholder populated results
    has_toc = any('TOC \\o "1-3"' in t for t in body_instrs)
    has_lof = any('TOC \\h \\z \\c "Figure"' in t for t in body_instrs)
    has_lot = any('TOC \\h \\z \\c "Table"' in t for t in body_instrs)
    body_txt = "\n".join(p.text for p in doc.paragraphs)
    populated = (
        "Chapter 1: Introduction" in body_txt
        and "End-to-end sequential" in body_txt
        and "Abbreviations and Technical Acronyms" in body_txt
        and "Right-click -> Update Field" not in body_txt
    )
    check(
        "7. TOC, LOF, LOT fields exist & populated",
        has_toc and has_lof and has_lot and populated,
        f"toc={has_toc}, lof={has_lof}, lot={has_lot}, populated={populated}",
    )

    # 8. Normal = Calibri 11, line_spacing = 1.15 (check Normal style + docDefaults)
    styles_xml = doc.styles.element
    rpr_def = styles_xml.find(qn("w:docDefaults") + "/" + qn("w:rPrDefault") + "/" + qn("w:rPr"))
    ppr_def = styles_xml.find(qn("w:docDefaults") + "/" + qn("w:pPrDefault") + "/" + qn("w:pPr"))
    norm = doc.styles["Normal"]

    eff_font = norm.font.name
    if eff_font is None and rpr_def is not None:
        rf = rpr_def.find(qn("w:rFonts"))
        if rf is not None:
            eff_font = rf.get(qn("w:ascii"))
    eff_size_pt = norm.font.size.pt if norm.font.size is not None else None
    if eff_size_pt is None and rpr_def is not None:
        sz = rpr_def.find(qn("w:sz"))
        if sz is not None and sz.get(qn("w:val")):
            eff_size_pt = int(sz.get(qn("w:val"))) / 2.0
    eff_ls = norm.paragraph_format.line_spacing
    if eff_ls is None and ppr_def is not None:
        sp = ppr_def.find(qn("w:spacing"))
        if sp is not None and sp.get(qn("w:line")):
            eff_ls = round(int(sp.get(qn("w:line"))) / 240.0, 2)

    n_ok = (
        eff_font == "Calibri"
        and eff_size_pt is not None
        and abs(eff_size_pt - 11.0) < 0.1
        and eff_ls == 1.15
    )
    check(
        "8. Normal style Calibri 11pt, 1.15 spacing",
        n_ok,
        f"font={eff_font}, size={eff_size_pt}, ls={eff_ls}",
    )

    # 9. Spot-check canonical timings in body
    spot_ok = all(s in body_txt for s in ("12.239", "4.50", "3.63"))
    check("9. Canonical benchmark numbers present", spot_ok, "checked 12.239, 4.50, 3.63")

    return len(failures) == 0


def render_pdf_pages() -> None:
    if not PDF_PATH.exists():
        print(f"PDF not found at {PDF_PATH}")
        return
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    pdf = pymupdf.open(str(PDF_PATH))
    print(f"\nPDF total pages: {len(pdf)}")

    # Locate key pages by text markers
    markers = {
        "page01_blank": [0],
        "page02_toc": [1],
    }
    for i, page in enumerate(pdf):
        txt = page.get_text("text")
        if "List of Figures" in txt and "Table of Contents" not in txt and i > 1 and "lof" not in markers:
            markers["lof"] = [i]
        elif "List of Tables" in txt and "List of Figures" not in txt and i > 1 and "lot" not in markers:
            markers["lot"] = [i]
        elif "Abstract" in txt and "Keywords:" in txt and "abstract" not in markers:
            markers["abstract"] = [i]
        elif "Horizontal strip decomposition and halo overlap strategy" in txt and "List of Figures" not in txt and "ch3_diag" not in markers:
            markers["ch3_diag"] = [i]
        elif "Parallel (ProcessPoolExecutor) Scaling Results" in txt and "ch5_tbl" not in markers:
            markers["ch5_tbl"] = [i]
        elif "Strong-scaling speedup curves" in txt and "ch5_chart" not in markers:
            markers["ch5_chart"] = [i]
        elif "References" in txt and "[1] R. C. Gonzalez" in txt and "refs" not in markers:
            markers["refs"] = [i]

    rendered: list[str] = []
    for tag, indices in markers.items():
        for idx in indices:
            pix = pdf[idx].get_pixmap(dpi=90)
            out = PAGES_DIR / f"{tag}_p{idx + 1}.png"
            pix.save(str(out))
            rendered.append(f"{tag}=p{idx + 1} -> {out.name}")
    print("Rendered pages:")
    for r in rendered:
        print("  ", r)


if __name__ == "__main__":
    ok = verify_docx()
    render_pdf_pages()
    if not ok:
        raise SystemExit(1)
