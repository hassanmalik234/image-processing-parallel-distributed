"""
update_fields.py – Populate TOC, List of Figures, List of Tables, and PAGE/NUMPAGES
fields using Microsoft Word COM automation, enforce black Calibri styling on TOC
styles, save the updated .docx, and export a preview PDF to the brain scratch dir.
"""

from __future__ import annotations

import os
from pathlib import Path

import win32com.client  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCX_PATH = (PROJECT_ROOT / "docs" / "PDC_Project_Report.docx").resolve()
SCRATCH_DIR = Path(
    r"C:\Users\Riphah\.gemini\antigravity\brain\1d308170-3a0d-4e11-a883-848633c01995\scratch"
)
PDF_PATH = (SCRATCH_DIR / "report_preview.pdf").resolve()


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0  # wdAlertsNone

        doc = word.Documents.Open(str(DOCX_PATH))

        # Force black Calibri 11pt, no underline on TOC / LOF / Hyperlink styles
        for style_name in ("TOC 1", "TOC 2", "TOC 3", "Table of Figures", "Hyperlink", "FollowedHyperlink"):
            try:
                st = doc.Styles(style_name)
                st.Font.Name = "Calibri"
                st.Font.Size = 11
                st.Font.Color = 0  # RGB(0,0,0)
                st.Font.Underline = 0  # wdUnderlineNone
            except Exception:
                pass

        # Update TOC, List of Figures / List of Tables, and all fields twice
        for _ in range(2):
            for i in range(1, doc.TablesOfContents.Count + 1):
                doc.TablesOfContents(i).Update()
            for i in range(1, doc.TablesOfFigures.Count + 1):
                doc.TablesOfFigures(i).Update()
            doc.Fields.Update()
            for sec_idx in range(1, doc.Sections.Count + 1):
                sec = doc.Sections(sec_idx)
                for hf_idx in (1, 2, 3):  # primary, first page, even
                    try:
                        sec.Headers(hf_idx).Range.Fields.Update()
                    except Exception:
                        pass
                    try:
                        sec.Footers(hf_idx).Range.Fields.Update()
                    except Exception:
                        pass

        # Ensure TOC/LOF/LOT result ranges are black Calibri 11pt
        for i in range(1, doc.TablesOfContents.Count + 1):
            rng = doc.TablesOfContents(i).Range
            rng.Font.Name = "Calibri"
            rng.Font.Size = 11
            rng.Font.Color = 0
            rng.Font.Underline = 0
        for i in range(1, doc.TablesOfFigures.Count + 1):
            rng = doc.TablesOfFigures(i).Range
            rng.Font.Name = "Calibri"
            rng.Font.Size = 11
            rng.Font.Color = 0
            rng.Font.Underline = 0

        doc.Save()
        # 17 = wdExportFormatPDF
        doc.ExportAsFixedFormat(
            OutputFileName=str(PDF_PATH),
            ExportFormat=17,
            OpenAfterExport=False,
            OptimizeFor=0,
            CreateBookmarks=1,
        )
        page_count = doc.ComputeStatistics(2)  # wdStatisticPages = 2
        print(f"Word COM update complete: {page_count} pages | PDF -> {PDF_PATH}")
    finally:
        if doc is not None:
            try:
                doc.Close(SaveChanges=False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit(SaveChanges=False)
            except Exception:
                pass


if __name__ == "__main__":
    main()
