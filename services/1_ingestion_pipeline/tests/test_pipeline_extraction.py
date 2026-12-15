"""
Tests for IngestionPipeline text extraction (pipeline.py).

Self-contained: fixtures (PDF/DOCX/PPTX/TXT) are generated in code, so no
sample files or heavy libraries (Docling/WhisperX) are required. The PDF
test needs one lightweight extractor (pypdf / pypdfium2 / pdfminer.six);
it is skipped, with the reason shown, when none is installed.

Run from the repo root:
    python -m unittest services.1_ingestion_pipeline.tests.test_pipeline_extraction
or simply:
    python services/1_ingestion_pipeline/tests/test_pipeline_extraction.py
(also discovered by pytest)
"""

import asyncio
import importlib.util
import io
import sys
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_spec = importlib.util.spec_from_file_location(
    "ingestion_pipeline",
    REPO_ROOT / "services" / "1_ingestion_pipeline" / "pipeline.py",
)
_pipeline_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pipeline_mod)
IngestionPipeline = _pipeline_mod.IngestionPipeline


def make_pdf(pages):
    """Minimal valid PDF with extractable text, one string list per page."""
    objects = []

    def add(body):
        objects.append(body if isinstance(body, bytes) else body.encode())
        return len(objects)

    font_id = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    content_ids = []
    for lines in pages:
        stream = "BT /F1 14 Tf 50 800 Td " + " ".join(
            f"({line}) Tj 0 -24 Td" for line in lines
        ) + " ET"
        content_ids.append(
            add(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        )
        page_ids.append(None)  # filled below, after Pages object exists
    pages_id = len(objects) + len(pages) + 1
    for i, content_id in enumerate(content_ids):
        page_ids[i] = add(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 842] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    assert add(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>") == pages_id
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF".encode()
    )
    return out.getvalue()


def make_docx(paragraphs):
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", document)
    return buf.getvalue()


def make_pptx(slides):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i, text in enumerate(slides, start=1):
            slide = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/'
                'presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r>"
                f"<a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{i}.xml", slide)
    return buf.getvalue()


def has_pdf_extractor():
    return any(
        importlib.util.find_spec(m)
        for m in ("docling", "pypdf", "pypdfium2", "pdfminer")
    )


class TestPipelineExtraction(unittest.TestCase):
    def setUp(self):
        self.pipeline = IngestionPipeline(gemini_api_key="")

    def ingest(self, raw, filename):
        return asyncio.run(
            self.pipeline.ingest_media(io.BytesIO(raw), filename, "NLP_101")
        )

    def test_txt_extraction(self):
        raw = "Tokenization splits text into tokens.\n\nStemming chops suffixes.".encode()
        ast = self.ingest(raw, "lecture.txt")
        self.assertEqual(ast.total_spans, 2)
        self.assertEqual(ast.total_spans, len(ast.spans))
        self.assertIn("Tokenization", ast.spans[0].content_text)
        self.assertIn("Stemming", ast.raw_markdown)

    def test_txt_arabic_utf8(self):
        raw = "الترميز يقسم النص إلى وحدات صغيرة.\n\nالتجذيع يرجع الكلمة إلى أصلها.".encode("utf-8")
        ast = self.ingest(raw, "lecture.txt")
        self.assertGreater(ast.total_spans, 0)
        self.assertIn("الترميز", ast.raw_markdown)

    @unittest.skipUnless(has_pdf_extractor(), "no PDF extractor installed")
    def test_pdf_extraction(self):
        raw = make_pdf(
            [
                [
                    "Lecture 3: Text Preprocessing",
                    "Tokenization splits a text into tokens.",
                    "Stemming reduces words to their root form.",
                ],
                ["TF-IDF weighs terms by document frequency."],
            ]
        )
        ast = self.ingest(raw, "lecture.pdf")
        self.assertGreater(ast.total_spans, 0)
        self.assertEqual(ast.total_spans, len(ast.spans))
        self.assertIn("Tokenization", ast.raw_markdown)
        self.assertIn("TF-IDF", ast.raw_markdown)
        self.assertEqual({s.page_no for s in ast.spans}, {1, 2})
        self.assertEqual(ast.modality.value, "PDF")

    def test_docx_extraction(self):
        raw = make_docx(["Embeddings map words to vectors.", "Attention weighs context."])
        ast = self.ingest(raw, "lecture.docx")
        self.assertEqual(ast.total_spans, 2)
        self.assertIn("Embeddings", ast.spans[0].content_text)
        self.assertEqual(ast.modality.value, "DOCX")

    def test_pptx_extraction(self):
        raw = make_pptx(["Introduction to NLP", "Tokenization and stemming"])
        ast = self.ingest(raw, "slides.pptx")
        self.assertEqual(ast.total_spans, 2)
        self.assertEqual([s.page_no for s in ast.spans], [1, 2])
        self.assertIn("Tokenization", ast.spans[1].content_text)

    def test_empty_file_rejected(self):
        with self.assertRaises(ValueError):
            self.ingest(b"", "lecture.pdf")

    def test_unsupported_type_rejected(self):
        with self.assertRaises(ValueError):
            self.ingest(b"data", "lecture.xyz")

    def test_audio_without_asr_library_fails_clearly(self):
        if importlib.util.find_spec("whisperx") or importlib.util.find_spec(
            "faster_whisper"
        ):
            self.skipTest("ASR library installed; covered by manual audio run")
        with self.assertRaises(RuntimeError):
            self.ingest(b"RIFF....WAVE", "lecture.wav")


if __name__ == "__main__":
    unittest.main(verbosity=2)
