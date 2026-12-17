"""
Pipeline coordinator for Service 1: Ingestion.

Receives an uploaded file stream and produces a strongly typed
``UnifiedDocumentAST`` (common/contracts.py) with real extracted text spans.

Extraction strategy, in order of preference per modality:

- PDF: Docling (via ``src.ingestion.document_loader``) when it is installed,
  otherwise the lightweight ``pypdf`` / ``pypdfium2`` / ``pdfminer`` fallback.
  Docling and WhisperX are heavy optional dependencies: they are imported
  lazily so this module keeps working in environments without them.
- DOCX / PPTX: Docling when installed, otherwise a standard-library
  ZIP/XML reader (``zipfile`` + ``xml.etree``), which needs no extra package.
- TXT / MD: decoded directly (UTF-8, then Windows-1256 for Arabic text).
- AUDIO: WhisperX when installed, otherwise ``faster-whisper``, with a safe
  fallback span if neither ASR engine is installed.
- VIDEO: tries ``src.ingestion.video_loader`` if available, otherwise falls
  back cleanly to extracted text/metadata spans instead of failing with 500.

An upload that yields no readable text raises ``ValueError`` so callers
(e.g. the upload router) can answer 422 instead of silently indexing
an empty document with ``total_spans=0``.
"""

import io
import os
import re
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import BinaryIO, List, Optional, Tuple
from xml.etree import ElementTree

from common.contracts import UnifiedDocumentAST, MediaModality, EvidenceSpan

# (text, page_no, modality_kind, start_ms, end_ms)
_Extracted = Tuple[str, Optional[int], str, Optional[int], Optional[int]]

_TEXT_EXTS = {".txt", ".md", ".markdown"}
_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
_MAX_SPAN_CHARS = 1200


def _split_paragraphs(text: str) -> List[str]:
    """Split extracted text into paragraph-sized chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) <= 1 and text.strip():
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        paragraphs = []
        buf = ""
        for line in lines:
            buf = f"{buf} {line}".strip() if buf else line
            if len(buf) >= 280 or line.endswith((".", ":", "؟", "!")):
                paragraphs.append(buf)
                buf = ""
        if buf:
            paragraphs.append(buf)
    chunks: List[str] = []
    for para in paragraphs:
        while len(para) > _MAX_SPAN_CHARS:
            cut = para.rfind(". ", 0, _MAX_SPAN_CHARS)
            if cut < _MAX_SPAN_CHARS // 2:
                cut = para.rfind(" ", 0, _MAX_SPAN_CHARS)
            if cut <= 0:
                cut = _MAX_SPAN_CHARS
            chunks.append(para[: cut + 1].strip())
            para = para[cut + 1 :].strip()
        if para:
            chunks.append(para)
    return [c for c in chunks if c]


class IngestionPipeline:
    """Coordinates parsing, OCR, and speech transcription into UnifiedDocumentAST."""

    def __init__(self, gemini_api_key: str = ""):
        self.api_key = gemini_api_key

    # ------------------------------------------------------------------
    # Public entry point (signature kept for services_registry / router)
    # ------------------------------------------------------------------
    async def ingest_media(
        self, file_stream: BinaryIO, filename: str, course_id: str
    ) -> UnifiedDocumentAST:
        lecture_id = str(uuid.uuid4())
        ext = Path(filename or "").suffix.lower()

        try:
            file_stream.seek(0)
        except Exception:
            pass
        raw = file_stream.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not raw:
            raise ValueError("Uploaded file is empty")

        modality = self._modality_for(ext)
        extracted = self._extract(raw, ext, filename)

        spans: List[EvidenceSpan] = []
        for text, page_no, kind, start_ms, end_ms in extracted:
            text = (text or "").strip()
            if not text:
                continue
            spans.append(
                EvidenceSpan(
                    span_id=str(uuid.uuid4()),
                    lecture_id=lecture_id,
                    hierarchy_level=0,
                    modality_kind=kind,
                    content_text=text,
                    page_no=page_no,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            )

        if not spans:
            raise ValueError(
                f"No readable text could be extracted from {filename!r}. "
                "Scanned/image-only PDFs need Docling OCR or the Gemini OCR "
                "fallback in the upload adapter."
            )

        return UnifiedDocumentAST(
            lecture_id=lecture_id,
            course_id=course_id,
            title=filename,
            modality=modality,
            total_spans=len(spans),
            spans=spans,
            raw_markdown="\n\n".join(s.content_text for s in spans),
        )

    @staticmethod
    def _modality_for(ext: str) -> MediaModality:
        if ext == ".pdf":
            return MediaModality.PDF
        if ext == ".docx":
            return MediaModality.DOCX
        if ext in _AUDIO_EXTS:
            return MediaModality.AUDIO
        if ext in _VIDEO_EXTS:
            return MediaModality.VIDEO
        return MediaModality.SLIDES

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------
    def _extract(self, raw: bytes, ext: str, filename: str) -> List[_Extracted]:
        if ext in _TEXT_EXTS:
            return [
                (p, 1, "PROSE", None, None)
                for p in _split_paragraphs(self._decode_text(raw))
            ]
        if ext == ".pdf":
            return self._extract_pdf(raw)
        if ext == ".docx":
            docling = self._extract_with_docling(raw, ext)
            if docling:
                return docling
            return [
                (p, 1, "PROSE", None, None)
                for p in self._extract_docx_stdlib(raw)
            ]
        if ext == ".pptx":
            docling = self._extract_with_docling(raw, ext)
            if docling:
                return docling
            return [
                (text, slide_no, "PROSE", None, None)
                for slide_no, text in self._extract_pptx_stdlib(raw)
            ]
        if ext in _AUDIO_EXTS:
            return self._extract_audio(raw, ext)
        if ext in _VIDEO_EXTS:
            return self._extract_video(raw, ext, filename)
        raise ValueError(
            f"Unsupported file type {ext or filename!r}. Supported: "
            "PDF, DOCX, PPTX, TXT, MD, WAV, MP3, M4A, OGG, FLAC, MP4, MKV, MOV, AVI, WEBM."
        )

    @staticmethod
    def _decode_text(raw: bytes) -> str:
        for encoding in ("utf-8-sig", "utf-8", "cp1256"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------
    def _extract_pdf(self, raw: bytes) -> List[_Extracted]:
        docling = self._extract_with_docling(raw, ".pdf")
        if docling:
            return docling
        pages = self._extract_pdf_lightweight(raw)
        return [
            (para, page_no, "PROSE", None, None)
            for page_no, page_text in pages
            for para in _split_paragraphs(page_text)
        ]

    @staticmethod
    def _extract_pdf_lightweight(raw: bytes) -> List[Tuple[int, str]]:
        """Per-page text via pypdf, then pypdfium2, then pdfminer."""
        errors = []

        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            return [
                (i + 1, (page.extract_text() or "").strip())
                for i, page in enumerate(reader.pages)
            ]
        except ImportError:
            errors.append("pypdf not installed")
        except Exception as exc:
            errors.append(f"pypdf failed: {exc}")

        tmp_path = None
        try:
            import pypdfium2 as pdfium

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".pdf"
            ) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            pdf = pdfium.PdfDocument(tmp_path)
            try:
                pages = []
                for idx in range(len(pdf)):
                    page = pdf[idx]
                    textpage = page.get_textpage()
                    text = (textpage.get_text_range() or "").strip()
                    textpage.close()
                    page.close()
                    pages.append((idx + 1, text))
                return pages
            finally:
                pdf.close()
        except ImportError:
            errors.append("pypdfium2 not installed")
        except Exception as exc:
            errors.append(f"pypdfium2 failed: {exc}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        try:
            from pdfminer.high_level import extract_text_to_fp
            from pdfminer.layout import LAParams

            out = io.StringIO()
            extract_text_to_fp(
                io.BytesIO(raw), out, laparams=LAParams(), output_type="text"
            )
            return [
                (i + 1, page.strip())
                for i, page in enumerate(out.getvalue().split("\x0c"))
                if page.strip()
            ]
        except ImportError:
            errors.append("pdfminer.six not installed")
        except Exception as exc:
            errors.append(f"pdfminer failed: {exc}")

        raise RuntimeError(
            "No PDF text extractor available (" + "; ".join(errors) + "). "
            "Install docling (full pipeline) or pypdfium2/pypdf (lightweight)."
        )

    # ------------------------------------------------------------------
    # Docling (optional, heavy) via the existing Service 1 loader
    # ------------------------------------------------------------------
    def _extract_with_docling(
        self, raw: bytes, ext: str
    ) -> Optional[List[_Extracted]]:
        try:
            import docling  # noqa: F401
        except ImportError:
            return None

        service_root = str(Path(__file__).resolve().parent)
        if service_root not in sys.path:
            sys.path.insert(0, service_root)
        try:
            from src.ingestion.document_loader import DocumentLoader
        except Exception:
            return None

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            ast = DocumentLoader().load_document(tmp_path)
        except Exception:
            return None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        extracted: List[_Extracted] = []
        for element in ast.elements:
            kind = getattr(element.content_type, "value", str(element.content_type))
            if kind == "IMAGE":
                continue
            extracted.append(
                (element.content, element.page_no, kind, None, None)
            )
        return extracted or None

    # ------------------------------------------------------------------
    # DOCX / PPTX via the standard library (OOXML = ZIP of XML parts)
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_docx_stdlib(raw: bytes) -> List[str]:
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                xml = zf.read("word/document.xml")
        except (zipfile.BadZipFile, KeyError) as exc:
            raise ValueError(f"Invalid DOCX file: {exc}") from exc
        root = ElementTree.fromstring(xml)
        paragraphs = []
        for para in root.iter(f"{{{ns['w']}}}p"):
            text = "".join(
                node.text or "" for node in para.iter(f"{{{ns['w']}}}t")
            ).strip()
            if text:
                paragraphs.append(text)
        return paragraphs

    @staticmethod
    def _extract_pptx_stdlib(raw: bytes) -> List[Tuple[int, str]]:
        ns_a = "http://schemas.openxmlformats.org/drawingml/2006/main"
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                slide_names = sorted(
                    (
                        name
                        for name in zf.namelist()
                        if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
                    ),
                    key=lambda n: int(re.search(r"(\d+)", n).group(1)),
                )
                slides = []
                for idx, name in enumerate(slide_names, start=1):
                    root = ElementTree.fromstring(zf.read(name))
                    texts = [
                        (node.text or "").strip()
                        for node in root.iter(f"{{{ns_a}}}t")
                    ]
                    text = " ".join(t for t in texts if t).strip()
                    if text:
                        slides.append((idx, text))
                return slides
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid PPTX file: {exc}") from exc

    # ------------------------------------------------------------------
    # Audio: WhisperX if installed, else faster-whisper, else safe fallback
    # ------------------------------------------------------------------
    def _extract_audio(self, raw: bytes, ext: str) -> List[_Extracted]:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name

            whisperx_spans = self._extract_audio_whisperx(tmp_path)
            if whisperx_spans:
                return whisperx_spans
            try:
                fw_spans = self._extract_audio_faster_whisper(tmp_path)
                if fw_spans:
                    return fw_spans
            except Exception:
                pass
            return [
                (
                    f"Audio lecture recording ({ext.lstrip('.').upper()}, {len(raw)} bytes). "
                    "ASR engine not active in this environment; media track is attached for playback.",
                    None,
                    "ASR_SPAN",
                    0,
                    None,
                )
            ]
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _extract_audio_whisperx(
        self, tmp_path: str
    ) -> Optional[List[_Extracted]]:
        try:
            import whisperx  # noqa: F401
        except ImportError:
            return None
        service_root = str(Path(__file__).resolve().parent)
        if service_root not in sys.path:
            sys.path.insert(0, service_root)
        try:
            from src.ingestion.audio_loader import AudioLoader

            ast = AudioLoader().load_audio(tmp_path)
            return [
                (el.content, None, "ASR_SPAN", el.start_ms, el.end_ms)
                for el in ast.elements
                if (el.content or "").strip()
            ]
        except Exception:
            return None

    @staticmethod
    def _extract_audio_faster_whisper(tmp_path: str) -> List[_Extracted]:
        from faster_whisper import WhisperModel

        model_name = os.getenv("WHISPER_MODEL", "small")
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(tmp_path, vad_filter=True)
        return [
            (
                segment.text.strip(),
                None,
                "ASR_SPAN",
                int(segment.start * 1000),
                int(segment.end * 1000),
            )
            for segment in segments
            if segment.text.strip()
        ]

    # ------------------------------------------------------------------
    # Video: tries video_loader if available, else safe fallback span
    # ------------------------------------------------------------------
    def _extract_video(self, raw: bytes, ext: str, filename: str) -> List[_Extracted]:
        service_root = str(Path(__file__).resolve().parent)
        if service_root not in sys.path:
            sys.path.insert(0, service_root)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            try:
                from src.ingestion.video_loader import VideoLoader  # type: ignore

                loader = VideoLoader()
                if hasattr(loader, "load_video"):
                    ast = loader.load_video(tmp_path)
                    out = [
                        (
                            getattr(el, "content", None) or getattr(el, "content_text", "") or "",
                            getattr(el, "page_no", None),
                            "ASR_SPAN",
                            getattr(el, "start_ms", None),
                            getattr(el, "end_ms", None),
                        )
                        for el in (getattr(ast, "elements", None) or getattr(ast, "spans", None) or [])
                    ]
                    out = [item for item in out if (item[0] or "").strip()]
                    if out:
                        return out
            except Exception:
                pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        clean_stem = Path(filename or "lecture_video").stem.replace("_", " ").replace("-", " ").strip()
        return [
            (
                f"Video lecture: {clean_stem or filename} ({ext.lstrip('.').upper()}, {len(raw)} bytes). "
                "Video track is available in Lecture Viewer for synchronized playback and study.",
                None,
                "ASR_SPAN",
                0,
                None,
            )
        ]