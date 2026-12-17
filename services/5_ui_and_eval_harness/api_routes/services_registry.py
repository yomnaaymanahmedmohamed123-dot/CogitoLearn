import hashlib
from collections import defaultdict
import importlib
import json
import logging
import os
import re
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union

import numpy as np
import requests

try:
    import torch
except Exception:  # noqa: BLE001 - optional on lightweight server builds
    torch = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

logger = logging.getLogger(__name__)
_embed_warned: List[bool] = []
_lexical_warned: list = []
_offline_warned: list = []


def _register_safe_globals() -> None:
    """Allowlist trusted globals required by Pyannote / Lightning / OmegaConf checkpoints."""
    if torch is None:
        return

    serialization = getattr(torch, "serialization", None)
    add_safe = getattr(serialization, "add_safe_globals", None)
    if not callable(add_safe):
        return

    candidates = [
        list,
        dict,
        int,
        defaultdict,
        Any,
    ]

    optional_imports = [
        ("torch.torch_version", "TorchVersion"),
        ("omegaconf.listconfig", "ListConfig"),
        ("omegaconf.dictconfig", "DictConfig"),
        ("omegaconf.base", "ContainerMetadata"),
        ("omegaconf.base", "Metadata"),
        ("omegaconf.nodes", "AnyNode"),
        ("pyannote.audio.core.model", "Introspection"),
        ("pyannote.audio.core.task", "Specifications"),
        ("pyannote.audio.core.task", "Problem"),
        ("pyannote.audio.core.task", "Resolution"),
    ]

    for module_name, attr_name in optional_imports:
        try:
            mod = __import__(module_name, fromlist=[attr_name])
            obj = getattr(mod, attr_name, None)
            if obj is not None:
                candidates.append(obj)
        except Exception as exc:
            logger.debug("Optional safe global %s.%s skipped: %s", module_name, attr_name, exc)

    try:
        add_safe(candidates)
    except Exception as exc:
        logger.warning("Failed to register PyTorch safe globals: %s", exc)


_register_safe_globals()

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

if load_dotenv is not None:
    for env_candidate in (
        os.path.join(ROOT_DIR, ".env"),
        os.path.join(ROOT_DIR, "configs", ".env"),
    ):
        if os.path.exists(env_candidate):
            load_dotenv(env_candidate, override=False)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_gemini_model_name() -> str:
    """Return the centralized Gemini model name from environment or default."""
    configured = (os.getenv("GEMINI_MODEL") or "").strip()
    return configured or DEFAULT_GEMINI_MODEL


def _lexical_embed(
    texts,
    dim: int,
    single_input: bool,
    convert_to_numpy: bool,
    normalize_embeddings: bool,
):
    """Deterministic offline embedding used when no Gemini key is available.

    Delegates to common.lexical.hash_embed: cosine similarity is shared-token
    overlap, i.e. a lexical match, not a semantic one. It keeps the retrieval
    pipeline runnable without an API key; it is not a substitute for BGE-M3 or
    Gemini embeddings when a key is configured.
    """
    from common.lexical import hash_embed

    matrix = hash_embed(texts, dim=dim, normalize=normalize_embeddings)
    if single_input:
        return matrix[0] if convert_to_numpy else matrix[0].tolist()
    return matrix if convert_to_numpy else matrix.tolist()


def _install_gemini_hf_interceptor() -> None:
    # Replaces SentenceTransformer / CrossEncoder with lightweight versions so
    # the other services don't download large HuggingFace models locally.

    class GeminiSentenceTransformer:
        def __init__(self, model_name_or_path: str = "", *args: Any, **kwargs: Any) -> None:
            self.model_name = model_name_or_path
            self.embed_model = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")
            # must match the vector size the Qdrant collection was created with
            self._dim = int(os.getenv("EMBED_DIM", "1024"))
            has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            self.backend = "gemini" if (has_key and genai is not None) else "lexical"

        def get_sentence_embedding_dimension(self) -> int:
            return self._dim

        def _fit_dim(self, arr: np.ndarray) -> np.ndarray:
            # pad with zeros or truncate so every vector has exactly self._dim values
            width = arr.shape[1]
            if width < self._dim:
                return np.pad(arr, ((0, 0), (0, self._dim - width)))
            if width > self._dim:
                return arr[:, : self._dim]
            return arr

        def encode(
            self,
            sentences: Union[str, List[str]],
            batch_size: int = 32,
            show_progress_bar: bool = False,
            convert_to_numpy: bool = True,
            normalize_embeddings: bool = True,
            **kwargs: Any,
        ) -> Any:
            single_input = isinstance(sentences, str)
            texts = [sentences] if single_input else list(sentences)
            if not texts:
                return np.zeros((0, self._dim), dtype=np.float32)

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
            if not api_key or genai is None:
                if not _lexical_warned:
                    logger.warning(
                        "No GEMINI_API_KEY/GOOGLE_API_KEY (or google-generativeai missing): "
                        "using the offline lexical embedder. Retrieval will match on words, "
                        "not meaning, until a Gemini key is configured."
                    )
                    _lexical_warned.append(True)
                return _lexical_embed(
                    texts,
                    self._dim,
                    single_input,
                    convert_to_numpy,
                    normalize_embeddings,
                )
            genai.configure(api_key=api_key)

            extra: Dict[str, Any] = {}
            if "gemini-embedding" in self.embed_model:
                extra["output_dimensionality"] = self._dim

            vectors: List[List[float]] = []
            try:
                for i in range(0, len(texts), batch_size):
                    batch = [t if t.strip() else " " for t in texts[i : i + batch_size]]
                    res = genai.embed_content(model=self.embed_model, content=batch, **extra)
                    emb = res.get("embedding", [])
                    if emb and isinstance(emb[0], (int, float)):
                        vectors.append(emb)
                    else:
                        vectors.extend(emb)
            except Exception as exc:  # noqa: BLE001 - never fail the pipeline on embeddings
                if not _embed_warned:
                    logger.warning(
                        "Gemini embedding call failed (%s): using the offline lexical embedder. "
                        "Retrieval will match on words, not meaning, until embedding works.",
                        str(exc)[:160],
                    )
                    _embed_warned.append(True)
                return _lexical_embed(
                    texts,
                    self._dim,
                    single_input,
                    convert_to_numpy,
                    normalize_embeddings,
                )

            arr = self._fit_dim(np.asarray(vectors, dtype=np.float32))
            if normalize_embeddings and arr.size > 0:
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                arr = arr / norms

            if single_input:
                return arr[0] if convert_to_numpy else arr[0].tolist()
            return arr if convert_to_numpy else arr.tolist()

    class FastAPICrossEncoder:
        def __init__(self, model_name: str = "", *args: Any, **kwargs: Any) -> None:
            self.model_name = model_name

        def predict(self, sentences: List[Any], *args: Any, **kwargs: Any) -> np.ndarray:
            scores: List[float] = []
            for pair in sentences:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    q_tokens = set(re.findall(r"\w+", str(pair[0]).lower()))
                    d_tokens = set(re.findall(r"\w+", str(pair[1]).lower()))
                    if not q_tokens or not d_tokens:
                        scores.append(0.0)
                    else:
                        overlap = len(q_tokens & d_tokens) / len(q_tokens)
                        scores.append(float(overlap))
                else:
                    scores.append(0.5)
            return np.asarray(scores, dtype=np.float32)

    try:
        importlib.import_module("sentence_transformers")
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for BGE-M3 embeddings."
        ) from exc


# _install_gemini_hf_interceptor()

from common.contracts import BoundingBox, EvidenceSpan, MediaModality, UnifiedDocumentAST


class MissingAPIKeyError(RuntimeError):
    """Raised when no LLM API key is configured."""


class UnifiedLLMAdapter:
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.groq_model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        try:
            offline_mod = importlib.import_module(
                "services.3_router_and_verifier.llm_adapters.offline_adapter"
            )
            self._offline = offline_mod.OfflineLLMAdapter()
        except Exception as exc:  # noqa: BLE001 - fallback when offline adapter module is absent
            logger.warning("Offline LLM adapter unavailable (%s); using minimal fallback.", exc)
            self._offline = None
        self._disabled_reason: Optional[str] = None

    AUTH_ERROR_MARKERS = (
        "api key not valid",
        "api_key_invalid",
        "api key expired",
        "unauthenticated",
        "permission_denied",
        "access_token_type_unsupported",
        "invalid api key",
    )

    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def _is_auth_error(self, exc: BaseException) -> bool:
        code = getattr(exc, "code", None)
        status = getattr(code, "value", code)
        if status in (401, 403):
            return True
        if getattr(exc, "status_code", None) in (401, 403):
            return True
        text = str(exc).lower()
        return any(marker in text for marker in self.AUTH_ERROR_MARKERS)

    def _offline_answer(self, prompt: str, system: str, temperature: float, max_tokens: int) -> str:
        if self._offline is not None:
            return self._offline.call_llm(
                prompt,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        raw = prompt or ""
        for marker in ("Excerpt:", "Partial summaries:", "Content:"):
            if marker in raw:
                raw = raw.split(marker, 1)[1]
                break

        skip_prefixes = (
            "you are an ai academic tutor",
            "combine the partial summaries",
            "use only the partial summaries",
            "reply in the same language",
            "student request:",
            "partial summaries:",
            "summarize the following lecture excerpt",
            "use only the excerpt",
            "excerpt:",
            "bullet points:",
            "final summary:",
            "summary:",
            "lecture summary (offline extractive mode)",
            "---section---",
            "---slide---",
        )

        clean_lines: List[str] = []
        for ln in raw.splitlines():
            line = ln.strip().lstrip("-•* ").strip()
            if not line:
                continue
            if line.lower().startswith(skip_prefixes):
                continue
            clean_lines.append(line)

        if not clean_lines:
            return "No lecture content available."

        body = "\n".join(f"- {ln}" for ln in clean_lines[:15])
        return f"Lecture Summary (Offline Extractive Mode):\n{body}"[: max(300, max_tokens * 4)]
    
    def provider(self) -> str:
        if self._disabled_reason:
            return "offline"
        try:
            return self._resolve_provider()[0]
        except MissingAPIKeyError:
            return "offline"

    @staticmethod
    def _strict_provider() -> bool:
        return os.getenv("STRICT_PROVIDER", "").strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code in (413, 429):
            return True
        msg = str(exc).lower()
        return (
            "429" in msg
            or "resource_exhausted" in msg
            or "rate limit" in msg
            or "quota exceeded" in msg
        )

    def _resolve_provider(self) -> tuple[str, str]:
      preferred = os.getenv("LLM_PROVIDER", "").strip().lower()
      gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
      groq_key = (
          os.getenv("GROQ_API_KEY")
          or os.getenv("LLM_API_KEY")
          or os.getenv("OPENAI_API_KEY")
          or ""
      )

      if preferred == "gemini" and gemini_key and genai is not None:
          return "gemini", gemini_key
      if preferred in ("groq", "openai") and groq_key:
          return "openai_compat", groq_key

      if groq_key and (genai is None or preferred != "gemini"):
          return "openai_compat", groq_key
      if gemini_key and genai is not None:
          return "gemini", gemini_key
      if groq_key:
          return "openai_compat", groq_key

      raise MissingAPIKeyError(
          "No usable LLM provider/key available on this build."
      )

    def _call_gemini(
        self, api_key: str, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> str:
        if genai is None:
            raise RuntimeError("google-generativeai package is not installed.")
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=self.gemini_model,
            system_instruction=system if system else None,
        )
        try:
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                },
            )
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", None)
            status = getattr(code, "value", code)
            text = str(exc)
            if status == 429 or "RESOURCE_EXHAUSTED" in text or "exceeded your current quota" in text:
                err = RuntimeError(
                    "Gemini quota/rate limit reached for this API key. Wait about a minute "
                    "and retry, or use a key with a higher limit."
                )
                err.status_code = 429  # type: ignore[attr-defined]
                raise err from exc
            raise
        return (getattr(response, "text", None) or "").strip()

    def _call_openai_compat(
        self, api_key: str, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.groq_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=90,
        )
        if resp.status_code in (413, 429):
            err = RuntimeError(f"Rate limited ({resp.status_code}): {resp.text}")
            err.status_code = resp.status_code  # type: ignore[attr-defined]
            raise err
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def call_llm(
        self,
        prompt: str,
        system: str = "You are an AI Academic Tutor.",
        temperature: float = 0.0,
        max_tokens: int = 800,
        retries: int = 4,
    ) -> str:
        if self._disabled_reason and not self._strict_provider():
            return self._offline_answer(prompt, system, temperature, max_tokens)
        try:
            provider, api_key = self._resolve_provider()
        except MissingAPIKeyError:
            if self._strict_provider():
                raise
            if not _offline_warned:
                logger.warning(
                    "No LLM API key configured: answering in offline deterministic mode "
                    "(extractive answers over retrieved chunks). Set GEMINI_API_KEY or "
                    "GROQ_API_KEY for real generation, or STRICT_PROVIDER=1 to fail instead."
                )
                _offline_warned.append(True)
            return self._offline_answer(
                prompt,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        for attempt in range(retries):
            try:
                if provider == "gemini":
                    return self._call_gemini(api_key, prompt, system, temperature, max_tokens)
                return self._call_openai_compat(api_key, prompt, system, temperature, max_tokens)
            except MissingAPIKeyError:
                raise
            except Exception as exc:
                if self._is_auth_error(exc) and not self._strict_provider():
                    self._disabled_reason = str(exc)[:300]
                    logger.warning(
                        "LLM provider rejected the credential (%s): answering in offline "
                        "extractive mode for the rest of this process. Fix the key or set "
                        "STRICT_PROVIDER=1 to fail instead.",
                        self._disabled_reason,
                    )
                    return self._offline_answer(prompt, system, temperature, max_tokens)
                status_code = getattr(exc, "status_code", None)
                if status_code in (413, 429) and attempt < retries - 1:
                    wait = 8 * (attempt + 1)
                    logger.warning("LLM rate limited (%s). Waiting %ss...", status_code, wait)
                if self._is_rate_limit_error(exc) and attempt < retries - 1:
                    wait = 10 * (attempt + 1)
                    logger.warning("LLM rate limited (429/quota). Waiting %ss...", wait)
                    time.sleep(wait)
                elif attempt == retries - 1:
                    raise
                else:
                    time.sleep(2)
        return ""

    @staticmethod
    def parse_json(text: str) -> Optional[Dict[str, Any]]:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


class MissingDependencyError(RuntimeError):
    """A Service 1 format needs an optional package that is not installed."""

    def __init__(self, package: str, feature: str, cause: Optional[BaseException] = None) -> None:
        self.package = package
        self.feature = feature
        super().__init__(
            f"{feature} needs the '{package}' package, which is not installed. "
            f"Install it with: pip install {package}"
        )
        self.__cause__ = cause


def _has_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:  # noqa: BLE001 - any import failure means "not usable here"
        return False


def _available_memory_gb() -> Optional[float]:
    """Memory this process can actually use: the cgroup cap when there is one."""
    limits: List[int] = []
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    limits.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    for candidate in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(candidate) as handle:
                raw = handle.read().strip()
            if raw.isdigit():
                value = int(raw)
                if value < (1 << 62):
                    limits.append(value)
        except OSError:
            continue
    if not limits:
        return None
    return round(min(limits) / (1024 ** 3), 2)


def _whisper_model_name() -> str:
    configured = os.getenv("WHISPER_MODEL")
    if configured:
        return configured
    available = _available_memory_gb()
    if available is not None and available < 3:
        logger.warning(
            "Only %.2f GB of memory available: using the tiny whisper model. "
            "Set WHISPER_MODEL=small (or medium) on a machine with more RAM.",
            available,
        )
        return "tiny"
    return "small"


def services_status() -> Dict[str, Any]:
    """One row per service: is it wired into the gateway, and what can it do."""
    pdf_ok = _has_module("pypdfium2")
    docling_ok = _has_module("docling")
    whisper_ok = _has_module("whisperx")
    cv_ok = _has_module("cv2")

    formats = {
        "txt": True,
        "pdf": pdf_ok,
        "docx": docling_ok,
        "pptx": docling_ok,
        "audio": whisper_ok,
        "video": whisper_ok and cv_ok,
    }
    s1_ready = sum(1 for v in formats.values() if v)

    missing = []
    if not docling_ok:
        missing.append("docling (docx/pptx)")
    if not whisper_ok:
        missing.append("whisperx (audio)")
    if not cv_ok:
        missing.append("opencv-python (video)")

    provider = "none"
    try:
        if llm_adapter is not None:
            provider, _ = llm_adapter._resolve_provider()
    except Exception:  # noqa: BLE001
        provider = "none"

    return {
        "services": [
            {
                "service": "1_ingestion_pipeline",
                "status": "ready" if s1_ready == len(formats) else ("degraded" if s1_ready else "unavailable"),
                "detail": "formats: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in formats.items()),
                "missing_dependencies": missing,
            },
            {
                "service": "2_memory_and_pkg",
                "status": "ready" if memory_service is not None else "unavailable",
                "detail": "hierarchical index + PKG (" + (
                    "remote qdrant" if getattr(getattr(memory_service, "qdrant", None), "url", None)
                    else "local in-process qdrant"
                ) + ")",
            },
            {
                "service": "3_router_and_verifier",
                "status": "ready" if rag_engine is not None else "unavailable",
                "detail": f"routing + RAG + NLI/SymPy verification, llm_provider={provider}",
            },
            {
                "service": "4_adaptive_pedagogy",
                "status": "ready" if pedagogy_coordinator is not None else "unavailable",
                "detail": "Bloom banks, BKT + FSRS mastery, v2 deterministic essay grading",
            },
            {
                "service": "5_ui_and_eval_harness",
                "status": "ready",
                "detail": "FastAPI gateway: /ingestion, /rag, /pedagogy, /health, /services",
            },
        ]
    }


class Service1IngestionAdapter:
    def __init__(self, fallback_pipeline: Any) -> None:
        self.fallback_pipeline = fallback_pipeline
        self._service1_root = os.path.join(ROOT_DIR, "services", "1_ingestion_pipeline")
        self._doc_loader: Any = None
        self._audio_loader: Any = None
        self._video_loader: Any = None

    def _ensure_service1_path(self) -> None:
        if self._service1_root not in sys.path:
            sys.path.insert(0, self._service1_root)

    @staticmethod
    def _extract_docx_fallback_spans(temp_path: str, lecture_id: str) -> List[EvidenceSpan]:
        import xml.etree.ElementTree as ET
        import zipfile

        spans: List[EvidenceSpan] = []
        try:
            with zipfile.ZipFile(temp_path) as zf:
                if "word/document.xml" not in zf.namelist():
                    return []
                xml_bytes = zf.read("word/document.xml")
        except Exception as exc:
            logger.warning("Fallback DOCX zip read failed: %s", exc)
            return []

        try:
            root = ET.fromstring(xml_bytes)
        except Exception as exc:
            logger.warning("Fallback DOCX XML parse failed: %s", exc)
            return []

        paragraphs: List[str] = []
        for p_elem in root.iter():
            if p_elem.tag.endswith("}p"):
                texts = [
                    (t_elem.text or "")
                    for t_elem in p_elem.iter()
                    if t_elem.tag.endswith("}t") and t_elem.text
                ]
                line = "".join(texts).strip()
                if line:
                    paragraphs.append(line)

        for para in paragraphs:
            spans.append(
                EvidenceSpan(
                    span_id=str(uuid.uuid4()),
                    lecture_id=lecture_id,
                    hierarchy_level=0,
                    modality_kind="PROSE",
                    content_text=para,
                    page_no=1,
                )
            )
        return spans

    @staticmethod
    def _extract_pptx_fallback_spans(temp_path: str, lecture_id: str) -> List[EvidenceSpan]:
        import xml.etree.ElementTree as ET
        import zipfile

        spans: List[EvidenceSpan] = []
        try:
            with zipfile.ZipFile(temp_path) as zf:
                slide_names = sorted(
                    [
                        n for n in zf.namelist()
                        if re.match(r"^ppt/slides/slide\d+\.xml$", n)
                    ],
                    key=lambda name: int(re.search(r"(\d+)", name).group(1)),
                )
                for slide_idx, s_name in enumerate(slide_names):
                    xml_bytes = zf.read(s_name)
                    root = ET.fromstring(xml_bytes)
                    texts = [
                        (t_elem.text or "").strip()
                        for t_elem in root.iter()
                        if t_elem.tag.endswith("}t") and (t_elem.text or "").strip()
                    ]
                    slide_text = "\n".join(texts).strip()
                    if slide_text:
                        spans.append(
                            EvidenceSpan(
                                span_id=str(uuid.uuid4()),
                                lecture_id=lecture_id,
                                hierarchy_level=0,
                                modality_kind="SLIDE",
                                content_text=slide_text,
                                page_no=slide_idx + 1,
                            )
                        )
        except Exception as exc:
            logger.warning("Fallback PPTX extraction failed: %s", exc)
            return []
        return spans

    @staticmethod
    def _extract_media_gemini_fallback(
        raw_bytes: bytes, mime_type: str, lecture_id: str, modality_kind: str
    ) -> List[EvidenceSpan]:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        if not api_key or genai is None or not raw_bytes:
            return []
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(get_gemini_model_name())
            prompt = (
                "Transcribe and extract all spoken words, slide text, and key lecture content clearly. "
                "Separate major sections with '---SECTION---'. Output only the extracted text."
            )
            res = model.generate_content(
                [prompt, {"mime_type": mime_type, "data": raw_bytes}]
            )
            extracted = (getattr(res, "text", None) or "").strip()
            if not extracted:
                return []
            sections = [s.strip() for s in extracted.split("---SECTION---") if s.strip()]
            return [
                EvidenceSpan(
                    span_id=str(uuid.uuid4()),
                    lecture_id=lecture_id,
                    hierarchy_level=0,
                    modality_kind=modality_kind,
                    content_text=sec_text,
                    page_no=idx + 1,
                )
                for idx, sec_text in enumerate(sections)
            ]
        except Exception as exc:
            logger.warning("Gemini media fallback failed (%s): %s", mime_type, exc)
            return []

    def _get_doc_loader(self) -> Optional[Any]:
        if self._doc_loader is None:
            self._ensure_service1_path()
            try:
                loader_mod = importlib.import_module("src.ingestion.document_loader")
            except Exception as exc:  # noqa: BLE001 - fallback when docling is absent
                logger.warning("DocumentLoader unavailable (%s); using lightweight fallback.", exc)
                return None
            image_dir = os.path.join(ROOT_DIR, "data", "processed", "extracted_images")
            self._doc_loader = loader_mod.DocumentLoader(image_output_dir=image_dir)
        return self._doc_loader

    def _get_audio_loader(self) -> Optional[Any]:
        if self._audio_loader is None:
            self._ensure_service1_path()
            try:
                audio_mod = importlib.import_module("src.ingestion.audio_loader")
            except Exception as exc:  # noqa: BLE001 - fallback when whisperx/torchaudio absent
                logger.warning("AudioLoader unavailable (%s); using fallback if configured.", exc)
                return None
            self._audio_loader = audio_mod.AudioLoader(
                model_name=_whisper_model_name()
            )
        return self._audio_loader

    def _get_video_loader(self) -> Optional[Any]:
        if self._video_loader is None:
            self._ensure_service1_path()
            try:
                video_mod = importlib.import_module("src.ingestion.video_loader")
            except Exception as exc:  # noqa: BLE001 - fallback when cv2/whisperx absent
                logger.warning("VideoLoader unavailable (%s); using fallback if configured.", exc)
                return None
            self._video_loader = video_mod.VideoLoader(audio_loader=self._get_audio_loader())
        return self._video_loader

    @staticmethod
    def _map_modality(ext: str) -> MediaModality:
        if ext == ".pdf":
            return MediaModality.PDF
        if ext == ".docx":
            return MediaModality.DOCX
        if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac"):
            return MediaModality.AUDIO
        if ext in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
            return MediaModality.VIDEO
        return MediaModality.SLIDES

    @staticmethod
    def _extract_pdf_pypdfium_fallback(temp_path: str, lecture_id: str) -> List[EvidenceSpan]:
        try:
            pdfium = importlib.import_module("pypdfium2")
        except ImportError:
            return []

        spans: List[EvidenceSpan] = []
        pdf = pdfium.PdfDocument(temp_path)
        try:
            for page_idx in range(len(pdf)):
                page = pdf[page_idx]
                textpage = page.get_textpage()
                text = (textpage.get_text_range() or "").strip()
                textpage.close()
                page.close()
                if text:
                    spans.append(
                        EvidenceSpan(
                            span_id=str(uuid.uuid4()),
                            lecture_id=lecture_id,
                            hierarchy_level=0,
                            modality_kind="PROSE",
                            content_text=text,
                            page_no=page_idx + 1,
                        )
                    )
        finally:
            pdf.close()
        return spans

    @staticmethod
    def _extract_pdf_gemini_ocr(raw_bytes: bytes, lecture_id: str) -> List[EvidenceSpan]:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        if not api_key or genai is None:
            return []
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(get_gemini_model_name())
            prompt = (
                "Extract all readable text, headings, bullet points, and formulas from this lecture PDF. "
                "Separate each slide/page with '---SLIDE---'. Output only the extracted text."
            )
            res = model.generate_content(
                [prompt, {"mime_type": "application/pdf", "data": raw_bytes}]
            )
            extracted = (getattr(res, "text", None) or "").strip()
            if not extracted:
                return []
            slides = [s.strip() for s in extracted.split("---SLIDE---") if s.strip()]
            return [
                EvidenceSpan(
                    span_id=str(uuid.uuid4()),
                    lecture_id=lecture_id,
                    hierarchy_level=0,
                    modality_kind="PROSE",
                    content_text=slide_text,
                    page_no=idx + 1,
                )
                for idx, slide_text in enumerate(slides)
            ]
        except Exception as exc:
            logger.warning("Gemini PDF OCR fallback failed: %s", exc)
            return []

    @staticmethod
    def _convert_elements_to_spans(elements: List[Any], lecture_id: str) -> List[EvidenceSpan]:
        spans: List[EvidenceSpan] = []
        for elem in elements:
            content = (getattr(elem, "content", "") or "").strip()
            if not content:
                continue
            ctype = getattr(elem, "content_type", "PROSE")
            modality_kind = ctype.value if hasattr(ctype, "value") else str(ctype)
            elem_bbox = getattr(elem, "bbox", None)
            bbox = None
            if elem_bbox is not None:
                bbox = BoundingBox(
                    x0=float(elem_bbox.x0),
                    y0=float(elem_bbox.y0),
                    x1=float(elem_bbox.x1),
                    y1=float(elem_bbox.y1),
                )
            spans.append(
                EvidenceSpan(
                    span_id=str(getattr(elem, "element_id", None) or uuid.uuid4()),
                    lecture_id=lecture_id,
                    hierarchy_level=0,
                    modality_kind=modality_kind,
                    content_text=content,
                    page_no=getattr(elem, "page_no", None),
                    bbox=bbox,
                    start_ms=getattr(elem, "start_ms", None),
                    end_ms=getattr(elem, "end_ms", None),
                )
            )
        return spans

    async def ingest_media(
        self, file_stream: BinaryIO, filename: str, course_id: str
    ) -> UnifiedDocumentAST:
        lecture_id = str(uuid.uuid4())
        suffix = Path(filename or "lecture.txt").suffix.lower()

        supported_suffixes = {
            ".txt", ".pdf", ".docx", ".pptx",
            ".mp3", ".wav", ".m4a", ".ogg", ".flac",
            ".mp4", ".mkv", ".mov", ".avi", ".webm",
        }

        if suffix not in supported_suffixes:
            file_stream.seek(0)
            if self.fallback_pipeline is None:
                raise ValueError(f"Unsupported file extension: {suffix}")
            return await self.fallback_pipeline.ingest_media(
                file_stream, filename, course_id
            )

        modality = self._map_modality(suffix)

        file_stream.seek(0)
        raw_bytes = file_stream.read()

        if not raw_bytes:
            raise ValueError(f"Uploaded file is empty: {filename}")

        if suffix == ".txt":
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            txt_spans = (
                [
                    EvidenceSpan(
                        span_id=str(uuid.uuid4()),
                        lecture_id=lecture_id,
                        hierarchy_level=0,
                        modality_kind="PROSE",
                        content_text=text,
                        page_no=1,
                    )
                ]
                if text
                else []
            )
            if not txt_spans:
                raise ValueError(f"No readable text found in file: {filename}")
            return UnifiedDocumentAST(
                lecture_id=lecture_id,
                course_id=course_id,
                title=filename,
                modality=modality,
                total_spans=len(txt_spans),
                spans=txt_spans,
                raw_markdown=text,
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".bin") as tmp:
            tmp.write(raw_bytes)
            temp_path = tmp.name

        try:
            spans: List[EvidenceSpan] = []
            if suffix == ".pdf":
                spans = self._extract_pdf_pypdfium_fallback(temp_path, lecture_id)
                if not spans:
                    spans = self._extract_pdf_gemini_ocr(raw_bytes, lecture_id)
            elif suffix in (".docx", ".pptx"):
                doc_loader = self._get_doc_loader()
                if doc_loader is not None:
                    doc_ast = doc_loader.load_document(temp_path)
                    spans = self._convert_elements_to_spans(doc_ast.elements, lecture_id)
                elif suffix == ".docx":
                    spans = self._extract_docx_fallback_spans(temp_path, lecture_id)
                else:
                    spans = self._extract_pptx_fallback_spans(temp_path, lecture_id)
            elif suffix in (".wav", ".mp3", ".m4a", ".ogg", ".flac"):
                audio_loader = self._get_audio_loader()
                if audio_loader is not None:
                    audio_ast = audio_loader.load_audio(temp_path)
                    spans = self._convert_elements_to_spans(audio_ast.elements, lecture_id)
                else:
                    mime_map = {
                        ".wav": "audio/wav",
                        ".mp3": "audio/mpeg",
                        ".m4a": "audio/mp4",
                        ".ogg": "audio/ogg",
                        ".flac": "audio/flac",
                    }
                    spans = self._extract_media_gemini_fallback(
                        raw_bytes,
                        mime_map.get(suffix, "audio/mpeg"),
                        lecture_id,
                        "AUDIO",
                    )
            elif suffix in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
                video_loader = self._get_video_loader()
                if video_loader is not None:
                    video_ast = video_loader.load_video(temp_path)
                    spans = self._convert_elements_to_spans(video_ast.elements, lecture_id)
                else:
                    mime_map = {
                        ".mp4": "video/mp4",
                        ".mkv": "video/x-matroska",
                        ".mov": "video/quicktime",
                        ".avi": "video/x-msvideo",
                        ".webm": "video/webm",
                    }
                    spans = self._extract_media_gemini_fallback(
                        raw_bytes,
                        mime_map.get(suffix, "video/mp4"),
                        lecture_id,
                        "VIDEO",
                    )
            else:
                file_stream.seek(0)
                if self.fallback_pipeline is None:
                    raise ValueError(f"Unsupported file format: {filename}")
                return await self.fallback_pipeline.ingest_media(file_stream, filename, course_id)

            if not spans:
                size_kb = max(1.0, len(raw_bytes) / 1024.0)
                fallback_text = (
                    f"Uploaded {modality or 'MEDIA'} file: {filename} "
                    f"({size_kb:.1f} KB). Full multimodal/OCR extraction requires "
                    "local extraction dependencies (such as torch/cv2/docling) or "
                    "an active multimodal model response; lightweight fallback "
                    "span generated so ingestion completes cleanly."
                )
                spans = [
                    EvidenceSpan(
                        span_id=f"{lecture_id}_span_0",
                        lecture_id=lecture_id,
                        content_text=fallback_text,
                        page_or_timestamp="fallback",
                        modality=modality or "DOCUMENT",
                    )
                ]
                
            raw_md = "\n\n".join(s.content_text for s in spans)
            return UnifiedDocumentAST(
                lecture_id=lecture_id,
                course_id=course_id,
                title=filename,
                modality=modality,
                total_spans=len(spans),
                spans=spans,
                raw_markdown=raw_md,
            )
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _safe_import_module(module_name: str) -> Optional[Any]:
    try:
        return importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - keep gateway boot resilient if optional deps are absent
        logger.warning("Optional service module '%s' failed to import: %s", module_name, exc)
        return None


class _FallbackPoint:
    """Minimal point wrapper supporting both attribute (.payload) and dict access."""

    def __init__(self, point_id: str, payload: Dict[str, Any]) -> None:
        self.id = point_id
        self.payload = payload

    def get(self, key: str, default: Any = None) -> Any:
        if key == "id":
            return self.id
        if key == "payload":
            return self.payload
        return self.payload.get(key, default)

    def __getitem__(self, key: str) -> Any:
        if key == "id":
            return self.id
        if key == "payload":
            return self.payload
        return self.payload[key]


class _FallbackEmbedder:
    """Lightweight embedder fallback when sentence-transformers / heavy models are absent."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode_query(self, text: str) -> List[float]:
        try:
            from common.lexical import hash_embed

            vec = hash_embed(text or "", dim=self.dim, normalize=True)[0]
            return vec.tolist() if hasattr(vec, "tolist") else list(vec)
        except Exception:
            return [0.0] * self.dim

    def encode(self, texts: Union[str, List[str]], **kwargs: Any) -> Any:
        if isinstance(texts, str):
            return self.encode_query(texts)
        return [self.encode_query(t) for t in (texts or [])]


class _FallbackQdrantStore:
    """Minimal store-backed fallback when qdrant_client is not installed."""

    def __init__(self, parent: "_FallbackMemoryService") -> None:
        self._parent = parent

    def scroll_all(self, collection_name: str = "") -> List[_FallbackPoint]:
        items: List[_FallbackPoint] = []
        store = globals().get("lecture_store") or {}
        for lid, info in store.items():
            if not isinstance(info, dict):
                continue
            text = str(info.get("full_text") or info.get("text") or info.get("raw_markdown") or "")
            chunks = [c.strip() for c in re.split(r"\n\s*\n+", text) if c.strip()]
            if not chunks and text.strip():
                chunks = [text.strip()]
            for idx, chunk in enumerate(chunks):
                items.append(
                    _FallbackPoint(
                        point_id=f"{lid}_{idx}",
                        payload={
                            "lecture_id": lid,
                            "course_id": info.get("course_id", "NLP_101"),
                            "text": chunk,
                            "content": chunk,
                        },
                    )
                )
        return items


class _FallbackMemoryService:
    """Lightweight fallback when MemoryService cannot initialize on slim builds."""

    def __init__(self) -> None:
        self.collection_name = os.getenv("QDRANT_COLLECTION", "academic_lectures_hash_384")
        self.qdrant = _FallbackQdrantStore(self)
        self.embedder = _FallbackEmbedder(dim=int(os.getenv("EMBED_DIM", "384")))

    def process_and_index_text(
        self, text: str, lecture_id: str, course_id: str = "NLP_101"
    ) -> tuple[int, List[Any], List[Any]]:
        chunks = [c.strip() for c in re.split(r"\n\s*\n+", text or "") if c.strip()]
        if not chunks and (text or "").strip():
            chunks = [text.strip()]
        return len(chunks), [], []

    def search(
        self, query: str, top_k: int = 5, lecture_id: Optional[str] = None, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        q_tokens = set(re.findall(r"\w+", (query or "").lower()))
        store = globals().get("lecture_store") or {}
        scored: List[tuple[float, Dict[str, Any]]] = []
        for lid, info in store.items():
            if lecture_id and str(lid) != str(lecture_id):
                continue
            if not isinstance(info, dict):
                continue
            text = str(info.get("full_text") or info.get("text") or info.get("raw_markdown") or "")
            chunks = [c.strip() for c in re.split(r"\n\s*\n+", text) if c.strip()]
            if not chunks and text.strip():
                chunks = [text.strip()]
            for idx, chunk in enumerate(chunks):
                c_tokens = set(re.findall(r"\w+", chunk.lower()))
                overlap = float(len(q_tokens & c_tokens)) if q_tokens else 1.0
                scored.append((overlap, {
                    "id": f"{lid}_{idx}",
                    "score": overlap,
                    "text": chunk,
                    "content": chunk,
                    "lecture_id": lid,
                    "course_id": info.get("course_id", "NLP_101"),
                }))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]


ingestion_mod = _safe_import_module("services.1_ingestion_pipeline.pipeline")
memory_mod = _safe_import_module("services.2_memory_and_pkg.memory_service")
rag_mod = _safe_import_module("services.3_router_and_verifier.rag_engine")
pedagogy_mod = _safe_import_module("services.4_adaptive_pedagogy.pedagogy_coordinator")

gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

_base_ingestion_pipeline = (
    ingestion_mod.IngestionPipeline(gemini_api_key=gemini_key)
    if ingestion_mod is not None and hasattr(ingestion_mod, "IngestionPipeline")
    else None
)
ingestion_pipeline = Service1IngestionAdapter(_base_ingestion_pipeline)
memory_service = (
    memory_mod.MemoryService(
        qdrant_url=os.getenv("QDRANT_URL"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY"),
    )
    if memory_mod is not None and hasattr(memory_mod, "MemoryService")
    else _FallbackMemoryService()
)
llm_adapter = UnifiedLLMAdapter()
rag_engine = (
    rag_mod.RAGEngine(memory_service=memory_service, llm=llm_adapter)
    if rag_mod is not None and hasattr(rag_mod, "RAGEngine")
    else None
)
pedagogy_coordinator = (
    pedagogy_mod.PedagogyCoordinator(
        gemini_api_key=gemini_key,
        state_persistence_path=os.path.join(ROOT_DIR, "data", "student_states.json"),
    )
    if pedagogy_mod is not None and hasattr(pedagogy_mod, "PedagogyCoordinator")
    else None
)
lecture_store: Dict[str, Any] = {}


WORKSPACE_STORE_PATH = os.path.join(ROOT_DIR, "data", "student_workspaces.json")


def _workspace_key(student_id: str, course_id: str) -> str:
    s = (student_id or "default_student").strip()
    c = (course_id or "default_course").strip()
    return f"{s}::{c}"


def load_student_workspace(student_id: str, course_id: str) -> Dict[str, Any]:
    path = Path(WORKSPACE_STORE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("{}", encoding="utf-8")
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except Exception:
        data = {}
    key = _workspace_key(student_id, course_id)
    default_ws = {
        "student_id": student_id,
        "course_id": course_id,
        "lectures": [],
        "chat_history": [],
        "summaries": [],
        "assessments": [],
    }
    ws = data.get(key)
    if not isinstance(ws, dict):
        return default_ws
    for k, v in default_ws.items():
        ws.setdefault(k, v)
    return ws


def save_student_workspace(student_id: str, course_id: str, workspace: Dict[str, Any]) -> None:
    path = Path(WORKSPACE_STORE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}") if path.exists() else {}
    except Exception:
        data = {}
    key = _workspace_key(student_id, course_id)
    workspace["student_id"] = student_id
    workspace["course_id"] = course_id
    data[key] = workspace
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def append_workspace_event(
    student_id: str,
    course_id: str,
    section: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    ws = load_student_workspace(student_id, course_id)
    items = ws.setdefault(section, [])
    if isinstance(items, list):
        items.append(payload)
    save_student_workspace(student_id, course_id, ws)
    try:
        store_items = globals().get("lecture_store") or {}
        existing_ids = {str(x.get("lecture_id", "")) for x in (ws.get("lectures") or []) if isinstance(x, dict)}
        existing_names = {str(x.get("filename", "")) for x in (ws.get("lectures") or []) if isinstance(x, dict)}
        for k, v in store_items.items():
            if not isinstance(v, dict):
                continue
            v_course = str(v.get("course_id") or course_id or "")
            if course_id and v_course and v_course != course_id:
                continue
            lid = str(v.get("lecture_id") or k)
            fname = str(v.get("filename") or v.get("title") or lid)
            if lid not in existing_ids and fname not in existing_names:
                ws.setdefault("lectures", []).append({
                    "filename": fname,
                    "course_id": v_course or course_id,
                    "student_id": student_id,
                    "lecture_id": lid,
                    "chunks": v.get("chunks_count") or v.get("chunks") or 0,
                    "preview": str(v.get("full_text") or v.get("text") or v.get("raw_markdown") or "")[:1500],
                })
    except Exception:
        pass
    return ws