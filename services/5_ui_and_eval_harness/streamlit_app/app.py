import base64
import json
import mimetypes
import os
import random
import re
from pathlib import Path

import requests
import streamlit as st

from audio_sync_player import render_audio_sync
from pdf_viewer_component import render_pdf_evidence

API_BASE_URL = (
    os.getenv("API_BASE_URL")
    or os.getenv("BACKEND_URL")
    or os.getenv("API_URL")
    or "http://127.0.0.1:8080"
).rstrip("/")
WORKSPACE_FILE = Path(__file__).resolve().parent / ".cogitolearn_workspaces.json"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _api_request(method: str, path: str, **kwargs):
    base = (API_BASE_URL or "http://127.0.0.1:8080").rstrip("/")
    clean_path = path if path.startswith("/") else f"/{path}"
    urls = [f"{base}{clean_path}"]
    local_fallback = "http://127.0.0.1:8080"
    if base != local_fallback:
        urls.append(f"{local_fallback}{clean_path}")

    last_exc = None
    for url in urls:
        try:
            return requests.request(method, url, **kwargs)
        except requests.exceptions.ConnectionError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No backend URL available")


def find_asset_file(stem_name: str):
    if not ASSETS_DIR.exists():
        return None
    exts = [".png", ".jpeg", ".jpg", ".webp"]
    for ext in exts:
        candidate = ASSETS_DIR / f"{stem_name}{ext}"
        if candidate.exists() and candidate.is_file():
            return candidate
    for item in ASSETS_DIR.iterdir():
        if item.is_file() and item.stem.lower() == stem_name.lower() and item.suffix.lower() in exts:
            return item
    return None


def get_image_data_uri(stem_name: str):
    img_path = find_asset_file(stem_name)
    if not img_path:
        return None
    mime_type, _ = mimetypes.guess_type(img_path.name)
    if not mime_type:
        mime_type = "image/jpeg" if img_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def fix_arabic_encoding(text):
    if not isinstance(text, str):
        return text
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _load_all_workspaces() -> dict:
    if WORKSPACE_FILE.exists():
        try:
            data = json.loads(WORKSPACE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_all_workspaces(all_ws: dict) -> None:
    try:
        WORKSPACE_FILE.write_text(json.dumps(all_ws, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _empty_workspace() -> dict:
    return {"lectures": [], "chat_history": [], "summaries": [], "quizzes": [], "assessments": []}


def _get_ws_key(sid: str, cid: str) -> str:
    return f"{(sid or 'student_01').strip()}::{(cid or 'NLP_101').strip()}"


def _ensure_workspace_loaded(sid: str, cid: str, api_base_url: str) -> dict:
    ws_key = _get_ws_key(sid, cid)
    if st.session_state.get("_active_ws_key") != ws_key:
        st.session_state["_active_ws_key"] = ws_key
        st.session_state["mcq_results"] = {}
        st.session_state["essay_results"] = {}

        all_disk = _load_all_workspaces()
        local_ws = all_disk.get(ws_key)
        merged = _empty_workspace()
        if isinstance(local_ws, dict):
            for k in merged:
                if isinstance(local_ws.get(k), list):
                    merged[k] = list(local_ws[k])

        try:
            r = _api_request("GET", f"/workspace/{sid}/{cid}", timeout=10)
            if r.ok and isinstance(r.json(), dict):
                remote_ws = r.json()
                for k in merged:
                    if isinstance(remote_ws.get(k), list) and remote_ws[k] and not merged[k]:
                        merged[k] = list(remote_ws[k])
        except Exception:
            pass

        st.session_state["course_workspace"] = merged

    st.session_state.setdefault("course_workspace", _empty_workspace())
    return st.session_state["course_workspace"]


def _get_active_lecture_text_for_concepts(api_base_url: str) -> tuple[str, str]:
    fname = str(st.session_state.get("lecture_name") or st.session_state.get("active_lecture_name") or "")
    lid = str(st.session_state.get("lecture_id") or st.session_state.get("active_lecture_id") or "")

    candidates = [
        st.session_state.get("lecture_text"),
        st.session_state.get("extracted_text"),
        st.session_state.get("full_text"),
        st.session_state.get("lecture_content"),
        st.session_state.get("content"),
    ]
    for wl in ((st.session_state.get("course_workspace") or {}).get("lectures") or []):
        if isinstance(wl, dict) and (
            (lid and str(wl.get("lecture_id", "")) == lid)
            or (fname and str(wl.get("filename", "")) == fname)
        ):
            candidates.append(wl.get("preview") or wl.get("text") or wl.get("content"))

    joined = "\n".join([str(c) for c in candidates if isinstance(c, str) and c.strip()])
    if len(joined.strip()) >= 40:
        return joined, fname

    if lid or fname:
        for path in [
            f"/lectures/{lid}" if lid else "",
            f"/lecture/{lid}" if lid else "",
            "/lectures",
        ]:
            if not path:
                continue
            try:
                r = _api_request("GET", path, timeout=8)
                if r.ok:
                    data = r.json()
                    if isinstance(data, dict):
                        txt = data.get("full_text") or data.get("text") or data.get("content") or data.get("preview") or ""
                        if isinstance(txt, str) and txt.strip():
                            st.session_state["lecture_text"] = txt
                            return txt, fname or str(data.get("filename") or "")
                        for key in ("lecture", "item", "data"):
                            sub = data.get(key)
                            if isinstance(sub, dict):
                                stxt = sub.get("full_text") or sub.get("text") or sub.get("content") or sub.get("preview") or ""
                                if isinstance(stxt, str) and stxt.strip():
                                    st.session_state["lecture_text"] = stxt
                                    return stxt, fname or str(sub.get("filename") or "")
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and (
                                (lid and str(item.get("lecture_id", "")) == lid)
                                or (fname and str(item.get("filename", "")) == fname)
                            ):
                                itxt = item.get("full_text") or item.get("text") or item.get("content") or item.get("preview") or ""
                                if isinstance(itxt, str) and itxt.strip():
                                    st.session_state["lecture_text"] = itxt
                                    return itxt, fname or str(item.get("filename") or "")
            except Exception:
                pass

    return joined, fname


def _extract_lecture_concepts(text: str, filename: str = "") -> list[str]:
    concepts = ["General Lecture Concept"]
    seen = {"general lecture concept"}

    def _add(cand: str):
        c = " ".join(fix_arabic_encoding(str(cand or "")).strip().split())
        c = c.lstrip("#*-0123456789. ").strip(" :|-")
        if not c:
            return
        low = c.lower()
        if low in seen or low.startswith(("http://", "https://", "slide ", "page ")):
            return
        if 3 <= len(c) <= 85 and not c.endswith((".", ";", ",")):
            seen.add(low)
            concepts.append(c)

    if text:
        for raw_line in str(text).splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#") or (len(line) <= 75 and line.endswith(":")):
                _add(line.rstrip(":"))
            else:
                _add(line)
            if len(concepts) >= 15:
                break

        if len(concepts) <= 2:
            for chunk in re.split(r"[\n.!?;]+", str(text)):
                words = [w.strip("()[]\"'") for w in chunk.strip().split() if w.strip()]
                if 1 <= len(words) <= 6:
                    phrase = " ".join(words)
                    if any(ch.isalpha() for ch in phrase):
                        _add(phrase)
                if len(concepts) >= 12:
                    break

    if len(concepts) == 1 and filename:
        stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
        _add(stem)

    return concepts


st.set_page_config(
    page_title="CogitoLearn | AI Academic Tutor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 10%, #0d1b3e 0%, #070d1f 55%, #050914 100%);
        color: #e6edf7;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #09132c 0%, #060c1d 100%);
        border-right: 1px solid rgba(79, 140, 255, 0.16);
    }
    .dark-card {
        background: rgba(15, 27, 58, 0.72);
        border: 1px solid rgba(96, 165, 250, 0.20);
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 12px;
    }
    .student-row {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .avatar-img {
        width: 46px;
        height: 46px;
        border-radius: 50%;
        object-fit: cover;
        border: 2px solid #3b82f6;
    }
    .online-dot {
        color: #34d399;
        font-size: 0.78rem;
        font-weight: 600;
    }
    [data-testid="stTabs"] button[role="tab"] {
        background: rgba(13, 24, 52, 0.65);
        border: 1px solid rgba(96, 165, 250, 0.18);
        border-radius: 10px 10px 0 0;
        color: #cbd5e1;
        padding: 8px 14px;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background: rgba(37, 99, 235, 0.28);
        border-color: #60a5fa;
        color: #ffffff;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults = {
        "lecture_data": None,
        "media_bytes": None,
        "media_mime": "",
        "chat_history": [],
        "cited_spans": [],
        "assessment": None,
        "quiz_feedback": {},
        "essay_feedback": None,
        "mcq_results": {},
        "essay_results": {},
        "shuffled_options": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()

# Sidebar: Ingestion & Session Settings
with st.sidebar:
    logo_uri = get_image_data_uri("logo")
    if logo_uri:
        st.markdown(
            f"""
            <div style="text-align:center;padding:8px 0 14px 0;">
                <img src="{logo_uri}" style="width:58px;height:58px;border-radius:14px;object-fit:cover;border:1px solid rgba(96,165,250,0.4);" />
                <div style="font-size:1.55rem;font-weight:800;color:#60a5fa;margin-top:6px;">CogitoLearn</div>
                <div style="font-size:0.76rem;color:#94a3b8;">Multimodal Adaptive Tutoring System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.title("CogitoLearn")
        st.caption("Multimodal Adaptive Tutoring System")
    st.divider()

    student_id = st.text_input("Student ID", value="student_01")
    course_id = st.text_input("Course ID", value="NLP_101")

    avatar_uri = get_image_data_uri(student_id)
    if avatar_uri:
        st.markdown(
            f"""
            <div class="dark-card">
                <div class="student-row">
                    <img src="{avatar_uri}" class="avatar-img" />
                    <div>
                        <div style="font-weight:700;font-size:0.98rem;">{student_id}</div>
                        <div class="online-dot">● Online</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    def _record_ws(section: str, item: dict) -> None:
        ws = _ensure_workspace_loaded(student_id, course_id, API_BASE_URL)
        sec_list = ws.setdefault(section, [])

        # Deduplicate lectures by filename/title so re-indexing updates the entry instead of duplicating
        if section == "lectures":
            fname_key = str(item.get("filename") or item.get("title") or "").strip().lower()
            lid_key = str(item.get("lecture_id") or "").strip()
            replaced = False
            for idx_ex, ex in enumerate(sec_list):
                if isinstance(ex, dict):
                    ex_fname = str(ex.get("filename") or ex.get("title") or "").strip().lower()
                    ex_lid = str(ex.get("lecture_id") or "").strip()
                    if (fname_key and ex_fname == fname_key) or (lid_key and ex_lid == lid_key):
                        sec_list[idx_ex] = item
                        replaced = True
                        break
            if not replaced:
                sec_list.append(item)
        else:
            sec_list.append(item)

        st.session_state["course_workspace"] = ws

        ws_key = _get_ws_key(student_id, course_id)
        all_disk = _load_all_workspaces()
        all_disk[ws_key] = ws
        _save_all_workspaces(all_disk)

        try:
            _api_request(
                "POST",
                f"/workspace/{student_id}/{course_id}/append",
                json={"section": section, "payload": item},
                timeout=10,
            )
        except Exception:
            pass

    st.subheader("Upload Lecture")
    uploaded_file = st.file_uploader(
        "Upload your lecture or recorded session",
        type=[
            "pdf",
            "docx",
            "pptx",
            "txt",
            "md",
            "mp3",
            "wav",
            "m4a",
            "ogg",
            "flac",
            "mp4",
            "mkv",
            "mov",
            "avi",
            "webm",
        ],
    )

    if uploaded_file is not None and st.button("Process & Index Lecture", type="primary", use_container_width=True):
        with st.spinner("Extracting content, generating embeddings, and building knowledge graph..."):
            try:
                file_bytes = uploaded_file.getvalue()
                files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}
                data = {"course_id": course_id}
                resp = _api_request("POST", "/ingestion/upload", files=files, data=data, timeout=600)
                resp.raise_for_status()

                lec_resp = resp.json()
                spans_list = lec_resp.get("spans") or []
                preview_txt = "\n".join(
                    str(s.get("text") or s.get("content") or "") if isinstance(s, dict) else str(s)
                    for s in spans_list[:20]
                ).strip()

                st.session_state.lecture_data = lec_resp
                st.session_state["lecture_id"] = lec_resp.get("lecture_id", "")
                st.session_state["lecture_name"] = lec_resp.get("title") or uploaded_file.name
                st.session_state["indexed_chunks"] = lec_resp.get("indexed_chunks", 0)
                if preview_txt:
                    st.session_state["lecture_text"] = preview_txt

                st.session_state.media_bytes = file_bytes
                st.session_state.media_mime = uploaded_file.type or ""
                st.session_state.chat_history = []
                st.session_state.cited_spans = []
                st.session_state.assessment = None
                st.session_state["assessment_pkg"] = {}
                st.session_state["mcq_results"] = {}
                st.session_state["essay_results"] = {}
                st.session_state["shuffled_options"] = {}

                st.success("Lecture indexed successfully.")
                lec_record = {
                    "filename": uploaded_file.name,
                    "title": lec_resp.get("title") or uploaded_file.name,
                    "course_id": course_id,
                    "student_id": student_id,
                    "lecture_id": lec_resp.get("lecture_id", ""),
                    "modality": lec_resp.get("modality", ""),
                    "chunks": lec_resp.get("indexed_chunks", 0),
                    "concepts": lec_resp.get("concepts", []),
                    "spans": spans_list,
                    "preview": preview_txt[:3000],
                }
                _record_ws("lectures", lec_record)
                st.session_state["_active_ws_key"] = ""
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    if st.session_state.lecture_data:
        lec = st.session_state.lecture_data
        st.divider()
        st.markdown(f"**Active Lecture:** {lec.get('title')}")
        st.markdown(f"**Modality:** `{lec.get('modality')}`")
        st.markdown(f"**Indexed Chunks:** {lec.get('indexed_chunks', 0)}")
        st.markdown(f"**Extracted Concepts:** {len(lec.get('concepts', []))}")

# Main Workspace Tabs
tab_media, tab_tutor, tab_quiz, tab_dashboard = st.tabs(
    ["Lecture Viewer", "AI Tutor & Summary", "Adaptive Assessment", "Student Progress"]
)

_ensure_workspace_loaded(student_id, course_id, API_BASE_URL)

# Tab 1: Multimodal Evidence Viewer
with tab_media:
    lec = st.session_state.lecture_data
    if not lec:
        st.info("Upload and process a lecture from the sidebar to view extracted content.")
    else:
        modality = str(lec.get("modality", "")).lower()
        spans = lec.get("spans", [])
        if modality in ("audio", "video"):
            render_audio_sync(
                media_bytes=st.session_state.media_bytes,
                media_format=st.session_state.media_mime,
                spans=spans,
            )
        else:
            render_pdf_evidence(spans=spans, highlighted_ids=st.session_state.cited_spans)

# Tab 2: Adaptive RAG Chat & Full Summarization
with tab_tutor:
    lec = st.session_state.lecture_data
    lecture_id = lec.get("lecture_id", "default") if lec else "default"

    col_title, col_sum = st.columns([3, 1])
    with col_title:
        st.subheader("Grounded Lecture Q&A")
    with col_sum:
        if st.button("Summarize Full Lecture", use_container_width=True):
            with st.spinner("Generating map-reduce summary..."):
                try:
                    res = _api_request(
                        "GET",
                        "/rag/summarize",
                        params={"lecture_id": lecture_id},
                        timeout=600,
                    )
                    res.raise_for_status()
                    payload = res.json()
                    summary_ans = payload.get("answer", "")
                    st.session_state.chat_history.append(
                        {"role": "user", "content": "Summarize the full lecture."}
                    )
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": summary_ans,
                            "meta": f"Route: {payload.get('route')} | Verified: {payload.get('verified')} | Cached: {payload.get('cached')}",
                        }
                    )
                    _record_ws(
                        "summaries",
                        {
                            "lecture_id": lecture_id,
                            "filename": (lec.get("title") if lec else lecture_id),
                            "content": summary_ans,
                        },
                    )
                except Exception as exc:
                    st.error(f"Summarization failed: {exc}")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    user_prompt = st.chat_input("Ask a question about the lecture...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and verifying answer..."):
                try:
                    res = _api_request(
                        "POST",
                        "/rag/chat",
                        json={"question": user_prompt, "lecture_id": lecture_id},
                        timeout=120,
                    )
                    res.raise_for_status()
                    payload = res.json()
                    answer = payload.get("answer", "")
                    sources = payload.get("sources", [])
                    meta = (
                        f"Route: {payload.get('route')} | "
                        f"Verified: {payload.get('verified')} | "
                        f"Sources: {sources} | "
                        f"Cached: {payload.get('cached')}"
                    )

                    st.markdown(answer)
                    st.caption(meta)

                    st.session_state.cited_spans = [str(s) for s in sources if s != "all"]
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer, "meta": meta}
                    )
                    _record_ws(
                        "chat_history",
                        {
                            "lecture_id": lecture_id,
                            "filename": (lec.get("title") if lec else lecture_id),
                            "question": user_prompt,
                            "answer": answer,
                        },
                    )
                except Exception as exc:
                    st.error(f"Query failed: {exc}")

# Tab 3: Bloom Assessment, BKT Mastery & Misconception Diagnostics
with tab_quiz:
    lec = st.session_state.lecture_data
    if not lec:
        st.info("Upload a lecture first to generate concept assessments.")
    else:
        concepts = lec.get("concepts", [])
        concept_options = {}
        for idx, c in enumerate(concepts):
            if isinstance(c, dict):
                raw_label = c.get("name_en") or c.get("name_ar") or c.get("concept_id") or f"Concept {idx + 1}"
                label = fix_arabic_encoding(str(raw_label))
                if label in concept_options:
                    label = f"{label} ({idx + 1})"
                concept_options[label] = c.get("concept_id")

        if not concept_options:
            _fetched_txt, _fetched_fname = _get_active_lecture_text_for_concepts(API_BASE_URL)
            _raw_concepts = _extract_lecture_concepts(
                _fetched_txt or st.session_state.get("lecture_text", ""),
                _fetched_fname or st.session_state.get("lecture_name", ""),
            )
            concept_options = {fix_arabic_encoding(c): c for c in (_raw_concepts or ["General Lecture Concept"])}

        _sample_parts = [str(lec.get("title") or "")]
        for _sp in (lec.get("spans") or [])[:20]:
            if isinstance(_sp, dict):
                _sample_parts.append(str(_sp.get("text") or _sp.get("content") or ""))
            else:
                _sample_parts.append(str(_sp))
        _sample_text = " ".join(_sample_parts)
        _ar_chars = sum(1 for ch in _sample_text if "\u0600" <= ch <= "\u06ff")
        _en_chars = sum(1 for ch in _sample_text if ("a" <= ch.lower() <= "z"))
        detected_lang = "ar" if _ar_chars > _en_chars else "en"

        def _find_lecture_evidence(query_text: str) -> str:
            q_words = [
                w.lower()
                for w in re.findall(r"[A-Za-z\u0600-\u06FF]{4,}", fix_arabic_encoding(query_text or ""))
            ]
            best_snippet = ""
            best_score = 0
            for _sp in (lec.get("spans") or []):
                sp_txt = fix_arabic_encoding(
                    str(_sp.get("text") or _sp.get("content") or "") if isinstance(_sp, dict) else str(_sp)
                ).strip()
                if not sp_txt:
                    continue
                low_sp = sp_txt.lower()
                score = sum(1 for w in q_words if w in low_sp)
                if score > best_score:
                    best_score = score
                    best_snippet = " ".join(sp_txt.split())[:260]
            return best_snippet

        c_col1, c_col2, c_col3 = st.columns([2, 1, 1])
        with c_col1:
            selected_name = st.selectbox("Target Concept", list(concept_options.keys()))
        with c_col2:
            include_essay = st.checkbox("Include Essay Question", value=True)
        with c_col3:
            st.write("")
            gen_clicked = st.button("Generate Assessment", type="primary", use_container_width=True)

        if gen_clicked:
            with st.spinner("Generating Bloom-aligned questions..."):
                try:
                    quiz_payload = {
                        "lecture_id": lec["lecture_id"],
                        "concept_id": concept_options.get(selected_name),
                        "include_essay": include_essay,
                        "questions_per_bloom_level": 1,
                        "language": detected_lang,
                    }
                    res = _api_request(
                        "POST",
                        "/pedagogy/generate-quiz",
                        json=quiz_payload,
                        timeout=600,
                    )
                    if res.status_code == 404:
                        res = _api_request(
                            "POST",
                            "/generate-quiz",
                            json=quiz_payload,
                            timeout=600,
                        )
                    res.raise_for_status()
                    gen_data = res.json()
                    st.session_state.assessment = gen_data
                    st.session_state.quiz_feedback = {}
                    st.session_state.essay_feedback = None
                    st.session_state["shuffled_options"] = {}
                    _record_ws(
                        "quizzes",
                        {
                            "lecture_id": lec["lecture_id"],
                            "filename": lec.get("title") or lec["lecture_id"],
                            "concept": selected_name,
                            "package": gen_data,
                        },
                    )
                except Exception as exc:
                    st.error(f"Quiz generation failed: {exc}")
                    st.button("Retry Generate Assessment", key="btn_retry_gen_quiz")

        assessment = st.session_state.assessment
        if assessment:
            st.divider()
            concept_title = fix_arabic_encoding(
                assessment.get("concept_name_en") or assessment.get("concept_name_ar") or selected_name
            )
            st.subheader(f"Assessment: {concept_title}")

            mcqs_by_bloom = assessment.get("mcqs_by_bloom") or {}
            st.session_state.setdefault("mcq_results", {})
            st.session_state.setdefault("essay_results", {})
            st.session_state.setdefault("shuffled_options", {})

            def _render_aligned_text(text: str, lang_code: str = "en") -> None:
                clean = fix_arabic_encoding(text or "").strip()
                if not clean:
                    return
                if lang_code == "ar":
                    st.markdown(f"<p dir='rtl' style='text-align: right;'>{clean}</p>", unsafe_allow_html=True)
                else:
                    st.markdown(clean)

            def _render_mcq_feedback(
                res_obj: dict,
                letter_to_oid: dict,
                oid_to_text: dict,
                question_stem: str,
                lang_code: str,
            ) -> None:
                if not isinstance(res_obj, dict):
                    st.info(str(res_obj))
                    return

                is_correct = bool(
                    res_obj.get("is_correct")
                    if "is_correct" in res_obj
                    else res_obj.get("correct", False)
                )
                raw_correct_oid = str(
                    res_obj.get("correct_option_id")
                    or res_obj.get("correct_answer")
                    or res_obj.get("expected_option")
                    or ""
                ).strip()

                oid_to_letter = {v: k for k, v in letter_to_oid.items()}
                correct_letter = oid_to_letter.get(raw_correct_oid, "")
                if not correct_letter and raw_correct_oid.upper() in ("A", "B", "C", "D"):
                    correct_letter = raw_correct_oid.upper()
                correct_option_text = oid_to_text.get(raw_correct_oid, "")

                if is_correct:
                    st.success("Correct answer!" if lang_code == "en" else "إجابة صحيحة!")
                else:
                    st.error("Incorrect answer." if lang_code == "en" else "إجابة غير صحيحة.")
                    evidence_note = _find_lecture_evidence(f"{question_stem} {correct_option_text}")
                    if lang_code == "ar":
                        corr_line = f"الإجابة الصحيحة هي ({correct_letter}): {correct_option_text}".strip(": ")
                        if evidence_note:
                            st.markdown(f"**التصويب من محتوى المحاضرة:** {corr_line} — {evidence_note}")
                        else:
                            st.markdown(f"**التصويب من محتوى المحاضرة:** {corr_line}")
                    else:
                        corr_line = f"Correct answer is ({correct_letter}): {correct_option_text}".strip(": ")
                        if evidence_note:
                            st.markdown(f"**Correction from lecture content:** {corr_line} — {evidence_note}")
                        else:
                            st.markdown(f"**Correction from lecture content:** {corr_line}")

            for bloom_level, questions in mcqs_by_bloom.items():
                st.markdown(f"#### Bloom Level: {str(bloom_level).upper()}")
                for q_idx, q in enumerate(questions or []):
                    item_id = str(q.get("item_id") or q.get("question_id") or f"{bloom_level}_{q_idx}")
                    q_text = fix_arabic_encoding(
                        q.get("question_text") or q.get("stem") or q.get("question") or ""
                    )
                    if not q_text:
                        st.warning(f"Question text is missing for item: {item_id}")
                        continue

                    options = list(q.get("options") or [])
                    if item_id not in st.session_state["shuffled_options"]:
                        rng = random.Random(f"{assessment.get('concept_id', '')}_{item_id}")
                        shuffled = options[:]
                        rng.shuffle(shuffled)
                        st.session_state["shuffled_options"][item_id] = shuffled
                    display_options = st.session_state["shuffled_options"][item_id]

                    st.markdown(f"**Q{q_idx + 1}:** {q_text}")

                    opt_labels = []
                    label_to_oid = {}
                    letter_to_oid = {}
                    oid_to_text = {}

                    for o_idx, opt in enumerate(display_options):
                        letter = chr(65 + o_idx)
                        if isinstance(opt, dict):
                            oid = str(opt.get("option_id") or opt.get("id") or letter)
                            otext = fix_arabic_encoding(
                                str(opt.get("text") or opt.get("label") or opt.get("content") or "")
                            )
                        else:
                            oid = letter
                            otext = fix_arabic_encoding(str(opt))

                        label = f"{letter}) {otext}".strip()
                        opt_labels.append(label)
                        label_to_oid[label] = oid
                        letter_to_oid[letter] = oid
                        oid_to_text[oid] = otext

                    chosen_label = st.radio(
                        "Choose an option:",
                        options=opt_labels if opt_labels else ["A", "B", "C", "D"],
                        key=f"radio_{item_id}",
                        index=None,
                    )

                    if st.button("Submit Answer", key=f"btn_{item_id}"):
                        if not chosen_label:
                            st.warning("Please choose an option before clicking Submit Answer.")
                        else:
                            selected_oid = label_to_oid.get(chosen_label, str(chosen_label).split(")")[0].strip())
                            try:
                                sub_res = _api_request(
                                    "POST",
                                    "/pedagogy/submit-mcq",
                                    json={
                                        "student_id": student_id,
                                        "question": q,
                                        "selected_option_id": selected_oid,
                                    },
                                    timeout=60,
                                )
                                sub_res.raise_for_status()
                                _mcq_data = sub_res.json()
                                st.session_state["mcq_results"][item_id] = _mcq_data

                                oid_to_letter_cur = {str(v): str(k) for k, v in letter_to_oid.items()}
                                raw_sel = str(selected_oid).strip()
                                sel_letter = oid_to_letter_cur.get(raw_sel, "")
                                if not sel_letter and raw_sel.lower().startswith("opt_") and len(raw_sel) == 5:
                                    sel_letter = raw_sel[-1].upper()
                                elif not sel_letter and raw_sel.upper() in ("A", "B", "C", "D"):
                                    sel_letter = raw_sel.upper()
                                if not sel_letter:
                                    sel_letter = raw_sel

                                sel_text = oid_to_text.get(raw_sel, "")
                                if not sel_text and sel_letter in ("A", "B", "C", "D"):
                                    sel_oid_from_l = letter_to_oid.get(sel_letter, "")
                                    sel_text = oid_to_text.get(sel_oid_from_l, "")

                                raw_corr = str(
                                    _mcq_data.get("correct_option_id")
                                    or _mcq_data.get("correct_answer")
                                    or _mcq_data.get("expected_option")
                                    or ""
                                ).strip()
                                corr_letter = oid_to_letter_cur.get(raw_corr, "")
                                if not corr_letter and raw_corr.lower().startswith("opt_") and len(raw_corr) == 5:
                                    corr_letter = raw_corr[-1].upper()
                                elif not corr_letter and raw_corr.upper() in ("A", "B", "C", "D"):
                                    corr_letter = raw_corr.upper()
                                if not corr_letter:
                                    corr_letter = raw_corr

                                corr_text = oid_to_text.get(raw_corr, "")
                                if not corr_text and corr_letter in ("A", "B", "C", "D"):
                                    corr_oid_from_l = letter_to_oid.get(corr_letter, "")
                                    corr_text = oid_to_text.get(corr_oid_from_l, "")

                                _record_ws(
                                    "assessments",
                                    {
                                        "type": "mcq",
                                        "item_id": item_id,
                                        "lecture_id": lec["lecture_id"],
                                        "filename": lec.get("title") or lec["lecture_id"],
                                        "bloom_level": str(bloom_level).upper(),
                                        "question_text": q_text,
                                        "selected": raw_sel,
                                        "selected_letter": sel_letter,
                                        "selected_text": sel_text,
                                        "correct_letter": corr_letter,
                                        "correct_text": corr_text,
                                        "result": _mcq_data,
                                    },
                                )
                                st.session_state["_dash_tick"] = st.session_state.get("_dash_tick", 0) + 1
                            except Exception as exc:
                                st.session_state["mcq_results"][item_id] = {
                                    "is_correct": False,
                                    "feedback_text": f"Submission failed: {exc}",
                                }

                    if item_id in st.session_state["mcq_results"]:
                        _render_mcq_feedback(
                            st.session_state["mcq_results"][item_id],
                            letter_to_oid=letter_to_oid,
                            oid_to_text=oid_to_text,
                            question_stem=q_text,
                            lang_code=detected_lang,
                        )
                    st.divider()

            essays = assessment.get("essay_questions") or []
            for e_idx, eq in enumerate(essays):
                eid_cur = str(eq.get("item_id") or eq.get("question_id") or f"essay_{e_idx}")
                essay_text = fix_arabic_encoding(
                    eq.get("question_text") or eq.get("stem") or eq.get("question") or ""
                )
                if not essay_text:
                    st.warning(f"Essay question text is missing for item: {eid_cur}")
                    continue

                st.markdown(f"**[ESSAY - {str(eq.get('bloom_level', 'ANALYZE')).upper()}]**")
                _render_aligned_text(essay_text, lang_code=detected_lang)
                essay_ans = st.text_area("Your response:", value="", key=f"essay_txt_{eid_cur}", height=140)
                if st.button("Evaluate Essay", key=f"essay_btn_{eid_cur}"):
                    with st.spinner("Evaluating response against rubric..."):
                        try:
                            e_res = _api_request(
                                "POST",
                                "/pedagogy/submit-essay",
                                json={
                                    "student_id": student_id,
                                    "question": eq,
                                    "student_answer": essay_ans,
                                },
                                timeout=90,
                            )
                            e_res.raise_for_status()
                            e_data = e_res.json()
                            st.session_state.essay_feedback = e_data
                            st.session_state.setdefault("essay_results", {})[eid_cur] = e_data
                            _record_ws(
                                "assessments",
                                {
                                    "type": "essay",
                                    "item_id": eid_cur,
                                    "lecture_id": lec["lecture_id"],
                                    "filename": lec.get("title") or lec["lecture_id"],
                                    "question_text": essay_text,
                                    "answer": essay_ans,
                                    "result": e_data,
                                },
                            )
                            st.session_state["_dash_tick"] = st.session_state.get("_dash_tick", 0) + 1
                        except Exception as exc:
                            st.error(f"Essay evaluation failed: {exc}")

                _eres_view = st.session_state.get("essay_results", {}).get(eid_cur) or getattr(st.session_state, "essay_feedback", None)
                if _eres_view:
                    if isinstance(_eres_view, dict):
                        ev_obj = _eres_view.get("evaluation") if isinstance(_eres_view.get("evaluation"), dict) else _eres_view
                        _pct = ev_obj.get("score_percentage")
                        _tot = ev_obj.get("total_score")
                        _max_s = ev_obj.get("max_score")
                        _fbd_text = fix_arabic_encoding(
                            ev_obj.get("feedback_text")
                            or ev_obj.get("feedback")
                            or _eres_view.get("feedback_text")
                            or _eres_view.get("feedback")
                            or ""
                        )

                        score_parts = []
                        if _pct is not None:
                            score_parts.append(f"{float(_pct):.1f}%")
                        if _tot is not None and _max_s is not None:
                            score_parts.append(f"{_tot}/{_max_s}")

                        if score_parts:
                            st.success(f"Essay Evaluated | Score: {' | '.join(score_parts)}")
                        else:
                            st.success("Essay Evaluated")

                        if _fbd_text:
                            st.markdown("**Evaluation & Feedback:**")
                            _render_aligned_text(_fbd_text, lang_code=detected_lang)

                        crit = ev_obj.get("criterion_scores")
                        if isinstance(crit, dict) and crit:
                            st.markdown("**Criterion Scores:**")
                            for c_name, c_val in crit.items():
                                _render_aligned_text(f"- {fix_arabic_encoding(str(c_name))}: {c_val}", lang_code=detected_lang)
                    else:
                        st.info(fix_arabic_encoding(str(_eres_view)))

# Tab 4: BKT & FSRS Student Dashboard
with tab_dashboard:
    ws_now = _ensure_workspace_loaded(student_id, course_id, API_BASE_URL)

    st.subheader(f"Learning Analytics for {student_id} ({course_id})")
    col_ref, _ = st.columns([1, 4])
    with col_ref:
        if st.button("Refresh Analytics", key="btn_refresh_analytics"):
            st.session_state["_dash_tick"] = st.session_state.get("_dash_tick", 0) + 1
            st.session_state["_active_ws_key"] = ""
            ws_now = _ensure_workspace_loaded(student_id, course_id, API_BASE_URL)

    try:
        dash_res = _api_request(
            "GET",
            f"/pedagogy/dashboard/{student_id}",
            params={"_ts": st.session_state.get("_dash_tick", 0)},
            timeout=30,
        )
        dash_res.raise_for_status()
        dash = dash_res.json() or {}

        tracked = dash.get("total_concepts_tracked", 0)
        mastered = dash.get("mastered_count", 0)
        avg_mastery = dash.get("average_mastery", 0.0)
        if isinstance(avg_mastery, (int, float)) and avg_mastery <= 1.0:
            avg_pct = f"{avg_mastery * 100:.1f}%"
            pct_val = float(avg_mastery * 100.0)
        else:
            avg_pct = f"{float(avg_mastery or 0.0):.1f}%"
            pct_val = float(avg_mastery or 0.0)

        due_reviews = dash.get("due_reviews") or []
        due_count = dash.get("due_reviews_count", len(due_reviews) if isinstance(due_reviews, list) else 0)
        weak_concepts = dash.get("weak_concepts") or []
        saved_assm = list(ws_now.get("assessments") or [])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tracked Concepts", tracked)
        m2.metric("Mastered", mastered)
        m3.metric("Average Mastery", avg_pct)
        m4.metric("Due Reviews (FSRS)", due_count)

        st.markdown("### Overall Student & Course Evaluation")
        if float(tracked or 0) == 0 and not saved_assm:
            st.warning(
                f"Student `{student_id}` in `{course_id}` — Level: Not Evaluated Yet (0%). "
                "Upload a lecture and solve MCQ/Essay questions in Adaptive Assessment to evaluate progress."
            )
        else:
            if pct_val < 50.0:
                st.error(f"Student `{student_id}` ({course_id}) — Overall Level: Weak ({pct_val:.1f}%). Focus on weak concepts and practice more questions.")
            elif pct_val < 75.0:
                st.warning(f"Student `{student_id}` ({course_id}) — Overall Level: Average ({pct_val:.1f}%). Keep practicing questions and essay responses.")
            elif pct_val < 90.0:
                st.info(f"Student `{student_id}` ({course_id}) — Overall Level: Good ({pct_val:.1f}%). Strong progress; review due items periodically.")
            else:
                st.success(f"Student `{student_id}` ({course_id}) — Overall Level: Excellent ({pct_val:.1f}%). Outstanding mastery.")

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### Weak Concepts (Mastery < 50%)")
            if weak_concepts:
                for wc in weak_concepts:
                    if isinstance(wc, dict):
                        cid_w = fix_arabic_encoding(str(wc.get("concept_id") or "Concept"))
                        m_val = wc.get("bkt_p_mastery")
                        m_str = f"{float(m_val) * 100:.1f}%" if isinstance(m_val, (int, float)) else str(m_val)
                        st.warning(f"**{cid_w}** — Mastery: `{m_str}`")
                    else:
                        st.write(f"- {fix_arabic_encoding(str(wc))}")
            else:
                st.info("No weak concepts detected.")

        with col_right:
            st.markdown("### Due Spaced Repetition Reviews")
            if due_reviews:
                for dr in due_reviews:
                    if isinstance(dr, dict):
                        cid_d = fix_arabic_encoding(str(dr.get("concept_id") or "Concept"))
                        m_val = dr.get("bkt_p_mastery")
                        m_str = f"{float(m_val) * 100:.1f}%" if isinstance(m_val, (int, float)) else str(m_val)
                        due_dt = str(dr.get("next_review_due") or "Now")[:19]
                        st.info(f"**{cid_d}** — Mastery: `{m_str}` | Due: `{due_dt}`")
                    else:
                        st.write(f"- {fix_arabic_encoding(str(dr))}")
            else:
                st.info("All scheduled reviews are up to date.")

        st.divider()
        st.markdown(f"### Saved Lectures & Full Activity ({student_id} / {course_id})")

        saved_lecs = list(ws_now.get("lectures") or [])
        saved_sums = list(ws_now.get("summaries") or [])
        saved_quizzes = list(ws_now.get("quizzes") or [])
        saved_chats = list(ws_now.get("chat_history") or [])

        def _matches_selected_lecture(item: dict, lec_id: str, lec_name: str) -> bool:
            if not isinstance(item, dict):
                return False
            item_id = str(item.get("lecture_id") or "").strip()
            item_name = fix_arabic_encoding(str(item.get("filename") or item.get("title") or "")).strip()
            if lec_id and item_id and item_id == lec_id:
                return True
            if lec_name and item_name and item_name == lec_name:
                return True
            return False

        if saved_lecs:
            lec_titles = [
                f"{i + 1}. {fix_arabic_encoding(str(l.get('filename') or l.get('title') or 'Lecture'))} (chunks: {l.get('chunks', 0)})"
                for i, l in enumerate(saved_lecs)
            ]
            selected_idx = st.selectbox(
                "Select a saved lecture to open and inspect its content, summaries, quizzes, evaluations & chat:",
                options=list(range(len(saved_lecs))),
                format_func=lambda idx: lec_titles[idx],
                key="saved_lec_selector",
            )
            chosen_lec = saved_lecs[selected_idx]
            lec_id_sel = str(chosen_lec.get("lecture_id") or "").strip()
            lec_name_sel = fix_arabic_encoding(str(chosen_lec.get("filename") or chosen_lec.get("title") or "Lecture")).strip()

            if st.button("Open Lecture & Restore Session", type="primary", key="btn_open_saved_lec"):
                st.session_state["lecture_id"] = lec_id_sel
                st.session_state["lecture_name"] = lec_name_sel
                st.session_state["indexed_chunks"] = chosen_lec.get("chunks", 0)
                if chosen_lec.get("preview"):
                    st.session_state["lecture_text"] = chosen_lec["preview"]
                st.session_state.lecture_data = {
                    "lecture_id": lec_id_sel,
                    "title": lec_name_sel,
                    "modality": chosen_lec.get("modality") or "PDF",
                    "indexed_chunks": chosen_lec.get("chunks", 0),
                    "concepts": chosen_lec.get("concepts") or [],
                    "spans": chosen_lec.get("spans") or [],
                }
                matched_q_for_restore = [
                    q for q in saved_quizzes if _matches_selected_lecture(q, lec_id_sel, lec_name_sel)
                ]
                if matched_q_for_restore and isinstance(matched_q_for_restore[-1].get("package"), dict):
                    st.session_state.assessment = matched_q_for_restore[-1]["package"]
                st.success(f"Opened '{lec_name_sel}' and restored its workspace items.")

            sub_content, sub_summary, sub_quiz, sub_eval, sub_chat = st.tabs(
                ["Lecture Content", "Summaries", "Quiz Questions", "Evaluations", "Chat"]
            )

            with sub_content:
                st.markdown(f"**File:** `{lec_name_sel}` | **Lecture ID:** `{lec_id_sel}` | **Course:** `{course_id}`")
                st.text_area(
                    "Extracted Lecture Content",
                    value=fix_arabic_encoding(chosen_lec.get("preview") or "No preview content stored for this lecture."),
                    height=260,
                    key=f"ta_lec_{selected_idx}",
                )

            with sub_summary:
                matched_sums = [
                    s for s in saved_sums if _matches_selected_lecture(s, lec_id_sel, lec_name_sel)
                ]
                if matched_sums:
                    for s_i, s_item in enumerate(matched_sums, 1):
                        with st.expander(f"Summary #{s_i} ({lec_name_sel})", expanded=(s_i == len(matched_sums))):
                            st.markdown(fix_arabic_encoding(s_item.get("content") if isinstance(s_item, dict) else str(s_item)))
                else:
                    st.info(f"No summaries saved yet for '{lec_name_sel}'. Generate a summary in 'AI Tutor & Summary'.")

            with sub_quiz:
                matched_quizzes = [
                    q for q in saved_quizzes if _matches_selected_lecture(q, lec_id_sel, lec_name_sel)
                ]

                def _norm_letter(val: str, q_opts: list | None = None) -> tuple[str, str]:
                    v = str(val or "").strip()
                    letter = ""
                    if v.upper() in ("A", "B", "C", "D"):
                        letter = v.upper()
                    elif v.lower().startswith("opt_") and len(v) == 5 and v[-1].lower() in ("a", "b", "c", "d"):
                        letter = v[-1].upper()

                    opt_txt = ""
                    if isinstance(q_opts, list):
                        for idx_o, o_item in enumerate(q_opts):
                            l_cand = chr(65 + idx_o)
                            if isinstance(o_item, dict):
                                oid_c = str(o_item.get("option_id") or o_item.get("id") or "").strip()
                                txt_c = fix_arabic_encoding(str(o_item.get("text") or o_item.get("label") or o_item.get("content") or ""))
                            else:
                                oid_c = l_cand
                                txt_c = fix_arabic_encoding(str(o_item))
                            if (v and oid_c == v) or (letter and l_cand == letter):
                                letter = letter or l_cand
                                opt_txt = txt_c
                                break
                    return (letter or v), opt_txt

                if matched_quizzes:
                    for q_i, q_item in enumerate(matched_quizzes, 1):
                        pkg_obj = (q_item.get("package") if isinstance(q_item, dict) else {}) or {}
                        raw_c = (
                            q_item.get("concept")
                            or pkg_obj.get("concept_name_ar")
                            or pkg_obj.get("concept_name_en")
                            or f"Quiz #{q_i}"
                        )
                        c_lbl = fix_arabic_encoding(str(raw_c))
                        with st.expander(f"Quiz Pack #{q_i} — {c_lbl}", expanded=(q_i == len(matched_quizzes))):
                            if st.button("Load This Quiz into Adaptive Assessment", key=f"load_q_{selected_idx}_{q_i}"):
                                st.session_state.assessment = pkg_obj
                                st.success("Loaded quiz into 'Adaptive Assessment'.")
                            mcqs_map = pkg_obj.get("mcqs_by_bloom") or {}
                            for b_lvl, q_list in mcqs_map.items():
                                st.markdown(f"**{str(b_lvl).upper()}** ({len(q_list or [])} MCQs)")
                                for idx_q, qq in enumerate(q_list or [], 1):
                                    qid_cur = str(qq.get("item_id") or qq.get("question_id") or "").strip()
                                    q_stem = fix_arabic_encoding(qq.get("question_text") or qq.get("stem") or str(qq)).strip()
                                    q_opts = qq.get("options") or []
                                    st.write(f"{idx_q}. {q_stem}")

                                    ans_rec = next(
                                        (
                                            a for a in reversed(saved_assm)
                                            if isinstance(a, dict)
                                            and a.get("type") == "mcq"
                                            and (
                                                (qid_cur and str(a.get("item_id") or "").strip() == qid_cur)
                                                or (q_stem and fix_arabic_encoding(str(a.get("question_text") or "")).strip() == q_stem)
                                            )
                                        ),
                                        None,
                                    )
                                    if ans_rec:
                                        res_d = ans_rec.get("result") if isinstance(ans_rec.get("result"), dict) else {}
                                        is_ok = bool(res_d.get("is_correct") if "is_correct" in res_d else res_d.get("correct", False))

                                        raw_sel_l = str(ans_rec.get("selected_letter") or ans_rec.get("selected") or "")
                                        sel_l, sel_t_fallback = _norm_letter(raw_sel_l, q_opts)
                                        sel_t = fix_arabic_encoding(str(ans_rec.get("selected_text") or "")) or sel_t_fallback

                                        raw_corr_id = str(
                                            res_d.get("correct_option_id")
                                            or res_d.get("correct_answer")
                                            or res_d.get("expected_option")
                                            or ans_rec.get("correct_letter")
                                            or ""
                                        )
                                        corr_l, corr_t_fallback = _norm_letter(raw_corr_id, q_opts)
                                        corr_t = fix_arabic_encoding(str(ans_rec.get("correct_text") or "")) or corr_t_fallback

                                        if is_ok:
                                            st.success(f"Your Answer: ({sel_l}) {sel_t} — Correct".strip())
                                        else:
                                            st.error(f"Your Answer: ({sel_l}) {sel_t} — Incorrect".strip())
                                            st.info(f"Correct Answer: ({corr_l}) {corr_t}".strip())
                            essays_list = pkg_obj.get("essay_questions") or []
                            if essays_list:
                                st.markdown(f"**ESSAYS** ({len(essays_list)})")
                                for idx_e, ee in enumerate(essays_list, 1):
                                    e_stem = fix_arabic_encoding(ee.get("question_text") or ee.get("prompt") or ee.get("stem") or str(ee))
                                    st.write(f"E{idx_e}. {e_stem}")
                else:
                    st.info("No quiz questions saved yet. Generate an assessment in 'Adaptive Assessment'.")

            with sub_eval:
                st.markdown("**Submitted Assessments & Results:**")
                if saved_assm:
                    for a_i, a_item in enumerate(saved_assm, 1):
                        a_type = str(a_item.get("type") or "item").upper()
                        q_txt = fix_arabic_encoding(str(a_item.get("question_text") or a_item.get("item_id") or ""))
                        res_d = a_item.get("result") if isinstance(a_item.get("result"), dict) else {}
                        if a_type == "MCQ":
                            ok_txt = "Correct" if res_d.get("is_correct") else "Incorrect"
                            sel_l = str(a_item.get("selected_letter") or a_item.get("selected") or "")
                            corr_l = str(a_item.get("correct_letter") or "")
                            st.write(f"{a_i}. `[MCQ]` {q_txt} — **{ok_txt}** (Your: `{sel_l}` | Correct: `{corr_l}`)")
                        else:
                            ev_d = res_d.get("evaluation") if isinstance(res_d.get("evaluation"), dict) else res_d
                            sc_txt = ev_d.get("score_percentage", ev_d.get("total_score", ""))
                            st.write(f"{a_i}. `[ESSAY]` {q_txt} — Score: `{sc_txt}`")
                else:
                    st.info("No submitted answers recorded yet.")

            with sub_chat:
                st.markdown(f"**Saved Chat History ({student_id} / {course_id}):**")
                if saved_chats:
                    for c_i, c_item in enumerate(saved_chats, 1):
                        if isinstance(c_item, dict):
                            q_msg = fix_arabic_encoding(str(c_item.get("question") or ""))
                            a_msg = fix_arabic_encoding(str(c_item.get("answer") or c_item))
                            lec_tag = fix_arabic_encoding(str(c_item.get("filename") or c_item.get("lecture_id") or ""))
                            tag_str = f" — *{lec_tag}*" if lec_tag else ""
                            st.markdown(f"**Q{c_i}{tag_str}:** {q_msg}")
                            st.markdown(a_msg)
                            st.divider()
                        else:
                            st.write(f"{c_i}. {fix_arabic_encoding(str(c_item))}")
                else:
                    st.info("No saved chat messages yet.")
        else:
            st.info("No saved lectures found for this Student ID and Course ID yet.")
    except Exception as exc:
        st.error(f"Failed to load analytics for {student_id}: {exc}")