"""Local-first Streamlit app for the Qwen3.5-4B Exam Generator."""

from __future__ import annotations

import hashlib
import html
import os
import re
import time
import urllib.parse
from collections import Counter
from typing import Any, Iterator

import streamlit as st

from exam_service import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENAI_URL,
    build_and_validate_result,
    build_audit_messages,
    check_backend_status,
    combine_reference_material,
    compose_topic,
    extract_reference_text,
    normalize_latex_for_markdown,
    save_exam_outputs,
    stream_ollama_chat,
    stream_openai_chat,
)
from schema import (
    CANONICAL_SYSTEM_PROMPT,
    EDUCATION_LEVELS,
    QUESTION_FORMATS,
    build_user_prompt,
    expected_mcq_option_count,
)

_UI_BLOOM_PROFILES: tuple[str, ...] = (
    "C1-C2",
    "C3-C4",
    "C1-C4",
    "C4-C5",
    "C1-C5",
)

# Design Read (antislop): academic print-room style for lecturers and students.
# Dials: ENERGY 1 / RHYTHM 2 / MOTION 1.
# - Typography (R-06): serif headings evoke printed exam sheets while keeping UI controls crisp.
# - Palette (R-01, R-25, R-29, R-34): uses Streamlit theme tokens so light and dark modes hold AA contrast.
# - Motion (R-19): functional focus/hover transitions only, disabled under prefers-reduced-motion.
_EDITORIAL_CSS = """
<style>
  /* Editorial serif title paired with crisp system UI controls (R-06) */
  .exam-header {
    padding-bottom: 0.75rem;
    margin-bottom: 1.25rem;
    border-bottom: 2px solid color-mix(in srgb, var(--text-color) 18%, transparent);
  }
  .exam-header h1 {
    font-family: Georgia, Cambria, "Times New Roman", serif;
    font-weight: 700;
    letter-spacing: -0.015em;
    line-height: 1.2;
    margin: 0 0 0.35rem 0;
    color: var(--text-color);
  }
  .exam-subtitle {
    margin: 0;
    font-size: 0.98rem;
    line-height: 1.5;
    color: color-mix(in srgb, var(--text-color) 78%, transparent);
  }

  /* Step section titles inside the specification workspace (R-05, R-06) */
  .step-heading {
    font-family: Georgia, Cambria, "Times New Roman", serif;
    font-size: 1.05rem;
    font-weight: 700;
    margin: 0.35rem 0 0.4rem 0;
    color: var(--text-color);
  }

  /* Readable exam sheet column preventing long-token overflow on narrow viewports (R-03) */
  .exam-sheet-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1.25rem;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.9rem;
    border-radius: 6px;
    border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
    background-color: var(--secondary-background-color);
    font-size: 0.9rem;
    line-height: 1.45;
    font-variant-numeric: tabular-nums;
  }
  .exam-sheet-meta span {
    overflow-wrap: anywhere;
  }

  .exam-paper-body,
  .st-key-student_sheet_card [data-testid="stMarkdownContainer"],
  .st-key-answer_key_card [data-testid="stMarkdownContainer"] {
    max-width: 76ch;
    overflow-wrap: anywhere;
    line-height: 1.6;
  }

  /* Tabular numerals for diagnostic counters and timings (R-17, R-36) */
  [data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums;
  }

  /* Explicit pointer affordances, 44px button target, and high-contrast focus rings (R-03, R-32, R-39) */
  .stButton > button:not(:disabled),
  .stDownloadButton > button:not(:disabled),
  button[role="tab"]:not(:disabled) {
    cursor: pointer;
    min-height: 44px;
  }
  .stButton > button:disabled,
  .stDownloadButton > button:disabled {
    cursor: not-allowed;
  }
  .stButton > button:focus-visible,
  .stDownloadButton > button:focus-visible,
  button[role="tab"]:focus-visible,
  input:focus-visible,
  textarea:focus-visible,
  select:focus-visible {
    outline: 2px solid var(--primary-color);
    outline-offset: 2px;
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
    }
  }
</style>
"""


def _safe_filename_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return slug[:60] or "exam"


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "last_exam": None,
        "_ref_file_cache": None,
        "_trigger_regenerate": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_RUNTIME_OLLAMA = "Local Ollama (My Laptop)"
_RUNTIME_LMSTUDIO = "Remote LM Studio (Delvyn's PC)"


def _default_lmstudio_url() -> str:
    """Return initial LM Studio URL from env vars without hardcoding host/port."""
    explicit = (os.environ.get("LMSTUDIO_URL") or DEFAULT_OPENAI_URL).strip()
    if explicit:
        return explicit
    host = os.environ.get("LMSTUDIO_HOST", "").strip()
    if not host:
        return ""
    port = os.environ.get("LMSTUDIO_PORT", "").strip()
    return _normalize_lmstudio_url(host, port)


def _default_lmstudio_model() -> str:
    return os.environ.get("LMSTUDIO_MODEL", "").strip() or DEFAULT_OPENAI_MODEL


def _normalize_lmstudio_url(raw_url: str, port: str = "") -> str:
    """Normalize an LM Studio base URL, injecting an optional port only if missing."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    port_clean = (port or "").strip().lstrip(":")
    if not port_clean:
        return cleaned
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.port is not None or not parsed.hostname:
        return cleaned
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    userinfo = ""
    if parsed.username:
        userinfo = parsed.username
        if parsed.password:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    return urllib.parse.urlunsplit(
        (parsed.scheme, f"{userinfo}{host}:{port_clean}", parsed.path, parsed.query, parsed.fragment)
    )


def validate_format_bloom_combo(
    question_format: str, bloom_profile: str
) -> tuple[str | None, str | None]:
    """Return (blocking_error, info_notice) for Bloom profile vs. question format."""
    if question_format in ("MCQ", "Complex MCQ"):
        if bloom_profile == "C5-C6":
            return (
                "C5-C6 requires open-ended tasks for C6 (Create). Switch Question Format "
                "to Mixed, Essay, or Case Study, or choose C3-C4 or C4-C6.",
                None,
            )
        if bloom_profile in ("C4-C6", "C1-C6"):
            return (
                None,
                "Multiple-choice questions cap at C5 (Evaluate). Choose Mixed, Essay, or "
                "Case Study if you want C6 (Create) tasks.",
            )
    return None, None


def _merge_bloom_format_guidance(
    custom_instructions: str | None,
    question_format: str,
    bloom_profile: str,
    language: str,
) -> str | None:
    """Append concise Bloom and format guidance without changing schema.py prompts."""
    extra: str | None = None
    if question_format in ("MCQ", "Complex MCQ") and bloom_profile in ("C4-C6", "C1-C6"):
        extra = (
            "Batasi semua soal pilihan ganda maksimal C4-C5; jangan beri label C6 pada soal pilihan ganda."
            if language == "id"
            else "Cap all MCQ and Complex MCQ items at C4-C5; do not tag any MCQ as C6."
        )
    elif question_format == "Mixed" and bloom_profile in ("C5-C6", "C4-C6", "C1-C6"):
        extra = (
            "Tempatkan soal C5-C6 pada Essay atau Studi Kasus, dan jaga Pilihan Ganda di C1-C4."
            if language == "id"
            else "Place C5-C6 items in Essay or Case Study questions and keep MCQs at C1-C4."
        )
    elif question_format == "Mixed" and bloom_profile in ("C4-C5", "C1-C5"):
        extra = (
            "Tempatkan soal C5 pada Essay atau Studi Kasus, jaga Pilihan Ganda di C1-C4, dan jangan buat soal C6."
            if language == "id"
            else "Place C5 items in Essay or Case Study questions, keep MCQs at C1-C4, and do not include C6."
        )
    elif bloom_profile in ("C4-C5", "C1-C5"):
        extra = (
            "Batasi tingkat kognitif maksimal sampai C5; jangan buat soal C6."
            if language == "id"
            else "Cap cognitive level at C5; do not include C6."
        )

    parts = [p.strip() for p in (custom_instructions, extra) if p and p.strip()]
    return "\n".join(parts) if parts else None


def _render_sidebar() -> dict[str, Any]:
    """Render model server and output settings in the sidebar."""
    with st.sidebar:
        st.header("Model Server")
        provider = st.radio(
            "Run on",
            options=[_RUNTIME_OLLAMA, _RUNTIME_LMSTUDIO],
            index=0,
            key="runtime_provider_radio",
        )
        is_ollama = provider == _RUNTIME_OLLAMA
        backend = "ollama" if is_ollama else "openai"

        raw_url = st.text_input(
            "Server URL",
            value=DEFAULT_OLLAMA_URL if is_ollama else _default_lmstudio_url(),
            key=f"server_url_{backend}",
            placeholder=DEFAULT_OLLAMA_URL if is_ollama else "http://<tailscale-ip>:<port>/v1",
        ).strip()
        port_val = ""
        if not is_ollama:
            port_val = st.text_input(
                "Port (if omitted in URL)",
                value=os.environ.get("LMSTUDIO_PORT", "").strip(),
                key="lmstudio_port_input",
                placeholder="e.g. 1234",
            ).strip()
        effective_url = (
            (raw_url or DEFAULT_OLLAMA_URL)
            if is_ollama
            else _normalize_lmstudio_url(raw_url, port_val)
        )
        default_model = DEFAULT_OLLAMA_MODEL if is_ollama else _default_lmstudio_model()
        discovered_key = f"discovered_models_{backend}"
        status_key = f"conn_status_{backend}"
        select_key = f"model_select_{backend}"
        pending_select_key = f"_pending_{select_key}"
        custom_option = "Custom (type manually)..."

        discovered = st.session_state.get(discovered_key)
        listed_models = (
            list(discovered["models"])
            if isinstance(discovered, dict)
            and discovered.get("url") == effective_url
            and discovered.get("models")
            else []
        )

        if listed_models:
            options = [*listed_models, custom_option]
            pending_val = st.session_state.pop(pending_select_key, None)
            if pending_val in options:
                st.session_state[select_key] = pending_val
            elif st.session_state.get(select_key) not in options:
                st.session_state[select_key] = listed_models[0]
            selected_opt = st.selectbox(
                "Model Name",
                options=options,
                key=select_key,
                help="Models listed by the server. Pick one or choose Custom to type manually.",
            )
            if selected_opt == custom_option:
                model_name = st.text_input(
                    "Custom Model Name",
                    value=default_model,
                    key=f"model_name_{backend}",
                    placeholder=default_model,
                ).strip()
            else:
                model_name = selected_opt
        else:
            st.session_state.pop(pending_select_key, None)
            model_name = st.text_input(
                "Model Name",
                value=default_model,
                key=f"model_name_{backend}",
                placeholder=default_model,
                help="Click 'Test Connection & Load Models' below to populate a dropdown of available models.",
            ).strip()

        api_key: str | None = None
        num_ctx: int | None = None
        if is_ollama:
            high_ctx = st.checkbox(
                "Use 16,384 context window",
                value=False,
                key="ollama_high_ctx_checkbox",
                help="Defaults to 4,096 tokens to fit 4 GB VRAM. Turn on only for long reference files.",
            )
            num_ctx = 16384 if high_ctx else 4096
        else:
            api_key_raw = st.text_input(
                "API Key (optional)",
                value="",
                type="password",
                key="lmstudio_api_key_input",
                placeholder="Optional Bearer token",
            ).strip()
            api_key = api_key_raw or None
            st.caption(
                "LM Studio uses the context length loaded on the server "
                "(16,384 recommended for 16 GB VRAM)."
            )

        if st.button("Test Connection & Load Models", use_container_width=True, key="test_conn_btn"):
            if not effective_url:
                st.session_state.pop(discovered_key, None)
                st.session_state.pop(status_key, None)
                st.error("Enter Delvyn's LM Studio Server URL (or set LMSTUDIO_URL).")
            else:
                target_model = model_name or default_model
                status = check_backend_status(
                    backend,
                    effective_url,
                    target_model,
                    api_key=api_key,
                )
                st.session_state[status_key] = {"url": effective_url, "status": status}
                models = status.get("models") or []
                if status["ready"] and models:
                    st.session_state[discovered_key] = {"url": effective_url, "models": models}
                    if st.session_state.get(select_key) != custom_option:
                        matched = next(
                            (m for m in models if m == target_model or m.startswith(f"{target_model}:")),
                            models[0],
                        )
                        st.session_state[pending_select_key] = matched
                else:
                    st.session_state.pop(discovered_key, None)
                st.rerun()

        saved_conn = st.session_state.get(status_key)
        if isinstance(saved_conn, dict) and saved_conn.get("url") == effective_url:
            status = saved_conn["status"]
            models = status.get("models") or []
            current_target = model_name or default_model
            if not status["ready"]:
                st.error(status["message"])
            elif models and any(
                m == current_target or m.startswith(f"{current_target}:") for m in models
            ):
                st.success(
                    f"Connected ({len(models)} model(s) listed): using '{current_target}'."
                )
            elif status["model_loaded"]:
                st.success(f"Connected: {status['message']}")
            else:
                st.warning(f"Server reachable, model not found: {status['message']}")

        st.divider()
        st.header("Output Settings")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.2,
            value=0.4,
            step=0.05,
            key="temperature_slider",
            help=(
                "0.4 is recommended for accurate math and formatting (matches Modelfile). "
                "Higher values add variety but can cause drift on a 4B model."
            ),
        )
        unlimited_tokens = st.checkbox(
            "No output token limit",
            value=False,
            key="unlimited_tokens_checkbox",
            help=(
                "Lets the model finish the answer key without cutting off at "
                "Max output tokens."
            ),
        )
        max_tokens_val = st.number_input(
            "Max output tokens",
            min_value=512,
            max_value=32768,
            value=8192,
            step=512,
            key="max_tokens_input",
            disabled=unlimited_tokens,
            help="Maximum tokens generated per exam.",
        )
        effective_max_tokens = -1 if unlimited_tokens else int(max_tokens_val)
        enable_thinking = st.checkbox(
            "Enable thinking before answering",
            value=not is_ollama,
            key=f"enable_thinking_{backend}",
            help=(
                "Recommended on Remote LM Studio for math and physics accuracy. "
                "Keep off for the fine-tuned local Ollama model."
            ),
        )

    return {
        "backend": backend,
        "base_url": effective_url,
        "model": model_name or default_model,
        "api_key": api_key,
        "num_ctx": num_ctx,
        "temperature": float(temperature),
        "max_tokens": effective_max_tokens,
        "enable_thinking": bool(enable_thinking),
    }


def _extract_uploaded_reference(uploaded_file: Any) -> tuple[str, str | None]:
    """Read and memoize text from an uploaded .txt, .md, .pdf, or .docx file."""
    if uploaded_file is None:
        st.session_state["_ref_file_cache"] = None
        return "", None

    file_bytes = uploaded_file.getvalue()
    sig = (
        uploaded_file.name,
        len(file_bytes),
        hashlib.sha256(file_bytes).hexdigest(),
    )
    cache = st.session_state.get("_ref_file_cache")
    if cache and cache.get("sig") == sig:
        return cache.get("text", ""), cache.get("error")

    try:
        extracted = extract_reference_text(file_bytes, uploaded_file.name)
        err = None
    except Exception as exc:
        extracted = ""
        err = str(exc)

    st.session_state["_ref_file_cache"] = {
        "sig": sig,
        "text": extracted,
        "error": err,
    }
    return extracted, err


def _render_exam_form() -> dict[str, Any]:
    """Render the four-step exam specification form and return form values."""
    with st.container(border=True):
        st.markdown('<h2 class="step-heading">1. Subject &amp; Topic</h2>', unsafe_allow_html=True)
        col_subj, col_topic = st.columns([1, 2])
        with col_subj:
            subject = st.text_input(
                "Subject / Mata Pelajaran (optional)",
                key="subject_input",
                placeholder="e.g., Kecerdasan Buatan, Fisika",
            )
        with col_topic:
            topic = st.text_input(
                "Topic / Topik *",
                key="topic_input",
                placeholder="e.g., Algoritma Pencarian A* dan Heuristik",
            )

        st.markdown(
            '<h2 class="step-heading">2. Reference Material (Optional)</h2>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload reference file (.txt, .md, .pdf, .docx)",
            type=["txt", "md", "pdf", "docx"],
            key="ref_file_input",
            help="Attach notes, a syllabus, or reading material for the questions to use.",
        )
        uploaded_text, upload_error = _extract_uploaded_reference(uploaded_file)

        if upload_error:
            st.error(f"Could not read '{uploaded_file.name}': {upload_error}")
        elif uploaded_file is not None:
            if uploaded_text:
                st.caption(
                    f"Extracted {len(uploaded_text):,} characters from {uploaded_file.name}."
                )
                with st.expander("Preview extracted reference text", expanded=False):
                    preview = uploaded_text[:2500]
                    if len(uploaded_text) > 2500:
                        preview += "\n\n... [truncated in preview; full text will be sent]"
                    st.text(preview)
            else:
                st.warning(
                    f"No selectable text was found in '{uploaded_file.name}'. "
                    "If this is a scanned PDF, paste notes below."
                )

        pasted_text = st.text_area(
            "Or paste reference material (optional)",
            key="pasted_ref_input",
            placeholder="Paste notes, formulas, code snippets, or a reading passage...",
            height=110,
        )
        combined_ref = combine_reference_material(uploaded_text, pasted_text)
        if combined_ref and uploaded_text and pasted_text.strip():
            st.caption(f"Combined reference material: {len(combined_ref):,} characters.")

        st.markdown(
            '<h2 class="step-heading">3. Education Level &amp; Cognitive Profile</h2>',
            unsafe_allow_html=True,
        )
        col_lvl, col_bloom = st.columns(2)
        with col_lvl:
            education_level = st.selectbox(
                "Education Level / Jenjang",
                options=EDUCATION_LEVELS,
                index=EDUCATION_LEVELS.index("Kuliah"),
                key="education_level_select",
            )
            option_count = expected_mcq_option_count(education_level)
            option_range = "A-D" if option_count == 4 else "A-E"
            st.caption(
                f"Multiple choice at {education_level} level uses "
                f"{option_count} options ({option_range})."
            )
        with col_bloom:
            bloom_profile = st.selectbox(
                "Bloom Profile",
                options=_UI_BLOOM_PROFILES,
                index=_UI_BLOOM_PROFILES.index("C1-C5"),
                key="bloom_profile_select",
                help=(
                    "Bloom's Taxonomy (C1-C5) difficulty levels:\n\n"
                    "- **C1 (Remember):** Recall facts, definitions, or rules.\n"
                    "- **C2 (Understand):** Explain ideas or classify concepts without calculation.\n"
                    "- **C3 (Apply):** Solve problems using formulas or procedures.\n"
                    "- **C4 (Analyze):** Compare mechanisms, trace code, or diagnose errors.\n"
                    "- **C5 (Evaluate):** Judge trade-offs, critique claims, or justify a choice.\n\n"
                    "Profiles: C1-C2 (recall), C3-C4 (apply/analyze), "
                    "C1-C4 (standard mix), C4-C5 (analyze/evaluate), C1-C5 (full mix)."
                ),
            )

        col_lang, col_bloom_flag = st.columns(2, vertical_alignment="center")
        with col_lang:
            language = (
                st.segmented_control(
                    "Language",
                    options=["id", "en"],
                    format_func=lambda code: (
                        "Indonesian (id)" if code == "id" else "English (en)"
                    ),
                    default="id",
                    required=True,
                    key="language_select",
                )
                or "id"
            )
        with col_bloom_flag:
            show_bloom_labels = st.checkbox(
                "Show Bloom labels on Student Sheet",
                value=False,
                key="show_bloom_checkbox",
                help="Leave off for student exams. Turn on only to print [C1] to [C5] tags on questions.",
            )

        st.markdown(
            '<h2 class="step-heading">4. Question Format, Count &amp; Instructions</h2>',
            unsafe_allow_html=True,
        )
        question_format = (
            st.segmented_control(
                "Question Format",
                options=list(QUESTION_FORMATS),
                default="Mixed",
                required=True,
                key="question_format_select",
            )
            or "Mixed"
        )
        combo_error, combo_notice = validate_format_bloom_combo(
            question_format, bloom_profile
        )
        if combo_error:
            st.error(combo_error)
        elif combo_notice:
            st.info(combo_notice)

        col_num, col_inst = st.columns([1, 2])
        with col_num:
            num_questions = st.number_input(
                "Number of Questions",
                min_value=1,
                value=4,
                step=1,
                key="num_questions_input",
            )
        with col_inst:
            custom_instructions = st.text_area(
                "Custom Instructions (optional)",
                key="custom_instructions_input",
                placeholder="Optional: e.g., include one code-tracing item and one error-diagnosis question.",
                height=90,
            )

        col_submit, col_hint = st.columns([1, 2], vertical_alignment="center")
        with col_submit:
            submitted = st.button(
                "Generate Exam",
                type="primary",
                disabled=bool(combo_error),
                use_container_width=True,
                key="generate_exam_btn",
            )
        with col_hint:
            st.caption(
                "Creates a student sheet (questions only) and an answer key with "
                "distractor notes and point rubrics."
            )

    return {
        "submitted": submitted,
        "subject": subject,
        "topic": topic,
        "uploaded_file_name": uploaded_file.name if uploaded_file is not None else None,
        "upload_error": upload_error,
        "reference_material": combined_ref,
        "education_level": education_level,
        "bloom_profile": bloom_profile,
        "language": language,
        "show_bloom_labels": bool(show_bloom_labels),
        "question_format": question_format,
        "num_questions": int(num_questions),
        "custom_instructions": custom_instructions,
    }


def _backend_ready_for_generation(
    backend: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
) -> tuple[bool, str | None]:
    status = check_backend_status(backend, base_url, model, api_key=api_key)
    if not status["ready"]:
        hint = (
            f"Start Ollama (`ollama serve`) at {base_url}."
            if backend == "ollama"
            else f"Ensure LM Studio server is running and reachable at {base_url}."
        )
        return False, f"{status['message']} {hint}"

    if not status["model_loaded"]:
        available = ", ".join(status["models"][:6]) if status.get("models") else "none"
        return (
            False,
            f"Model '{model}' is not loaded at {base_url} (found: {available}).",
        )

    return True, None


def _stream_and_store_exam(
    *,
    runtime_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    user_prompt: str,
    topic: str,
    education_level: str,
    bloom_profile: str,
    question_format: str,
    num_questions: int,
    language: str,
    show_bloom_labels: bool,
    status_verb: str,
    enable_thinking_override: bool | None = None,
) -> None:
    """Check backend readiness, stream chat output with live thinking updates, and store result."""
    backend = runtime_cfg["backend"]
    base_url = runtime_cfg["base_url"]
    model = runtime_cfg["model"]
    api_key = runtime_cfg["api_key"]
    num_ctx = runtime_cfg["num_ctx"]
    temperature = runtime_cfg["temperature"]
    max_tokens = runtime_cfg["max_tokens"]
    enable_thinking = (
        runtime_cfg.get("enable_thinking", False)
        if enable_thinking_override is None
        else enable_thinking_override
    )
    backend_label = "Ollama" if backend == "ollama" else "LM Studio"

    ok, err_msg = _backend_ready_for_generation(backend, base_url, model, api_key=api_key)
    if not ok:
        st.error(err_msg or f"{backend_label} backend is not ready.")
        return

    t0 = time.perf_counter()
    raw_output = ""
    stream_holder = st.empty()
    with stream_holder.container():
        with st.status(
            f"{status_verb} via {backend_label} ({model})...",
            expanded=True,
        ) as gen_status:
            state = {"thinking_chars": 0, "last_update": 0, "writing": False}

            def _on_reasoning(piece: str) -> None:
                state["thinking_chars"] += len(piece)
                if (
                    state["last_update"] == 0
                    or state["thinking_chars"] - state["last_update"] >= 250
                ):
                    state["last_update"] = state["thinking_chars"]
                    gen_status.update(
                        label=f"Thinking via {backend_label} ({model})... ({state['thinking_chars']:,} chars)",
                        state="running",
                    )

            def _track_writing(chunks: Iterator[str]) -> Iterator[str]:
                for chunk in chunks:
                    if not state["writing"]:
                        state["writing"] = True
                        gen_status.update(
                            label=f"Writing exam via {backend_label} ({model})...",
                            state="running",
                        )
                    yield chunk

            try:
                if backend == "ollama":
                    raw_iter = stream_ollama_chat(
                        base_url,
                        model,
                        messages,
                        temperature,
                        max_tokens,
                        num_ctx=num_ctx,
                        enable_thinking=enable_thinking,
                        on_reasoning=_on_reasoning,
                    )
                else:
                    raw_iter = stream_openai_chat(
                        base_url,
                        model,
                        messages,
                        temperature,
                        max_tokens,
                        api_key=api_key,
                        enable_thinking=enable_thinking,
                        on_reasoning=_on_reasoning,
                    )
                streamed = st.write_stream(_track_writing(raw_iter))
                raw_output = (
                    streamed
                    if isinstance(streamed, str)
                    else "".join(str(part) for part in streamed)
                )
                elapsed = time.perf_counter() - t0
                gen_status.update(
                    label=f"Completed in {elapsed:.2f}s via {backend_label} ({model})",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                gen_status.update(
                    label=f"{backend_label} request failed",
                    state="error",
                    expanded=True,
                )
                st.error(
                    f"Request failed while streaming from {backend_label}: {exc}. "
                    "Check that the server is running and the model fits in memory."
                )
                return
    stream_holder.empty()

    result = build_and_validate_result(
        user_prompt,
        raw_output,
        elapsed,
        strip_student_bloom_labels=not show_bloom_labels,
    )
    st.session_state["last_exam"] = {
        "result": result,
        "topic": topic,
        "education_level": education_level,
        "bloom_profile": bloom_profile,
        "question_format": question_format,
        "num_questions": num_questions,
        "language": language,
        "show_bloom_labels": bool(show_bloom_labels),
        "backend": backend,
        "model": model,
        "base_url": base_url,
        "saved_paths": None,
    }


def _run_exam_generation(
    *,
    form_data: dict[str, Any],
    runtime_cfg: dict[str, Any],
) -> None:
    """Validate inputs, build prompts, and run exam generation."""
    if form_data["upload_error"]:
        st.error(
            f"Fix or remove the invalid reference file '{form_data['uploaded_file_name']}' "
            f"before generating: {form_data['upload_error']}"
        )
        return

    try:
        full_topic = compose_topic(form_data["subject"], form_data["topic"])
    except ValueError:
        st.error("Topic / Topik is required. Enter an exam topic before generating.")
        return

    combo_error, _ = validate_format_bloom_combo(
        form_data["question_format"], form_data["bloom_profile"]
    )
    if combo_error:
        st.error(combo_error)
        return

    custom_clean = _merge_bloom_format_guidance(
        form_data["custom_instructions"],
        form_data["question_format"],
        form_data["bloom_profile"],
        form_data["language"],
    )
    user_prompt = build_user_prompt(
        topic=full_topic,
        education_level=form_data["education_level"],
        bloom_profile=form_data["bloom_profile"],
        question_formats=form_data["question_format"],
        num_questions=form_data["num_questions"],
        language=form_data["language"],
        reference_material=form_data["reference_material"],
        custom_instructions=custom_clean,
        show_bloom_labels=form_data["show_bloom_labels"],
    )
    messages = [
        {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    _stream_and_store_exam(
        runtime_cfg=runtime_cfg,
        messages=messages,
        user_prompt=user_prompt,
        topic=full_topic,
        education_level=form_data["education_level"],
        bloom_profile=form_data["bloom_profile"],
        question_format=form_data["question_format"],
        num_questions=form_data["num_questions"],
        language=form_data["language"],
        show_bloom_labels=form_data["show_bloom_labels"],
        status_verb="Generating exam",
    )


def _run_exam_audit(*, exam: dict[str, Any], runtime_cfg: dict[str, Any]) -> None:
    """Run Pass-2 math, logic, and Bloom verification on the current exam."""
    result = exam["result"]
    user_prompt = result["user_prompt"]
    draft = result["raw_clean"] or (
        f"<<<STUDENT_SHEET>>>\n{result['student_sheet']}\n<<</STUDENT_SHEET>>>\n"
        f"<<<ANSWER_KEY>>>\n{result['answer_key']}\n<<</ANSWER_KEY>>>"
    )
    _stream_and_store_exam(
        runtime_cfg=runtime_cfg,
        messages=build_audit_messages(user_prompt, draft),
        user_prompt=user_prompt,
        topic=exam["topic"],
        education_level=exam["education_level"],
        bloom_profile=exam["bloom_profile"],
        question_format=exam["question_format"],
        num_questions=exam["num_questions"],
        language=exam["language"],
        show_bloom_labels=bool(exam.get("show_bloom_labels", False)),
        status_verb="Verifying & fixing exam (Pass 2)",
        enable_thinking_override=None if runtime_cfg["backend"] == "ollama" else True,
    )


def _render_student_sheet_tab(exam: dict[str, Any], slug: str) -> None:
    result = exam["result"]
    student_sheet = result["student_sheet"]
    raw_clean = result["raw_clean"]

    if student_sheet:
        with st.container(border=True, key="student_sheet_card"):
            st.markdown(normalize_latex_for_markdown(student_sheet))
    else:
        st.warning(
            "Could not find a complete student sheet block. Check the raw output below "
            "or open Validation & Diagnostics, then try regenerating."
        )
        if raw_clean:
            with st.expander(
                "Raw output (unsplit, may contain answers)",
                expanded=False,
            ):
                st.code(raw_clean, language="markdown")

    download_payload = student_sheet or raw_clean
    st.download_button(
        "Download Student Sheet (.md)",
        data=download_payload,
        file_name=f"{slug}_student.md",
        mime="text/markdown",
        disabled=not bool(download_payload),
        key="download_student_btn",
    )


def _render_answer_key_tab(exam: dict[str, Any], slug: str) -> None:
    result = exam["result"]
    answer_key = result["answer_key"]
    student_sheet = result["student_sheet"]
    raw_clean = result["raw_clean"]

    if answer_key:
        with st.container(border=True, key="answer_key_card"):
            st.markdown(normalize_latex_for_markdown(answer_key))
    else:
        st.warning(
            "Answer key block is missing or cut off. Raise Max output tokens "
            "(or turn on No output token limit), then click Regenerate Exam."
        )

    col_dl, col_save = st.columns(2)
    with col_dl:
        st.download_button(
            "Download Answer Key (.md)",
            data=answer_key,
            file_name=f"{slug}_key.md",
            mime="text/markdown",
            disabled=not bool(answer_key),
            use_container_width=True,
            key="download_key_btn",
        )
    with col_save:
        can_save = bool(answer_key)
        if st.button(
            "Save both to outputs/",
            disabled=not can_save,
            use_container_width=True,
            key="save_outputs_btn",
        ):
            try:
                stu_path, key_path = save_exam_outputs(
                    exam["topic"],
                    student_sheet or raw_clean,
                    answer_key,
                )
                exam["saved_paths"] = (str(stu_path), str(key_path))
            except Exception as exc:
                st.error(f"Failed to save files to outputs/: {exc}")
        if not can_save:
            st.caption(
                "Save disabled because the answer key is empty. Raise Max output tokens or regenerate the exam first."
            )

    saved_paths = exam.get("saved_paths")
    if saved_paths:
        st.success(f"Saved student sheet to `{saved_paths[0]}` and answer key to `{saved_paths[1]}`.")


def _render_diagnostics_tab(exam: dict[str, Any]) -> None:
    result = exam["result"]
    errors: list[str] = result["errors"]
    warnings: list[str] = result["warnings"]
    stats: dict[str, Any] = result["stats"]

    if not errors and not warnings and result["student_sheet"] and result["answer_key"]:
        st.success(
            "All checks passed (0 errors, 0 warnings): sections, option counts, "
            "answer isolation, and rationales are valid."
        )
    elif not errors:
        st.warning(
            f"Passed with {len(warnings)} warning(s) and 0 errors. "
            "Review the warnings below before using this exam."
        )
    else:
        st.error(
            f"Found {len(errors)} error(s) and {len(warnings)} warning(s). "
            "Click Regenerate Exam or raise Max output tokens if the output was cut off."
        )

    if st.button("Regenerate Exam", key="regenerate_exam_btn"):
        st.session_state["_trigger_regenerate"] = True
        st.rerun()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("MCQ", stats.get("mcq_count", 0))
    col2.metric("Complex MCQ", stats.get("complex_mcq_count", 0))
    col3.metric("Essay / Case", stats.get("essay_count", 0))
    col4.metric(
        "Chars (Student / Key)",
        f"{len(result['student_sheet']):,} / {len(result['answer_key']):,}",
    )
    col5.metric("Generation Time", f"{result['elapsed_seconds']:.2f}s")

    key_letters: list[str] = stats.get("key_letters") or []
    if key_letters:
        counts = Counter(key_letters)
        summary = ", ".join(f"{letter}: {counts[letter]}" for letter in sorted(counts))
        st.caption(
            f"Key letter sequence: {' '.join(key_letters)} | Balance: {summary}"
        )
    else:
        st.caption("Key balance: no standard MCQ answer letters found.")

    st.subheader("Errors")
    if errors:
        for err in errors:
            st.error(err)
    else:
        st.caption("No validation errors.")

    st.subheader("Warnings")
    if warnings:
        for warn in warnings:
            st.warning(warn)
    else:
        st.caption("No validation warnings.")

    with st.expander("Prompt sent to model", expanded=False):
        st.code(result["user_prompt"], language="markdown")

    with st.expander("Cleaned raw output", expanded=False):
        st.code(result["raw_clean"], language="markdown")


def _render_output_workspace() -> None:
    exam = st.session_state.get("last_exam")
    if not exam:
        st.info(
            "No exam yet. Enter a topic above and click Generate Exam."
        )
        return

    st.markdown(
        (
            '<div class="exam-sheet-meta">'
            f"<span><strong>Topic:</strong> {html.escape(str(exam['topic']))}</span>"
            f"<span><strong>Level:</strong> {html.escape(str(exam['education_level']))}</span>"
            f"<span><strong>Format:</strong> {html.escape(str(exam['question_format']))} "
            f"({int(exam['num_questions'])} item(s))</span>"
            f"<span><strong>Bloom:</strong> {html.escape(str(exam['bloom_profile']))}</span>"
            f"<span><strong>Runtime:</strong> {html.escape(str(exam['backend']))} / "
            f"{html.escape(str(exam['model']))}</span>"
            f"<span><strong>Time:</strong> {exam['result']['elapsed_seconds']:.2f}s</span>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    col_verify, col_verify_hint = st.columns([1, 2], vertical_alignment="center")
    with col_verify:
        if st.button(
            "Verify & Fix Exam (Pass 2)",
            disabled=not (exam["result"]["student_sheet"] or exam["result"]["raw_clean"]),
            use_container_width=True,
            key="verify_exam_btn",
        ):
            st.session_state["_trigger_verify"] = True
            st.rerun()
    with col_verify_hint:
        st.caption(
            "Optional Pass 2: asks the model to re-solve math, check inequalities, and verify Bloom tags."
        )

    slug = _safe_filename_slug(exam["topic"])
    tab_student, tab_key, tab_diag = st.tabs(
        [
            "Student Exam Sheet",
            "Answer Key & Rationale",
            "Validation & Diagnostics",
        ]
    )

    with tab_student:
        _render_student_sheet_tab(exam, slug)
    with tab_key:
        _render_answer_key_tab(exam, slug)
    with tab_diag:
        _render_diagnostics_tab(exam)


def main() -> None:
    """Entry point for the Qwen3.5-4B Exam Generator Streamlit app."""
    st.set_page_config(
        page_title="Exam Generator | Qwen3.5-4B",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(_EDITORIAL_CSS)
    _init_session_state()

    st.markdown(
        '<div class="exam-header">'
        "<h1>Exam Generator</h1>"
        '<p class="exam-subtitle">'
        "Generate Indonesian or English exams locally with a separate student sheet, "
        "answer key, and format checks."
        "</p></div>",
        unsafe_allow_html=True,
    )

    runtime_cfg = _render_sidebar()
    form_data = _render_exam_form()

    regenerate_requested = bool(st.session_state.pop("_trigger_regenerate", False))
    verify_requested = bool(st.session_state.pop("_trigger_verify", False))
    if form_data["submitted"] or regenerate_requested:
        _run_exam_generation(
            form_data=form_data,
            runtime_cfg=runtime_cfg,
        )
    elif verify_requested and st.session_state.get("last_exam"):
        _run_exam_audit(
            exam=st.session_state["last_exam"],
            runtime_cfg=runtime_cfg,
        )

    _render_output_workspace()


if __name__ == "__main__":
    main()
