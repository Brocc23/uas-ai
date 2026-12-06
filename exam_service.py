"""Backend service layer for the Qwen3.5-2B Exam Generator Streamlit GUI.

Reuses canonical schema, validation, and HTTP helpers from ``schema.py``,
``validate_dataset.py``, and ``local_runner.py``.
"""

from __future__ import annotations

import io
import json
import os
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Iterator

from local_runner import (
    _generate_openai,
    _http_json,
    _normalize_openai_v1,
    _slugify,
)
from schema import CANONICAL_SYSTEM_PROMPT, parse_exam_output
from validate_dataset import validate_record

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5-exam")
DEFAULT_OPENAI_URL = (
    os.environ.get("LMSTUDIO_URL") or os.environ.get("OPENAI_BASE_URL") or ""
)
DEFAULT_OPENAI_MODEL = os.environ.get("LMSTUDIO_MODEL", "qwen3.5-4b")

_SUPPORTED_TEXT_EXTS = {".txt", ".md", ".markdown"}
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_OPEN_PREFIX = "<think>"
_THINK_CLOSE_PREFIX = "</think>"


def _model_matches(candidate: str, target: str, *, allow_bare_prefix: bool) -> bool:
    if not candidate or not target:
        return False
    if candidate == target or candidate.startswith(f"{target}:"):
        return True
    if allow_bare_prefix:
        return candidate.startswith(target)
    return False


def check_backend_status(
    backend: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Probe Ollama or an OpenAI-compatible server without raising exceptions.

    Returns a dict with keys: ``ready``, ``model_loaded``, ``models``,
    ``message``, and ``url``.
    """
    backend_norm = (backend or "").strip().lower()
    target = (model or "").strip()

    if backend_norm not in {"ollama", "openai"}:
        return {
            "ready": False,
            "model_loaded": False,
            "models": [],
            "message": f"Unsupported backend: {backend!r}. Expected 'ollama' or 'openai'.",
            "url": base_url,
        }

    default_url = DEFAULT_OLLAMA_URL if backend_norm == "ollama" else DEFAULT_OPENAI_URL
    raw_base = (base_url or "").strip() or default_url
    if not raw_base:
        return {
            "ready": False,
            "model_loaded": False,
            "models": [],
            "message": "Server URL is empty. Enter a server URL or set LMSTUDIO_URL.",
            "url": "",
        }

    if backend_norm == "ollama":
        probe_url = f"{raw_base.rstrip('/')}/api/tags"
    else:
        probe_url = f"{_normalize_openai_v1(raw_base)}/models"

    try:
        data = _http_json(
            probe_url,
            timeout=10.0,
            api_key=api_key if backend_norm == "openai" else None,
        )
        if not isinstance(data, dict):
            raise ValueError("Unexpected JSON response shape from server.")
    except Exception as exc:
        return {
            "ready": False,
            "model_loaded": False,
            "models": [],
            "message": f"Cannot reach {backend_norm} at {probe_url}: {exc}",
            "url": probe_url,
        }

    if backend_norm == "ollama":
        entries = data.get("models", [])
        models = [
            str(item["name"])
            for item in entries
            if isinstance(item, dict) and item.get("name")
        ]
        model_loaded = any(
            _model_matches(m, target, allow_bare_prefix=False) for m in models
        )
    else:
        entries = data.get("data", [])
        models = [
            str(item["id"])
            for item in entries
            if isinstance(item, dict) and item.get("id")
        ]
        model_loaded = any(
            _model_matches(m, target, allow_bare_prefix=True) for m in models
        )

    if not target:
        msg = f"{backend_norm} ready at {probe_url} ({len(models)} model(s) listed; no target model specified)."
    elif model_loaded:
        msg = f"{backend_norm} ready at {probe_url}: model '{target}' is loaded."
    else:
        msg = (
            f"{backend_norm} reachable at {probe_url}, but model '{target}' was not found "
            f"({len(models)} model(s) listed)."
        )

    return {
        "ready": True,
        "model_loaded": model_loaded,
        "models": models,
        "message": msg,
        "url": probe_url,
    }


_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_paragraph_text(p_elem: ET.Element) -> str:
    parts: list[str] = []
    for elem in p_elem.iter():
        if elem.tag == f"{_W_NS}t" and elem.text:
            parts.append(elem.text)
        elif elem.tag == f"{_W_NS}tab":
            parts.append("\t")
        elif elem.tag in (f"{_W_NS}br", f"{_W_NS}cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _extract_docx_text(file_bytes: bytes, filename: str) -> str:
    """Extract paragraph and table text from a Word .docx file using stdlib zip/XML."""
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
            xml_bytes = archive.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError(f"Failed to read DOCX '{filename}': {exc}") from exc

    lines: list[str] = []
    body = root.find(f"{_W_NS}body")
    if body is None:
        for p_elem in root.iter(f"{_W_NS}p"):
            text = _docx_paragraph_text(p_elem)
            if text:
                lines.append(text)
        return "\n".join(lines).strip()

    for child in body:
        if child.tag == f"{_W_NS}p":
            text = _docx_paragraph_text(child)
            if text:
                lines.append(text)
        elif child.tag == f"{_W_NS}tbl":
            for row in child.findall(f"{_W_NS}tr"):
                cells: list[str] = []
                for cell in row.findall(f"{_W_NS}tc"):
                    cell_parts = [
                        _docx_paragraph_text(p)
                        for p in cell.findall(f".//{_W_NS}p")
                    ]
                    cell_text = " ".join(part for part in cell_parts if part)
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    lines.append(" | ".join(cells))

    return "\n".join(lines).strip()


def extract_reference_text(file_bytes: bytes, filename: str) -> str:
    """Extract clean text from uploaded ``.txt``, ``.md``, ``.pdf``, or ``.docx`` bytes."""
    if not file_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    ext = Path(filename or "").suffix.lower()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "pypdf is required to read .pdf reference files (pip install pypdf)."
            ) from exc

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        except Exception as exc:
            raise ValueError(f"Failed to read PDF '{filename}': {exc}") from exc

    if ext == ".docx":
        return _extract_docx_text(file_bytes, filename)

    if ext == ".doc":
        raise ValueError(
            "Legacy binary .doc files are not supported; please save as .docx or .pdf."
        )

    if ext not in _SUPPORTED_TEXT_EXTS:
        raise ValueError(
            f"Unsupported reference file type '{ext or '(none)'}'. "
            "Supported formats: .txt, .md, .pdf, .docx."
        )

    if file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return file_bytes.decode("utf-16").strip()

    if b"\x00" in file_bytes:
        raise ValueError(f"File '{filename}' appears to be binary, not plain text.")

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return file_bytes.decode(encoding).strip()
        except UnicodeDecodeError:
            continue

    return file_bytes.decode("utf-8", errors="replace").strip()


def combine_reference_material(
    uploaded_text: str | None,
    pasted_text: str | None,
) -> str | None:
    """Merge non-empty uploaded and pasted reference material, or return None."""
    parts = [
        text.strip()
        for text in (uploaded_text, pasted_text)
        if text and text.strip()
    ]
    if not parts:
        return None
    return "\n\n".join(parts)


def compose_topic(subject: str, topic: str) -> str:
    """Combine optional subject and required topic without duplicating subject."""
    topic_clean = (topic or "").strip()
    if not topic_clean:
        raise ValueError("Topic must not be empty.")

    subject_clean = (subject or "").strip()
    if not subject_clean:
        return topic_clean

    # Word-boundary check prevents false positives like "AI" inside "Explainability".
    if re.search(rf"(?i)(?<!\w){re.escape(subject_clean)}(?!\w)", topic_clean):
        return topic_clean
    return f"{subject_clean} - {topic_clean}"


def _partial_think_prefix_index(buf: str) -> int | None:
    """Return index of trailing partial '<think>' or '</think>' prefix, if any."""
    last_lt = buf.rfind("<")
    if last_lt == -1 or len(buf) - last_lt >= len(_THINK_CLOSE_PREFIX):
        return None
    tail = buf[last_lt:].lower()
    if _THINK_OPEN_PREFIX.startswith(tail) or _THINK_CLOSE_PREFIX.startswith(tail):
        return last_lt
    return None


def _iter_strip_think(raw_chunks: Iterator[str]) -> Iterator[str]:
    """Yield text chunks while stripping <think>...</think> across chunk boundaries."""
    buf = ""
    in_think = False
    emitted = False

    def emit(text: str) -> str | None:
        nonlocal emitted
        out = text if emitted else text.lstrip()
        if out:
            emitted = True
            return out
        return None

    for piece in raw_chunks:
        if not piece:
            continue
        buf += piece
        while buf:
            if in_think:
                close_m = _THINK_CLOSE_RE.search(buf)
                if close_m:
                    buf = buf[close_m.end() :]
                    if not emitted:
                        buf = buf.lstrip()
                    in_think = False
                    continue
                # Keep just enough trailing chars in case '</think>' spans chunks.
                keep = len(_THINK_CLOSE_PREFIX) - 1
                if len(buf) > keep:
                    buf = buf[-keep:]
                break

            tag_m = _THINK_TAG_RE.search(buf)
            if tag_m:
                before = buf[: tag_m.start()]
                if before:
                    cleaned = emit(before)
                    if cleaned:
                        yield cleaned
                buf = buf[tag_m.end() :]
                if tag_m.group(0).lower() == _THINK_OPEN_PREFIX:
                    in_think = True
                elif not emitted:
                    buf = buf.lstrip()
                continue

            split_idx = _partial_think_prefix_index(buf)
            if split_idx is not None:
                before = buf[:split_idx]
                if before:
                    cleaned = emit(before)
                    if cleaned:
                        yield cleaned
                buf = buf[split_idx:]
                break

            cleaned = emit(buf)
            buf = ""
            if cleaned:
                yield cleaned
            break

    if not in_think and buf:
        cleaned = emit(buf)
        if cleaned:
            yield cleaned


def stream_ollama_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None,
    num_ctx: int | None = None,
) -> Iterator[str]:
    """Stream cleaned chat chunks from Ollama /api/chat with thinking disabled."""
    raw_base = (base_url or "").strip() or DEFAULT_OLLAMA_URL
    url = f"{raw_base.rstrip('/')}/api/chat"
    if max_tokens is None or max_tokens <= 0:
        num_predict = -1
        effective_num_ctx = num_ctx if num_ctx is not None else 16384
    else:
        num_predict = int(max_tokens)
        effective_num_ctx = (
            num_ctx if num_ctx is not None else max(16384, min(32768, num_predict + 4096))
        )
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": {
            "temperature": temperature,
            "top_p": 0.85,
            "top_k": 20,
            "repeat_penalty": 1.05,
            "num_ctx": effective_num_ctx,
            "num_predict": num_predict,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    def raw_stream() -> Iterator[str]:
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise RuntimeError(f"Ollama error: {obj['error']}")
                piece = obj.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if obj.get("done"):
                    break

    yield from _iter_strip_think(raw_stream())


def stream_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None,
    api_key: str | None = None,
) -> Iterator[str]:
    """Stream cleaned chat chunks from an OpenAI-compatible /v1/chat/completions endpoint."""
    raw_base = (base_url or "").strip() or DEFAULT_OPENAI_URL
    if not raw_base:
        raise ValueError("Server URL is required (pass base_url or set LMSTUDIO_URL).")
    url = f"{_normalize_openai_v1(raw_base)}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stop": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = int(max_tokens)

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _open_stream(body: dict[str, Any]):
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=600.0)

    def raw_stream() -> Iterator[str]:
        try:
            resp = _open_stream(payload)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422):
                fallback_payload = dict(payload)
                fallback_payload.pop("chat_template_kwargs", None)
                resp = _open_stream(fallback_payload)
            else:
                raise

        with resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    yield piece

    yield from _iter_strip_think(raw_stream())


def generate_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    api_key: str | None = None,
) -> str:
    """Generate a response from an OpenAI-compatible server via local_runner."""
    raw_base = (base_url or "").strip() or DEFAULT_OPENAI_URL
    if not raw_base:
        raise ValueError("Server URL is required (pass base_url or set LMSTUDIO_URL).")
    return _generate_openai(
        raw_base, model, messages, temperature, max_tokens, api_key=api_key
    )


def build_and_validate_result(
    user_prompt: str,
    raw_output: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Parse model output into sections, normalize LaTeX, and run canonical dataset validation."""
    parsed = parse_exam_output(raw_output)
    student_sheet = normalize_latex_for_markdown(parsed["student_sheet"])
    answer_key = normalize_latex_for_markdown(parsed["answer_key"])
    raw_clean = normalize_latex_for_markdown(parsed["raw_clean"])
    record = {
        "messages": [
            {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": raw_clean},
        ]
    }
    errors, warnings, stats = validate_record(record, idx=0)
    return {
        "student_sheet": student_sheet,
        "answer_key": answer_key,
        "raw_clean": raw_clean,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
        "elapsed_seconds": float(elapsed_seconds),
        "user_prompt": user_prompt,
    }


def save_exam_outputs(
    topic: str,
    student_sheet: str,
    answer_key: str,
    out_dir: str | Path = "outputs",
) -> tuple[Path, Path]:
    """Save student sheet and answer key as UTF-8 Markdown files without overwriting.

    Uses ``local_runner._slugify(topic)`` for base filenames
    (``<slug>_student.md`` and ``<slug>_key.md``) and appends an incrementing
    numeric suffix (``<slug>_2_student.md``, ...) if either target already exists.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slug = _slugify(topic)

    stu_path = out_path / f"{slug}_student.md"
    key_path = out_path / f"{slug}_key.md"
    counter = 2
    while stu_path.exists() or key_path.exists():
        stu_path = out_path / f"{slug}_{counter}_student.md"
        key_path = out_path / f"{slug}_{counter}_key.md"
        counter += 1

    stu_path.write_text(student_sheet or "", encoding="utf-8")
    key_path.write_text(answer_key or "", encoding="utf-8")
    return stu_path, key_path


_CODE_SEGMENT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_BLOCK_LATEX_RE = re.compile(r"\\\[([\s\S]*?)\\\]")
_INLINE_LATEX_RE = re.compile(r"\\\((.+?)\\\)")


def normalize_latex_for_markdown(text: str) -> str:
    """Convert \\(...\\) and \\[...\\] delimiters to $...$ and $$...$$ outside code blocks."""
    if not text:
        return text
    parts = _CODE_SEGMENT_RE.split(text)
    for idx in range(0, len(parts), 2):
        segment = parts[idx]
        segment = _BLOCK_LATEX_RE.sub(lambda m: f"$${m.group(1)}$$", segment)
        segment = _INLINE_LATEX_RE.sub(lambda m: f"${m.group(1)}$", segment)
        parts[idx] = segment
    return "".join(parts)


__all__ = [
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_OPENAI_URL",
    "build_and_validate_result",
    "check_backend_status",
    "combine_reference_material",
    "compose_topic",
    "extract_reference_text",
    "generate_openai_chat",
    "normalize_latex_for_markdown",
    "save_exam_outputs",
    "stream_ollama_chat",
    "stream_openai_chat",
]
