"""Unit and AppTest smoke tests for exam_service.py and app.py."""

from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import exam_service  # noqa: E402


class _FakeResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def read(self) -> bytes:
        return b"".join(self._lines)

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestStreamOllamaChat(unittest.TestCase):
    def test_stream_ollama_chat_16384_fallback_floor(self) -> None:
        captured_payloads: list[dict] = []

        def fake_urlopen(req, timeout=600.0):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse(
                [
                    json.dumps({"message": {"content": "Hello "}, "done": False}).encode("utf-8") + b"\n",
                    json.dumps({"message": {"content": "world"}, "done": True}).encode("utf-8") + b"\n",
                ]
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            chunks = list(
                exam_service.stream_ollama_chat(
                    base_url="http://localhost:11434",
                    model="qwen-exam",
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.3,
                    max_tokens=2048,
                )
            )

        self.assertEqual("".join(chunks), "Hello world")
        self.assertEqual(len(captured_payloads), 1)
        self.assertEqual(captured_payloads[0]["options"]["num_ctx"], 16384)
        self.assertEqual(captured_payloads[0]["options"]["num_predict"], 2048)
        self.assertFalse(captured_payloads[0]["think"])

    def test_stream_ollama_chat_explicit_num_ctx_4096(self) -> None:
        captured_payloads: list[dict] = []

        def fake_urlopen(req, timeout=600.0):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse(
                [
                    json.dumps({"message": {"content": "ok"}, "done": True}).encode("utf-8") + b"\n",
                ]
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            chunks = list(
                exam_service.stream_ollama_chat(
                    base_url="http://localhost:11434",
                    model="qwen-exam",
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.3,
                    max_tokens=2048,
                    num_ctx=4096,
                )
            )

        self.assertEqual("".join(chunks), "ok")
        self.assertEqual(captured_payloads[0]["options"]["num_ctx"], 4096)


class TestStreamOpenAIChat(unittest.TestCase):
    def test_sse_streaming_think_stripping_and_auth_header(self) -> None:
        captured_headers: list[dict[str, str]] = []
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"<thi"}}]}\n',
            b"\n",
            b'data: {"choices":[{"delta":{"content":"nk>secret</think><<<STUDENT_SHEET>>>\\nQ1"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"\\n<<<ANSWER_KEY>>>\\n1. A"}}]}\n',
            b"data: [DONE]\n",
        ]

        def fake_urlopen(req, timeout=600.0):
            captured_headers.append({k.lower(): v for k, v in req.header_items()})
            return _FakeResponse(sse_lines)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            chunks = list(
                exam_service.stream_openai_chat(
                    base_url="http://localhost:1234",
                    model="qwen3.5-4b",
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.3,
                    max_tokens=2048,
                    api_key="sk-test-key",
                )
            )

        out = "".join(chunks)
        self.assertEqual(out, "<<<STUDENT_SHEET>>>\nQ1\n<<<ANSWER_KEY>>>\n1. A")
        self.assertNotIn("secret", out)
        self.assertEqual(captured_headers[0].get("authorization"), "Bearer sk-test-key")

    def test_chat_template_kwargs_400_and_422_fallback(self) -> None:
        for status_code in (400, 422):
            with self.subTest(status_code=status_code):
                seen_payloads: list[dict] = []

                def fake_urlopen(req, timeout=600.0, code=status_code):
                    payload = json.loads(req.data.decode("utf-8"))
                    seen_payloads.append(payload)
                    if "chat_template_kwargs" in payload:
                        raise urllib.error.HTTPError(
                            req.full_url, code, "Bad Request", hdrs=None, fp=io.BytesIO(b"unsupported")
                        )
                    return _FakeResponse(
                        [
                            b'data: {"choices":[{"delta":{"content":"fallback ok"}}]}\n',
                            b"data: [DONE]\n",
                        ]
                    )

                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    chunks = list(
                        exam_service.stream_openai_chat(
                            base_url="http://localhost:1234",
                            model="qwen3.5-4b",
                            messages=[{"role": "user", "content": "hi"}],
                            temperature=0.3,
                            max_tokens=1024,
                        )
                    )

                self.assertEqual("".join(chunks), "fallback ok")
                self.assertEqual(len(seen_payloads), 2)
                self.assertIn("chat_template_kwargs", seen_payloads[0])
                self.assertNotIn("chat_template_kwargs", seen_payloads[1])


class TestNormalizeLatexForMarkdown(unittest.TestCase):
    def test_converts_delimiters_and_preserves_code_and_currency(self) -> None:
        raw = (
            r"Inline \(x^2 + 1\) and block:\n"
            r"\[\int_0^1 x\,dx = \frac{1}{2}\]"
            "\n"
            r"Code inline: `\(a + b\)` and fenced:"
            "\n```python\n"
            r'expr = r"\[y = mx + b\]"'
            "\n```\n"
            r"Price is \$50 and \$100."
        )
        normalized = exam_service.normalize_latex_for_markdown(raw)
        self.assertIn("$x^2 + 1$", normalized)
        self.assertIn("$$\\int_0^1 x\\,dx = \\frac{1}{2}$$", normalized)
        self.assertIn("`\\(a + b\\)`", normalized)
        self.assertIn('expr = r"\\[y = mx + b\\]"', normalized)
        self.assertIn(r"\$50", normalized)
        self.assertIn(r"\$100", normalized)


class TestAppSmoke(unittest.TestCase):
    def test_sidebar_runtime_switch_context_toggle_and_empty_answer_key_guard(self) -> None:
        from streamlit.testing.v1 import AppTest

        with mock.patch(
            "exam_service.check_backend_status",
            return_value={
                "ok": True,
                "url": "http://localhost:11434",
                "models": ["qwen-exam"],
                "model_available": True,
                "error": None,
            },
        ):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
            at.run()
            self.assertFalse(at.exception)

            # Default runtime is Local Ollama with 4096 context (checkbox off)
            self.assertEqual(at.sidebar.radio[0].value, "Local Ollama (My Laptop)")
            self.assertFalse(at.sidebar.checkbox[0].value)

            # Toggle 16384 context on
            at.sidebar.checkbox[0].set_value(True).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.sidebar.checkbox[0].value)

            # Switch to Remote LM Studio
            at.sidebar.radio[0].set_value("Remote LM Studio (Delvyn's PC)").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.sidebar.radio[0].value, "Remote LM Studio (Delvyn's PC)")

            # Empty answer_key save guard: button should be disabled when answer_key is empty
            at.session_state["last_exam"] = {
                "result": {
                    "student_sheet": "Q1",
                    "answer_key": "",
                    "raw": "Q1",
                    "raw_clean": "Q1",
                    "used_fallback": False,
                    "errors": [],
                    "warnings": [],
                    "stats": {
                        "mcq_count": 1,
                        "complex_mcq_count": 0,
                        "essay_count": 0,
                        "key_letters": [],
                    },
                    "user_prompt": "Buat 1 soal",
                    "elapsed_seconds": 1.0,
                },
                "slug": "test_slug",
                "topic": "Algebra",
                "education_level": "SMA",
                "question_format": "Multiple Choice",
                "num_questions": 1,
                "bloom_profile": "Balanced",
                "backend": "ollama",
                "model": "qwen-exam",
                "language": "EN",
                "elapsed": 1.0,
            }
            at.run()
            self.assertFalse(at.exception)
            save_buttons = [b for b in at.button if b.label == "Save both to outputs/"]
            self.assertEqual(len(save_buttons), 1)
            self.assertTrue(save_buttons[0].disabled)

    def test_c5_c6_format_bloom_guard_and_ui_blocking(self) -> None:
        from streamlit.testing.v1 import AppTest
        import app as app_mod

        err, notice = app_mod.validate_format_bloom_combo("MCQ", "C5-C6")
        self.assertIsNotNone(err)
        self.assertIsNone(notice)

        err_mix, notice_mix = app_mod.validate_format_bloom_combo("Mixed", "C5-C6")
        self.assertIsNone(err_mix)
        self.assertIsNone(notice_mix)

        err_cap, notice_cap = app_mod.validate_format_bloom_combo("MCQ", "C1-C6")
        self.assertIsNone(err_cap)
        self.assertIsNotNone(notice_cap)

        guided = app_mod._merge_bloom_format_guidance(None, "MCQ", "C1-C6", "id")
        self.assertIsNotNone(guided)
        self.assertIn("C4-C5", guided)

        with mock.patch(
            "exam_service.check_backend_status",
            return_value={
                "ready": True,
                "url": "http://localhost:11434",
                "models": ["qwen3.5-exam"],
                "model_loaded": True,
                "message": "ok",
            },
        ):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
            at.run()
            self.assertFalse(at.exception)

            at.selectbox(key="bloom_profile_select").set_value("C5-C6")
            at.segmented_control(key="question_format_select").set_value("MCQ").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("C5-C6" in e.value for e in at.error))
            gen_btns = [b for b in at.button if b.label == "Generate Exam"]
            self.assertEqual(len(gen_btns), 1)
            self.assertTrue(gen_btns[0].disabled)

            at.segmented_control(key="question_format_select").set_value("Mixed").run()
            self.assertFalse(at.exception)
            gen_btns = [b for b in at.button if b.label == "Generate Exam"]
            self.assertFalse(gen_btns[0].disabled)

    def test_lmstudio_url_env_defaults_and_port_normalization(self) -> None:
        import os
        import app as app_mod

        self.assertEqual(app_mod._normalize_lmstudio_url("100.116.233.47", "1234"), "http://100.116.233.47:1234")
        self.assertEqual(app_mod._normalize_lmstudio_url("http://100.116.233.47:8080/v1", "1234"), "http://100.116.233.47:8080/v1")
        self.assertEqual(app_mod._normalize_lmstudio_url("http://100.116.233.47", ""), "http://100.116.233.47")
        self.assertEqual(app_mod._normalize_lmstudio_url("", "1234"), "")

        with mock.patch.dict(os.environ, {"LMSTUDIO_HOST": "100.116.233.47", "LMSTUDIO_PORT": "1234"}, clear=False):
            with mock.patch.object(app_mod, "DEFAULT_OPENAI_URL", ""):
                self.assertEqual(app_mod._default_lmstudio_url(), "http://100.116.233.47:1234")

        status = exam_service.check_backend_status("openai", "", "qwen3.5-4b")
        self.assertFalse(status["ready"])
        self.assertIn("empty", status["message"].lower())


class TestExamServiceHelpers(unittest.TestCase):
    def test_check_backend_status_ollama_and_openai(self) -> None:
        # Ollama ready
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse([json.dumps({"models": [{"name": "qwen-exam:latest"}]}).encode("utf-8")]),
        ):
            status = exam_service.check_backend_status("ollama", "http://localhost:11434", "qwen-exam")
        self.assertTrue(status["ready"])
        self.assertTrue(status["model_loaded"])

        # OpenAI/LM Studio missing model
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse([json.dumps({"data": [{"id": "other-model"}]}).encode("utf-8")]),
        ):
            status_missing = exam_service.check_backend_status("openai", "http://localhost:1234", "qwen3.5-4b")
        self.assertTrue(status_missing["ready"])
        self.assertFalse(status_missing["model_loaded"])

        # Connection error
        with mock.patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            status_err = exam_service.check_backend_status("ollama", "http://localhost:11434", "qwen-exam")
        self.assertFalse(status_err["ready"])
        self.assertTrue(status_err["message"])

    def test_extract_reference_text_formats_and_errors(self) -> None:
        self.assertEqual(exam_service.extract_reference_text(b"hello\nworld", "notes.txt"), "hello\nworld")
        self.assertEqual(exam_service.extract_reference_text(b"# Heading", "notes.md"), "# Heading")
        with self.assertRaises(ValueError):
            exam_service.extract_reference_text(b"123", "bad.exe")

        # .docx via zipfile XML
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>DocxText</w:t></w:r></w:p></w:body></w:document>',
            )
        self.assertEqual(exam_service.extract_reference_text(buf.getvalue(), "doc.docx"), "DocxText")

        # .pdf via mocked pypdf.PdfReader
        fake_page = mock.MagicMock()
        fake_page.extract_text.return_value = "PdfPage1"
        fake_reader = mock.MagicMock()
        fake_reader.pages = [fake_page]
        with mock.patch("pypdf.PdfReader", return_value=fake_reader):
            self.assertEqual(exam_service.extract_reference_text(b"%PDF-1.4", "doc.pdf"), "PdfPage1")

    def test_combine_reference_material_and_compose_topic(self) -> None:
        combined = exam_service.combine_reference_material("from file", "pasted")
        self.assertIn("pasted", combined)
        self.assertIn("from file", combined)
        self.assertEqual(exam_service.compose_topic("Calculus", "Integration"), "Calculus - Integration")
        self.assertEqual(exam_service.compose_topic("", "Integration"), "Integration")

    def test_build_and_validate_result_and_save_exam_outputs(self) -> None:
        import tempfile

        user_prompt = (
            "Education Level: SMA\n"
            "Question Format: Multiple Choice\n"
            "Number of Questions: 1\n"
            "Topic: Math\n"
        )
        raw = (
            "<think>hidden</think>"
            "<<<STUDENT_SHEET>>>\n"
            "1. What is 1+1?\nA. 1\nB. 2\nC. 3\nD. 4\nE. 5\n"
            "<<</STUDENT_SHEET>>>\n"
            "<<<ANSWER_KEY>>>\n"
            "1. B (C1)\n"
            "Rationale: 1+1 equals 2; distractor A undercounts and C-E overcount.\n"
            "<<</ANSWER_KEY>>>\n"
        )
        res = exam_service.build_and_validate_result(
            user_prompt=user_prompt,
            raw_output=raw,
            elapsed_seconds=1.2,
        )
        self.assertEqual(res["errors"], [])
        self.assertIn("What is 1+1?", res["student_sheet"])
        self.assertIn("1. B", res["answer_key"])
        self.assertNotIn("hidden", res["raw_clean"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            s1, k1 = exam_service.save_exam_outputs("Math", res["student_sheet"], res["answer_key"], out_dir=out_dir)
            s2, k2 = exam_service.save_exam_outputs("Math", res["student_sheet"], res["answer_key"], out_dir=out_dir)
            self.assertTrue(s1.exists() and k1.exists())
            self.assertTrue(s2.exists() and k2.exists())
            self.assertIn("_2_", s2.name)
            self.assertIn("_2_", k2.name)


if __name__ == "__main__":
    unittest.main()
