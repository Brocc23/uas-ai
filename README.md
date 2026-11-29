# Qwen3.5-4B Exam Generator Distillation Pipeline

End-to-end distillation pipeline for fine-tuning **Qwen3.5-4B** (`unsloth/Qwen3.5-4B`) into a specialized bilingual (Indonesian & English) exam generator following `.agents/skills/exam-generator/SKILL.md`, with Markdown LaTeX math formatting (`$...$` inline, `$$...$$` display).

The distilled model produces two tagged sections per request:
- `<<<STUDENT_SHEET>>>` ... `<<</STUDENT_SHEET>>>`: clean header, instructions, and numbered questions (4 options `A`–`D` for SD/SMP; 5 options `A`–`E` for SMA/SMK/Kuliah/University).
- `<<<ANSWER_KEY>>>` ... `<<</ANSWER_KEY>>>`: solved-from-scratch answer key, misconception-based distractor rationales, and point-breakdown rubrics for essays/case studies.

---

## Project Structure

```text
.
├── .agents/skills/exam-generator/SKILL.md  # Exam design specification
├── data_batches/                           # 13 stratified JSONL shards (12 records each)
├── schema.py                               # Canonical system prompt, prompt builder & output parser
├── prepare_dataset.py                      # Merges, validates, and splits shards (train/val)
├── validate_dataset.py                     # Structural, leak, Bloom, and option validator CLI
├── dataset_exam_generator.jsonl            # Merged dataset (156 records)
├── dataset_train.jsonl                     # Stratified training split (140 records)
├── dataset_val.jsonl                       # Stratified validation split (16 records)
├── FineTune_Qwen_Exam_Generator.ipynb      # Google Colab T4 4-bit QLoRA (16384 ctx) + GGUF Q4_K_M notebook
├── Modelfile.template                      # Ollama Modelfile template for Q4_K_M GGUF
├── local_runner.py                         # Multi-backend local inference & eval CLI
├── exam_service.py                         # Backend service, PDF/text parsing & validation helpers
├── app.py                                  # Local-first Streamlit GUI for exam generation
├── requirements.txt                        # Python dependencies for local HF/PDF/GUI support
└── tests/
    ├── test_distillation_pipeline.py       # Unit & hygiene test suite
    └── test_app.py                         # Backend service & Streamlit GUI smoke tests
```

---

## Step 1: Dataset Preparation & Validation

Install local dependencies (only `pypdf` is needed for PDF reference files; `transformers>=5.2.0` is needed for `--backend hf`):

```bash
pip install -r requirements.txt
```

Merge and split the 13 shards in `data_batches/` into `dataset_exam_generator.jsonl` (156 records), `dataset_train.jsonl` (140 records), and `dataset_val.jsonl` (16 records):

```bash
python prepare_dataset.py
```

Validate all generated JSONL files (checks schema, zero answer leaks on student sheets, unrequested Bloom tags, forbidden option phrases, option counts per level, and duplicates):

```bash
python validate_dataset.py dataset_exam_generator.jsonl dataset_train.jsonl dataset_val.jsonl
```

---

## Step 2: Google Colab Distillation (T4 GPU)

Open `FineTune_Qwen_Exam_Generator.ipynb` in Google Colab with a **T4 GPU** runtime:

1. Upload `dataset_train.jsonl` and `dataset_val.jsonl` (or mount Google Drive).
2. The notebook loads `unsloth/Qwen3.5-4B` with **4-bit QLoRA** (`load_in_4bit = True`, `max_seq_length = 16384`) so 4B + 16384 context fits safely on Colab T4 (14.5 GB) and 16 GB GPUs, and trains using `train_on_responses_only` so loss is computed only on assistant exam outputs.
3. Export the fine-tuned model to **GGUF (`q4_k_m`)** for local deployment (or save the PEFT LoRA adapter).

---

## Step 3: Local Deployment & Testing

### Option A: Ollama (Recommended)

Generate a `Modelfile` from `Modelfile.template` pointing to your exported `.gguf` file, then create the Ollama model:

```bash
python local_runner.py --write-modelfile ./qwen3.5_4b_exam_gguf/Qwen3.5-4B.Q4_K_M.gguf
ollama create qwen3.5-exam -f Modelfile
```

Verify readiness, generate an exam (use `--num-ctx 4096` for laptops or `16384` default for 16 GB+ GPUs), and evaluate against the validation split:

```bash
python local_runner.py --backend ollama --model qwen3.5-exam --check

python local_runner.py --backend ollama --model qwen3.5-exam \
  --topic "Graf dan Pohon" --level Kuliah --bloom C3-C4 --formats Mixed --num 4 --lang id \
  --num-ctx 4096 --save-dir outputs --validate

python local_runner.py --backend ollama --model qwen3.5-exam --eval-val dataset_val.jsonl
```

### Option B: OpenAI-Compatible Local Server (`llama-server` / LM Studio)

Start your local server (e.g., `llama-server -m Qwen3.5-4B.Q4_K_M.gguf --port 8080`) and run:

```bash
python local_runner.py --backend openai --base-url http://localhost:8080/v1 --check

python local_runner.py --backend openai --base-url http://localhost:8080/v1 \
  --topic "Dynamic Programming" --level University --bloom C4-C6 --formats "Case Study" --num 2 --lang en \
  --validate
```

### Option C: Direct HuggingFace / PEFT

Requires `transformers>=5.2.0` (from `requirements.txt`) for Qwen3.5 weights:

```bash
python local_runner.py --backend hf --model-path unsloth/Qwen3.5-4B --adapter-path ./lora_adapter \
  --topic "Termodinamika" --level SMA --bloom C3-C4 --formats MCQ --num 5 --lang id --validate
```

---

## Local GUI (Streamlit)

Run the local-first Streamlit web interface after starting Ollama with `qwen3.5-exam` (`http://localhost:11434`):

```bash
streamlit run app.py
```

Key features:
- **Dual-runtime connection & generation controls**: Switch between **Local Ollama** (`qwen3.5-exam` at `http://localhost:11434`, with `4096` safe laptop `num_ctx` default toggleable to `16384`) and **Remote LM Studio on Delvyn's 16 GB PC** over Tailscale (OpenAI-compatible endpoint). Verifies server/model availability on submit, disables Qwen3.5 thinking mode (`think=False` + `<think>` tag stripping), and lets you configure `temperature` and output tokens.
- **Guided exam builder**: Enter optional subject and required topic, upload `.txt`/`.md`/`.pdf`/`.docx` or paste reference material, pick education level (`SD`, `SMP`, `SMA`, `SMK`, `Kuliah`, `University` with automatic 4 vs. 5 MCQ option expectations), Bloom profile, language (`id`/`en`), question format, arbitrary question count (`1+`), and custom instructions.
- **Separated outputs & export**: View **Student Exam Sheet** (zero answer leaks) and **Answer Key & Rationale** in separate tabs, download either as `.md`, or save both into `outputs/`.
- **Live validation diagnostics**: Automatically runs `validate_record(...)` to surface schema compliance, option counts, key distribution, errors, and warnings.

---

## Running Unit Tests

Run the full unit test suite (including schema, validator, dataset invariants, mocked runner backends, notebook syntax/config, and workspace hygiene):

```bash
python -m unittest discover -s tests -v
```
