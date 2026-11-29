---
name: exam-generator
description: >-
  Use when creating exams, quizzes, or practice questions from a topic, syllabus, or
  study material. Enforces operational Bloom's taxonomy alignment, format gating,
  LaTeX math formatting ($...$ / $$...$$), misconception-first distractors, calibrated
  options, solve-from-scratch verification, and clean student/key sheets.
---

# Exam Generator

Build exam questions around what separates genuine mechanistic understanding from surface memorization or test-taking intuition. Match the user's topic, audience level, cognitive profile, format, and language.

## Workflow

### 1. Scope, Bloom Alignment & Trap-First Planning
1. Confirm **topic/source**, **audience level** (`4` MCQ options `A`–`D` for `SD`/`SMP`; `5` options `A`–`E` for `SMA`/University), **cognitive profile (`C1`–`C6`)**, **formats & counts**, and **language**.
2. Classify every item strictly by **what the examinee must do**, never by story dressing or topic jargon:
   - **`C1` Remember**: Recall basic facts, terms, definitions, or rules from memory—no calculation or new scenario.
   - **`C2` Understand**: Explain ideas, summarize, classify, or interpret meaning qualitatively without numerical plug-and-chug.
   - **`C3` Apply**: Use learned concepts, formulas, or procedures in new or practical situations to reach a deterministic result (e.g., compute, trace, solve). *Multi-step formula or plug-and-chug calculation is still `C3`, never `C4`–`C6`.*
   - **`C4` Analyze**: Break information, data, or code into parts to examine relationships, compare mechanisms, diagnose failures/bugs, or find which assumption fails (cannot be solved by plugging into a single formula).
   - **`C5` Evaluate**: Judge the value or validity of ideas, methods, claims, or designs against explicit criteria and defend trade-offs.
   - **`C6` Create**: Combine elements to form a new idea, product, or original solution (design, synthesize, construct under constraints where no preset formula applies).
3. **Format-gate higher Bloom levels**:
   - `MCQ` / `Complex MCQ`: cap at **`C1`–`C4`** (or **`C5`** only for criteria-based evaluation/critique items). **Never assign `C6` (`Create`) to `MCQ` or `Complex MCQ`.**
   - **`C6` (`Create`)**: requires **`Essay` or `Case Study`** (or the open-ended items of `Mixed`). If a request pairs `C4`–`C6` or `C1`–`C6` with MCQ-only formats, cap items at `C4`/`C5` rather than mislabeling `C3`/`C4` items as `C6` (or switch to `Mixed`/`Essay` when `C6` is required).
4. Extract distinct **concepts, edge cases, and failure modes** from the source so no two items test the same idea. **Avoid pure regurgitation essays** (e.g., *"Compare 4 textbook traits of X vs Y"*) unless recall drills are requested; prefer prompts that force examinees to **predict outcomes, trace steps, diagnose failures, fix flaws, design solutions, or defend trade-offs**.

### 2. Write Tight, Self-Contained Stems, Stimuli & LaTeX Math
- **Authentic evidence (`C3`–`C6`)**: Anchor applied and analytical items in concrete stimuli (data, sequences, code, experimental results, constraints) that must actively be used—never decorative story fluff around a definition.
- **Stem–key contract**: Ensure the stem asks for what the options/rubric actually deliver (never ask to *"evaluate severity"* if options only classify definitions).
- **Self-contained data**: Include every constant, table subset, or rule needed across all sub-parts of an item (including follow-up parts) unless memorization is explicitly expected at that level.
- **Clean & consistent framing**: One central problem per stem, answerable before reading options. Maintain strict organism/domain consistency across stem and all options. Prefer positive phrasing; if negative (`NOT`, `EXCEPT`, `BUKAN`, `KECUALI`) is unavoidable, **BOLD AND CAPITALIZE** it (never double negatives). Remove keyword echoes between stem and key.
- **Math, Science & LaTeX Formatting**:
  - Format all equations, formulas, variables, fractions, exponents/subscripts, inequalities, matrices, chemical formulas/ions, and formula-attached units using Markdown LaTeX: **`$ ... $`** (inline) and **`$$ ... $$`** (display block on its own line).
  - **Never** use `\(...\)` or `\[...\]` delimiters, and never leave raw ASCII math (`3/4`, `x^2`, `Delta G0`, `Cu2+`, `tau = 0.5`, `>=`) when an equation or symbol belongs in LaTeX.
  - Use standard KaTeX-safe commands (`\frac`, `\sqrt`, `\sum`, `\text{}`, `\rightarrow`, `\begin{pmatrix}...\end{pmatrix}`). Keep MCQ option lines (`A.`–`E.`) single-line with inline `$ ... $`; reserve `$$ ... $$` for stems, stimuli, or Answer Key solutions.
  - Keep programming code, syntax, and identifiers in backticks (`` `dp[i][j]` ``) or fenced code blocks rather than `$ ... $`.
  - Escape or spell out literal currency (`USD 50` or `\$50`, `Rp80.000` in prose or `\text{Rp}` inside math) so `$` signs never collide with math delimiters.

### 3. Engineer Same-Scope, Calibrated Distractors
- **Multiple Choice (Single Best Answer)**:
  1. Write the single unambiguously best answer first.
  2. **Same-Scope Rule**: Every distractor must operate inside the **exact same stage, mechanism, compartment, or category** left open by the stem—never pad with out-of-scope options that test-wise examinees eliminate without knowing the concept.
  3. **No Downstream-Truth Ambiguity**: Reject any distractor that could be defended as a secondary consequence of the right answer. Every distractor must be categorically false under the stimulus.
  4. **Misconception-Driven**: Derive wrong options from real errors—computed wrong calculation paths, swapped neighboring mechanisms, reversed causality, or plausible-sounding false rules. Never use *"All/None of the above"*.
  5. **Calibrate Option Weight**: Match word count, clause complexity, specificity, and tone across all options—never let the key stand out as the longest, most nuanced, or most "textbook-complete" option. Sort numeric/ordered options monotonically.
- **Complex MCQ** (when requested): Make each statement independently verifiable and state the exact selection/scoring rule.
- **Essay / Case**: Bound deliverables with specific tasks and point weights per sub-part (e.g., `[10 pts]` or `[10 poin]`).

### 4. Solve-From-Scratch Audit & Delivery
Before outputting, silently verify:
1. **Solve every item from scratch** using *only* the information provided in the exam (check math, indices, polarity, units, and that every required lookup value is present).
2. **Audit Bloom & LaTeX**: Confirm each item's required cognitive operation matches its assigned `C1`–`C6` tag (especially ensuring `C3` calculations are not labeled `C4`–`C6`, and no `MCQ` is labeled `C6`), and verify every `$` / `$$` delimiter and brace `{}` is balanced.
3. **Balance key letters**: Count correct letters across all MCQs (`A`–`D` or `A`–`E`); swap option order if any letter appears `0` times or dominates.
4. **Fact-check rationales**: Ensure explanations contain no imprecise generalizations or context mismatches.
5. **Zero leaks**: Confirm the Student Exam Sheet contains no answers, hints, or `[C1]`–`[C6]` Bloom labels (unless explicitly requested).

Present two cleanly separated sections:
1. **Student Exam Sheet** — Header, instructions, and numbered questions only.
2. **Answer Key & Rationale** — Always state each item's Bloom tag and one-phrase justification (e.g., `[C3 — Apply: computes ...]` or `[C6 — Create: designs ...]`), even when Bloom labels are omitted from the Student Exam Sheet:
   - **MCQ**: Correct letter, Bloom tag + justification, why the key is right, and one line per distractor stating the specific misconception/error it represents.
   - **Essay / Case**: Bloom tag + justification, model solution, and concise point breakdown summing to each sub-part's weight.
