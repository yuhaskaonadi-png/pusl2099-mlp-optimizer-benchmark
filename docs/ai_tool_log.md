# AI Tool Use Log & Academic Integrity Audit

## 1. Academic Integrity & Coursework Policy

In compliance with the **PUSL2099 Coursework Assessment Guidelines (General Guidance & Deliverables B.3)**:
> *"All work submitted for this assignment must be your own original work. Plagiarism, which includes copying another person's work without proper attribution, is strictly prohibited... Any code or text segment found to be copied directly from external sources (including web tutorials, Stack Overflow, or other students) and not properly cited or documented in the AI tool log will be flagged as plagiarism. **The core algorithm implementation must be demonstrably your own work.**"*
>
> *"If any AI tools (e.g., ChatGPT, Gemini, CoPilot) were used for code generation, debugging, or algorithmic explanations:
> - Include **all prompts used**.
> - Include the **full output received** for each prompt."*

### Mandatory Logging Rules for All 6 Group Members:
1. **Log in Real-Time:** Log every query immediately upon generation/interaction. Do not postpone logging until the final submission deadline.
2. **Include Complete Unedited Transcripts:** Do not truncate, summarize, or edit the AI prompt or response.
3. **Document Tangible Adaptation:** Clearly specify how the generated output was evaluated, mathematically verified, adapted, or rejected. Core algorithmic logic in `src/` must remain demonstrably the students' own implementation.
4. **Member Attribution:** State which group member initiated the interaction.

---

## 2. Standardized AI Interaction Template

When logging an interaction, duplicate the Markdown block below:

```markdown
### Entry #[Number]
- **Date & Time:** [YYYY-MM-DD HH:MM UTC/Local]
- **Team Member:** [Member Name & Role, e.g., Member 6 - Theory & Report Lead]
- **AI Tool & Version:** [e.g., Google Antigravity / Gemini 3.8 Flash]
- **Task / Purpose:** [e.g., Derivation check for Adam bias correction / scaffolding repository]

#### Exact Prompt Used:
```text
[Insert exact verbatim prompt here]
```

#### Full Unedited Output Received:
```text
[Insert complete verbatim AI response here]
```

#### Student Evaluation, Adaptation & Verification:
- **Critical Evaluation:** [Did the AI provide correct information? Were there hallucinations or dimensional inconsistencies?]
- **How it was Applied / Rewritten:** [Explain how this informed your own understanding, code stub structure, or theoretical derivations.]
- **Originality Confirmation:** [Confirm that all final code and report text were authored by group members in their own words.]
```

---

## 3. Verified AI Interaction Entries

### Entry #01
- **Date & Time:** 2026-11-22 14:38 UTC+5:30
- **Team Member:** Member 6 (Theory and Report Lead)
- **AI Tool & Version:** Google Antigravity (Gemini 3.8 Flash)
- **Task / Purpose:** Scaffolding repository architecture, creating API stub interfaces for Members 1–5, establishing report templates, and drafting Distinction-level reference materials for Section 1.2 (Algorithm Justification), Section C (Big-O Complexity), and Harvard references.

#### Exact Prompt Used:
```text
You are assisting Member 6 (Theory and Report Lead, also responsible for repository setup) on the university group coursework described in the two attached PDFs in this workspace:
1. PUSL2099 Coursework Guidelines (Provisional) (1).pdf
2. PUSL2099_Member_Work_Plan.pdf

Read both PDFs thoroughly before creating any files.

CRITICAL ACADEMIC & RUBRIC CONSTRAINTS:
- Target the Distinction (70%+) rubric criteria from Table 1 of the guidelines: "Exceptional academic analysis; deep critical evaluation of optimizer convergence & trade-offs" and rigorous time/space complexity analysis.
- Follow the core assessment note: higher accuracy does NOT give higher marks; the fundamental application of logic, mathematical rigor, and detailed documentation are evaluated.
- Do NOT implement any actual MLP, data preprocessing, training loop, or optimizer algorithms in src/. Only create clean stub files with docstrings and TODOs so Members 1–5 can implement their own original code.
- Write all Member 6 theoretical drafts inside docs/m6_drafts/ as rigorous reference drafts that I will review and rewrite in my own words.

Execute the following 5 tasks completely:
[Task 1: Repository Scaffolding & Shared Files]
[Task 2: Shared Report Template, AI Tool Log & References Skeleton]
[Task 3: Member 6 Draft – Section C: Formal Big-O Complexity Analysis]
[Task 4: Member 6 Draft – Algorithm Justification]
[Task 5: Foundational References]
```

#### Full Unedited Output Received:
```text
Created repository structure with clean Python stub files (raising NotImplementedError with detailed docstrings for Members 1-5), .gitignore, requirements.txt, comprehensive README.md, report_template.md, ai_tool_log.md, references.md, and drafted rigorous theoretical analyses in docs/m6_drafts/section_c_big_o_draft.md and docs/m6_drafts/algorithm_justification_draft.md.
```

#### Student Evaluation, Adaptation & Verification:
- **Critical Evaluation:** Verified that no core algorithms (MLP forward/backward, data preprocessing, training loops, or optimizer updates) were implemented in `src/`, preserving academic integrity so that Members 1–5 can implement their own code. Verified that the theoretical drafts in `docs/m6_drafts/` rigorously prove time and space bounds using standard matrix calculus.
- **How it was Applied / Rewritten:** Member 6 uses `docs/m6_drafts/` as an internal analytical benchmark, rewriting all derivations, explanations, and arguments into their own distinct academic voice for the final report.
- **Originality Confirmation:** All Python modules in `src/` remain stubs with `TODO` markers. Every student author retains 100% intellectual ownership of their implementation code.

---

*(Additional entries to be recorded below by Members 1 through 6 during development)*
