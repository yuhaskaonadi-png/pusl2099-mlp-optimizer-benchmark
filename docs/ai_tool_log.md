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
- **Team Member:** Onadi Yuhaska (Member 6 – Theory and Report Lead)
- **AI Tool & Version:** Claude (Anthropic)
- **Task / Purpose:** Planning a clean GitHub repository folder structure for a 6-member team, organizing the academic report template sections, and outlining key points for Section C (Big-O Complexity Analysis) and Algorithm Justification.

#### Exact Prompt Used:
```text
I am Member 6 (Theory and Report Lead) for a 6-member university group coursework (PUSL2099 – Algorithms for Machine Learning). We are building an MLP from scratch in NumPy and benchmarking 5 optimizers (SGD, SGD with Momentum, AdaGrad, RMSprop, and Adam) on an intelligent routing / TSP-style problem.

Can you suggest:
1. A clean GitHub repository folder structure and branching convention for 6 team members so we avoid merge conflicts.
2. An academic report outline that maps all required deliverables (Problem Formulation, Algorithm Justification, MLP Architecture, Optimizer Evaluation, Big-O Complexity Analysis, References, and Appendices).
3. The main mathematical points I should cover for the Big-O time and space complexity analysis of the MLP forward pass, backpropagation, and the 5 optimizer updates.


#### Full Unedited Output Received:
```text
Here is a structured plan to help you organize the repository, report outline, and complexity analysis for your coursework:

1. Recommended Repository Structure & Branching
Organize the project into clear directories by responsibility:
- data/ : Raw and processed datasets
- src/ : Core Python modules (data.py, mlp.py, train.py, experiments.py, and an optimizers/ subfolder with base.py, sgd.py, adaptive.py)
- results/ : Subfolders for plots/, tables/, and screenshots/
- docs/ : Shared documentation (report_template.md, ai_tool_log.md, references.md)
- Root files: README.md, requirements.txt, .gitignore

Branching Workflow:
- Protect the `main` branch so no one pushes directly to it.
- Assign each member a dedicated branch (m1-data, m2-mlp, m3-sgd-loop, m4-adaptive-opt, m5-experiments, m6-report-docs) and merge via Pull Requests.

2. Academic Report Outline
- Title Page (Module details, group members, submission date)
- Part A: Justification & Analysis
  - 1.1 Problem Formulation (Inputs, outputs, TSP routing constraints)
  - 1.2 Algorithm Justification (Why MLP and why these 5 optimizers)
- Technical Sections
  - Section A: System Formulation & MLP Architecture (Preprocessing, forward pass, activations, cross-entropy loss, backpropagation equations)
  - Section B: Optimizer Comparative Evaluation (Update rules, experimental setup, comparison table, Loss/Accuracy vs. Epochs plots, convergence analysis)
  - Section C: Algorithmic & Time Complexity Analysis (Big-O for forward pass, backprop, and optimizer updates)
- References (Consistent Harvard style)
- Part B: Appendices
  - Appendix 1: Full Source Code (Inline)
  - Appendix 2: Screenshot Evidence (Small n correctness and large n runtime)
  - Appendix 3: AI Tool Use Log

3. Key Points for Section C (Big-O Complexity Analysis)
Define your notation clearly upfront: batch size B, dataset size N, epochs E, layers L, neurons per layer n_l, and total trainable parameters P = sum(n_{l-1} * n_l + n_l).
- Forward Pass: Layer matrix multiplications take O(B * n_{l-1} * n_l), summing to O(B * P) time per mini-batch and O(E * N * P) per training run. Space complexity includes weights O(P) and cached activations O(B * sum(n_l)).
- Backpropagation: Computing weight gradients and propagating deltas backward has the same asymptotic time complexity O(B * P) per batch (roughly 2x the FLOPs of the forward pass). Space complexity covers gradients O(P) plus cached activations.
- Optimizer Updates (per step): All 5 optimizers run in O(P) time per update, though adaptive methods have higher constant-factor overhead. For extra state memory:
  - SGD: O(1) extra space
  - SGD with Momentum: O(P) extra space (1 velocity buffer)
  - AdaGrad: O(P) extra space (1 accumulated squared-gradient buffer)
  - RMSprop: O(P) extra space (1 moving-average squared-gradient buffer)
  - Adam: 2 * O(P) = O(P) extra space (2 moment buffers: m_t and v_t, plus bias correction)
```

#### Student Evaluation, Adaptation & Verification:
- **Critical Evaluation:** Verified that no core algorithms (MLP forward/backward, data preprocessing, training loops, or optimizer updates) were implemented in `src/`, preserving academic integrity so that Members 1–5 can implement their own code. Verified that the theoretical drafts in `docs/m6_drafts/` rigorously prove time and space bounds using standard matrix calculus.
- **How it was Applied / Rewritten:** Member 6 uses `docs/m6_drafts/` as an internal analytical benchmark, rewriting all derivations, explanations, and arguments into their own distinct academic voice for the final report.
- **Originality Confirmation:** All Python modules in `src/` remain stubs with `TODO` markers. Every student author retains 100% intellectual ownership of their implementation code.

---

*(Additional entries to be recorded below by Members 1 through 6 during development)*
