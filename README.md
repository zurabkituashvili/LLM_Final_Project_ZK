# Multi-LLM Collaborative Debate System

This is a Python implementation of the final project: three LLM solvers independently solve a problem, review each other's answers, refine their own answers, and a fourth LLM judge selects the best final answer.

The project uses **one OpenAI API key** and can run all four roles with the same OpenAI model but different system prompts/personas.

## What is included

```text
collaborative_debate_system/
├── data/
│   └── problems.jsonl              # 25 verifiable challenge problems
├── debate_system/
│   ├── agents.py                   # Four candidate agent/persona definitions
│   ├── config.py                   # .env and runtime configuration
│   ├── evaluation.py               # Accuracy, improvement, consensus, judge metrics
│   ├── llm_client.py               # OpenAI SDK wrapper
│   ├── pipeline.py                 # Full Stage 0–4 debate workflow
│   ├── plotting.py                 # Required evaluation plots
│   ├── prompts.py                  # Role, solver, review, refinement, judge prompts
│   ├── role_assignment.py          # Deterministic role assignment
│   ├── run.py                      # CLI entry point
│   └── utils.py                    # JSON parsing and file helpers
├── notebooks/
│   └── evaluation_analysis.ipynb   # Notebook template for report/presentation analysis
├── scripts/
│   └── smoke_test.py               # Runs the project in mock mode
├── tests/
│   └── test_evaluation.py          # Small tests for answer checking
├── outputs/
│   ├── plots/
│   └── runs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Workflow implemented

### Stage 0: Role Assignment

Four candidate LLM agents self-assess whether they are better suited as a Solver or Judge for the current question.

Each returns JSON like:

```json
{
  "role_preferences": ["Solver", "Judge"],
  "solver_confidence": 0.85,
  "judge_confidence": 0.70,
  "reasoning": "brief explanation"
}
```

### Stage 0.5: Deterministic Role Assignment

The code then assigns roles algorithmically:

1. The candidate with the highest `judge_confidence` becomes the Final Judge.
2. The remaining three become `solver_1`, `solver_2`, and `solver_3`, sorted by `solver_confidence`.
3. Ties are broken by fixed candidate order, so results are reproducible.

### Stage 1: Independent Solution Generation

Each solver receives only the original problem and produces:

```json
{
  "solution_id": "solver_1",
  "reasoning": ["step 1", "step 2", "step 3"],
  "final_answer": "short final answer only",
  "confidence": 0.90
}
```

### Stage 2: Peer Review

Each solver reviews the other two solvers, producing 6 total reviews per problem.

The review checks:

- strengths
- weaknesses
- errors
- severity
- suggested changes
- overall assessment

### Stage 3: Refinement

Each solver receives the two peer reviews written about its own solution. It must accept or reject critiques explicitly and produce a refined answer.

### Stage 4: Final Judgment

The Judge receives:

- all original solver solutions
- all peer reviews
- all refined solutions

It chooses the winner and copies the winning answer as `best_answer`.

## Metrics generated

The system automatically computes:

- **Overall Accuracy** of the debate system
- **Single-LLM Baseline Accuracy**
- **Simple Voting Baseline Accuracy**
- **Improvement Rate**
- **Consensus Rate**
- **Judge Accuracy When Solvers Disagree**
- **Accuracy by Category**

## Plots generated

Every run creates:

- `accuracy_comparison.png`
- `process_metrics.png`
- `accuracy_by_category.png`

These are saved in the run folder under `outputs/runs/run_.../plots/`.

## Setup

### 1. Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API key

Put it in the project root like this:

```env
OPENAI_API_KEY=your_real_key_here
OPENAI_MODEL=gpt-4o-mini
```

## Run instructions

### First: run without API calls

This checks that the project structure, imports, metrics, and plotting work.

```bash
python -m debate_system.run --mock --limit 2
```

to speed things up:
```
python -m debate_system.run --limit N --max-workers 3-6
```

or:

```bash
python scripts/smoke_test.py
```

### Then: run a small real test

This makes real OpenAI API calls for 1 problem.

```bash
python -m debate_system.run --limit 1
```

### Then: run more problems

```bash
python -m debate_system.run --limit 5
```

### Final full run for submission

```bash
python -m debate_system.run --all
```

## Output files

Each run creates a new folder:

```text
outputs/runs/run_YYYYMMDD_HHMMSS/
```

Inside it:

```text
predictions.jsonl
metrics.json
evaluation_rows.csv
report.md
plots/
├── accuracy_comparison.png
├── process_metrics.png
└── accuracy_by_category.png
```

## Notes about cost

For each problem, the full pipeline performs multiple LLM calls:

- 1 single baseline call
- 4 role-assessment calls
- 3 initial solver calls
- 6 peer-review calls
- 3 refinement calls
- 1 final judge call

That is **18 calls per problem**. For 25 problems, that is **450 calls**.
