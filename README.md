# Learning When to Collaborate: Cost-Aware Reinforcement Learning for Multi-Agent LLM Math Reasoning
CS 175 Final Project - Kyi Lei Aye and Anika Parkhi

- project.ipynb   Demo notebook. Trains the REINFORCE controller on the saved train_table, sweeps λ on validation, and reports test accuracy, cost and action mix against always-Answer, always-Collaborate and always-Verify.
- project.html    HTML export of project.ipynb with all outputs shown.

- data/
  train_table.parquet   One row per GSM8K question (8,792 rows) with the split, Agent A's 9 features, whether each action was correct, and the tokens each action used. project.ipynb reads only this file.

- src/
  parsing.py                 Pulls the final numeric answer and B's CORRECT/INCORRECT verdict out of model outputs.
  - math_project/__init__.py   Makes the helper functions in math_project importable.
  - math_project/data.py       Downloads GSM8K, makes the train/validation/test split (seed 42) and reads/writes JSONL files.
  - math_project/generation.py Runs Agent A (Qwen2.5-1.5B) on every question with the shared solve prompt.
  math_project/features.py   Computes the controller features from Agent A's solution (lengths, calculation steps, confidence, answer validity, arithmetic consistency).
  - math_project/evaluation.py Scores policies on the test split and plots accuracy against cost.
  tests/test_math_project.py Unit tests for the helpers, which run without a model.
  - notebooks/a_solve_2.ipynb      Agent A solves every question (Answer action).
  - notebooks/b_solve.ipynb        Agent B (Qwen2.5-3B) solves every question on its own.
  - notebooks/b_check.ipynb        Agent B checks Agent A's solution and gives feedback and a verdict.
  - notebooks/a_reconcile.ipynb    Agent A compares its solution with B's and gives a final answer (Collaborate action).
  - notebooks/a_revise.ipynb       Agent A revises its answer when B flagged it as wrong (Verify action).
  - notebooks/merge_features.ipynb Joins all outputs and features into train_table.parquet.



# Learning When to Collaborate: Cost-Aware Reinforcement Learning for Multi-Agent LLM Math Reasoning
CS 175 Final Project - Kyi Lei Aye and Anika Parkhi

## Files

- **README.md**: This file.
- **project.ipynb**: Trains the REINFORCE controller on train_table.parquet, sweeps λ on validation, and compares test accuracy, cost and action mix against always-Answer, always-Collaborate and always-Verify.
- **project.html**: HTML export of project.ipynb with all outputs shown.

### data/
- **train_table.parquet**: One row per GSM8K question (8,792 rows) with the split, Agent A's 9 features, correctness of each action, and tokens used by each action. The only file project.ipynb reads.

### src/
- **parsing.py**: Extracts the final numeric answer and Agent B's CORRECT/INCORRECT verdict from model outputs.
- **math_project/\_\_init\_\_.py**: Makes the math_project helpers importable.
- **math_project/data.py**: Downloads GSM8K, creates the train/validation/test split (seed 42), and reads/writes JSONL files.
- **math_project/generation.py**: Runs Agent A (Qwen2.5-1.5B) on each question with the shared solve prompt.
- **math_project/features.py**: Computes the controller features from Agent A's solution.
- **math_project/evaluation.py**: Scores policies on the test split and plots accuracy against cost.
- **tests/test_math_project.py**: Unit tests for the helpers (no model needed).
- **notebooks/data_prep.ipynb**: Builds questions.jsonl with the train/validation/test split.
- **notebooks/a_solve_2.ipynb**: Agent A solves each question (Answer action).
- **notebooks/b_solve.ipynb**: Agent B (Qwen2.5-3B) solves each question on its own (reference only).
- **notebooks/b_check.ipynb**: Agent B checks Agent A's solution and gives feedback and a verdict.
- **notebooks/a_reconcile.ipynb**: Agent A compares its solution with Agent B's and gives a final answer (Collaborate action).
- **notebooks/a_revise.ipynb**: Agent A revises its answer when Agent B flags it as wrong (Verify action).
- **notebooks/merge_features.ipynb**: Joins all outputs and features into train_table.parquet.

## Pipeline order
data_prep → a_solve_2, b_solve → b_check, a_reconcile → a_revise → merge_features → project.ipynb