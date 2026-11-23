# Cost-Aware-Reinforcement-Learning-for-Multi-Agent-LLM-Math-Reasoning
Learning When To Collaborate: Cost-Aware Reinforcement Learning for Multi-Agent LLM Math Reasoning

## Preprocessing and evaluation

Reusable helpers for Anika's preprocessing and evaluation work are in
[`math_project/`](./math_project). They preserve the project notebook's
Hugging Face split behavior: the official GSM8K test split remains untouched,
and 10% of the official training split is reserved for validation using
`seed=42`. Keep the generated `questions.jsonl` and use the same file for both
teammates so question IDs and split membership stay aligned.

```python
from math_project import (
    build_feature_records,
    evaluate_policies,
    load_jsonl,
    plot_accuracy_cost,
    prepare_gsm8k,
    write_jsonl,
)

# Requires `pip install datasets`; do not overwrite a shared split accidentally.
prepare_gsm8k("data/questions.jsonl")

# Requires vLLM in the GPU/model-generation environment.
from math_project.generation import generate_agent_a
generate_agent_a("data/questions.jsonl", "data/a_solve.jsonl")

a_rows = load_jsonl("data/a_solve.jsonl")
feature_rows = build_feature_records(a_rows)
write_jsonl(feature_rows, "data/features.jsonl")
```

Agent A uses the same solve prompt as the existing notebook, a deterministic
sampling temperature, and resumable JSONL output. Each generated record retains
the raw solution, parsed answer, token log probability, prompt, and model name.
The six ordered controller features are question word count, solution word
count, calculation-step estimate, `exp(mean_logprob)` confidence, numeric-answer
validity, and arithmetic consistency. Arithmetic consistency is a heuristic:
it checks supported arithmetic equalities in the solution and is `0` if none
can be checked. Missing confidence is represented as `0.0`.

### Test-set evaluation interface

The evaluator expects one answer and call count per question and action:

```python
from math_project import evaluate_policies, load_jsonl, plot_accuracy_cost

questions = load_jsonl("data/questions.jsonl")
action_rows = {
    "Answer": load_jsonl("data/a_solve.jsonl"),
    "Collaborate": load_jsonl("data/collaborate.jsonl"),
    "Verify": load_jsonl("data/verify.jsonl"),
}
outcomes = {
    action: {
        row["qid"]: {
            "parsed_answer": row["parsed_answer"],
            "additional_calls": 0 if action == "Answer" else row["additional_calls"],
        }
        for row in rows
    }
    for action, rows in action_rows.items()
}

# Each policy maps every test qid to the action selected by that trained model.
policies = {
    "always_answer": always_answer_actions,
    "lambda_0.01": controller_actions_at_0_01,
    "lambda_0.05": controller_actions_at_0_05,
}
summaries, per_question = evaluate_policies(
    questions,
    outcomes,
    policies,
    policy_lambdas={"lambda_0.01": 0.01, "lambda_0.05": 0.05},
)
plot_accuracy_cost(summaries, "results/accuracy_cost.png")
```

`additional_calls` excludes Agent A's shared initial call: Answer is `0`,
Collaborate is normally `2`, and Verify is `1` when no revision is requested or
`2` when Agent A revises. The reported average total cost adds the shared call,
so Answer costs 1 total call. Evaluation filters to `split == "test"` and
reports accuracy, average additional calls, and average total calls. Tune
controller settings and lambda values on validation data before running this
test-set evaluation. Plotting additionally requires `pip install matplotlib`.

Run the local, model-free tests with:

```sh
python -m unittest discover -s tests -v
```
