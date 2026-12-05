"""Held-out policy evaluation and accuracy-versus-call-cost plotting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .features import answers_match

ACTIONS = ("Answer", "Collaborate", "Verify")


def evaluate_policies(
    questions: Sequence[dict[str, Any]],
    outcomes_by_action: Mapping[str, Mapping[str, dict[str, Any]]],
    policies: Mapping[str, Mapping[str, str]],
    *,
    policy_lambdas: Mapping[str, float | None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate action selections on test records using stored branch outcomes.

    Each action's outcome map is keyed by qid and has ``parsed_answer`` and
    ``additional_calls``. Answer must use 0 additional calls; extra calls exclude
    Agent A's shared initial solve, so total calls are always 1 + additional.
    """
    test_questions = [row for row in questions if row.get("split") == "test"]
    if not test_questions:
        raise ValueError("No test questions were supplied")
    qids = [row.get("qid") for row in test_questions]
    if any(not isinstance(qid, str) or not qid for qid in qids):
        raise ValueError("Every test question must have a non-empty qid")
    if len(set(qids)) != len(qids):
        raise ValueError("Test questions contain duplicate qids")
    if any("gt_answer" not in row for row in test_questions):
        raise ValueError("Every test question must include gt_answer")
    if not policies:
        raise ValueError("At least one policy is required")
    if set(outcomes_by_action) != set(ACTIONS):
        raise ValueError(f"outcomes_by_action must define exactly: {', '.join(ACTIONS)}")

    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for policy_name, actions_by_qid in policies.items():
        correct_count = 0
        total_calls = 0
        total_additional_calls = 0
        for question in test_questions:
            qid = question["qid"]
            if qid not in actions_by_qid:
                raise ValueError(f"Policy {policy_name!r} has no action for {qid}")
            action = actions_by_qid[qid]
            if action not in ACTIONS:
                raise ValueError(f"Policy {policy_name!r} selected invalid action {action!r}")
            try:
                outcome = outcomes_by_action[action][qid]
            except KeyError as error:
                raise ValueError(f"Missing {action} outcome for {qid}") from error
            if "parsed_answer" not in outcome or "additional_calls" not in outcome:
                raise ValueError(
                    f"{action} outcome for {qid} needs parsed_answer and additional_calls"
                )
            additional_calls = outcome["additional_calls"]
            if isinstance(additional_calls, bool) or not isinstance(additional_calls, int):
                raise ValueError(f"{action} additional_calls for {qid} must be an integer")
            if additional_calls < 0:
                raise ValueError(f"{action} additional_calls for {qid} cannot be negative")
            if action == "Answer" and additional_calls != 0:
                raise ValueError("Answer outcomes must use 0 additional calls")

            correct = answers_match(outcome["parsed_answer"], question["gt_answer"])
            calls = 1 + additional_calls
            correct_count += int(correct)
            total_additional_calls += additional_calls
            total_calls += calls
            details.append(
                {
                    "policy": policy_name,
                    "lambda": (policy_lambdas or {}).get(policy_name),
                    "qid": qid,
                    "action": action,
                    "parsed_answer": outcome["parsed_answer"],
                    "correct": int(correct),
                    "additional_calls": additional_calls,
                    "total_calls": calls,
                }
            )

        count = len(test_questions)
        summaries.append(
            {
                "policy": policy_name,
                "lambda": (policy_lambdas or {}).get(policy_name),
                "n": count,
                "accuracy": correct_count / count,
                "average_additional_calls": total_additional_calls / count,
                "average_total_calls": total_calls / count,
            }
        )
    return summaries, details


def plot_accuracy_cost(
    summaries: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> None:
    """Plot test accuracy against average total LLM calls per question."""
    if not summaries:
        raise ValueError("No evaluation summaries to plot")
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Plotting requires matplotlib. Install it with: pip install matplotlib"
        ) from error

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    controller_summaries = sorted(
        (summary for summary in summaries if summary.get("lambda") is not None),
        key=lambda summary: float(summary["lambda"]),
    )
    baseline_summaries = [summary for summary in summaries if summary.get("lambda") is None]

    if controller_summaries:
        axis.plot(
            [float(summary["average_total_calls"]) for summary in controller_summaries],
            [float(summary["accuracy"]) for summary in controller_summaries],
            marker="o",
            label="Controller (varying λ)",
        )
    for summary in [*controller_summaries, *baseline_summaries]:
        policy = str(summary["policy"])
        calls = float(summary["average_total_calls"])
        accuracy = float(summary["accuracy"])
        if summary.get("lambda") is None:
            axis.scatter(calls, accuracy, label=policy)
        label = (
            f"{policy} (λ={summary['lambda']})"
            if summary.get("lambda") is not None
            else policy
        )
        axis.annotate(label, (calls, accuracy), xytext=(5, 5), textcoords="offset points")
    axis.set_xlabel("Average total LLM calls per question")
    axis.set_ylabel("Test accuracy")
    axis.set_ylim(0, 1)
    axis.set_title("GSM8K accuracy-cost trade-off")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
