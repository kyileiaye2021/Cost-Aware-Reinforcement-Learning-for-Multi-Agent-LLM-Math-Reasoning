"""Controller feature extraction and shared answer parsing."""

from __future__ import annotations

import ast
import math
import operator
import re
from decimal import Decimal, InvalidOperation
from typing import Any

FEATURE_NAMES = (
    "question_length",
    "solution_length",
    "calculation_steps",
    "confidence",
    "valid_answer",
    "arithmetic_consistent",
)

_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_ANSWER_MARKER = re.compile(r"(?:final\s+)?answer\s*:\s*", re.IGNORECASE)
_STEP_HEADING = re.compile(r"^\s*(?:step\s+\d+|\d+[\).])\b", re.IGNORECASE)
_EQUATION = re.compile(r"(?<![<>=])=(?![=])")
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def parse_answer(text: str | None) -> str | None:
    """Parse the number after the last Answer: marker, or fall back to the last number."""
    if not text:
        return None
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        end = markers[-1].end()
        line = text[end:].splitlines()[0]
        match = _NUMBER.search(line)
        if match:
            return match.group().replace(",", "")
    numbers = _NUMBER.findall(text)
    return numbers[-1].replace(",", "") if numbers else None


def answers_match(candidate: Any, ground_truth: Any) -> bool:
    """Compare numeric answers without losing precision for large GSM8K integers."""
    if candidate is None or ground_truth is None:
        return False
    try:
        left = Decimal(str(candidate).replace(",", "").strip())
        right = Decimal(str(ground_truth).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return False
    if not left.is_finite() or not right.is_finite():
        return False
    return abs(left - right) <= Decimal("0.0001")


def _evaluate_expression(expression: str) -> float | None:
    expression = expression.strip().replace(",", "").replace("$", "")
    if ":" in expression:
        prefix, remainder = expression.split(":", maxsplit=1)
        if prefix.strip().lower().startswith("step ") or prefix.strip().isdigit():
            expression = remainder
    expression = re.sub(r"^[^0-9.(+-]*", "", expression)
    expression = re.sub(r"[^0-9.)]+$", "", expression)
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return None

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent is outside the feature check's safe range")
            return _BINARY_OPERATORS[type(node.op)](left, right)
        raise ValueError("Unsupported arithmetic expression")

    try:
        value = evaluate(tree)
    except (ArithmeticError, OverflowError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _checked_equations(solution: str) -> list[bool]:
    checks: list[bool] = []
    for line in solution.splitlines():
        if not _EQUATION.search(line):
            continue
        left, right = _EQUATION.split(line, maxsplit=1)
        left_value = _evaluate_expression(left)
        right_value = _evaluate_expression(right)
        if left_value is not None and right_value is not None:
            checks.append(math.isclose(left_value, right_value, rel_tol=1e-5, abs_tol=1e-6))
    return checks


def _calculation_steps(solution: str, equation_checks: list[bool]) -> int:
    lines = solution.splitlines()
    headings = sum(bool(_STEP_HEADING.match(line)) for line in lines)
    if headings:
        return headings
    return len(equation_checks)


def extract_features(
    question: str,
    solution: str,
    mean_logprob: float | None,
    parsed_answer: str | None = None,
) -> dict[str, int | float]:
    """Create the six numeric controller features from A's input and initial output.

    Lengths use whitespace-delimited word counts. Confidence is the geometric
    mean token probability, exp(mean_logprob), matching the existing A notebook.
    Arithmetic consistency is 1 only when at least one supported equation can be
    checked and every such equation is correct.
    """
    answer = parsed_answer if parsed_answer is not None else parse_answer(solution)
    valid_answer = int(answers_match(answer, answer))
    equations = _checked_equations(solution)
    if mean_logprob is None:
        confidence = 0.0
    else:
        logprob = float(mean_logprob)
        if not math.isfinite(logprob) or logprob > 0:
            raise ValueError("mean_logprob must be a finite log probability at or below 0")
        confidence = math.exp(max(logprob, -745.0))

    return {
        "question_length": len(question.split()),
        "solution_length": len(solution.split()),
        "calculation_steps": _calculation_steps(solution, equations),
        "confidence": confidence,
        "valid_answer": valid_answer,
        "arithmetic_consistent": int(bool(equations) and all(equations)),
    }


def feature_vector(features: dict[str, int | float]) -> list[float]:
    """Return features in the stable order declared by ``FEATURE_NAMES``."""
    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        raise ValueError(f"Missing controller features: {', '.join(missing)}")
    return [float(features[name]) for name in FEATURE_NAMES]


def build_feature_records(
    initial_solutions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build ordered controller feature rows from Agent A generation records."""
    records: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for row in initial_solutions:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid:
            raise ValueError("Every Agent A record must have a non-empty qid")
        if qid in seen_qids:
            raise ValueError(f"Duplicate Agent A qid: {qid}")
        seen_qids.add(qid)
        question = row.get("question")
        solution = row.get("output")
        if not isinstance(question, str) or not isinstance(solution, str):
            raise ValueError(f"Agent A record {qid!r} needs question and output text")
        features = extract_features(
            question,
            solution,
            row.get("mean_logprob"),
            row.get("parsed_answer"),
        )
        record = {"qid": qid, "split": row.get("split"), **features}
        record["feature_vector"] = feature_vector(features)
        records.append(record)
    return records
