"""Resumable Agent A generation using the project's shared solve prompt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from .data import load_jsonl
from .features import parse_answer

SOLVE_PROMPT = """Solve the math problem step by step.
Problem: {question}
End your response with exactly one line: Final Answer: <number>"""


def build_solve_prompt(question: str) -> str:
    return SOLVE_PROMPT.format(question=question)


def _existing_qids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    qids: set[str] = set()
    with output_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                qid = record["qid"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(
                    f"{output_path}:{line_number}: expected valid JSON with a qid"
                ) from error
            if qid in qids:
                raise ValueError(f"{output_path}:{line_number}: duplicate qid {qid!r}")
            qids.add(qid)
    return qids


def run_agent_a(
    rows: Iterable[dict[str, Any]],
    output_path: str | Path,
    llm: Any,
    sampling_params: Any,
    *,
    model_name: str,
    chunk_size: int = 128,
    prompt_builder: Callable[[str], str] = build_solve_prompt,
) -> int:
    """Generate missing rows and append them as JSONL; return the number generated."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    rows = list(rows)
    row_by_qid: dict[str, dict[str, Any]] = {}
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid:
            raise ValueError("Every question record must have a non-empty qid")
        if qid in row_by_qid:
            raise ValueError(f"Duplicate question id: {qid}")
        if not isinstance(row.get("question"), str):
            raise ValueError(f"Question {qid!r} has no text")
        if not isinstance(row.get("split"), str) or "gt_answer" not in row:
            raise ValueError(f"Question {qid!r} needs split and gt_answer fields")
        row_by_qid[qid] = row

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    completed = _existing_qids(destination)
    unknown_qids = completed - row_by_qid.keys()
    if unknown_qids:
        raise ValueError(f"Output contains qids absent from input: {sorted(unknown_qids)[:5]}")
    pending = [row for row in rows if row["qid"] not in completed]
    tokenizer = llm.get_tokenizer()
    generated = 0

    for start in range(0, len(pending), chunk_size):
        chunk = pending[start : start + chunk_size]
        prompts = [prompt_builder(row["question"]) for row in chunk]
        formatted_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        outputs = llm.generate(formatted_prompts, sampling_params)
        if len(outputs) != len(chunk):
            raise RuntimeError("The model returned a different number of outputs than inputs")

        with destination.open("a", encoding="utf-8") as file:
            for row, prompt, request_output in zip(chunk, prompts, outputs):
                if not request_output.outputs:
                    raise RuntimeError(f"Model returned no completion for {row['qid']}")
                completion = request_output.outputs[0]
                token_count = len(completion.token_ids)
                mean_logprob = (
                    completion.cumulative_logprob / token_count
                    if token_count and completion.cumulative_logprob is not None
                    else None
                )
                record = {
                    "qid": row["qid"],
                    "split": row["split"],
                    "question": row["question"],
                    "gt_answer": row["gt_answer"],
                    "prompt": prompt,
                    "output": completion.text,
                    "parsed_answer": parse_answer(completion.text),
                    "mean_logprob": mean_logprob,
                    "n_output_tokens": token_count,
                    "finish_reason": completion.finish_reason,
                    "model": model_name,
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                generated += 1
    return generated


def generate_agent_a(
    questions_path: str | Path,
    output_path: str | Path,
    *,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    chunk_size: int = 128,
) -> int:
    """Load vLLM lazily, then run Agent A on every question not already generated."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError as error:
        raise ImportError(
            "Agent A generation requires vLLM and a supported GPU runtime. "
            "Install vLLM in the model-generation environment."
        ) from error

    rows = load_jsonl(questions_path)
    completed = _existing_qids(Path(output_path))
    unknown_qids = completed - {row.get("qid") for row in rows}
    if unknown_qids:
        raise ValueError(f"Output contains qids absent from input: {sorted(unknown_qids)[:5]}")
    if all(row["qid"] in completed for row in rows):
        return 0

    llm = LLM(model_name, dtype="float16", max_model_len=4096)
    sampling_params = SamplingParams(temperature=0, max_tokens=512, logprobs=1)
    return run_agent_a(
        rows,
        output_path,
        llm,
        sampling_params,
        model_name=model_name,
        chunk_size=chunk_size,
    )
