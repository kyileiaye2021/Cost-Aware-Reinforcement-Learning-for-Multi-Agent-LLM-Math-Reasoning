import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.math_project.data import extract_ground_truth, load_jsonl, prepare_gsm8k, write_jsonl
from src.math_project.evaluation import evaluate_policies
from src.math_project.features import (
    FEATURE_NAMES,
    answers_match,
    build_feature_records,
    extract_features,
    feature_vector,
    parse_answer,
)
from src.math_project.generation import run_agent_a


class DataTests(unittest.TestCase):
    def test_extract_ground_truth(self):
        self.assertEqual(extract_ground_truth("work\n#### 1,200"), "1200")
        with self.assertRaises(ValueError):
            extract_ground_truth("answer missing")

    def test_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "records.jsonl"
            records = [{"qid": "train_00000", "question": "What is 2 + 2?"}]
            write_jsonl(records, path)
            self.assertEqual(load_jsonl(path), records)

    def test_prepare_gsm8k_uses_seeded_train_split_and_keeps_official_test(self):
        class FakeDataset(list):
            def train_test_split(self, *, test_size, seed):
                self.split_args = (test_size, seed)
                return {
                    "train": [{"question": "train", "answer": "work #### 1"}],
                    "test": [{"question": "validation", "answer": "work #### 2"}],
                }

        train = FakeDataset()
        official_test = [{"question": "official test", "answer": "work #### 3"}]
        fake_dataset = {"train": train, "test": official_test}
        fake_module = SimpleNamespace(load_dataset=lambda *args: fake_dataset)
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "questions.jsonl"
            with patch.dict(sys.modules, {"datasets": fake_module}):
                records = prepare_gsm8k(output_path)
            self.assertEqual(train.split_args, (0.1, 42))
            self.assertEqual(
                [(row["qid"], row["split"]) for row in records],
                [("train_00000", "train"), ("val_00000", "val"), ("test_00000", "test")],
            )
            self.assertEqual(records[-1]["question"], "official test")
            with self.assertRaises(FileExistsError):
                with patch.dict(sys.modules, {"datasets": fake_module}):
                    prepare_gsm8k(output_path)


class FeatureTests(unittest.TestCase):
    def test_parse_answer_uses_final_marker(self):
        self.assertEqual(parse_answer("Step 1: 2 + 3 = 5\nFinal Answer: 5"), "5")
        self.assertEqual(parse_answer("The result is 42."), "42")
        self.assertIsNone(parse_answer("No numeric answer"))

    def test_feature_vector_and_arithmetic_consistency(self):
        features = extract_features(
            "What is 2 plus 3?",
            "Step 1: 2 + 3 = 5\nFinal Answer: 5",
            mean_logprob=-0.5,
        )
        self.assertEqual(tuple(features), FEATURE_NAMES)
        self.assertEqual(features["calculation_steps"], 1)
        self.assertEqual(features["valid_answer"], 1)
        self.assertEqual(features["arithmetic_consistent"], 1)
        self.assertAlmostEqual(features["confidence"], 0.6065306597)
        self.assertEqual(len(feature_vector(features)), len(FEATURE_NAMES))

    def test_inconsistent_arithmetic_and_missing_confidence(self):
        features = extract_features("Compute.", "Step 1: 4 * 3 = 10\nFinal Answer: 10", None)
        self.assertEqual(features["arithmetic_consistent"], 0)
        self.assertEqual(features["confidence"], 0.0)

    def test_build_feature_records_preserves_order_and_identity(self):
        records = build_feature_records(
            [
                {
                    "qid": "train_00000",
                    "split": "train",
                    "question": "What is 2 + 2?",
                    "output": "Final Answer: 4",
                    "mean_logprob": -0.5,
                    "parsed_answer": "4",
                }
            ]
        )
        self.assertEqual(records[0]["qid"], "train_00000")
        self.assertEqual(records[0]["split"], "train")
        self.assertEqual(len(records[0]["feature_vector"]), len(FEATURE_NAMES))

    def test_numeric_answer_comparison(self):
        self.assertTrue(answers_match("1,200", "1200"))
        self.assertFalse(answers_match(None, "0"))


class GenerationTests(unittest.TestCase):
    def test_generation_is_resumable_and_records_required_fields(self):
        class FakeTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"]

        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def get_tokenizer(self):
                return FakeTokenizer()

            def generate(self, prompts, sampling_params):
                self.calls += 1
                return [
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                text="Final Answer: 4",
                                token_ids=[1, 2],
                                cumulative_logprob=-1.0,
                                finish_reason="stop",
                            )
                        ]
                    )
                    for _ in prompts
                ]

        rows = [
            {
                "qid": "train_00000",
                "split": "train",
                "question": "What is 2 + 2?",
                "gt_answer": "4",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "a_solve.jsonl"
            llm = FakeLLM()
            generated = run_agent_a(
                rows,
                output_path,
                llm,
                object(),
                model_name="test-model",
            )
            self.assertEqual(generated, 1)
            self.assertEqual(run_agent_a(rows, output_path, llm, object(), model_name="test-model"), 0)
            self.assertEqual(llm.calls, 1)
            result = json.loads(output_path.read_text(encoding="utf-8").strip())
            self.assertEqual(result["parsed_answer"], "4")
            self.assertEqual(result["mean_logprob"], -0.5)


class EvaluationTests(unittest.TestCase):
    def test_uses_test_only_and_reports_total_calls(self):
        questions = [
            {"qid": "train_0", "split": "train", "gt_answer": "2"},
            {"qid": "test_0", "split": "test", "gt_answer": "4"},
        ]
        outcomes = {
            "Answer": {
                "test_0": {"parsed_answer": "0", "additional_calls": 0},
            },
            "Collaborate": {
                "test_0": {"parsed_answer": "4", "additional_calls": 2},
            },
            "Verify": {
                "test_0": {"parsed_answer": "4", "additional_calls": 1},
            },
        }
        summaries, details = evaluate_policies(
            questions,
            outcomes,
            {
                "always_answer": {"test_0": "Answer"},
                "controller_lambda_0.1": {"test_0": "Verify"},
            },
            policy_lambdas={"controller_lambda_0.1": 0.1},
        )
        self.assertEqual(summaries[0]["accuracy"], 0)
        self.assertEqual(summaries[1]["accuracy"], 1)
        self.assertEqual(summaries[1]["average_total_calls"], 2)
        self.assertEqual(len(details), 2)
        self.assertEqual(details[1]["qid"], "test_0")


if __name__ == "__main__":
    unittest.main()
