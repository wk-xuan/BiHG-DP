import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
from src.evaluate.frozen_fpr import apply_frozen_fpr_budgets, freeze_validation_fpr_budgets


PROJECT = Path(__file__).resolve().parents[1]
VALIDATION_LABELS = [1, 0, 1, 0, 1] + [0] * 18
VALIDATION_SCORES = [.98, .95, .88, .85, .80] + [.01] * 18
TEST_LABELS = [0, 1, 0, 1, 0, 0]
TEST_SCORES = [.98, .98, .90, .89, .84, .02]


class FrozenFprTests(unittest.TestCase):
    def test_integer_caps_and_frozen_threshold_transfer(self):
        selection = freeze_validation_fpr_budgets(VALIDATION_LABELS, VALIDATION_SCORES)
        self.assertEqual([selection[p]["fpBudget"] for p in ("1", "5", "10")], [0, 1, 2])
        self.assertEqual([selection[p]["threshold"] for p in ("1", "5", "10")], [.98, .88, .80])
        points = apply_frozen_fpr_budgets(TEST_LABELS, TEST_SCORES, selection)
        self.assertEqual([points[p]["threshold"] for p in ("1", "5", "10")], [.98, .88, .80])
        self.assertEqual([points[p]["fp"] for p in ("1", "5", "10")], [1, 2, 3])
        self.assertEqual([points[p]["recall"] for p in ("1", "5", "10")], [.5, 1., 1.])
        self.assertEqual([points[p]["budget_met"] for p in ("1", "5", "10")], [False] * 3)
        self.assertEqual(points["1"]["fpr"], .25)
        self.assertEqual(points["1"]["precision"], .5)
        self.assertEqual(points["1"]["validationSelection"], selection["1"])

    def test_tied_scores_and_reject_all(self):
        selection = freeze_validation_fpr_budgets([1, 0], [1., 1.])
        self.assertEqual(selection["1"]["decisionRule"], "rejectAll")
        points = apply_frozen_fpr_budgets([1, 0], [1., 1.], selection)
        self.assertIsNone(points["1"]["threshold"])
        self.assertEqual((points["1"]["tp"], points["1"]["fp"]), (0, 0))
        self.assertTrue(points["1"]["budget_met"])

    def test_single_class_and_invalid_selections(self):
        self.assertIsNone(freeze_validation_fpr_budgets([1], [1.]))
        self.assertIsNone(apply_frozen_fpr_budgets(TEST_LABELS, TEST_SCORES, None))
        selection = freeze_validation_fpr_budgets(VALIDATION_LABELS, VALIDATION_SCORES)
        self.assertIsNone(apply_frozen_fpr_budgets([1], [1.], selection)["5"]["budget_met"])
        selection["1"]["selection_split"] = "test"
        with self.assertRaisesRegex(ValueError, "must come from validation"):
            apply_frozen_fpr_budgets(TEST_LABELS, TEST_SCORES, selection)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            freeze_validation_fpr_budgets([0, 1], [1.01, 0.])

    def test_offline_cli_uses_archive_prefix_lengths_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            validation, test, output = [Path(folder) / f"{name}.json" for name in ("val", "test", "out")]
            validation.write_text(json.dumps({"records": [
                {"y_true": label, "y_score": score, "prefix_length": length}
                for label, score, length in zip([0, *VALIDATION_LABELS], [1., *VALIDATION_SCORES],
                                                [1, *([2] * len(VALIDATION_LABELS))], strict=True)
            ]}), encoding="utf-8")
            test.write_text(json.dumps({"split": "test", "testPredictions": {
                "binaryLabels": TEST_LABELS, "deviationScores": TEST_SCORES,
                "prefixLengths": [2] * len(TEST_LABELS),
            }}), encoding="utf-8")
            command = [sys.executable, "run.py", "evaluate-fpr", "--validation", str(validation),
                       "--test", str(test), "--output", str(output)]
            result = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = output.read_bytes()
            self.assertEqual(json.loads(saved)["frozen_validation_fpr_budgets"]["1"]["threshold"], .98)
            result = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(output.read_bytes(), saved)

    def test_saved_run_and_legacy_run_on_inference_command(self):
        config = SimpleNamespace(model=SimpleNamespace(backend="native", name="BiHG-DP"),
                                 dataset=SimpleNamespace(name="helpdesk"))
        prepared = SimpleNamespace(testSamples=[{"relativeTarget": y} for y in TEST_LABELS],
                                   caseSplit=SimpleNamespace(testIds=["case1"]))
        modules = {
            "torch": SimpleNamespace(load=lambda *args, **kwargs: {}),
            "src.preprocessing.preprocessor": SimpleNamespace(prepare_testing=lambda *args: prepared),
            "src.train.runtime": SimpleNamespace(score_native=lambda *args: (None, TEST_LABELS, TEST_SCORES)),
        }
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
            run_info = {"decisionThreshold": .5, "validationF1Threshold": .9}
            for new_run in (False, True):
                with self.subTest(new_run=new_run):
                    if new_run:
                        run_info["validationFprBudgets"] = freeze_validation_fpr_budgets(
                            VALIDATION_LABELS, VALIDATION_SCORES,
                        )
                    test_json = Path(folder) / f"out_{new_run}.json"
                    args = Namespace(run_dir=Path(folder), output=test_json, data=None, device="cpu")
                    with patch.object(run, "load_run", return_value=(config, run_info, "unused.pt")):
                        run.test(args)
                    payload = json.loads(test_json.read_bytes())
                    self.assertEqual(payload["fixed_0_5"]["threshold"], .5)
                    self.assertEqual(payload["validation_max_f1"]["threshold"], .9)
                    self.assertEqual("frozen_validation_fpr_budgets" in payload, new_run)
                    if new_run:
                        self.assertEqual(payload["frozen_validation_fpr_budgets"]["10"]["threshold"], .8)


if __name__ == "__main__":
    unittest.main()
