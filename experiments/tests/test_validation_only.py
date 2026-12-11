"""Verify tuning and catalogue evaluation run with no test file or test cache."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import full_rank
from diagnose_training import records
from intent_analysis import analyze
from tune_dccf import dev_result


UTF8_CAPTURE = {"capture_output": True, "encoding": "utf-8",
                "env": {**os.environ, "PYTHONIOENCODING": "utf-8"}}


class TestValidationOnly(unittest.TestCase):
    def test_parser_requires_an_exact_completed_train_dev_trace(self):
        trace = ("INFO:root:Data splits: train,dev\nBest Iter(dev)= 1\n"
                 "Dev After Training: (NDCG@10:0.4000)\n----- END: fixture -----\n")
        with TemporaryDirectory() as folder:
            log = Path(folder) / "run.txt"
            log.write_text(trace, encoding="utf-8")
            self.assertEqual(dev_result(log), (1, {"NDCG@10": "0.4000"}))
            for invalid in (trace.replace("train,dev", "train,dev,test"),
                            "Test Before Training: (NDCG@10:0.4000)\n" + trace,
                            trace.split("----- END:")[0]):
                log.write_text(invalid, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "validation-only"):
                    dev_result(log)

    def test_train_and_catalogue_eval_without_test_split(self):
        src = Path(__file__).resolve().parents[2] / "ReChorus/src"
        with TemporaryDirectory() as path:
            root = Path(path)
            data = root / "ReChorus/data"
            dataset = data / "Tiny"
            dataset.mkdir(parents=True)
            (dataset / "train.csv").write_text(
                "user_id\titem_id\ttime\n1\t1\t1\n1\t2\t2\n2\t1\t1\n2\t3\t2\n", encoding="utf-8",
            )
            (dataset / "dev.csv").write_text(
                "user_id\titem_id\ttime\tneg_items\n1\t3\t3\t[4,5]\n2\t2\t3\t[4,5]\n", encoding="utf-8",
            )
            log = root / "ReChorus/log/E5v2-test/DCCF-Tiny-s0.txt"
            model = root / "ReChorus/model/E5v2-test/DCCF-Tiny-s0.pt"
            proc = subprocess.run(
                [sys.executable, "main.py", "--model_name", "DCCF", "--dataset", "Tiny",
                 "--path", str(data), "--log_file", str(log), "--model_path", str(model),
                 "--gpu", "", "--epoch", "1", "--batch_size", "2", "--emb_size", "4",
                 "--n_intents", "2", "--num_workers", "0", "--main_metric", "NDCG@10",
                 "--dev_only", "--diagnostics", "--save_final_results", "0"],
                cwd=src, **UTF8_CAPTURE,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue((dataset / "BaseReader-dev-only.pkl").is_file())
            self.assertIn("Data splits: train,dev", log.read_text(encoding="utf-8"))
            self.assertNotIn("Test After Training:", log.read_text(encoding="utf-8"))
            self.assertEqual(len(records(log)), 1)
            with patch.object(full_rank, "ROOT", root):
                row, = full_rank.evaluate(log, torch.device("cpu"))
                intent_rows = list(analyze(log, dev_only=True))
            self.assertEqual((row["split"], row["rows"]), ("dev", 2))
            self.assertEqual({row["side"] for row in intent_rows}, {"user", "item"})
            self.assertTrue(all(row["prototypes"] == 2 for row in intent_rows))

    def test_full_catalogue_checkpoint_is_saved_before_the_test_split_is_read(self):
        src = Path(__file__).resolve().parents[2] / "ReChorus/src"
        with TemporaryDirectory() as path:
            root = Path(path)
            data = root / "ReChorus/data"
            dataset = data / "Tiny"
            dataset.mkdir(parents=True)
            (dataset / "train.csv").write_text(
                "user_id\titem_id\ttime\n1\t1\t1\n1\t2\t2\n2\t1\t1\n2\t3\t2\n", encoding="utf-8",
            )
            (dataset / "dev.csv").write_text(
                "user_id\titem_id\ttime\tneg_items\n1\t3\t3\t[4,5]\n2\t2\t3\t[4,5]\n", encoding="utf-8",
            )
            log_dir = root / "ReChorus/log/E2v2-test"
            model_dir = root / "ReChorus/model/E2v2-test"

            def train(run):
                return subprocess.run(
                    [sys.executable, "main.py", "--model_name", "DCCF", "--dataset", "Tiny",
                     "--path", str(data), "--log_file", str(log_dir / f"{run}.txt"),
                     "--model_path", str(model_dir / f"{run}.pt"), "--gpu", "", "--epoch", "2",
                     "--batch_size", "2", "--emb_size", "4", "--n_intents", "2", "--num_workers", "0",
                     "--main_metric", "NDCG@10", "--dev_selection", "full", "--test_final_only",
                     "--save_final_results", "0"],
                    cwd=src, **UTF8_CAPTURE,
                )

            missing_test = train("missing-test")
            self.assertNotEqual(missing_test.returncode, 0)
            self.assertIn("test.csv", missing_test.stderr)
            self.assertTrue((model_dir / "missing-test.pt").is_file())
            self.assertFalse((dataset / "BaseReader.pkl").exists())
            self.assertIn("Dev  After Training:", (log_dir / "missing-test.txt").read_text(encoding="utf-8"))

            (dataset / "test.csv").write_text(
                "user_id\titem_id\ttime\tneg_items\n1\t5\t4\t[2,4]\n2\t4\t4\t[3,5]\n", encoding="utf-8",
            )
            completed = train("full-dev")
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            log = log_dir / "full-dev.txt"
            trace = log.read_text(encoding="utf-8")
            self.assertIn("Dev checkpoint selection: full", trace)
            self.assertNotIn("Test Before Training", trace)
            self.assertLess(trace.index("Best Iter(dev)"), trace.index("Test After Training:"))
            checkpoints = [torch.load(model_dir / f"{name}.pt", weights_only=True)
                           for name in ("missing-test", "full-dev")]
            torch.testing.assert_close(*checkpoints, rtol=0, atol=0)
            with patch.object(full_rank, "ROOT", root):
                dev, test = full_rank.evaluate(log, torch.device("cpu"))
                dev_without_test, = full_rank.evaluate(log, torch.device("cpu"), dev_only=True)
            self.assertEqual(dev, dev_without_test)
            self.assertEqual(test["split"], "test")


if __name__ == "__main__":
    unittest.main()
