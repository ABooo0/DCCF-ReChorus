"""Verify tuning and catalogue evaluation run with no test file or test cache."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import full_rank
from diagnose_training import records
from intent_analysis import analyze


class TestValidationOnly(unittest.TestCase):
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
                cwd=src, capture_output=True, text=True,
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


if __name__ == "__main__":
    unittest.main()
