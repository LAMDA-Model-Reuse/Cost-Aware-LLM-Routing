"""All eight fitted router checkpoints must reproduce quality/cost predictions."""
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
from scripts.checks import smoke_all_methods as smoke
from train import create_router
from utils.routing_experiment import load_checkpoint, save_checkpoint


class CheckpointRoundTripTest(unittest.TestCase):
    def test_eight_checkpoint_predictions_are_identical(self):
        previous = Path.cwd()
        threads = torch.get_num_threads()
        level = logging.getLogger().level
        try:
            torch.set_num_threads(1)
            logging.getLogger().setLevel(logging.INFO)
            with tempfile.TemporaryDirectory(prefix="orbit-checkpoints-") as tmp:
                directory = Path(tmp)
                os.chdir(ROOT)
                base = smoke._prepare(directory, real=False, benchmarks=["XRouteBench"])["XRouteBench"]
                os.chdir(directory)
                for method in ["CarrotRouter", "mlp", "knn", "GraphRouter", "SaveRouter", "UniRoute", "EmbedLLM", "MIRT"]:
                    with self.subTest(method=method):
                        captured = []
                        def construct(args):
                            router = create_router(args)
                            captured.append(router)
                            return router
                        with patch.object(smoke, "create_router", side_effect=construct):
                            result = smoke._run(base, method, directory, directory, None, False)
                        self.assertEqual(result["status"], "PASS")
                        router = captured[0]
                        embeddings = router.embedder.run_embed(texts=router.test_df["prompt"].tolist())
                        expected = router.predict(embeddings)
                        path = directory / f"{method}.pt"
                        save_checkpoint(router, path)
                        restored = load_checkpoint(path, router.train_df, router.test_df, router.model_list)
                        actual = restored.predict(embeddings)
                        for left, right in zip(expected, actual):
                            np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-7)
        finally:
            os.chdir(previous)
            torch.set_num_threads(threads)
            logging.getLogger().setLevel(level)


if __name__ == "__main__":
    unittest.main()
