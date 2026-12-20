"""Tests for the SageMaker PyTorch training script and inference handlers."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
except ImportError:  # pragma: no cover - torch is installed in CI
    torch = None


def load_mnist_module():
    path = ROOT / "ml-ops" / "source" / "code" / "mnist.py"
    spec = importlib.util.spec_from_file_location("mnist_training", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mnist_training"] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "torch is not installed")
class TestMnistScript(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mnist = load_mnist_module()

    def test_net_forward_shape_and_log_softmax(self):
        model = self.mnist.Net()
        output = model(torch.zeros(2, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (2, 10))
        logsumexp = torch.logsumexp(output, dim=1)
        self.assertTrue(torch.allclose(logsumexp, torch.zeros(2), atol=1e-5))

    def test_save_and_load_round_trip(self):
        model = self.mnist.Net()
        with tempfile.TemporaryDirectory() as tmp:
            self.mnist.save_model(model, tmp)
            self.assertTrue((Path(tmp) / "model.pth").exists())
            loaded = self.mnist.model_fn(tmp)

        self.assertFalse(loaded.training)
        for expected, actual in zip(model.parameters(), loaded.parameters()):
            self.assertTrue(torch.allclose(expected.cpu(), actual.cpu()))

    def test_model_fn_loads_legacy_data_parallel_checkpoint(self):
        model = self.mnist.Net()
        legacy_state = {f"module.{key}": value for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(legacy_state, Path(tmp) / "model.pth")
            loaded = self.mnist.model_fn(tmp)
        for expected, actual in zip(model.parameters(), loaded.parameters()):
            self.assertTrue(torch.allclose(expected.cpu(), actual.cpu()))

    def test_inference_handlers(self):
        input_data = torch.zeros(1, 1, 28, 28)
        tensor = self.mnist.input_fn(json.dumps(input_data.tolist()), "application/json")
        self.assertEqual(tuple(tensor.shape), (1, 1, 28, 28))

        model = self.mnist.Net().eval()
        probabilities = self.mnist.predict_fn(tensor, model)
        self.assertEqual(tuple(probabilities.shape), (1, 10))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)

        body = self.mnist.output_fn(probabilities, "application/json")
        decoded = json.loads(body)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(len(decoded[0]), 10)

    def test_inference_handlers_reject_unsupported_content_type(self):
        with self.assertRaises(ValueError):
            self.mnist.input_fn("data", "text/csv")
        with self.assertRaises(ValueError):
            self.mnist.output_fn(torch.zeros(1, 10), "text/csv")


if __name__ == "__main__":
    unittest.main()
