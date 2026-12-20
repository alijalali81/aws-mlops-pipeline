"""Tests for the Chalice Lambda handler and image preprocessing."""

import base64
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = ROOT / "ml-ops" / "source" / "sample_5.png"

sys.path.insert(0, str(ROOT / "ml-ops" / "source"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lambda_app = load_module("lambda_app", ROOT / "ml-ops" / "lambda" / "app.py")
source_test = load_module("source_test", ROOT / "ml-ops" / "source" / "test.py")


class FakeRuntime:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        body = io.BytesIO(json.dumps(self.probabilities).encode("utf-8"))
        return {"Body": body}


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.raw = SAMPLE_IMAGE.read_bytes()
        self.b64 = base64.b64encode(self.raw).decode()

    def test_preprocess_shape_and_normalization(self):
        tensor = lambda_app.preprocess_image(self.b64)
        self.assertEqual(tensor.shape, (1, 1, 28, 28))
        self.assertEqual(tensor.dtype, np.float32)

        pixels = tensor * lambda_app.MNIST_STD + lambda_app.MNIST_MEAN
        self.assertGreaterEqual(float(pixels.min()), -1e-4)
        self.assertLessEqual(float(pixels.max()), 1.0001)
        self.assertGreater(float(tensor.std()), 0.0)

    def test_lambda_and_source_test_use_same_preprocessing(self):
        from_lambda = lambda_app.preprocess_image(self.b64)
        from_source = source_test.preprocess_image(self.raw)
        np.testing.assert_allclose(from_lambda, from_source, rtol=1e-6, atol=1e-6)

    def test_invalid_base64_raises_bad_request(self):
        with self.assertRaises(lambda_app.BadRequestError):
            lambda_app.preprocess_image("not-valid-base64!!!")

    def test_invalid_image_raises_bad_request(self):
        bad = base64.b64encode(b"not an image").decode()
        with self.assertRaises(lambda_app.BadRequestError):
            lambda_app.preprocess_image(bad)


class TestPredict(unittest.TestCase):
    def setUp(self):
        self.b64 = base64.b64encode(SAMPLE_IMAGE.read_bytes()).decode()
        self.probabilities = [0.01] * 10
        self.probabilities[5] = 0.91

    def test_predict_returns_digit_and_probabilities(self):
        runtime = FakeRuntime([self.probabilities])
        result = lambda_app.predict(
            self.b64, endpoint_name="test-endpoint", runtime_client=runtime
        )

        self.assertEqual(result["prediction"], 5)
        self.assertEqual(len(result["probabilities"]), 10)
        self.assertAlmostEqual(result["probabilities"][5], 0.91, places=5)

        self.assertEqual(len(runtime.calls), 1)
        call = runtime.calls[0]
        self.assertEqual(call["EndpointName"], "test-endpoint")
        self.assertEqual(call["ContentType"], "application/json")
        payload = np.asarray(json.loads(call["Body"]))
        self.assertEqual(payload.shape, (1, 1, 28, 28))

    def test_predict_uses_endpoint_from_environment(self):
        runtime = FakeRuntime([self.probabilities])
        with mock.patch.dict("os.environ", {"ENDPOINT_NAME": "env-endpoint"}):
            lambda_app.predict(self.b64, runtime_client=runtime)
        self.assertEqual(runtime.calls[0]["EndpointName"], "env-endpoint")

    def test_missing_endpoint_raises_bad_request(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(lambda_app.BadRequestError):
                lambda_app.predict(self.b64, runtime_client=FakeRuntime([]))

    def test_health_route(self):
        self.assertEqual(lambda_app.health(), {"status": "ok"})


class TestNaming(unittest.TestCase):
    def test_endpoint_name_is_sanitized(self):
        naming = load_module("naming_for_lambda_test", ROOT / "ml-ops" / "source" / "naming.py")
        self.assertEqual(naming.endpoint_name("my_stack.name", "abcdef123456"), "my-stack-name-abcdef1")
        self.assertEqual(naming.endpoint_name("MyStack", "1234567890"), "MyStack-1234567")
        long_name = naming.endpoint_name("x" * 80, "abcdef")
        self.assertLessEqual(len(long_name), 63)
        self.assertEqual(long_name, "x" * 20 + "-abcdef")

    def test_job_name_format(self):
        naming = load_module("naming_for_lambda_test2", ROOT / "ml-ops" / "source" / "naming.py")
        self.assertEqual(
            naming.job_name("mnist-mlops", "abcdef123456", "2026-01-02-03-04-05"),
            "mnist-mlops-abcdef1-2026-01-02-03-04-05",
        )


if __name__ == "__main__":
    unittest.main()
