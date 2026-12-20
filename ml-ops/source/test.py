"""Smoke-test the deployed SageMaker endpoint with a bundled MNIST '5' image."""

import argparse
import io
import json
import sys
from pathlib import Path

import boto3
import numpy as np
from PIL import Image, ImageOps

from naming import endpoint_name

HERE = Path(__file__).resolve().parent

# Must match the normalization used in ml-ops/source/code/mnist.py and lambda/app.py.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def preprocess_image(image_bytes):
    """Resize and normalize raw image bytes to the model input tensor."""
    img = Image.open(io.BytesIO(image_bytes))
    img.load()
    img = ImageOps.grayscale(img).resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MNIST_MEAN) / MNIST_STD
    return arr.reshape((1, 1, 28, 28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack_name", help="CloudFormation stack / pipeline name")
    parser.add_argument("commit_id", help="Git commit SHA from CodeBuild")
    parser.add_argument(
        "--image",
        default=str(HERE / "sample_5.png"),
        help="Path to a sample image (defaults to the bundled MNIST '5')",
    )
    parser.add_argument("--expected-label", type=int, default=5)
    args = parser.parse_args()

    name = endpoint_name(args.stack_name, args.commit_id)
    image_bytes = Path(args.image).read_bytes()
    payload = json.dumps(preprocess_image(image_bytes).tolist())

    runtime = boto3.client("runtime.sagemaker")
    response = runtime.invoke_endpoint(
        EndpointName=name,
        ContentType="application/json",
        Body=payload,
    )
    result = response["Body"].read().decode("utf-8")
    probabilities = np.asarray(json.loads(result), dtype=np.float32).reshape(-1)
    prediction = int(probabilities.argmax())

    print(f"Endpoint: {name}")
    print(f"Probabilities: {probabilities.tolist()}")
    print(f"Predicted digit: {prediction} (expected {args.expected_label})")

    if prediction != args.expected_label:
        print("Model prediction failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
