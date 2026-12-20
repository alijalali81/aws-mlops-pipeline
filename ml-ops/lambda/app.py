"""Chalice serverless API that forwards MNIST images to a SageMaker endpoint."""

import base64
import binascii
import io
import json
import os

import boto3
import numpy as np
from chalice import BadRequestError, Chalice
from PIL import Image, ImageOps, UnidentifiedImageError

app = Chalice(app_name="mnist-predictor")
app.debug = os.environ.get("CHALICE_DEBUG", "").lower() == "true"

# Must match the normalization used in ml-ops/source/code/mnist.py.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def preprocess_image(data_base64):
    """Decode a base64 image and normalize it to the MNIST model input tensor."""
    try:
        img_bytes = base64.b64decode(data_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadRequestError("'data' must be valid base64-encoded image bytes.") from exc

    try:
        img = Image.open(io.BytesIO(img_bytes))
        img.load()
        img = ImageOps.grayscale(img).resize((28, 28), Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise BadRequestError("'data' must decode to a valid image.") from exc

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MNIST_MEAN) / MNIST_STD
    return arr.reshape((1, 1, 28, 28))


def predict(data_base64, endpoint_name=None, runtime_client=None):
    """Invoke the SageMaker endpoint and return the predicted digit."""
    endpoint = endpoint_name or os.environ.get("ENDPOINT_NAME")
    if not endpoint:
        raise BadRequestError("Server is missing ENDPOINT_NAME configuration.")

    tensor = preprocess_image(data_base64)
    payload = json.dumps(tensor.tolist())

    client = runtime_client or boto3.client("runtime.sagemaker")
    response = client.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="application/json",
        Body=payload,
    )
    result = json.loads(response["Body"].read().decode("utf-8"))
    probabilities = np.asarray(result, dtype=np.float32).reshape(-1)
    prediction = int(probabilities.argmax())

    return {
        "prediction": prediction,
        "probabilities": [round(float(p), 6) for p in probabilities.tolist()],
    }


@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}


@app.route("/", methods=["POST"])
def index():
    body = app.current_request.json_body
    if not isinstance(body, dict) or "data" not in body:
        raise BadRequestError("Missing image data ('data' base64 field).")
    return predict(body["data"])
