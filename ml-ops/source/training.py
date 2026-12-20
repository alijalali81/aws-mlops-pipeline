"""Download MNIST, run a SageMaker PyTorch training job, and deploy an endpoint."""

import argparse
import gzip
import hashlib
import shutil
import time
from pathlib import Path

import requests
import sagemaker
from sagemaker.pytorch import PyTorch

from naming import endpoint_name, job_name

HERE = Path(__file__).resolve().parent

MNIST_MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def download_mnist(dest_dir):
    """Download and extract the raw MNIST files expected by torchvision."""
    raw_dir = Path(dest_dir) / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for filename, expected_md5 in MNIST_FILES.items():
        extracted = raw_dir / filename[: -len(".gz")]
        if extracted.exists():
            continue

        url = MNIST_MIRROR + filename
        gz_path = raw_dir / filename
        print(f"Downloading {url}")
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(gz_path, "wb") as fh:
                for chunk in response.iter_content(chunk_size=1 << 16):
                    fh.write(chunk)

        digest = hashlib.md5(gz_path.read_bytes()).hexdigest()
        if digest != expected_md5:
            gz_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {filename}: {digest} != {expected_md5}"
            )

        with gzip.open(gz_path, "rb") as src, open(extracted, "wb") as dst:
            shutil.copyfileobj(src, dst)
        gz_path.unlink()

    return raw_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", help="SageMaker execution role ARN")
    parser.add_argument("bucket", help="S3 bucket used for training data")
    parser.add_argument("stack_name", help="CloudFormation stack / pipeline name")
    parser.add_argument("commit_id", help="Git commit SHA from CodeBuild")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--endpoint-instance-type", default="ml.m5.large")
    parser.add_argument("--framework-version", default="2.1")
    parser.add_argument("--py-version", default="py310")
    parser.add_argument("--prefix", default="sagemaker/pytorch-mnist")
    args = parser.parse_args()

    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.gmtime())
    training_job_name = job_name(args.stack_name, args.commit_id, timestamp)
    deployed_endpoint_name = endpoint_name(args.stack_name, args.commit_id)

    data_dir = HERE / "data"
    download_mnist(data_dir)

    sagemaker_session = sagemaker.Session()
    inputs = sagemaker_session.upload_data(
        path=str(data_dir),
        bucket=args.bucket,
        key_prefix=args.prefix,
    )
    print(f"Uploaded training data to {inputs}")

    estimator = PyTorch(
        entry_point="mnist.py",
        source_dir=str(HERE / "code"),
        role=args.role,
        framework_version=args.framework_version,
        py_version=args.py_version,
        instance_count=1,
        instance_type=args.instance_type,
        hyperparameters={"epochs": args.epochs, "backend": "gloo"},
    )

    print(f"Training job name: {training_job_name}")
    estimator.fit({"training": inputs}, job_name=training_job_name)

    print(f"Deploying endpoint: {deployed_endpoint_name}")
    estimator.deploy(
        initial_instance_count=1,
        instance_type=args.endpoint_instance_type,
        endpoint_name=deployed_endpoint_name,
    )
    print(f"Endpoint ready: {deployed_endpoint_name}")


if __name__ == "__main__":
    main()
