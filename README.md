# AWS MLOps Workshop: SageMaker + CodePipeline + Serverless Inference

[![Tests](https://github.com/alijalali81/aws-mlops-workshop/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/aws-mlops-workshop/actions/workflows/tests.yml)

An end-to-end MLOps reference project on AWS. A GitHub push can train an MNIST
classifier with **Amazon SageMaker**, deploy it as a real-time endpoint, run an
automated smoke test against that endpoint, and expose it through a **Chalice**
serverless API backed by **AWS Lambda**.

```mermaid
flowchart LR
    GH[GitHub repo] --> CP[CodePipeline]
    CP --> CB1[CodeBuild: training.py]
    CB1 --> SM[SageMaker training job]
    SM --> EP[SageMaker endpoint]
    CP --> CB2[CodeBuild: test.py]
    CB2 --> EP
    API[Chalice API / Lambda] --> EP
```

## What's in this repo

| Path | Purpose |
|---|---|
| `ml-ops/infra/pipeline.yaml` | CloudFormation stack: S3 buckets, CodePipeline, CodeBuild projects, SageMaker / CodeBuild / Pipeline IAM roles |
| `ml-ops/source/training.py` | Downloads MNIST, uploads it to S3, launches a SageMaker PyTorch training job and deploys the endpoint |
| `ml-ops/source/code/mnist.py` | PyTorch training script + SageMaker inference handlers (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) |
| `ml-ops/source/test.py` | Sends the bundled `sample_5.png` image to the deployed endpoint and fails if the predicted digit is not 5 |
| `ml-ops/source/naming.py` | Shared, deterministic SageMaker job / endpoint naming helpers |
| `ml-ops/lambda/app.py` | Chalice app: accepts a base64 image over `POST /`, normalizes it and forwards it to the SageMaker endpoint |
| `ml-ops/lambda/post.sh` | Sends `sample_5.png` to the deployed Chalice API |
| `tests/` | Unit tests for the Lambda handler, preprocessing parity, PyTorch model / handlers and CloudFormation template |

## Prerequisites

- AWS account with permissions to create CloudFormation stacks, IAM roles,
  SageMaker resources, CodePipeline, CodeBuild, S3 and Lambda resources
- [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) configured (`aws sts get-caller-identity` should work)
- Python 3.11+ and `pip`
- An **AWS CodeStar Connections** GitHub connection (AWS Console:
  **Developer Tools > Settings > Connections > Create connection**) approved for
  the repository. Copy its ARN.

## 1. Deploy the CI/CD pipeline

Use a lowercase, hyphenated stack name (for example `mnist-mlops`):

```bash
aws cloudformation deploy \
  --template-file ml-ops/infra/pipeline.yaml \
  --stack-name mnist-mlops \
  --parameter-overrides \
    Email=you@example.com \
    ConnectionArn=arn:aws:codestar-connections:us-east-1:123456789012:connection/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
    Repo=alijalali81/aws-mlops-workshop \
    Branch=main \
  --capabilities CAPABILITY_IAM
```

The stack creates:

- `ArtifactStoreBucket` and `DataBucket` (versioned S3 buckets)
- CodeBuild projects `ModelTrainingProject` and `TestEndpointProjectQA`
- CodePipeline `mnist-mlops` with stages **Source → Build_and_Train → Test_Model**
- An SNS topic that emails you pipeline notifications

Start a pipeline run manually:

```bash
aws codepipeline start-pipeline-execution --name mnist-mlops
```

You can also add an Amazon EventBridge rule on GitHub webhook events to trigger
the pipeline automatically on every push.

### What the pipeline does

1. **Source** pulls the repository as a ZIP artifact through the CodeStar connection.
2. **Build_and_Train** runs `ml-ops/source/training.py` (Python 3.11 on
   `aws/codebuild/standard:7.0`):
   - downloads MNIST from the public mirror and verifies MD5 checksums
   - uploads the data to `DataBucket`
   - launches a SageMaker PyTorch 2.1 (Python 3.10) training job on `ml.m5.large`
   - deploys the model to endpoint `<stack>-<short-sha>` on `ml.m5.large`
3. **Test_Model** runs `ml-ops/source/test.py`, which normalizes the bundled
   MNIST `5` image exactly like the model input, invokes the endpoint and fails
   the pipeline if the prediction is not `5`.

### Local run (without CodePipeline)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r ml-ops/source/requirements.txt

python ml-ops/source/training.py \
  arn:aws:iam::<account-id>:role/mnist-mlops-sagemaker-role \
  mnist-mlops-pipeline-data-<account-id> \
  mnist-mlops \
  <7-char-commit-sha>
```

Useful options: `--epochs 5` (default), `--instance-type ml.m5.large`,
`--endpoint-instance-type ml.m5.large`.

## 2. Deploy the serverless prediction API

The Chalice app lives in `ml-ops/lambda`. It needs the `ENDPOINT_NAME`
environment variable; edit `ml-ops/lambda/.chalice/config.json` and replace
`REPLACE_WITH_SAGEMAKER_ENDPOINT_NAME` with the endpoint printed by the pipeline
(for example `mnist-mlops-a1b2c3d`).

```bash
cd ml-ops/lambda
python3 -m pip install -r requirements-dev.txt
chalice deploy --stage dev
```

Send the bundled sample image:

```bash
./post.sh
# or: ./post.sh /path/to/digit.png
```

Example response:

```json
{
  "prediction": 5,
  "probabilities": [0.000001, 0.000002, 0.000004, 0.00001, 0.000003, 0.99995, 0.000001, 0.000002, 0.00002, 0.000007]
}
```

Missing or invalid base64 / image data returns HTTP 400. The API normalizes
inputs with the same MNIST mean (`0.1307`) and standard deviation (`0.3081`)
used during training.

## 3. Run the tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

python -m unittest discover -s tests -v
```

The suite covers:

- base64/image preprocessing and normalization parity between the Lambda app
  and `ml-ops/source/test.py`
- Lambda prediction logic with a mocked SageMaker runtime client
- PyTorch model forward pass, checkpoint save/load (including legacy
  `DataParallel` checkpoints) and SageMaker inference handlers
- CloudFormation template structure and embedded CodeBuild buildspecs
- `cfn-lint` validation of `ml-ops/infra/pipeline.yaml` (run in CI)

## Cost and cleanup

SageMaker training instances and real-time endpoints are billed by the hour.
The default `ml.m5.large` instance types keep the demo inexpensive, but
**remember to clean up**:

```bash
# Delete the serverless API
(cd ml-ops/lambda && chalice delete --stage dev)

# Delete the SageMaker endpoint(s) and models
aws sagemaker list-endpoints --query "Endpoints[?starts_with(EndpointName, 'mnist-mlops')].EndpointName" --output text
aws sagemaker delete-endpoint --endpoint-name <endpoint-name>
aws sagemaker list-models --query "Models[?starts_with(ModelName, 'mnist-mlops')].ModelName" --output text

# Empty the S3 buckets (CloudFormation cannot delete non-empty buckets)
aws s3 rm "s3://mnist-mlops-pipeline-artifact-store-<account-id>" --recursive
aws s3 rm "s3://mnist-mlops-pipeline-data-<account-id>" --recursive

# Delete the CloudFormation stack
aws cloudformation delete-stack --stack-name mnist-mlops
```

## What was modernized

This repository started as a 2020 workshop using Python 3.6 and Python 2-era
libraries. It now uses:

- CodeStar Connections instead of storing a GitHub personal access token in
  CloudFormation parameters
- CodeBuild `standard:7.0` with Python 3.11 and corrected source paths
- SageMaker PyTorch 2.1 (Python 3.10) on `ml.m5.large`, with SageMaker SDK v2
  and explicit inference handlers returning probabilities
- Pillow 10+ (`Image.Resampling.LANCZOS`), NumPy 1.26+ and no OpenCV / `wget`
  dependency in the test stage
- A bundled, deterministic MNIST sample image (the previous external image URL
  returns 404)
- Consistent MNIST normalization across training, endpoint smoke test and the
  Lambda API
- Unit tests and GitHub Actions CI
