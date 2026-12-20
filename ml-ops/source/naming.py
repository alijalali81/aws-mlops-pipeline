"""Shared naming helpers for SageMaker jobs and endpoints."""

import re

MAX_NAME_LENGTH = 63


def sanitize_stack_name(stack_name):
    """Return a SageMaker-safe version of a CloudFormation stack name."""
    safe = re.sub(r"[^A-Za-z0-9-]", "-", stack_name).strip("-")
    return safe[:20].strip("-") or "mnist"


def endpoint_name(stack_name, commit_id):
    """Endpoint name shared by training.py and test.py."""
    return f"{sanitize_stack_name(stack_name)}-{commit_id[:7]}"[:MAX_NAME_LENGTH]


def job_name(stack_name, commit_id, timestamp):
    """Unique SageMaker training job name for a pipeline execution."""
    safe_stack = sanitize_stack_name(stack_name)
    name = f"{safe_stack}-{commit_id[:7]}-{timestamp}"
    return name[:MAX_NAME_LENGTH].rstrip("-")
