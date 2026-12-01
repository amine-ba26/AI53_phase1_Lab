from __future__ import annotations

import hashlib
import json
import importlib.metadata
import platform
import subprocess
from pathlib import Path

import torch


def training_data_identity(
    train_manifest: Path = Path("data/processed/manifests/train.csv"),
    validation_manifest: Path = Path("data/processed/manifests/validation.csv"),
) -> str:
    """Return a deterministic identity for the training + validation manifests.

    This helper is provided because the final evaluator uses the same identity
    to verify that the selected MLflow Run matches the current prepared data.
    Do not hard-code the value.
    """
    paths = (train_manifest, validation_manifest)
    if any(not path.exists() for path in paths):
        return "unavailable"

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_run_manifest(params: dict, device: str, mlflow_run_id: str) -> dict:
    """Build experiment provenance metadata.

    """
    git_commit = "unknown"
    git_dirty = True
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
        )
        if commit.returncode == 0:
            git_commit = commit.stdout.strip()
        if status.returncode == 0:
            git_dirty = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    def package_version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "unavailable"

    cuda_runtime = "unavailable"
    if torch.cuda.is_available():
        cuda_runtime = torch.version.cuda or "available"

    train_params = params.get("train", {})
    return {
        "git": {
            "commit": git_commit,
            "dirty": git_dirty,
        },
        "data": {
            "training_data_identity": training_data_identity(),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "torchvision": package_version("torchvision"),
            "dvc": package_version("dvc"),
            "mlflow": package_version("mlflow"),
            "platform": platform.platform(),
            "cuda_runtime": cuda_runtime,
        },
        "execution": {
            "device": str(device),
            "random_state": int(train_params.get("random_state", 0)),
            "mlflow_run_id": mlflow_run_id,
        },
        "configuration": {
            "image_size": int(params.get("data", {}).get("image_size", 0)),
            "training": dict(train_params),
            "augmentation": dict(params.get("augmentation", {})),
        },
    }


def write_run_manifest(params: dict, device: str, mlflow_run_id: str, path: Path) -> dict:
    manifest = build_run_manifest(params, device, mlflow_run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
