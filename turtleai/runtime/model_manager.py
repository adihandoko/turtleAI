"""Local GGUF model registry and offline verification (Phase 2)."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel

from turtleai.config import ModelConfig

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = {1, 2, 3}
REMOTE_SCHEMES = {"http", "https", "ftp", "ftps", "s3", "gs", "hf", "ssh"}


class ModelError(Exception):
    """Base error for model management failures."""


class OfflineVerificationError(ModelError):
    """Raised when a configured path or resource violates offline-only guarantees."""


class ModelInfo(BaseModel):
    """Metadata and validation status for a local GGUF model file."""

    name: str
    path: Path
    size_bytes: int
    gguf_version: int | None = None
    is_valid_gguf: bool = False
    sha256: str | None = None


def ensure_local_path(raw_path: str, label: str = "path") -> Path:
    """Reject remote URLs and return a local filesystem Path."""
    stripped = raw_path.strip()
    if not stripped:
        raise OfflineVerificationError(f"{label} cannot be empty.")

    parsed = urlparse(stripped)
    if parsed.scheme.lower() in REMOTE_SCHEMES:
        raise OfflineVerificationError(
            f"Remote URL is forbidden in offline mode for {label}: '{raw_path}'"
        )
    return Path(stripped)


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a local file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class ModelManager:
    """Manages local GGUF models and verifies offline availability."""

    def __init__(
        self,
        config: ModelConfig,
        models_dir: str | Path = "./models",
    ) -> None:
        self.config = config
        self.models_dir = Path(models_dir)

    def inspect_gguf(self, path: Path, compute_sha256: bool = False) -> ModelInfo:
        """Inspect a local file and verify its GGUF magic header and version."""
        if not path.exists():
            raise ModelError(f"Model file not found: {path}")
        if not path.is_file():
            raise ModelError(f"Model path is not a regular file: {path}")

        size_bytes = path.stat().st_size
        gguf_version: int | None = None
        is_valid = False

        if size_bytes >= 8:
            with path.open("rb") as handle:
                header = handle.read(8)
            if header[:4] == GGUF_MAGIC:
                version = struct.unpack("<I", header[4:8])[0]
                gguf_version = version
                is_valid = version in SUPPORTED_GGUF_VERSIONS

        digest = compute_file_sha256(path) if (compute_sha256 and is_valid) else None
        return ModelInfo(
            name=path.stem,
            path=path,
            size_bytes=size_bytes,
            gguf_version=gguf_version,
            is_valid_gguf=is_valid,
            sha256=digest,
        )

    def verify_model(
        self,
        model_path: str | Path | None = None,
        compute_sha256: bool = False,
    ) -> ModelInfo:
        """Verify that the target (or configured) model is local and valid GGUF."""
        raw = str(model_path) if model_path is not None else self.config.model_path
        local_path = ensure_local_path(raw, label="model_path")
        info = self.inspect_gguf(local_path, compute_sha256=compute_sha256)
        if not info.is_valid_gguf:
            raise ModelError(
                f"File '{local_path}' is not a valid GGUF model "
                f"(size={info.size_bytes} bytes, gguf_version={info.gguf_version})."
            )
        return info

    def list_local_models(self) -> list[ModelInfo]:
        """List all *.gguf files in models_dir with their validation status."""
        if not self.models_dir.exists() or not self.models_dir.is_dir():
            return []

        results: list[ModelInfo] = []
        for candidate in sorted(self.models_dir.glob("*.gguf")):
            if candidate.is_file():
                results.append(self.inspect_gguf(candidate, compute_sha256=False))
        return results
