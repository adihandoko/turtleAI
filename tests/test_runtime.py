"""Unit tests for Phase 2: ModelManager, LlamaRuntime, and offline verification."""

from __future__ import annotations

import os
import stat
import struct
import threading
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from turtleai.cli.commands import cli
from turtleai.config import ModelConfig
from turtleai.logging_setup import AUDIT_LOG_FILENAME, AuditLogger
from turtleai.runtime.llama_runtime import (
    InferenceError,
    InferenceTimeoutError,
    LlamaRuntime,
    ParallelInferenceError,
    extract_response_text,
)
from turtleai.runtime.model_manager import (
    GGUF_MAGIC,
    ModelError,
    ModelManager,
    OfflineVerificationError,
    ensure_local_path,
)


def _create_fake_gguf(path: Path, version: int = 3, payload: bytes = b"fake-weights") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(GGUF_MAGIC + struct.pack("<I", version) + payload)
    return path


def _create_fake_llama_binary(path: Path, script_body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/python3\n" + script_body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_ensure_local_path_rejects_remote_urls() -> None:
    for url in (
        "https://huggingface.co/model.gguf",
        "http://example.com/model.gguf",
        "hf://Qwen/model.gguf",
        "s3://bucket/model.gguf",
    ):
        with pytest.raises(OfflineVerificationError, match="Remote URL is forbidden"):
            ensure_local_path(url, label="model_path")


def test_model_manager_verifies_valid_gguf_and_computes_sha256(tmp_path: Path) -> None:
    model_file = _create_fake_gguf(tmp_path / "models" / "test-coder.gguf", version=3)
    cfg = ModelConfig(model_path=str(model_file), model_name="test-coder")
    manager = ModelManager(cfg, models_dir=tmp_path / "models")

    info = manager.verify_model(compute_sha256=True)
    assert info.is_valid_gguf is True
    assert info.gguf_version == 3
    assert info.sha256 is not None and len(info.sha256) == 64

    listed = manager.list_local_models()
    assert len(listed) == 1
    assert listed[0].name == "test-coder"


def test_model_manager_rejects_invalid_gguf_header(tmp_path: Path) -> None:
    bad_file = tmp_path / "models" / "not_gguf.gguf"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"NOT_A_GGUF_FILE")

    cfg = ModelConfig(model_path=str(bad_file))
    manager = ModelManager(cfg, models_dir=tmp_path / "models")

    with pytest.raises(ModelError, match="not a valid GGUF model"):
        manager.verify_model()


def test_offline_readiness_detects_missing_and_ready_states(tmp_path: Path) -> None:
    model_file = _create_fake_gguf(tmp_path / "model.gguf")
    bin_file = _create_fake_llama_binary(tmp_path / "llama-cli", "print('ok')\n")

    # Missing binary
    cfg_missing = ModelConfig(binary_path=str(tmp_path / "missing-bin"), model_path=str(model_file))
    report_missing = LlamaRuntime(cfg_missing).verify_offline_readiness()
    assert report_missing.ready is False
    assert report_missing.binary_ok is False
    assert report_missing.model_ok is True

    # Ready state
    cfg_ready = ModelConfig(binary_path=str(bin_file), model_path=str(model_file))
    report_ready = LlamaRuntime(cfg_ready).verify_offline_readiness()
    assert report_ready.ready is True
    assert report_ready.binary_ok is True
    assert report_ready.model_ok is True
    assert report_ready.gguf_version == 3


def test_llama_runtime_generate_cpu_only_and_sanitized_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = _create_fake_gguf(tmp_path / "model.gguf")
    bin_file = _create_fake_llama_binary(
        tmp_path / "llama-cli",
        (
            "import json, os, sys\n"
            "payload = {\n"
            "    'argv': sys.argv[1:],\n"
            "    'openai_key': os.environ.get('OPENAI_API_KEY'),\n"
            "    'http_proxy': os.environ.get('HTTP_PROXY'),\n"
            "    'llama_offline': os.environ.get('LLAMA_OFFLINE'),\n"
            "}\n"
            "print(json.dumps(payload))\n"
        ),
    )

    monkeypatch.setenv("OPENAI_API_KEY", "secret-should-not-leak")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8080")

    audit = AuditLogger(tmp_path / "logs", session_id="test-phase2")
    cfg = ModelConfig(
        binary_path=str(bin_file),
        model_path=str(model_file),
        model_name="qwen2.5-coder-3b-q4_k_m",
        threads=4,
    )
    runtime = LlamaRuntime(cfg, audit_logger=audit)

    # max_cores=1 (ECO mode cap) should clamp threads from 4 down to 1
    result = runtime.generate("Write a hello function", max_tokens=64, max_cores=1)
    assert result.exit_code == 0
    assert result.threads_used == 1
    assert result.truncated is False

    import json

    seen = json.loads(result.text)
    assert "-ngl" in seen["argv"] and seen["argv"][seen["argv"].index("-ngl") + 1] == "0"
    assert "-t" in seen["argv"] and seen["argv"][seen["argv"].index("-t") + 1] == "1"
    assert "--offline" in seen["argv"]
    assert "--simple-io" in seen["argv"]
    assert seen["openai_key"] is None
    assert seen["http_proxy"] is None
    assert seen["llama_offline"] == "1"

    audit_file = tmp_path / "logs" / AUDIT_LOG_FILENAME
    assert audit_file.exists()
    assert "local_inference" in audit_file.read_text(encoding="utf-8")


def test_llama_runtime_enforces_no_parallel_inference(tmp_path: Path) -> None:
    model_file = _create_fake_gguf(tmp_path / "model.gguf")
    bin_file = _create_fake_llama_binary(
        tmp_path / "llama-cli",
        "import time\ntime.sleep(0.4)\nprint('done')\n",
    )
    cfg = ModelConfig(binary_path=str(bin_file), model_path=str(model_file))
    runtime = LlamaRuntime(cfg)

    errors: list[Exception] = []

    def first_call() -> None:
        runtime.generate("slow prompt", timeout_seconds=5)

    t = threading.Thread(target=first_call)
    t.start()
    time.sleep(0.1)
    try:
        runtime.generate("concurrent prompt", timeout_seconds=5)
    except ParallelInferenceError as exc:
        errors.append(exc)
    finally:
        t.join(timeout=5)

    assert len(errors) == 1


def test_llama_runtime_timeout_and_output_truncation(tmp_path: Path) -> None:
    model_file = _create_fake_gguf(tmp_path / "model.gguf")

    # Timeout test
    slow_bin = _create_fake_llama_binary(
        tmp_path / "llama-slow",
        "import time\ntime.sleep(3)\nprint('late')\n",
    )
    cfg_slow = ModelConfig(binary_path=str(slow_bin), model_path=str(model_file))
    with pytest.raises(InferenceTimeoutError):
        LlamaRuntime(cfg_slow).generate("hello", timeout_seconds=1)

    # Truncation test
    loud_bin = _create_fake_llama_binary(
        tmp_path / "llama-loud",
        "print('A' * 5000)\n",
    )
    cfg_loud = ModelConfig(binary_path=str(loud_bin), model_path=str(model_file))
    result = LlamaRuntime(cfg_loud, max_output_bytes=128).generate("hello", timeout_seconds=5)
    assert result.truncated is True
    assert len(result.text) == 128

    # Empty prompt rejected
    with pytest.raises(InferenceError, match="empty"):
        LlamaRuntime(cfg_loud).generate("   ")


def test_cli_models_command(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _create_fake_gguf(models_dir / "qwen-test.gguf", version=3)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("mode: eco\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(cli, ["--config", str(cfg_path), "models", "--dir", str(models_dir)])
    assert res.exit_code == 0
    assert "qwen-test" in res.output
    assert "VALID (v3)" in res.output


def test_extract_response_text_strips_llama_cli_banner() -> None:
    raw = (
        "Loading model...\n\n"
        "build : b13056\n\n"
        "> Reply with TURTLE_OK\n"
        "TURTLE_OK\n\n"
        "Exiting...\n"
    )
    assert extract_response_text(raw, "Reply with TURTLE_OK") == "TURTLE_OK"
    assert extract_response_text("plain json output", "any prompt") == "plain json output"


def test_llama_runtime_throttled_duty_cycle_execution(tmp_path: Path) -> None:
    model_file = _create_fake_gguf(tmp_path / "model.gguf")
    bin_file = _create_fake_llama_binary(
        tmp_path / "llama-duty",
        "import time\ntime.sleep(0.15)\nprint('THROTTLED_OK')\n",
    )
    cfg = ModelConfig(binary_path=str(bin_file), model_path=str(model_file))
    res = LlamaRuntime(cfg).generate("hi", timeout_seconds=5, cpu_duty_cycle=0.45)
    assert res.exit_code == 0
    assert res.text == "THROTTLED_OK"
