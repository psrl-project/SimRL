"""Lifecycle management for one `vllm serve` subprocess."""

from __future__ import annotations

import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ._logging import srl_logger

_POLL_INTERVAL_S = 2.0
_TERMINATE_TIMEOUT_S = 30.0


class VLLMServer:
    """Manages the lifecycle of one `vllm serve` subprocess."""

    def __init__(
        self,
        model_path: str,
        port: int,
        tp: int,
        extra_serve_args: dict[str, Any],
        ready_timeout: int,
        log_path: Path,
        gpu: int | None = None,
    ):
        self.model_path = model_path
        self.port = port
        self.tp = tp
        self.extra_serve_args = extra_serve_args
        self.ready_timeout = ready_timeout
        self.log_path = log_path
        self.gpu = gpu
        self.process: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _command(self) -> list[str]:
        command = [
            "vllm",
            "serve",
            self.model_path,
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.tp),
        ]
        for key, value in self.extra_serve_args.items():
            option = f"--{str(key).replace('_', '-')}"
            if isinstance(value, bool):
                if value:
                    command.append(option)
                continue
            command.extend((option, str(value)))
        return command

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.ready_timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            assert self.process is not None, "vLLM server process was not started."
            return_code = self.process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"vLLM server exited early with code {return_code}. See log at "
                    f"{self.log_path}."
                )
            try:
                with urllib.request.urlopen(health_url, timeout=5):  # noqa: S310
                    srl_logger.info(f"vLLM server is ready at {self.base_url!r}.")
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(_POLL_INTERVAL_S)
        raise TimeoutError(
            f"vLLM server did not become ready within {self.ready_timeout}s."
        )

    def __enter__(self) -> "VLLMServer":
        command = self._command()
        srl_logger.info(f"Launching vLLM server: {' '.join(command)}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = self.log_path.open("w", encoding="utf-8")
        env = None
        if self.gpu is not None:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self.gpu)}
        self.process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self._log_handle = log_handle
        self._wait_until_ready()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.process is None:
            return
        srl_logger.info("Shutting down vLLM server...")
        self.process.terminate()
        try:
            self.process.wait(timeout=_TERMINATE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            srl_logger.warning("vLLM server did not exit in time, killing it.")
            self.process.kill()
            self.process.wait()
        self._log_handle.close()
