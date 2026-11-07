"""Unit tests for tensora.runtime TPU device lock diagnostics and process management."""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest

from tensora.runtime import (
    TPUBusyError,
    _is_notebook_kernel,
    _parse_pid_from_error,
    _tpu_holders,
    disable_torch_tpu,
    init_devices,
)


def test_disable_torch_tpu_stubs_without_importing_torch() -> None:
    """disable_torch_tpu() must set TORCH_DEVICE_BACKEND_AUTOLOAD=0 and register stubs."""
    disable_torch_tpu()
    assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
    assert "torch_tpu" in sys.modules
    assert "torch_tpu._loader" in sys.modules
    assert "torch_xla" in sys.modules
    assert sys.modules["torch_tpu"] is not None


def test_parse_pid_from_error() -> None:
    """_parse_pid_from_error extracts PID from standard libtpu ABORTED messages."""
    msg = (
        "ABORTED: The TPU is already in use by process with pid 2415. "
        "Not attempting to load libtpu.so in this process."
    )
    assert _parse_pid_from_error(msg) == 2415
    assert _parse_pid_from_error("Some unrelated error") is None


def test_tpu_holders_excludes_self_and_parent() -> None:
    """_tpu_holders must never return os.getpid() or os.getppid() by default."""
    my_pid = os.getpid()
    parent_pid = os.getppid()
    fake_stdout = f"{my_pid}\n{parent_pid}\n99999\n"

    with (
        patch("tensora.runtime.os.path.exists", return_value=True),
        patch("tensora.runtime.subprocess.run") as mock_run,
        patch("tensora.runtime.Path.is_dir", return_value=False),
    ):
        mock_run.return_value.stdout = fake_stdout
        holders = _tpu_holders(include_parent=False)
        assert my_pid not in holders
        assert parent_pid not in holders
        assert 99999 in holders


def test_init_devices_raises_tpu_busy_error_with_pid() -> None:
    """When jax.devices() fails with 'already in use', init_devices raises TPUBusyError."""
    err = RuntimeError(
        "Unable to initialize backend 'tpu': ABORTED: The TPU is already in use by process with pid 4321."
    )
    with (
        patch("jax.devices", side_effect=err),
        patch("tensora.runtime._tpu_holders", return_value={4321}),
        patch("tensora.runtime._is_notebook_kernel", return_value=False),
    ):
        with pytest.raises(TPUBusyError, match="4321"):
            init_devices(kill_stale=False)


def test_init_devices_protects_notebook_kernel_by_default() -> None:
    """kill_stale=True must warn and avoid killing ipykernel processes unless allow_kill_kernel=True."""
    err = RuntimeError(
        "Unable to initialize backend 'tpu': ABORTED: The TPU is already in use by process with pid 5555."
    )
    with (
        patch("jax.devices", side_effect=err),
        patch("tensora.runtime._tpu_holders", return_value={5555}),
        patch("tensora.runtime._is_notebook_kernel", return_value=True),
        patch("tensora.runtime.os.kill") as mock_kill,
    ):
        with pytest.warns(RuntimeWarning, match="ipykernel"), pytest.raises(TPUBusyError):
            init_devices(kill_stale=True, allow_kill_kernel=False)
        mock_kill.assert_not_called()

