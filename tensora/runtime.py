"""TPU runtime initialization, stale-lock detection, and process-safe device management."""

from __future__ import annotations

import functools
import os
import re
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

_TPU_DEVICE_PATHS: tuple[str, ...] = (
    "/dev/accel0",
    "/dev/accel1",
    "/dev/accel2",
    "/dev/accel3",
    "/dev/vfio/0",
    "/dev/vfio/1",
    "/dev/vfio/2",
    "/dev/vfio/3",
    "/dev/vfio/vfio",
    "/tmp/libtpu_lockfile",
)

_REEXEC_ENV_VAR = "_TENSORA_TPU_REEXEC"
_SHIMS_APPLIED = False


class TPUBusyError(RuntimeError):
    """Raised when the Cloud TPU device is locked by another process or runtime."""


def _pid_cmdline(pid: int) -> str:
    """Return the command line string for a PID on Linux, or empty string if unavailable."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _is_notebook_kernel(pid: int) -> bool:
    """Return True if `pid` appears to be an interactive Jupyter / Colab ipykernel process."""
    cmdline = _pid_cmdline(pid).lower()
    return any(tok in cmdline for tok in ("ipykernel", "ipykernel_launcher", "colab_kernel", "jupyter"))


def _tpu_holders(include_parent: bool = False) -> set[int]:
    """Return PIDs holding TPU device files (Linux only).

    Always excludes `os.getpid()`. By default also excludes `os.getppid()` so a subprocess
    never silently kills its own parent shell or notebook kernel.
    """
    my_pid = os.getpid()
    parent_pid = os.getppid()
    excluded = {my_pid} if include_parent else {my_pid, parent_pid}
    pids: set[int] = set()

    for dev in _TPU_DEVICE_PATHS:
        if not os.path.exists(dev):
            continue
        # 1. Try lsof if installed
        try:
            res = subprocess.run(
                ["lsof", "-t", dev],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            for token in res.stdout.split():
                if token.isdigit():
                    pid = int(token)
                    if pid not in excluded:
                        pids.add(pid)
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            pass

        # 2. Fallback: scan /proc/<pid>/fd symlinks directly (works when lsof is missing in containers)
        proc_root = Path("/proc")
        if proc_root.is_dir():
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid in excluded or pid in pids:
                    continue
                fd_dir = entry / "fd"
                try:
                    for fd in fd_dir.iterdir():
                        try:
                            target = os.readlink(fd)
                            if target == dev:
                                pids.add(pid)
                                break
                        except OSError:
                            continue
                except OSError:
                    continue

    return pids


def _parse_pid_from_error(err_msg: str) -> int | None:
    """Extract the holder PID from JAX/libtpu error messages like 'process with pid 2415'."""
    match = re.search(r"process\s+with\s+pid\s+(\d+)", err_msg, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def apply_jax_compat_shims() -> None:
    """Apply JAX / Flax NNX compatibility shims lazily without initializing the TPU backend."""
    global _SHIMS_APPLIED
    if _SHIMS_APPLIED:
        return

    import jax

    # Compatibility shim 1: some Flax NNX versions expect `mutable_array` in `jax._src.core`
    try:
        import jax._src.core as _core

        if not hasattr(_core, "mutable_array"):
            _core.mutable_array = lambda x: x
        if not hasattr(_core, "MutableArray"):
            _core.MutableArray = type("MutableArray", (), {})
    except Exception:
        pass

    # Compatibility shim 2: Flax NNX compilation passes `abstracted_axes=None` to `jax.jit`
    _orig_jit = jax.jit
    try:
        _orig_jit(lambda x: x, abstracted_axes=None)
    except TypeError:

        @functools.wraps(_orig_jit)
        def _patched_jit(fun: Any = None, **kwargs: Any) -> Any:
            kwargs.pop("abstracted_axes", None)
            if fun is None:
                return lambda f: _orig_jit(f, **kwargs)
            return _orig_jit(fun, **kwargs)

        jax.jit = _patched_jit  # type: ignore[assignment]

    # Compatibility shim 3: jax.core.get_opaque_trace_state moved to jax.extend.core in newer JAX
    try:
        import jax.extend.core as _extend_core

        if hasattr(_extend_core, "get_opaque_trace_state"):
            jax.core.get_opaque_trace_state = _extend_core.get_opaque_trace_state  # type: ignore[attr-defined]
    except Exception:
        pass

    _SHIMS_APPLIED = True


def disable_torch_tpu() -> None:
    """Prevent PyTorch (`torch_tpu` / `torch_xla`) from acquiring the TPU lock needed by JAX.

    Sets `TORCH_DEVICE_BACKEND_AUTOLOAD=0` (PyTorch's official mechanism to skip loading
    out-of-tree device backend extensions like `torch_tpu` on `import torch`) so `libtpu.so`
    is never claimed by PyTorch when importing `transformers` or `datasets`.
    """
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

    # If torch was already imported in this process, neutralize its .tpu namespace
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "tpu"):
        try:
            torch_mod.tpu.is_available = lambda: False
            torch_mod.tpu.device_count = lambda: 0
            torch_mod.tpu.manual_seed = lambda seed: None
            torch_mod.tpu.manual_seed_all = lambda seed: None
        except Exception:
            pass


def _count_cache_entries(cache_dir: str) -> int:
    """Count cached XLA compilation files in a local or Drive directory."""
    if cache_dir.startswith("gs://"):
        return -1
    path = Path(cache_dir)
    if not path.is_dir():
        return 0
    try:
        return sum(1 for p in path.rglob("*") if p.is_file())
    except OSError:
        return 0


def configure_compilation_cache(
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Configure JAX persistent compilation cache, preferring GCS or mounted Google Drive.

    On ephemeral Colab/Kaggle VMs, `/tmp` is wiped when the VM resets. If a GCS path
    (`TENSORA_CACHE_DIR=gs://...`) or mounted Google Drive (`/content/drive/MyDrive`) is
    available, Tensora defaults the compilation cache there so subsequent runs skip XLA
    compilation.
    """
    import jax

    env_dir = os.environ.get("TENSORA_CACHE_DIR") or os.environ.get("JAX_COMPILATION_CACHE_DIR")
    drive_mount = Path("/content/drive/MyDrive")
    kaggle_working = Path("/kaggle/working")

    if cache_dir is not None:
        resolved = str(cache_dir)
        source = "explicit"
        persistent = resolved.startswith("gs://") or "/drive/" in resolved
    elif env_dir:
        resolved = env_dir
        source = "env(TENSORA_CACHE_DIR)"
        persistent = True
    elif drive_mount.is_dir():
        resolved = str(drive_mount / ".cache" / "tensora_jax_cache")
        source = "colab_google_drive"
        persistent = True
    elif kaggle_working.is_dir():
        resolved = str(kaggle_working / ".tensora_jax_cache")
        source = "kaggle_working"
        persistent = True
    else:
        resolved = "/tmp/tensora_jax_cache"
        source = "ephemeral_local_tmp"
        persistent = False

    if not resolved.startswith("gs://"):
        try:
            Path(resolved).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    entries_before = _count_cache_entries(resolved)

    try:
        jax.config.update("jax_compilation_cache_dir", resolved)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    except Exception:
        pass

    return {
        "cache_dir": resolved,
        "source": source,
        "persistent_across_vms": persistent,
        "entries_before": entries_before,
    }


def check_compilation_cache_status(
    cache_info: dict[str, Any],
    first_step_time_s: float | None = None,
) -> dict[str, Any]:
    """Determine whether the JAX compilation cache hit or missed after compilation."""
    cache_dir = str(cache_info.get("cache_dir", "/tmp/tensora_jax_cache"))
    before = int(cache_info.get("entries_before", 0))
    after = _count_cache_entries(cache_dir)

    if after < 0:
        # GCS bucket: infer from compile latency if available
        status = (
            "HIT (inferred from fast startup)"
            if (first_step_time_s is not None and first_step_time_s < 5.0)
            else "GCS_ACTIVE"
        )
        new_entries = 0
    elif after > before:
        status = "MISS (compiled & wrote to cache)"
        new_entries = after - before
    elif before > 0 and after == before:
        status = "HIT (loaded from persistent cache)"
        new_entries = 0
    else:
        status = "MISS"
        new_entries = 0

    return {
        **cache_info,
        "entries_after": after,
        "new_entries": new_entries,
        "status": status,
    }


def init_devices(
    kill_stale: bool = False,
    *,
    reexec_on_kill: bool = False,
    allow_kill_kernel: bool = False,
    cache_dir: str | Path | None = None,
) -> list[Any]:
    """Initialize and return JAX devices with actionable diagnostics on TPU lock conflicts.

    Args:
        kill_stale: If True, terminate stale background processes holding `/dev/accel*` or
            `/dev/vfio/*` (excluding current PID, parent PID, and live notebook kernels unless
            `allow_kill_kernel=True`).
        reexec_on_kill: If True and stale processes were killed, replace the current process via
            `os.execv` so JAX can initialize a fresh PJRT client cleanly. Ideal for CLI scripts.
        allow_kill_kernel: If True with `kill_stale=True`, also permit killing `ipykernel`
            processes. Defaults to False to avoid wiping interactive notebook state.

    Returns:
        List of active `jax.Device` instances.

    Raises:
        TPUBusyError: When the TPU is locked by another process (or by `torch_tpu` in-process).
    """
    disable_torch_tpu()
    apply_jax_compat_shims()
    import jax

    # Proactively clear stale non-kernel TPU holders BEFORE JAX attempts backend initialization,
    # so `jax.devices()` can succeed on the first try in-process without caching a backend error.
    if kill_stale:
        pre_holders = _tpu_holders(include_parent=False)
        if pre_holders:
            pre_targets = {
                pid
                for pid in pre_holders
                if allow_kill_kernel or not _is_notebook_kernel(pid)
            }
            pre_killed = False
            for pid in sorted(pre_targets):
                try:
                    os.kill(pid, signal.SIGKILL)
                    pre_killed = True
                except OSError:
                    pass
            if pre_killed:
                time.sleep(0.5)

    try:
        return list(jax.devices())
    except RuntimeError as e:
        err_str = str(e)
        if "already in use" not in err_str.lower():
            raise

        my_pid = os.getpid()
        parent_pid = os.getppid()
        reported_pid = _parse_pid_from_error(err_str)

        # Case 1: The current process itself grabbed libtpu.so earlier (e.g. torch_tpu imported before JAX)
        if reported_pid == my_pid:
            raise TPUBusyError(
                f"TPU is already locked by the current process (PID {my_pid}) before JAX initialized.\n"
                "Likely cause: `torch` / `torch_tpu` or `transformers` was imported before `tensora.init_devices()`.\n"
                "Fix: Call `from tensora.runtime import disable_torch_tpu, init_devices; init_devices()` "
                "at the very top of your script/notebook, and restart the session."
            ) from e

        holders = _tpu_holders(include_parent=False)
        if reported_pid is not None and reported_pid not in (my_pid, parent_pid):
            holders.add(reported_pid)

        # Check if parent process (e.g. Colab notebook kernel spawning `!python`) is the holder
        parent_holders = _tpu_holders(include_parent=True) - holders
        if reported_pid == parent_pid:
            parent_holders.add(parent_pid)

        if parent_holders and not holders:
            p_pid = sorted(parent_holders)[0]
            is_nb = _is_notebook_kernel(p_pid)
            nb_note = " (active Jupyter/Colab notebook kernel)" if is_nb else ""
            raise TPUBusyError(
                f"TPU is held by your parent process PID {p_pid}{nb_note}.\n"
                "Likely cause: You ran `!python ...` inside a notebook cell after the notebook kernel "
                "already imported JAX or torch_tpu.\n"
                "Fixes:\n"
                "  1. Restart the Colab/Jupyter session (Runtime -> Restart session) and run `!python ...` "
                "as the first cell, OR\n"
                "  2. Call the training function directly in Python inside the notebook cell instead of `!python`."
            ) from e

        kernel_pids = {pid for pid in holders if _is_notebook_kernel(pid)}
        non_kernel_pids = holders - kernel_pids

        if kill_stale and holders:
            if kernel_pids and not allow_kill_kernel:
                warnings.warn(
                    f"Holder PID(s) {sorted(kernel_pids)} appear to be live Jupyter/ipykernel processes. "
                    "Skipping them to avoid wiping notebook session state (pass allow_kill_kernel=True "
                    "or restart the notebook runtime to release them).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            targets = holders if allow_kill_kernel else non_kernel_pids
            killed: list[int] = []
            for pid in sorted(targets):
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed.append(pid)
                except OSError:
                    pass

            if killed:
                time.sleep(0.5)
                if reexec_on_kill and not os.environ.get(_REEXEC_ENV_VAR):
                    os.environ[_REEXEC_ENV_VAR] = "1"
                    print(
                        f"[tensora] Killed stale TPU holder PID(s) {killed}. "
                        "Re-executing process for clean JAX TPU backend init...",
                        flush=True,
                    )
                    os.execv(sys.executable, [sys.executable, *sys.argv])

                raise TPUBusyError(
                    f"Killed stale TPU holder PID(s) {killed}. "
                    "Re-run the command (JAX caches backend init failure in-process)."
                ) from e

        holder_desc = (
            ", ".join(
                f"{pid} ({'ipykernel' if pid in kernel_pids else (_pid_cmdline(pid)[:40] or 'python')})"
                for pid in sorted(holders)
            )
            if holders
            else (str(reported_pid) if reported_pid else "unknown")
        )
        raise TPUBusyError(
            f"TPU is held by PID(s): {holder_desc}.\n"
            "Likely causes: another notebook kernel or background process imported JAX or torch_xla/torch_tpu.\n"
            "Fixes: restart the runtime, stop the other process, or pass kill_stale=True "
            "(CLI: --kill-stale)."
        ) from e


__all__ = [
    "TPUBusyError",
    "apply_jax_compat_shims",
    "check_compilation_cache_status",
    "configure_compilation_cache",
    "disable_torch_tpu",
    "init_devices",
]
