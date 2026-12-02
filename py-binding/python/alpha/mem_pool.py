# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Scoped and global NumPy large-array memory pool backed by ``PyDataMem_SetHandler``."""

from contextvars import ContextVar
from typing import Any

from .algo import _algo

__all__ = [
  "MemoryPool",
  "memory_pool",
  "enable_mem_pool",
  "disable_mem_pool",
  "clear_mem_pool",
  "mem_pool_stats",
]

_POOL_DEPTH: ContextVar[int] = ContextVar("_alpha_mem_pool_depth", default=0)


def _to_bytes(mb: float, name: str, *, allow_zero: bool = False) -> int:
  if allow_zero:
    if mb < 0:
      raise ValueError(f"{name} must be >= 0, got {mb}")
  else:
    if mb <= 0:
      raise ValueError(f"{name} must be > 0, got {mb}")
  val = int(mb * 1024 * 1024)
  if not allow_zero and val == 0:
    return 1
  return val


class MemoryPool:
  """Context manager that installs a bounded LRU memory pool as NumPy's data allocator.

  While active in the current thread/async context, all NumPy array allocations of
  at least ``min_mb`` MiB (including outputs of ``alpha`` operators and intermediate
  NumPy expressions) reuse hot pages from an LRU-bounded pool instead of calling
  OS ``mmap``/``munmap`` on every operation.
  """

  def __init__(
    self,
    *,
    max_mb: float = 512.0,
    min_mb: float = 1.0,
    clear_on_exit: bool = True,
  ) -> None:
    self._min_bytes = _to_bytes(min_mb, "min_mb", allow_zero=False)
    self._max_bytes = _to_bytes(max_mb, "max_mb", allow_zero=True)
    self._clear_on_exit = bool(clear_on_exit)
    self._stack: list[tuple[Any, tuple[int, int], Any]] = []

  def __enter__(self) -> "MemoryPool":
    st = _algo.mem_pool_stats()
    prev_cfg = (int(st["min_bytes"]), int(st["max_bytes"]))
    prev_handler = _algo.mem_pool_enable(self._min_bytes, self._max_bytes)
    depth_tok = _POOL_DEPTH.set(_POOL_DEPTH.get() + 1)
    self._stack.append((prev_handler, prev_cfg, depth_tok))
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    if not self._stack:
      return
    prev_handler, (prev_min, prev_max), depth_tok = self._stack.pop()
    _POOL_DEPTH.reset(depth_tok)
    remaining_depth = _POOL_DEPTH.get()
    should_clear = self._clear_on_exit and remaining_depth == 0
    _algo.mem_pool_restore(prev_handler, clear=should_clear)
    if remaining_depth > 0:
      _algo.mem_pool_configure(prev_min, prev_max)

  def stats(self) -> dict[str, Any]:
    """Return current memory pool statistics and active NumPy handler name."""
    return _algo.mem_pool_stats()

  def clear(self) -> int:
    """Release all idle cached buffers back to the OS and return freed bytes."""
    return int(_algo.mem_pool_clear())


memory_pool = MemoryPool


def enable_mem_pool(*, max_mb: float = 512.0, min_mb: float = 1.0) -> Any:
  """Enable the NumPy large-array memory pool and return the previous handler token."""
  min_bytes = _to_bytes(min_mb, "min_mb", allow_zero=False)
  max_bytes = _to_bytes(max_mb, "max_mb", allow_zero=True)
  return _algo.mem_pool_enable(min_bytes, max_bytes)


def disable_mem_pool(prev_handler: Any = None, *, clear: bool = True) -> None:
  """Restore a previous NumPy memory handler token (or default if ``None``)."""
  _algo.mem_pool_restore(prev_handler, clear=bool(clear))


def clear_mem_pool() -> int:
  """Release all idle cached buffers back to the OS and return freed bytes."""
  return int(_algo.mem_pool_clear())


def mem_pool_stats() -> dict[str, Any]:
  """Return current memory pool statistics and active NumPy handler name."""
  return _algo.mem_pool_stats()
