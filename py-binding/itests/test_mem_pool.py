# Copyright 2026 MSD-RS Project LiJia
# SPDX-License-Identifier: BSD-2-Clause

"""Integration tests for ``alpha.memory_pool`` (``PyDataMem_SetHandler``)."""

import asyncio
import gc
import threading

import numpy as np
from numpy._core.multiarray import get_handler_name
import pytest

import alpha as al


@pytest.fixture(autouse=True)
def _clean_pool_state():
  """Ensure every test starts and ends with default NumPy allocator and empty cache."""
  al.disable_mem_pool(None, clear=True)
  yield
  al.disable_mem_pool(None, clear=True)


def test_handler_install_and_restore():
  orig = get_handler_name()
  assert orig == "default_allocator"

  with al.memory_pool(max_mb=64, min_mb=1) as pool:
    arr = np.empty(2 * 1024 * 1024 // 8, dtype=np.float64)
    assert get_handler_name() == "alpha_mem_pool"
    assert get_handler_name(arr) == "alpha_mem_pool"
    st = pool.stats()
    assert st["active_handler"] == "alpha_mem_pool"
    assert st["active_scopes"] == 1
    assert st["live_count"] == 1

  assert get_handler_name() == orig
  assert al.mem_pool_stats()["active_handler"] == orig
  assert al.mem_pool_stats()["cached_bytes"] == 0


def test_handler_restored_on_exception():
  orig = get_handler_name()
  with pytest.raises(RuntimeError, match="boom"):
    with al.memory_pool(max_mb=64, min_mb=1):
      assert get_handler_name() == "alpha_mem_pool"
      _ = np.empty(300_000, dtype=np.float64)
      raise RuntimeError("boom")

  assert get_handler_name() == orig
  assert al.mem_pool_stats()["active_scopes"] == 0
  assert al.mem_pool_stats()["cached_bytes"] == 0


def test_empty_reuse_hits():
  n = 250_000  # 2,000,000 bytes >= 1 MiB
  with al.memory_pool(max_mb=64, min_mb=1):
    st0 = al.mem_pool_stats()
    base_hits = st0["hits"]
    base_misses = st0["misses"]

    a = np.empty(n, dtype=np.float64)
    del a
    for _ in range(5):
      b = np.empty(n, dtype=np.float64)
      b[0] = 1.0
      del b

    st1 = al.mem_pool_stats()
    assert st1["misses"] == base_misses + 1
    assert st1["hits"] == base_hits + 5


def test_zeros_calloc_clears_dirty_recycled_pages():
  n = 250_000  # ~1.91 MiB
  with al.memory_pool(max_mb=64, min_mb=1):
    dirty = np.empty(n, dtype=np.float64)
    dirty.fill(123.456)
    del dirty

    st_before = al.mem_pool_stats()
    hits_before = st_before["hits"]
    assert st_before["cached_count"] >= 1

    z = np.zeros(n, dtype=np.float64)
    st_after = al.mem_pool_stats()
    assert st_after["hits"] == hits_before + 1
    assert np.all(z == 0.0)
    assert not np.any(z.view(np.uint8) != 0)


def test_ndarray_resize_realloc_transitions():
  with al.memory_pool(max_mb=64, min_mb=1):
    # 1. small -> small (passthrough)
    a = np.arange(64, dtype=np.float64)
    a.resize(128, refcheck=False)
    assert np.array_equal(a[:64], np.arange(64, dtype=np.float64))

    # 2. small -> large (safely delegates to libc::realloc since old_size is unknown)
    a.resize(262_144, refcheck=False)  # 2 MiB
    assert np.array_equal(a[:64], np.arange(64, dtype=np.float64))
    assert al.mem_pool_stats()["live_count"] == 0
    del a

    # 3. pooled large -> slightly smaller (>= old_cap/2 && >= min_bytes): stays in pool
    b = np.empty(262_144, dtype=np.float64)  # 2 MiB
    b[:64] = np.arange(64, dtype=np.float64)
    assert al.mem_pool_stats()["live_count"] == 1
    b.resize(200_000, refcheck=False)  # 1.6 MB
    assert np.array_equal(b[:64], np.arange(64, dtype=np.float64))
    assert al.mem_pool_stats()["live_count"] == 1

    # 4. large -> larger (grow)
    b.resize(524_288, refcheck=False)  # 4 MiB
    assert np.array_equal(b[:64], np.arange(64, dtype=np.float64))
    assert al.mem_pool_stats()["live_count"] == 1

    # 5. large -> small (< min_bytes): leaves pool
    b.resize(32, refcheck=False)
    assert np.array_equal(b[:32], np.arange(32, dtype=np.float64))
    assert al.mem_pool_stats()["live_count"] == 0


def test_small_and_zero_byte_arrays_bypass_pool():
  with al.memory_pool(max_mb=64, min_mb=1):
    st0 = al.mem_pool_stats()

    z0 = np.empty(0, dtype=np.float64)
    z1 = np.zeros((0, 100), dtype=np.float64)
    small = np.ones(10_000, dtype=np.float64)  # 80 KB < 1 MiB
    del z0, z1, small

    st1 = al.mem_pool_stats()
    assert st1["hits"] == st0["hits"]
    assert st1["misses"] == st0["misses"]
    assert st1["live_count"] == 0
    assert st1["cached_count"] == 0


def test_slice_view_retains_pooled_buffer():
  n = 300_000  # ~2.29 MiB
  with al.memory_pool(max_mb=64, min_mb=1):
    a = np.arange(n, dtype=np.float64)
    v = a[100:200]
    assert al.mem_pool_stats()["live_count"] == 1

    del a
    gc.collect()
    assert al.mem_pool_stats()["live_count"] == 1
    assert al.mem_pool_stats()["cached_count"] == 0
    assert v[0] == 100.0

    del v
    gc.collect()
    assert al.mem_pool_stats()["live_count"] == 0
    assert al.mem_pool_stats()["cached_count"] == 1


def test_array_outliving_scope_frees_cleanly():
  with al.memory_pool(max_mb=64, min_mb=1, clear_on_exit=True):
    outlived = np.ones(300_000, dtype=np.float64)
    assert al.mem_pool_stats()["live_count"] == 1

  st_after_exit = al.mem_pool_stats()
  assert st_after_exit["active_handler"] == "default_allocator"
  assert st_after_exit["live_count"] == 1
  assert st_after_exit["cached_bytes"] == 0
  assert outlived.sum() == 300_000.0

  del outlived
  gc.collect()
  st_after_del = al.mem_pool_stats()
  assert st_after_del["live_count"] == 0
  assert st_after_del["cached_bytes"] == 0


def test_nested_memory_pool_reentrancy():
  n = 300_000
  with al.memory_pool(max_mb=64, min_mb=1, clear_on_exit=True):
    a = np.empty(n, dtype=np.float64)
    del a
    assert al.mem_pool_stats()["cached_count"] == 1

    with al.memory_pool(max_mb=32, min_mb=2, clear_on_exit=True):
      assert get_handler_name() == "alpha_mem_pool"
      assert al.mem_pool_stats()["max_bytes"] == 32 * 1024 * 1024
      b = np.empty(400_000, dtype=np.float64)
      del b

    # Inner exit preserves outer handler, outer config, and cached blocks
    assert get_handler_name() == "alpha_mem_pool"
    assert al.mem_pool_stats()["max_bytes"] == 64 * 1024 * 1024
    assert al.mem_pool_stats()["min_bytes"] == 1 * 1024 * 1024
    assert al.mem_pool_stats()["cached_count"] >= 1

  assert get_handler_name() == "default_allocator"
  assert al.mem_pool_stats()["cached_bytes"] == 0


def test_lru_eviction_across_distinct_sizes():
  # max_mb = 64 MiB; cycle through 30 MiB -> 38 MiB -> 50 MiB
  with al.memory_pool(max_mb=64, min_mb=1):
    s30 = (30 * 1024 * 1024) // 8
    s38 = (38 * 1024 * 1024) // 8
    s50 = (50 * 1024 * 1024) // 8

    for sz in (s30, s38, s50):
      arr = np.empty(sz, dtype=np.float64)
      del arr
      assert al.mem_pool_stats()["cached_bytes"] <= 64 * 1024 * 1024

    assert al.mem_pool_stats()["evictions"] >= 2

    hits_before = al.mem_pool_stats()["hits"]
    for _ in range(3):
      arr = np.empty(s50, dtype=np.float64)
      del arr
    assert al.mem_pool_stats()["hits"] >= hits_before + 3


def test_multithread_cross_thread_free_and_algo():
  rng = np.random.default_rng(7)
  x = rng.standard_normal(500 * 1000)

  al.set_ctx(start=0, end=0, groups=500, flags=0)
  ref_sum = al.SUM(x, 20)
  ref_ma = al.MA(x, 20)
  ref_sd = al.STDDEV(x, 20)

  errors: list[BaseException] = []
  queue: list[np.ndarray] = []
  q_lock = threading.Lock()
  done = threading.Event()

  def producer():
    try:
      with al.memory_pool(max_mb=128, min_mb=1):
        for _ in range(12):
          arr = np.empty(300_000, dtype=np.float64)
          arr.fill(3.14)
          with q_lock:
            queue.append(arr)
    except BaseException as exc:
      errors.append(exc)
    finally:
      done.set()

  def consumer():
    try:
      while not done.is_set() or queue:
        item = None
        with q_lock:
          if queue:
            item = queue.pop()
        if item is not None:
          assert item[0] == 3.14
          del item
    except BaseException as exc:
      errors.append(exc)

  def algo_worker():
    try:
      with al.memory_pool(max_mb=128, min_mb=1):
        al.set_ctx(start=0, end=0, groups=500, flags=0)
        for _ in range(5):
          np.testing.assert_array_equal(al.SUM(x, 20), ref_sum)
          np.testing.assert_array_equal(al.MA(x, 20), ref_ma)
          np.testing.assert_array_equal(al.STDDEV(x, 20), ref_sd)
    except BaseException as exc:
      errors.append(exc)

  t_prod = threading.Thread(target=producer)
  t_cons = threading.Thread(target=consumer)
  t_algo = threading.Thread(target=algo_worker)
  t_prod.start()
  t_cons.start()
  t_algo.start()
  t_prod.join()
  t_cons.join()
  t_algo.join()
  assert not errors


def test_asyncio_context_isolation():
  async def run_test():
    assert get_handler_name() == "default_allocator"
    ev = asyncio.Event()

    async def task_enable():
      with al.memory_pool(max_mb=32, min_mb=1):
        assert get_handler_name() == "alpha_mem_pool"
        ev.set()
        await asyncio.sleep(0.01)
        assert get_handler_name() == "alpha_mem_pool"

    async def task_observer():
      await ev.wait()
      # Must NOT inherit sibling task's handler
      assert get_handler_name() == "default_allocator"

    await asyncio.gather(task_enable(), task_observer())
    assert get_handler_name() == "default_allocator"

  asyncio.run(run_test())


def test_bit_exact_equivalence_for_compound_expressions():
  rng = np.random.default_rng(2026)
  close = rng.standard_normal(500 * 1000) + 20.0
  close[rng.random(close.size) < 0.03] = np.nan

  al.set_ctx(start=0, end=0, groups=500, flags=al.FLAG_SKIP_NAN)
  ref_sum = al.SUM(close, 20)
  ref_ma = al.MA(close, 20)
  ref_sd = al.STDDEV(close, 20)
  ref_expr = (close - ref_ma) / ref_sd

  with al.memory_pool(max_mb=128, min_mb=1):
    p_sum = al.SUM(close, 20)
    p_ma = al.MA(close, 20)
    p_sd = al.STDDEV(close, 20)
    p_expr = (close - al.MA(close, 20)) / al.STDDEV(close, 20)

    assert np.array_equal(p_sum, ref_sum, equal_nan=True)
    assert np.array_equal(p_ma, ref_ma, equal_nan=True)
    assert np.array_equal(p_sd, ref_sd, equal_nan=True)
    assert np.array_equal(p_expr, ref_expr, equal_nan=True)
    assert p_sum.view(np.uint64).tobytes() == ref_sum.view(np.uint64).tobytes()
    assert p_ma.view(np.uint64).tobytes() == ref_ma.view(np.uint64).tobytes()
    assert p_sd.view(np.uint64).tobytes() == ref_sd.view(np.uint64).tobytes()
    assert p_expr.view(np.uint64).tobytes() == ref_expr.view(np.uint64).tobytes()
