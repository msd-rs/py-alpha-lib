// Copyright 2026 MSD-RS Project LiJia
// SPDX-License-Identifier: BSD-2-Clause

//! Bounded LRU large-block memory pool for NumPy arrays via `PyDataMem_SetHandler`.
//!
//! Small allocations (`< min_bytes`) pass directly through to `libc::{malloc,calloc,realloc,free}`
//! with a lock-free L1-resident counting filter on `free`/`realloc`.
//! Large allocations (`>= min_bytes`) are rounded to 64 KiB buckets, 64-byte aligned, and
//! cached up to `max_bytes` using global LRU eviction so repeated NumPy/alpha operations avoid
//! Linux `mmap`/`munmap` page-fault and TLB-shootdown contention.

use std::alloc::Layout;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_uint, c_void};
use std::mem::forget;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi::{PyCapsule_New, PyObject};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyCapsule, PyDict};

const POOL_ALIGN: usize = 64;
const BUCKET_GRANULARITY: usize = 64 * 1024;
const DEFAULT_MIN_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_BYTES: usize = 512 * 1024 * 1024;
const FILTER_LEN: usize = 1024;

// NumPy C-API slots from `numpy/__multiarray_api.h`
const NPY_FEATURE_VERSION_SLOT: isize = 211;
const NPY_SET_HANDLER_SLOT: isize = 304;
const NPY_GET_HANDLER_SLOT: isize = 305;
const NPY_1_22_API_VERSION: c_uint = 0x0000_000f;

#[repr(C)]
struct PyDataMemAllocator {
  ctx: *mut c_void,
  malloc: Option<unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void>,
  calloc: Option<unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut c_void>,
  realloc: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void>,
  free: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, usize)>,
}

#[repr(C)]
struct PyDataMemHandler {
  name: [c_char; 127],
  version: u8,
  allocator: PyDataMemAllocator,
}

unsafe impl Sync for PyDataMemHandler {}

const fn make_handler_name(src: &[u8]) -> [c_char; 127] {
  let mut buf = [0 as c_char; 127];
  let mut i = 0;
  while i < src.len() && i < 126 {
    buf[i] = src[i] as c_char;
    i += 1;
  }
  buf
}

static HANDLER: PyDataMemHandler = PyDataMemHandler {
  name: make_handler_name(b"alpha_mem_pool"),
  version: 1,
  allocator: PyDataMemAllocator {
    ctx: ptr::null_mut(),
    malloc: Some(pool_malloc),
    calloc: Some(pool_calloc),
    realloc: Some(pool_realloc),
    free: Some(pool_free),
  },
};

struct ArrayApiPtr(NonNull<*const c_void>);
unsafe impl Send for ArrayApiPtr {}
unsafe impl Sync for ArrayApiPtr {}

static NPY_ARRAY_API: PyOnceLock<ArrayApiPtr> = PyOnceLock::new();
static HANDLER_CAPSULE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static GLOBAL_POOL: BufferPool = BufferPool::new();

#[inline]
fn round_up_bucket(size: usize) -> Option<usize> {
  if size == 0 {
    return None;
  }
  let mask = BUCKET_GRANULARITY - 1;
  size
    .checked_add(mask)
    .map(|v| (v & !mask).max(BUCKET_GRANULARITY))
}

#[inline]
fn ptr_hash(addr: usize) -> usize {
  ((addr >> 12).wrapping_mul(0x9e37_79b9_7f4a_7c15_usize)) & (FILTER_LEN - 1)
}

fn dealloc_blocks(blocks: Vec<(usize, usize)>) {
  for (addr, cap) in blocks {
    if let Ok(layout) = Layout::from_size_align(cap, POOL_ALIGN) {
      unsafe {
        std::alloc::dealloc(addr as *mut u8, layout);
      }
    }
  }
}

struct PoolState {
  min_bytes: usize,
  max_bytes: usize,
  cached_bytes: usize,
  live_bytes: usize,
  seq: u64,
  hits: u64,
  misses: u64,
  evictions: u64,
  live_pooled: HashMap<usize, usize>,
  free_buckets: HashMap<usize, Vec<(usize, u64)>>,
  lru_index: BTreeMap<u64, (usize, usize)>,
}

impl PoolState {
  fn new() -> Self {
    Self {
      min_bytes: DEFAULT_MIN_BYTES,
      max_bytes: DEFAULT_MAX_BYTES,
      cached_bytes: 0,
      live_bytes: 0,
      seq: 0,
      hits: 0,
      misses: 0,
      evictions: 0,
      live_pooled: HashMap::new(),
      free_buckets: HashMap::new(),
      lru_index: BTreeMap::new(),
    }
  }

  fn evict_to_limit(&mut self, target_cached_bytes: usize, to_free: &mut Vec<(usize, usize)>) {
    while self.cached_bytes > target_cached_bytes {
      let Some((&seq, &(cap, addr))) = self.lru_index.iter().next() else {
        break;
      };
      self.lru_index.remove(&seq);
      if let Some(bucket) = self.free_buckets.get_mut(&cap) {
        if let Some(pos) = bucket.iter().position(|&(a, s)| a == addr && s == seq) {
          bucket.remove(pos);
          if bucket.is_empty() {
            self.free_buckets.remove(&cap);
          }
        }
      }
      self.cached_bytes -= cap;
      self.evictions += 1;
      to_free.push((addr, cap));
    }
  }

  fn drain_all(&mut self, to_free: &mut Vec<(usize, usize)>) -> usize {
    let freed = self.cached_bytes;
    for (cap, bucket) in self.free_buckets.drain() {
      for (addr, _seq) in bucket {
        to_free.push((addr, cap));
      }
    }
    self.lru_index.clear();
    self.cached_bytes = 0;
    freed
  }
}

struct PoolStatsSnapshot {
  active_scopes: usize,
  hits: u64,
  misses: u64,
  evictions: u64,
  live_count: usize,
  live_bytes: usize,
  cached_count: usize,
  cached_bytes: usize,
  min_bytes: usize,
  max_bytes: usize,
}

struct BufferPool {
  min_bytes: AtomicUsize,
  active_scopes: AtomicUsize,
  cache_on_free: AtomicBool,
  live_filter: [AtomicU32; FILTER_LEN],
  state: OnceLock<Mutex<PoolState>>,
}

impl BufferPool {
  const fn new() -> Self {
    Self {
      min_bytes: AtomicUsize::new(DEFAULT_MIN_BYTES),
      active_scopes: AtomicUsize::new(0),
      cache_on_free: AtomicBool::new(false),
      live_filter: [const { AtomicU32::new(0) }; FILTER_LEN],
      state: OnceLock::new(),
    }
  }

  #[inline]
  fn lock_state(&self) -> std::sync::MutexGuard<'_, PoolState> {
    let mtx = self.state.get_or_init(|| Mutex::new(PoolState::new()));
    mtx.lock().unwrap_or_else(|e| e.into_inner())
  }

  fn enable(&self, min_bytes: usize, max_bytes: usize) {
    let mut to_free = Vec::new();
    {
      let mut st = self.lock_state();
      st.min_bytes = min_bytes;
      st.max_bytes = max_bytes;
      self.min_bytes.store(min_bytes, Ordering::Release);
      self.cache_on_free.store(true, Ordering::Release);
      self.active_scopes.fetch_add(1, Ordering::AcqRel);
      st.evict_to_limit(max_bytes, &mut to_free);
    }
    dealloc_blocks(to_free);
  }

  fn restore(&self, clear: bool) {
    let prev = self.active_scopes.load(Ordering::Acquire);
    let remaining = if prev > 0 {
      self.active_scopes.fetch_sub(1, Ordering::AcqRel) - 1
    } else {
      0
    };
    if clear {
      if remaining == 0 {
        self.cache_on_free.store(false, Ordering::Release);
      }
      let _ = self.clear();
    }
  }

  fn configure(&self, min_bytes: Option<usize>, max_bytes: Option<usize>) {
    let mut to_free = Vec::new();
    {
      let mut st = self.lock_state();
      if let Some(min_b) = min_bytes {
        st.min_bytes = min_b;
        self.min_bytes.store(min_b, Ordering::Release);
      }
      if let Some(max_b) = max_bytes {
        st.max_bytes = max_b;
        st.evict_to_limit(max_b, &mut to_free);
      }
    }
    dealloc_blocks(to_free);
  }

  fn clear(&self) -> usize {
    let mut to_free = Vec::new();
    let freed = {
      let mut st = self.lock_state();
      st.drain_all(&mut to_free)
    };
    dealloc_blocks(to_free);
    freed
  }

  fn stats(&self) -> PoolStatsSnapshot {
    let st = self.lock_state();
    PoolStatsSnapshot {
      active_scopes: self.active_scopes.load(Ordering::Acquire),
      hits: st.hits,
      misses: st.misses,
      evictions: st.evictions,
      live_count: st.live_pooled.len(),
      live_bytes: st.live_bytes,
      cached_count: st.lru_index.len(),
      cached_bytes: st.cached_bytes,
      min_bytes: st.min_bytes,
      max_bytes: st.max_bytes,
    }
  }

  unsafe fn alloc_pooled(&self, size: usize, zeroed: bool) -> *mut c_void {
    let Some(cap) = round_up_bucket(size) else {
      return ptr::null_mut();
    };
    let Ok(layout) = Layout::from_size_align(cap, POOL_ALIGN) else {
      return ptr::null_mut();
    };

    let hit = {
      let mut st = self.lock_state();
      if let Some((addr, seq)) = st.free_buckets.get_mut(&cap).and_then(|v| v.pop()) {
        if st.free_buckets.get(&cap).is_some_and(|v| v.is_empty()) {
          st.free_buckets.remove(&cap);
        }
        st.lru_index.remove(&seq);
        st.cached_bytes -= cap;
        st.hits += 1;
        st.live_pooled.insert(addr, cap);
        st.live_bytes += cap;
        self.live_filter[ptr_hash(addr)].fetch_add(1, Ordering::Release);
        Some(addr)
      } else {
        st.misses += 1;
        None
      }
    };

    if let Some(addr) = hit {
      if zeroed {
        unsafe {
          ptr::write_bytes(addr as *mut u8, 0, size);
        }
      }
      return addr as *mut c_void;
    }

    let raw = unsafe {
      if zeroed {
        std::alloc::alloc_zeroed(layout)
      } else {
        std::alloc::alloc(layout)
      }
    };
    if raw.is_null() {
      return ptr::null_mut();
    }

    let addr = raw as usize;
    {
      let mut st = self.lock_state();
      st.live_pooled.insert(addr, cap);
      st.live_bytes += cap;
      self.live_filter[ptr_hash(addr)].fetch_add(1, Ordering::Release);
    }
    raw as *mut c_void
  }

  #[inline]
  unsafe fn malloc(&self, size: usize) -> *mut c_void {
    if size == 0 || size < self.min_bytes.load(Ordering::Relaxed) {
      return unsafe { libc::malloc(size) };
    }
    unsafe { self.alloc_pooled(size, false) }
  }

  #[inline]
  unsafe fn calloc(&self, nelem: usize, elsize: usize) -> *mut c_void {
    let Some(total) = nelem.checked_mul(elsize) else {
      return ptr::null_mut();
    };
    if total == 0 || total < self.min_bytes.load(Ordering::Relaxed) {
      return unsafe { libc::calloc(nelem, elsize) };
    }
    unsafe { self.alloc_pooled(total, true) }
  }

  unsafe fn free(&self, ptr: *mut c_void) {
    if ptr.is_null() {
      return;
    }
    let addr = ptr as usize;
    let bucket_idx = ptr_hash(addr);
    if self.live_filter[bucket_idx].load(Ordering::Acquire) == 0 {
      unsafe { libc::free(ptr) };
      return;
    }

    let mut to_free = Vec::new();
    let is_pooled = {
      let mut st = self.lock_state();
      if let Some(cap) = st.live_pooled.remove(&addr) {
        self.live_filter[bucket_idx].fetch_sub(1, Ordering::Release);
        st.live_bytes -= cap;
        if self.cache_on_free.load(Ordering::Acquire) && cap <= st.max_bytes {
          let target = st.max_bytes - cap;
          st.evict_to_limit(target, &mut to_free);
          st.seq += 1;
          let seq = st.seq;
          st.free_buckets.entry(cap).or_default().push((addr, seq));
          st.lru_index.insert(seq, (cap, addr));
          st.cached_bytes += cap;
        } else {
          to_free.push((addr, cap));
        }
        true
      } else {
        false
      }
    };

    if !is_pooled {
      unsafe { libc::free(ptr) };
      return;
    }
    dealloc_blocks(to_free);
  }

  unsafe fn realloc(&self, ptr: *mut c_void, new_size: usize) -> *mut c_void {
    if ptr.is_null() {
      return unsafe { self.malloc(new_size) };
    }
    let addr = ptr as usize;
    if self.live_filter[ptr_hash(addr)].load(Ordering::Acquire) == 0 {
      return unsafe { libc::realloc(ptr, new_size) };
    }

    let old_cap_opt = {
      let st = self.lock_state();
      st.live_pooled.get(&addr).copied()
    };

    let Some(old_cap) = old_cap_opt else {
      return unsafe { libc::realloc(ptr, new_size) };
    };

    if new_size == 0 {
      unsafe { self.free(ptr) };
      return ptr::null_mut();
    }

    let min_b = self.min_bytes.load(Ordering::Relaxed);
    if new_size <= old_cap && new_size >= old_cap / 2 && new_size >= min_b {
      return ptr;
    }

    let new_ptr = unsafe { self.malloc(new_size) };
    if new_ptr.is_null() {
      return ptr::null_mut();
    }
    unsafe {
      ptr::copy_nonoverlapping(ptr as *const u8, new_ptr as *mut u8, old_cap.min(new_size));
      self.free(ptr);
    }
    new_ptr
  }
}

unsafe extern "C" fn pool_malloc(_ctx: *mut c_void, size: usize) -> *mut c_void {
  unsafe { GLOBAL_POOL.malloc(size) }
}

unsafe extern "C" fn pool_calloc(_ctx: *mut c_void, nelem: usize, elsize: usize) -> *mut c_void {
  unsafe { GLOBAL_POOL.calloc(nelem, elsize) }
}

unsafe extern "C" fn pool_realloc(
  _ctx: *mut c_void,
  ptr: *mut c_void,
  new_size: usize,
) -> *mut c_void {
  unsafe { GLOBAL_POOL.realloc(ptr, new_size) }
}

unsafe extern "C" fn pool_free(_ctx: *mut c_void, ptr: *mut c_void, _size: usize) {
  unsafe { GLOBAL_POOL.free(ptr) }
}

fn get_array_api<'py>(py: Python<'py>) -> PyResult<NonNull<*const c_void>> {
  let api = NPY_ARRAY_API
    .get_or_try_init(py, || -> PyResult<ArrayApiPtr> {
      let multiarray = PyModule::import(py, "numpy._core.multiarray")
        .or_else(|_| PyModule::import(py, "numpy.core.multiarray"))?;
      let capsule = multiarray.getattr("_ARRAY_API")?.cast_into::<PyCapsule>()?;
      let ptr = capsule.pointer_checked(None)?;
      // Keep capsule alive for the process lifetime so the API table pointer stays valid.
      forget(capsule);
      let api_ptr = ptr.cast::<*const c_void>();

      let feature_ver = unsafe {
        let f_ptr = api_ptr.as_ptr().offset(NPY_FEATURE_VERSION_SLOT).read();
        if f_ptr.is_null() {
          return Err(PyRuntimeError::new_err(
            "NumPy PyArray_GetNDArrayCFeatureVersion slot is null",
          ));
        }
        let get_feature_ver: unsafe extern "C" fn() -> c_uint = std::mem::transmute(f_ptr);
        get_feature_ver()
      };
      if feature_ver < NPY_1_22_API_VERSION {
        return Err(PyRuntimeError::new_err(format!(
          "NumPy C-API feature version 0x{feature_ver:x} is older than required 1.22 (0x{NPY_1_22_API_VERSION:x})"
        )));
      }
      Ok(ArrayApiPtr(api_ptr))
    })?;
  Ok(api.0)
}

unsafe fn set_handler_fn<'py>(
  py: Python<'py>,
) -> PyResult<unsafe extern "C" fn(*mut PyObject) -> *mut PyObject> {
  let api = get_array_api(py)?;
  let f_ptr = unsafe { api.as_ptr().offset(NPY_SET_HANDLER_SLOT).read() };
  if f_ptr.is_null() {
    return Err(PyRuntimeError::new_err("NumPy PyDataMem_SetHandler slot is null"));
  }
  Ok(unsafe { std::mem::transmute(f_ptr) })
}

unsafe fn get_handler_fn<'py>(
  py: Python<'py>,
) -> PyResult<unsafe extern "C" fn() -> *mut PyObject> {
  let api = get_array_api(py)?;
  let f_ptr = unsafe { api.as_ptr().offset(NPY_GET_HANDLER_SLOT).read() };
  if f_ptr.is_null() {
    return Err(PyRuntimeError::new_err("NumPy PyDataMem_GetHandler slot is null"));
  }
  Ok(unsafe { std::mem::transmute(f_ptr) })
}

fn get_pool_capsule<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyAny>> {
  HANDLER_CAPSULE
    .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
      let ptr = unsafe {
        PyCapsule_New(
          &HANDLER as *const PyDataMemHandler as *mut c_void,
          c"mem_handler".as_ptr(),
          None,
        )
      };
      if ptr.is_null() {
        return Err(PyErr::fetch(py));
      }
      Ok(unsafe { Bound::from_owned_ptr(py, ptr) }.unbind())
    })
    .map(|obj| obj.bind(py))
}

#[pyfunction]
#[pyo3(signature = (min_bytes = DEFAULT_MIN_BYTES, max_bytes = DEFAULT_MAX_BYTES))]
pub fn mem_pool_enable<'py>(
  py: Python<'py>,
  min_bytes: usize,
  max_bytes: usize,
) -> PyResult<Py<PyAny>> {
  if min_bytes == 0 {
    return Err(PyValueError::new_err("min_bytes must be > 0"));
  }
  let set_fn = unsafe { set_handler_fn(py)? };
  let capsule = get_pool_capsule(py)?;

  GLOBAL_POOL.enable(min_bytes, max_bytes);
  let prev_ptr = unsafe { set_fn(capsule.as_ptr()) };
  if prev_ptr.is_null() {
    GLOBAL_POOL.restore(false);
    return Err(PyErr::fetch(py));
  }
  Ok(unsafe { Bound::from_owned_ptr(py, prev_ptr) }.unbind())
}

#[pyfunction]
#[pyo3(signature = (prev_handler = None, clear = false))]
pub fn mem_pool_restore<'py>(
  py: Python<'py>,
  prev_handler: Option<Bound<'py, PyAny>>,
  clear: bool,
) -> PyResult<()> {
  let target_ptr = match &prev_handler {
    Some(obj) => {
      if !obj.is_exact_instance_of::<PyCapsule>() {
        return Err(PyTypeError::new_err(
          "prev_handler must be a PyCapsule or None",
        ));
      }
      obj.as_ptr()
    }
    None => ptr::null_mut(),
  };

  let set_fn = unsafe { set_handler_fn(py)? };
  let cur_ptr = unsafe { set_fn(target_ptr) };
  if cur_ptr.is_null() {
    return Err(PyErr::fetch(py));
  }
  let _cur_owned = unsafe { Bound::from_owned_ptr(py, cur_ptr) };

  GLOBAL_POOL.restore(clear);
  Ok(())
}

#[pyfunction]
#[pyo3(signature = (min_bytes = None, max_bytes = None))]
pub fn mem_pool_configure(
  min_bytes: Option<usize>,
  max_bytes: Option<usize>,
) -> PyResult<()> {
  if min_bytes == Some(0) {
    return Err(PyValueError::new_err("min_bytes must be > 0"));
  }
  GLOBAL_POOL.configure(min_bytes, max_bytes);
  Ok(())
}

#[pyfunction]
pub fn mem_pool_clear() -> usize {
  GLOBAL_POOL.clear()
}

#[pyfunction]
pub fn mem_pool_stats<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
  let get_fn = unsafe { get_handler_fn(py)? };
  let handler_ptr = unsafe { get_fn() };
  if handler_ptr.is_null() {
    return Err(PyErr::fetch(py));
  }
  let handler_obj = unsafe { Bound::from_owned_ptr(py, handler_ptr) };
  let active_handler = if let Ok(cap) = handler_obj.cast::<PyCapsule>() {
    if let Ok(raw_ptr) = cap.pointer_checked(Some(c"mem_handler")) {
      let h = unsafe { &*(raw_ptr.as_ptr() as *const PyDataMemHandler) };
      unsafe { CStr::from_ptr(h.name.as_ptr()) }
        .to_string_lossy()
        .into_owned()
    } else {
      "unknown".to_string()
    }
  } else {
    "unknown".to_string()
  };

  let snap = GLOBAL_POOL.stats();
  let d = PyDict::new(py);
  d.set_item("active_handler", active_handler)?;
  d.set_item("active_scopes", snap.active_scopes)?;
  d.set_item("hits", snap.hits)?;
  d.set_item("misses", snap.misses)?;
  d.set_item("evictions", snap.evictions)?;
  d.set_item("live_count", snap.live_count)?;
  d.set_item("live_bytes", snap.live_bytes)?;
  d.set_item("cached_count", snap.cached_count)?;
  d.set_item("cached_bytes", snap.cached_bytes)?;
  d.set_item("min_bytes", snap.min_bytes)?;
  d.set_item("max_bytes", snap.max_bytes)?;
  Ok(d)
}

pub fn register_mem_pool(m: &Bound<'_, PyModule>) -> PyResult<()> {
  m.add_function(wrap_pyfunction!(mem_pool_enable, m)?)?;
  m.add_function(wrap_pyfunction!(mem_pool_restore, m)?)?;
  m.add_function(wrap_pyfunction!(mem_pool_configure, m)?)?;
  m.add_function(wrap_pyfunction!(mem_pool_clear, m)?)?;
  m.add_function(wrap_pyfunction!(mem_pool_stats, m)?)?;
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_round_up_bucket() {
    assert_eq!(round_up_bucket(0), None);
    assert_eq!(round_up_bucket(1), Some(65536));
    assert_eq!(round_up_bucket(65536), Some(65536));
    assert_eq!(round_up_bucket(65537), Some(131072));
    assert_eq!(round_up_bucket(40_000_000), Some(40_042_496));
  }

  #[test]
  fn test_pool_alloc_reuse_and_calloc_zeroing() {
    let pool = BufferPool::new();
    pool.enable(1024 * 1024, 16 * 1024 * 1024);

    unsafe {
      // Small allocation bypasses pool
      let small = pool.malloc(512);
      assert!(!small.is_null());
      assert_eq!(pool.stats().live_count, 0);
      pool.free(small);

      // Large allocation enters pool and is recycled
      let sz = 2 * 1024 * 1024;
      let p1 = pool.malloc(sz) as *mut u8;
      assert!(!p1.is_null());
      ptr::write_bytes(p1, 0xAA, sz);
      assert_eq!(pool.stats().misses, 1);
      assert_eq!(pool.stats().live_count, 1);

      pool.free(p1 as *mut c_void);
      assert_eq!(pool.stats().live_count, 0);
      assert_eq!(pool.stats().cached_count, 1);

      // calloc on recycled dirty buffer must return zeroed memory
      let p2 = pool.calloc(sz / 8, 8) as *mut u8;
      assert_eq!(p2, p1);
      assert_eq!(pool.stats().hits, 1);
      let slice = std::slice::from_raw_parts(p2, sz);
      assert!(slice.iter().all(|&b| b == 0));

      pool.free(p2 as *mut c_void);
      pool.restore(true);
      assert_eq!(pool.stats().cached_bytes, 0);
    }
  }

  #[test]
  fn test_pool_realloc_transitions() {
    let pool = BufferPool::new();
    pool.enable(1024 * 1024, 32 * 1024 * 1024);

    unsafe {
      // small -> large delegates safely to libc::realloc (old_size is unknown)
      let s = pool.malloc(128) as *mut u8;
      for i in 0..128 {
        *s.add(i) = i as u8;
      }
      let s_grown = pool.realloc(s as *mut c_void, 2 * 1024 * 1024) as *mut u8;
      assert!(!s_grown.is_null());
      assert_eq!(pool.stats().live_count, 0);
      for i in 0..128 {
        assert_eq!(*s_grown.add(i), i as u8);
      }
      pool.free(s_grown as *mut c_void);

      // NULL -> large enters pool
      let p = pool.realloc(ptr::null_mut(), 2 * 1024 * 1024) as *mut u8;
      assert!(!p.is_null());
      assert_eq!(pool.stats().live_count, 1);
      for i in 0..128 {
        *p.add(i) = i as u8;
      }

      // large -> slightly smaller (>= old_cap / 2 && >= min_bytes): in-place
      let p_same = pool.realloc(p as *mut c_void, 1500 * 1024) as *mut u8;
      assert_eq!(p_same, p);

      // large -> grow
      let p_big = pool.realloc(p_same as *mut c_void, 4 * 1024 * 1024) as *mut u8;
      assert!(!p_big.is_null());
      assert_ne!(p_big, p_same);
      for i in 0..128 {
        assert_eq!(*p_big.add(i), i as u8);
      }

      // large -> small (< min_bytes)
      let p_small = pool.realloc(p_big as *mut c_void, 256) as *mut u8;
      assert!(!p_small.is_null());
      assert_eq!(pool.stats().live_count, 0);
      for i in 0..128 {
        assert_eq!(*p_small.add(i), i as u8);
      }

      pool.free(p_small as *mut c_void);
      pool.restore(true);
    }
  }

  #[test]
  fn test_pool_lru_eviction_and_late_free() {
    let pool = BufferPool::new();
    pool.enable(1024 * 1024, 4 * 1024 * 1024);

    unsafe {
      let a = pool.malloc(2 * 1024 * 1024);
      let b = pool.malloc(2 * 1024 * 1024);
      let c = pool.malloc(2 * 1024 * 1024);
      let d = pool.malloc(2 * 1024 * 1024);

      pool.free(a);
      pool.free(b);
      assert_eq!(pool.stats().cached_bytes, 4 * 1024 * 1024);

      // Freeing c must evict oldest (a)
      pool.free(c);
      let st = pool.stats();
      assert_eq!(st.cached_bytes, 4 * 1024 * 1024);
      assert_eq!(st.evictions, 1);

      // Restore with clear=true while d is still alive; freeing d afterwards must not refill cache
      pool.restore(true);
      assert_eq!(pool.stats().cached_bytes, 0);
      pool.free(d);
      assert_eq!(pool.stats().live_count, 0);
      assert_eq!(pool.stats().cached_bytes, 0);
    }
  }
}
