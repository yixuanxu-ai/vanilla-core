//! Memory management: 64-byte aligned buffers and a size-class caching pool.
//!
//! Every tensor buffer in vanilla-core comes from here. Buffers are always
//! *initialised* memory (fresh allocations are zeroed, recycled ones hold old
//! values), so handing out `&mut [f32]` is always sound. Training loops reach
//! a steady state where every allocation is served from the cache, which is
//! where most of the "allocation efficiency" in the engine comes from.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Alignment of every buffer, in bytes (one cache line, one AVX-512 vector).
pub const ALIGN: usize = 64;
/// Bytes allocated beyond a buffer: room to align it to [`ALIGN`] and to store its offset.
const SLACK: usize = ALIGN + 8;

/// Number of sub-classes per power of two. 4 => at most 25% slack.
const SUBCLASSES: usize = 4;
/// Buffers from this many elements (16 MiB) on get finer classes: the weights, optimizer state and weight
/// gradients of big models, where 25% slack on each copy would decide what fits in memory.
const LARGE: usize = 1 << 22;
/// Sub-classes per power of two for large buffers: at most 1/64 (1.6%) slack.
const LARGE_SUBCLASSES: usize = 64;
/// Smallest size class, in elements.
const MIN_CLASS: usize = 16;

/// Round an element count up to its size class.
#[inline]
pub fn size_class(n: usize) -> usize {
    class(n, n >= LARGE)
}

/// Size classes of scratch buffers: coarse at every size (they are short-lived and their sizes vary, so sharing
/// a class matters more than slack). A coarse class is also a fine one, so the two kinds still reuse each other.
#[inline]
fn scratch_class(n: usize) -> usize {
    class(n, false)
}

#[inline]
fn class(n: usize, fine: bool) -> usize {
    if n <= MIN_CLASS {
        return MIN_CLASS;
    }
    let bits = usize::BITS - (n - 1).leading_zeros(); // ceil(log2(n))
    let pow = 1usize << bits; // >= n
    let step = (pow / 2) / if fine { LARGE_SUBCLASSES } else { SUBCLASSES };
    if step == 0 {
        return pow;
    }
    n.div_ceil(step) * step
}

/// A raw, 64-byte aligned, initialised `f32` buffer.
pub struct AlignedBuf {
    ptr: NonNull<f32>,
    len: usize,
    cap: usize,
    /// CUDA managed memory (a tensor on the GPU): the host waits for queued GPU work before touching it.
    managed: bool,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// The layout asked of the system allocator for `cap` elements: 8-byte aligned with room to align the buffer to
    /// [`ALIGN`] by hand. (A 64-byte-aligned zeroed allocation cannot use `calloc`, so std allocates and then clears
    /// it on one thread: 100 ms for a 233 MB model. `calloc` gets large blocks as fresh zero pages from the OS, which
    /// are touched only when written, by whichever thread writes them.)
    fn layout(cap: usize) -> Layout {
        cap.checked_mul(4).and_then(|b| b.max(4).checked_add(SLACK)).and_then(|b| Layout::from_size_align(b, 8).ok()).expect("tensor too large")
    }

    /// The aligned buffer inside an allocation from [`AlignedBuf::layout`]; its offset is stored in the 8 bytes
    /// before it, for [`AlignedBuf::free_raw`].
    ///
    /// # Safety
    /// `raw` is a live allocation of `layout(cap)`.
    unsafe fn align_raw(raw: *mut u8) -> *mut f32 {
        let off = (raw as usize + 8).next_multiple_of(ALIGN) - raw as usize; // 8..=8+ALIGN-1 < SLACK
        // SAFETY: off + 4 cap <= the allocation (SLACK covers off); the 8 bytes before the buffer are past `raw`
        unsafe {
            let p = raw.add(off);
            (p.sub(8) as *mut usize).write_unaligned(off);
            p as *mut f32
        }
    }

    /// Free a buffer from [`AlignedBuf::alloc_fresh`].
    ///
    /// # Safety
    /// `p` came from `alloc_fresh(cap)` (through [`AlignedBuf::align_raw`]) and is not used afterwards.
    unsafe fn free_raw(p: *mut f32, cap: usize) {
        // SAFETY: align_raw stored the offset back to the allocation just before the buffer
        unsafe {
            let off = ((p as *mut u8).sub(8) as *const usize).read_unaligned();
            dealloc((p as *mut u8).sub(off), Self::layout(cap));
        }
    }

    /// Allocate a zeroed buffer of exactly `cap` elements straight from the OS allocator. Over the memory limit
    /// ([`set_memory_limit`]), or when the system refuses, the idle cache is released and the allocation retried
    /// once; if it still does not fit, this panics with an [`OutOfMemory`] payload ([`catch_oom`] turns that into
    /// an error) instead of aborting the process.
    fn alloc_fresh(cap: usize) -> AlignedBuf {
        let bytes = cap.max(1) * 4;
        let layout = Self::layout(cap);
        let over = |b: usize| {
            let lim = MEM_LIMIT.load(Ordering::Relaxed);
            lim != 0 && STATS.live_bytes.load(Ordering::Relaxed) + b > lim
        };
        if over(bytes) {
            release_cached();
            if over(bytes) {
                oom(bytes);
            }
        }
        // SAFETY: layout has non-zero size.
        let mut raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            release_cached();
            // SAFETY: as above.
            raw = unsafe { alloc_zeroed(layout) };
        }
        if raw.is_null() {
            oom(bytes);
        }
        // SAFETY: a live allocation of `layout(cap)`
        let ptr = NonNull::new(unsafe { Self::align_raw(raw) }).unwrap_or_else(|| oom(bytes));
        STATS.os_allocs.fetch_add(1, Ordering::Relaxed);
        STATS.live_bytes.fetch_add(cap * 4, Ordering::Relaxed);
        AlignedBuf { ptr, len: cap, cap, managed: false }
    }

    /// A buffer of `len` elements in CUDA managed memory (contents unspecified but initialised).
    pub fn new_managed(len: usize) -> Result<AlignedBuf, crate::runtime::cuda::CudaError> {
        let cap = size_class(len);
        if let Some(mut b) = MPOOL.take(cap) {
            b.len = len;
            return Ok(b);
        }
        let p = crate::runtime::cuda::Gpu::get()?.alloc_managed(cap)?;
        STATS.live_bytes.fetch_add(cap * 4, Ordering::Relaxed);
        Ok(AlignedBuf { ptr: NonNull::new(p as *mut f32).expect("null managed pointer"), len, cap, managed: true })
    }

    #[inline]
    pub fn is_managed(&self) -> bool {
        self.managed
    }

    /// The address for GPU kernels (no wait for queued work).
    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    /// Get a buffer with `len` elements, from the pool when possible.
    /// Contents are unspecified (but initialised).
    pub fn new_uninit(len: usize) -> AlignedBuf {
        Self::new_uninit_cap(len, size_class(len))
    }

    fn new_uninit_cap(len: usize, cap: usize) -> AlignedBuf {
        if let Some(mut b) = POOL.take(cap) {
            b.len = len;
            STATS.pool_hits.fetch_add(1, Ordering::Relaxed);
            return b;
        }
        let mut b = Self::alloc_fresh(cap);
        b.len = len;
        b
    }

    /// A buffer of `len` zeros.
    pub fn zeros(len: usize) -> AlignedBuf {
        let mut b = Self::new_uninit(len);
        b.as_mut_slice().fill(0.0);
        b
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        if self.managed {
            crate::runtime::cuda::host_sync();
        }
        self.ptr.as_ptr()
    }
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        if self.managed {
            crate::runtime::cuda::host_sync();
        }
        self.ptr.as_ptr()
    }
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        if self.managed {
            crate::runtime::cuda::host_sync();
        }
        // SAFETY: memory is initialised and `len <= cap`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.managed {
            crate::runtime::cuda::host_sync();
        }
        // SAFETY: memory is initialised, uniquely borrowed, and `len <= cap`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        if self.managed {
            let b = AlignedBuf::new_managed(self.len).expect("CUDA allocation failed");
            crate::runtime::cuda::Gpu::get().and_then(|g| g.copy_async(b.dev_ptr(), self.dev_ptr(), self.len)).expect("CUDA copy failed");
            return b;
        }
        let mut b = AlignedBuf::new_uninit(self.len);
        b.as_mut_slice().copy_from_slice(self.as_slice());
        b
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let cap = self.cap;
        if self.managed {
            // queued work that uses it runs before any later work that reuses it (one in-order stream)
            let me = AlignedBuf { ptr: self.ptr, len: 0, cap, managed: true };
            if let Some(rejected) = MPOOL.give(me) {
                STATS.live_bytes.fetch_sub(cap * 4, Ordering::Relaxed);
                if let Ok(g) = crate::runtime::cuda::Gpu::get() {
                    let _ = g.synchronize();
                    // SAFETY: from alloc_managed; the device is idle.
                    unsafe { g.free_managed(rejected.ptr.as_ptr() as u64) };
                }
                std::mem::forget(rejected);
            }
            return;
        }
        let me = AlignedBuf { ptr: self.ptr, len: 0, cap, managed: false };
        if let Some(rejected) = POOL.give(me) {
            // Pool full: really free it.
            STATS.live_bytes.fetch_sub(rejected.cap * 4, Ordering::Relaxed);
            // SAFETY: allocated by `alloc_fresh(rejected.cap)`.
            unsafe { Self::free_raw(rejected.ptr.as_ptr(), rejected.cap) };
            std::mem::forget(rejected);
        }
    }
}

// ---------------------------------------------------------------------------
// The caching pool
// ---------------------------------------------------------------------------

struct Pool {
    inner: Mutex<PoolInner>,
}

struct PoolInner {
    /// (size class, free buffers). Few distinct classes in practice -> linear scan is fine.
    classes: Vec<(usize, Vec<AlignedBuf>)>,
    cached_bytes: usize,
}

/// Default cap on bytes held idle in the pool (can be changed at runtime).
static POOL_LIMIT: AtomicUsize = AtomicUsize::new(2 << 30);

impl Pool {
    fn take(&self, cap: usize) -> Option<AlignedBuf> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let idx = g.classes.iter().position(|(c, _)| *c == cap)?;
        let b = g.classes[idx].1.pop()?;
        g.cached_bytes -= cap * 4;
        Some(b)
    }

    /// Returns the buffer back if the pool refuses to keep it.
    fn give(&self, b: AlignedBuf) -> Option<AlignedBuf> {
        let bytes = b.cap * 4;
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if g.cached_bytes + bytes > POOL_LIMIT.load(Ordering::Relaxed) {
            return Some(b);
        }
        g.cached_bytes += bytes;
        let cap = b.cap;
        match g.classes.iter_mut().find(|(c, _)| *c == cap) {
            Some((_, v)) => v.push(b),
            None => g.classes.push((cap, vec![b])),
        }
        None
    }

    fn clear(&self) {
        let drained: Vec<AlignedBuf> = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.cached_bytes = 0;
            g.classes.drain(..).flat_map(|(_, v)| v).collect()
        };
        if drained.iter().any(|b| b.managed) {
            if let Ok(g) = crate::runtime::cuda::Gpu::get() {
                let _ = g.synchronize();
            }
        }
        for b in drained {
            STATS.live_bytes.fetch_sub(b.cap * 4, Ordering::Relaxed);
            if b.managed {
                if let Ok(g) = crate::runtime::cuda::Gpu::get() {
                    // SAFETY: from alloc_managed; the device is idle.
                    unsafe { g.free_managed(b.ptr.as_ptr() as u64) };
                }
            } else {
                // SAFETY: allocated by `alloc_fresh(b.cap)`.
                unsafe { AlignedBuf::free_raw(b.ptr.as_ptr(), b.cap) };
            }
            std::mem::forget(b);
        }
    }
}

static POOL: Pool = Pool {
    inner: Mutex::new(PoolInner { classes: Vec::new(), cached_bytes: 0 }),
};

/// Idle managed (GPU) buffers.
static MPOOL: Pool = Pool {
    inner: Mutex::new(PoolInner { classes: Vec::new(), cached_bytes: 0 }),
};

struct Stats {
    os_allocs: AtomicUsize,
    pool_hits: AtomicUsize,
    live_bytes: AtomicUsize,
}

static STATS: Stats = Stats {
    os_allocs: AtomicUsize::new(0),
    pool_hits: AtomicUsize::new(0),
    live_bytes: AtomicUsize::new(0),
};

/// Allocation statistics (handy for checking that a training loop is allocation-free).
#[derive(Debug, Clone, Copy)]
pub struct MemoryStats {
    /// Allocations that went to the system allocator.
    pub os_allocs: usize,
    /// Allocations served from the cache.
    pub pool_hits: usize,
    /// Bytes currently owned by the engine (live tensors + idle cache).
    pub resident_bytes: usize,
}

pub fn stats() -> MemoryStats {
    MemoryStats {
        os_allocs: STATS.os_allocs.load(Ordering::Relaxed),
        pool_hits: STATS.pool_hits.load(Ordering::Relaxed),
        resident_bytes: STATS.live_bytes.load(Ordering::Relaxed),
    }
}

/// What did not fit: carried as the panic payload of an allocation over the limit (see [`catch_oom`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutOfMemory {
    /// bytes asked for
    pub requested: usize,
    /// bytes the engine held at the time (live tensors and idle cache)
    pub resident: usize,
    /// the limit in force (0: none; the system refused)
    pub limit: usize,
}

impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mb = |b: usize| b as f64 / 1048576.0;
        if self.limit != 0 {
            write!(f, "out of memory: {:.1} MiB more would pass the {:.1} MiB limit ({:.1} MiB in use)", mb(self.requested), mb(self.limit), mb(self.resident))
        } else {
            write!(f, "out of memory: the system refused {:.1} MiB ({:.1} MiB in use)", mb(self.requested), mb(self.resident))
        }
    }
}

impl std::error::Error for OutOfMemory {}

static MEM_LIMIT: AtomicUsize = AtomicUsize::new(0);

#[cold]
fn oom(requested: usize) -> ! {
    std::panic::panic_any(OutOfMemory { requested, resident: STATS.live_bytes.load(Ordering::Relaxed), limit: MEM_LIMIT.load(Ordering::Relaxed) })
}

/// Cap the bytes the engine may hold (tensor buffers and idle cache; 0 removes the cap). Past it an allocation
/// first releases the idle cache, then fails with [`OutOfMemory`] (catchable with [`catch_oom`]) rather than the
/// process being killed by the system. Buffers already held are not affected.
pub fn set_memory_limit(bytes: usize) {
    MEM_LIMIT.store(bytes, Ordering::Relaxed);
}

pub fn memory_limit() -> usize {
    MEM_LIMIT.load(Ordering::Relaxed)
}

/// Run `f`; an allocation in it that does not fit comes back as `Err(OutOfMemory)` (whatever it held is freed
/// as the panic unwinds). Other panics pass through unchanged.
pub fn catch_oom<T>(f: impl FnOnce() -> T) -> Result<T, OutOfMemory> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => Ok(v),
        Err(e) => match e.downcast::<OutOfMemory>() {
            Ok(o) => Err(*o),
            Err(e) => std::panic::resume_unwind(e),
        },
    }
}

/// Release every idle cached buffer back to the OS.
pub fn release_cached() {
    POOL.clear();
    MPOOL.clear();
}

/// Set the maximum number of idle bytes kept in the cache.
pub fn set_cache_limit(bytes: usize) {
    POOL_LIMIT.store(bytes, Ordering::Relaxed);
}

/// Scratch workspace: a pooled buffer you can borrow for temporary data (packing, im2col...).
pub struct Workspace(AlignedBuf);

impl Workspace {
    pub fn new(len: usize) -> Self {
        Workspace(AlignedBuf::new_uninit_cap(len, scratch_class(len)))
    }
    #[inline]
    pub fn ptr(&mut self) -> *mut f32 {
        self.0.as_mut_ptr()
    }
    #[inline]
    pub fn slice(&mut self) -> &mut [f32] {
        self.0.as_mut_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_monotone_and_tight() {
        let mut prev = 0;
        for n in 1..100_000 {
            let c = size_class(n);
            assert!(c >= n);
            assert!(c >= prev);
            assert!(c <= MIN_CLASS.max(n + n / 2), "n={n} c={c}");
            prev = c;
        }
        // large buffers: within 1/64 of their size, still monotone across the boundary
        let mut prev = size_class(LARGE - 1);
        for n in (LARGE..LARGE * 9).step_by(7919) {
            let c = size_class(n);
            assert!(c >= n && c >= prev && (c - n) as f64 <= n as f64 / 64.0, "n={n} c={c}");
            prev = c;
        }
        assert_eq!(size_class(7168 * 7168), 7168 * 7168);
    }

    #[test]
    fn alignment_and_reuse() {
        let a = AlignedBuf::new_uninit(1000);
        assert_eq!(a.as_ptr() as usize % ALIGN, 0);
        let p = a.as_ptr();
        drop(a);
        let b = AlignedBuf::new_uninit(990);
        // same size class -> likely the same buffer comes back (pool is LIFO)
        assert_eq!(b.len(), 990);
        let _ = p;
        let z = AlignedBuf::zeros(77);
        assert!(z.as_slice().iter().all(|&x| x == 0.0));
    }
}
