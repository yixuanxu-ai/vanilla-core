//! A tiny, fast, persistent thread pool.
//!
//! * Workers spin briefly after each job (sub-millisecond), then park on a condvar,
//!   so back-to-back kernels (the common case in a CNN) don't pay wake-up latency.
//! * Tasks are claimed dynamically from an atomic counter, which load-balances
//!   automatically on hybrid CPUs (Apple P/E cores, Intel P/E cores).
//! * The calling thread participates, and nested `parallel_for` runs serially.
//! * Panics inside tasks are caught and re-raised on the calling thread.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type TaskFn = dyn Fn(usize) + Sync;

struct Job {
    f: *const TaskFn,
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    /// the first task panic's payload, re-raised on the submitting thread (so typed payloads such as
    /// `OutOfMemory` reach the caller's catch_unwind unchanged)
    payload: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}
// SAFETY: `f` points to a `Sync` closure that outlives every call made through it
// (the submitting thread waits until `done == n` before returning).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Claim and run tasks until none are left.
    fn run(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            // SAFETY: i < n, so the submitter is still waiting and `f` is alive.
            let f = unsafe { &*self.f };
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i)));
            if let Err(e) = r {
                let mut p = self.payload.lock().unwrap_or_else(|e| e.into_inner());
                if p.is_none() {
                    *p = Some(e);
                }
                self.panicked.store(true, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

struct Shared {
    epoch: AtomicU64,
    slot: Mutex<Option<Arc<Job>>>,
    cv: Condvar,
    shutdown: AtomicBool,
    spin: Duration,
}

pub struct ThreadPool {
    shared: Arc<Shared>,
    n_threads: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
}

thread_local! {
    static IN_PARALLEL: Cell<bool> = const { Cell::new(false) };
}

/// Whether the current thread is executing inside a parallel region (where nested
/// parallel calls run serially).
pub fn in_worker() -> bool {
    IN_PARALLEL.with(|c| c.get())
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> ThreadPool {
        let n_threads = n_threads.max(1);
        let spin_us = std::env::var("VANILLA_SPIN_US").ok().and_then(|s| s.parse().ok()).unwrap_or(500u64);
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            slot: Mutex::new(None),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            spin: Duration::from_micros(spin_us),
        });
        let handles = (1..n_threads)
            .map(|i| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("vanilla-{i}"))
                    .spawn(move || worker(s))
                    .expect("failed to spawn worker")
            })
            .collect();
        ThreadPool { shared, n_threads, handles }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Run `f(i)` for every `i in 0..n`, in parallel.
    pub fn parallel_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if n == 1 || self.n_threads == 1 || IN_PARALLEL.with(|c| c.get()) {
            for i in 0..n {
                f(i);
            }
            return;
        }
        // SAFETY: erase the lifetime; we block below until every task finished.
        let f_short: *const (dyn Fn(usize) + Sync + '_) = f;
        let f_static: *const TaskFn = unsafe { std::mem::transmute(f_short) };
        let job = Arc::new(Job {
            f: f_static,
            n,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            payload: Mutex::new(None),
        });
        {
            let mut g = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());
            *g = Some(job.clone());
            self.shared.epoch.fetch_add(1, Ordering::Release);
        }
        self.shared.cv.notify_all();

        IN_PARALLEL.with(|c| c.set(true));
        job.run();
        IN_PARALLEL.with(|c| c.set(false));

        let mut spins = 0u32;
        while job.done.load(Ordering::Acquire) < n {
            spins += 1;
            if spins < 1 << 16 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        {
            let mut g = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());
            if g.as_ref().is_some_and(|j| Arc::ptr_eq(j, &job)) {
                *g = None;
            }
        }
        if job.panicked.load(Ordering::Relaxed) {
            match job.payload.lock().unwrap_or_else(|e| e.into_inner()).take() {
                Some(p) => std::panic::resume_unwind(p),
                None => panic!("a task panicked inside vanilla-core's thread pool"),
            }
        }
    }
}

fn worker(s: Arc<Shared>) {
    IN_PARALLEL.with(|c| c.set(true));
    let mut seen = s.epoch.load(Ordering::Acquire);
    loop {
        // Spin for a while, then park.
        let start = Instant::now();
        let mut k = 0u32;
        loop {
            if s.shutdown.load(Ordering::Relaxed) {
                return;
            }
            let e = s.epoch.load(Ordering::Acquire);
            if e != seen {
                seen = e;
                break;
            }
            k += 1;
            if k % 128 == 0 && start.elapsed() > s.spin {
                let mut g = s.slot.lock().unwrap_or_else(|e| e.into_inner());
                while s.epoch.load(Ordering::Acquire) == seen && !s.shutdown.load(Ordering::Relaxed) {
                    g = s.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                drop(g);
                k = 0;
                continue;
            }
            std::hint::spin_loop();
        }
        let job = s.slot.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(job) = job {
            job.run();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Relaxed);
        {
            let _g = self.shared.slot.lock();
            self.shared.epoch.fetch_add(1, Ordering::Release);
        }
        self.shared.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Global pool
// ---------------------------------------------------------------------------

static GLOBAL: Mutex<Option<Arc<ThreadPool>>> = Mutex::new(None);

fn default_threads() -> usize {
    if let Some(n) = std::env::var("VANILLA_NUM_THREADS").ok().and_then(|s| s.parse::<usize>().ok()) {
        return n.max(1);
    }
    physical_cores()
}

/// The global pool (created lazily with `VANILLA_NUM_THREADS` or the number of physical cores).
pub fn pool() -> Arc<ThreadPool> {
    let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(|| Arc::new(ThreadPool::new(default_threads()))).clone()
}

/// Replace the global pool with one of `n` threads.
pub fn set_num_threads(n: usize) {
    let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some(Arc::new(ThreadPool::new(n)));
}

pub fn num_threads() -> usize {
    pool().num_threads()
}

/// `f(i)` for `i in 0..n` on the global pool.
#[inline]
pub fn parallel_for(n: usize, f: impl Fn(usize) + Sync) {
    if n <= 1 {
        if n == 1 {
            f(0);
        }
        return;
    }
    pool().parallel_for(n, &f);
}

/// Split `0..n` into contiguous ranges of at least `min_chunk` items and run them in parallel.
pub fn parallel_chunks(n: usize, min_chunk: usize, f: impl Fn(std::ops::Range<usize>) + Sync) {
    if n == 0 {
        return;
    }
    let threads = num_threads();
    let max_tasks = n.div_ceil(min_chunk.max(1));
    let tasks = max_tasks.min(threads * 4).max(1);
    if tasks == 1 {
        f(0..n);
        return;
    }
    let chunk = n.div_ceil(tasks);
    let tasks = n.div_ceil(chunk);
    parallel_for(tasks, |t| {
        let s = t * chunk;
        f(s..(s + chunk).min(n))
    });
}

/// A raw pointer that may be shared across tasks that write disjoint regions.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub struct SyncConstPtr<T>(pub *const T);
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}
impl<T> SyncConstPtr<T> {
    #[inline]
    pub fn get(self) -> *const T {
        self.0
    }
}

// ---------------------------------------------------------------------------
// CPU topology (no dependencies: straight OS calls)
// ---------------------------------------------------------------------------

/// Number of physical cores (hyper-threads don't help dense FP kernels).
pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let phys = os_physical_cores().unwrap_or(logical);
    phys.clamp(1, logical)
}

#[cfg(target_os = "linux")]
fn os_physical_cores() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut set = std::collections::HashSet::new();
    let (mut phys, mut core) = (None::<String>, None::<String>);
    for line in s.lines().chain(std::iter::once("")) {
        if line.trim().is_empty() {
            if let (Some(p), Some(c)) = (phys.take(), core.take()) {
                set.insert((p, c));
            }
            continue;
        }
        let mut it = line.splitn(2, ':');
        let (k, v) = (it.next()?.trim(), it.next().unwrap_or("").trim().to_string());
        match k {
            "physical id" => phys = Some(v),
            "core id" => core = Some(v),
            _ => {}
        }
    }
    if set.is_empty() {
        None
    } else {
        Some(set.len())
    }
}

#[cfg(target_os = "macos")]
fn os_physical_cores() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> c_int;
    }
    let mut v: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    let name = b"hw.physicalcpu\0";
    // SAFETY: valid NUL-terminated name and output buffer.
    let r = unsafe { sysctlbyname(name.as_ptr() as *const c_char, &mut v as *mut i32 as *mut c_void, &mut len, std::ptr::null_mut(), 0) };
    if r == 0 && v > 0 {
        Some(v as usize)
    } else {
        None
    }
}

#[cfg(windows)]
fn os_physical_cores() -> Option<usize> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Slpi {
        mask: usize,
        relationship: u32,
        data: [u64; 2],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(buf: *mut Slpi, len: *mut u32) -> i32;
    }
    let mut len: u32 = 0;
    // SAFETY: first call only queries the required size.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len) };
    if len == 0 {
        return None;
    }
    let n = len as usize / std::mem::size_of::<Slpi>();
    let mut buf = vec![Slpi { mask: 0, relationship: 0, data: [0; 2] }; n + 1];
    // SAFETY: buffer is large enough for `len` bytes.
    let ok = unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) };
    if ok == 0 {
        return None;
    }
    let n = len as usize / std::mem::size_of::<Slpi>();
    let cores = buf[..n].iter().filter(|e| e.relationship == 0).count();
    if cores > 0 {
        Some(cores)
    } else {
        None
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn os_physical_cores() -> Option<usize> {
    None
}

/// `(0..n).map(f)` with the items computed in parallel; results in index order.
pub fn parallel_map<T: Send + Default + Clone>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); n];
    let p = SyncPtr(out.as_mut_ptr());
    let p = &p;
    parallel_for(n, |i| {
        // SAFETY: each task writes its own slot.
        unsafe { *p.0.add(i) = f(i) };
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn runs_every_task_once() {
        let pool = ThreadPool::new(4);
        for n in [0usize, 1, 2, 7, 1000] {
            let sum = AtomicU64::new(0);
            let count = AtomicUsize::new(0);
            pool.parallel_for(n, &|i| {
                sum.fetch_add(i as u64, Ordering::Relaxed);
                count.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(count.load(Ordering::Relaxed), n);
            assert_eq!(sum.load(Ordering::Relaxed), (n as u64) * (n as u64).saturating_sub(1) / 2);
        }
    }

    #[test]
    fn nested_is_serial_and_correct() {
        let pool = Arc::new(ThreadPool::new(3));
        let count = AtomicUsize::new(0);
        let p2 = pool.clone();
        pool.parallel_for(8, &|_| {
            p2.parallel_for(8, &|_| {
                count.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(count.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn panics_propagate() {
        let pool = ThreadPool::new(2);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(10, &|i| {
                if i == 5 {
                    panic!("boom");
                }
            })
        }));
        assert!(r.is_err());
        // pool still usable
        let c = AtomicUsize::new(0);
        pool.parallel_for(10, &|_| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(c.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn topology_sane() {
        let p = physical_cores();
        assert!(p >= 1);
    }
}
