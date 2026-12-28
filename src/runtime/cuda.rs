//! NVIDIA GPU runtime on the CUDA *driver* API, loaded at run time.
//!
//! Nothing is linked at build time: `libcuda.so.1` / `nvcuda.dll` (installed with the NVIDIA
//! driver) is opened when the GPU is first used, so the engine builds and runs everywhere
//! and simply reports "no CUDA device" where there is none. Kernels are the engine's own PTX
//! (see `kernels::cuda`), which the driver compiles for the installed GPU; no CUDA toolkit,
//! cuBLAS or cuDNN is involved.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuEvent = *mut c_void;
type CuStream = *mut c_void;
pub type DevPtr = u64;

#[derive(Debug, Clone)]
pub struct CudaError(pub String);

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA: {}", self.0)
    }
}
impl std::error::Error for CudaError {}

pub type Result<T> = std::result::Result<T, CudaError>;

// ---------------------------------------------------------------------------
// Dynamic loading (dlopen / LoadLibrary), no build-time linking
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: c_int = 2;
    pub const NAMES: &[&str] = &["libcuda.so.1", "libcuda.so"];
    pub unsafe fn open(name: *const c_char) -> *mut c_void {
        dlopen(name, RTLD_NOW)
    }
    pub unsafe fn sym(h: *mut c_void, name: *const c_char) -> *mut c_void {
        dlsym(h, name)
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void};
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: &[&str] = &["nvcuda.dll"];
    pub unsafe fn open(name: *const c_char) -> *mut c_void {
        LoadLibraryA(name)
    }
    pub unsafe fn sym(h: *mut c_void, name: *const c_char) -> *mut c_void {
        GetProcAddress(h, name)
    }
}

macro_rules! driver_api {
    ($($field:ident = $sym:literal : fn($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api {
            $($field: unsafe extern "system" fn($($arg),*) -> CuResult,)*
            cuGetErrorString: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
        }
        impl Api {
            unsafe fn load() -> std::result::Result<Api, String> {
                let mut h = std::ptr::null_mut();
                for n in dl::NAMES {
                    let c = CString::new(*n).unwrap();
                    h = dl::open(c.as_ptr());
                    if !h.is_null() {
                        break;
                    }
                }
                if h.is_null() {
                    return Err("NVIDIA driver library not found".into());
                }
                let get = |s: &str| -> std::result::Result<*mut c_void, String> {
                    let c = CString::new(s).unwrap();
                    let p = dl::sym(h, c.as_ptr());
                    if p.is_null() { Err(format!("missing driver symbol {s}")) } else { Ok(p) }
                };
                Ok(Api {
                    $($field: std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) -> CuResult>(get($sym)?),)*
                    cuGetErrorString: std::mem::transmute::<*mut c_void, unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult>(get("cuGetErrorString")?),
                })
            }
        }
    };
}

driver_api! {
    cuInit = "cuInit": fn(c_uint);
    cuDeviceGetCount = "cuDeviceGetCount": fn(*mut c_int);
    cuDeviceGet = "cuDeviceGet": fn(*mut CuDevice, c_int);
    cuDeviceGetName = "cuDeviceGetName": fn(*mut c_char, c_int, CuDevice);
    cuDeviceGetAttribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CuDevice);
    cuDevicePrimaryCtxRetain = "cuDevicePrimaryCtxRetain": fn(*mut CuContext, CuDevice);
    cuCtxSetCurrent = "cuCtxSetCurrent": fn(CuContext);
    cuCtxSynchronize = "cuCtxSynchronize": fn();
    cuMemAlloc = "cuMemAlloc_v2": fn(*mut DevPtr, usize);
    cuMemFree = "cuMemFree_v2": fn(DevPtr);
    cuMemcpyHtoD = "cuMemcpyHtoD_v2": fn(DevPtr, *const c_void, usize);
    cuMemcpyDtoH = "cuMemcpyDtoH_v2": fn(*mut c_void, DevPtr, usize);
    cuMemsetD32 = "cuMemsetD32_v2": fn(DevPtr, c_uint, usize);
    cuMemAllocManaged = "cuMemAllocManaged": fn(*mut DevPtr, usize, c_uint);
    cuMemcpyDtoDAsync = "cuMemcpyDtoDAsync_v2": fn(DevPtr, DevPtr, usize, CuStream);
    cuMemcpyHtoDAsync = "cuMemcpyHtoDAsync_v2": fn(DevPtr, *const c_void, usize, CuStream);
    cuMemsetD32Async = "cuMemsetD32Async": fn(DevPtr, c_uint, usize, CuStream);
    cuMemPrefetchAsync = "cuMemPrefetchAsync": fn(DevPtr, usize, CuDevice, CuStream);
    cuMemAdvise = "cuMemAdvise": fn(DevPtr, usize, c_int, CuDevice);
    cuModuleLoadDataEx = "cuModuleLoadDataEx": fn(*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    cuModuleGetFunction = "cuModuleGetFunction": fn(*mut CuFunction, CuModule, *const c_char);
    cuLaunchKernel = "cuLaunchKernel": fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CuStream, *mut *mut c_void, *mut *mut c_void);
    cuEventCreate = "cuEventCreate": fn(*mut CuEvent, c_uint);
    cuEventRecord = "cuEventRecord": fn(CuEvent, CuStream);
    cuEventSynchronize = "cuEventSynchronize": fn(CuEvent);
    cuEventElapsedTime = "cuEventElapsedTime": fn(*mut f32, CuEvent, CuEvent);
    cuEventDestroy = "cuEventDestroy_v2": fn(CuEvent);
}

// ---------------------------------------------------------------------------
// Device / context
// ---------------------------------------------------------------------------

/// The first CUDA device and its primary context. All engine GPU work goes through it.
pub struct Gpu {
    api: Api,
    ctx: CuContext,
    /// Freed buffers kept for reuse, by exact length: inference repeats the same shapes, and
    /// cuMemAlloc / cuMemFree are slow and synchronise the device.
    pool: std::sync::Mutex<Vec<(usize, DevPtr)>>,
    dev: CuDevice,
    pub name: String,
    pub sm_count: usize,
    pub compute_capability: (i32, i32),
}

// The driver's context and function handles may be used from any thread once made current.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// The GPU, or why there is none (no driver, no device, init failure).
    pub fn get() -> Result<&'static Gpu> {
        static G: OnceLock<std::result::Result<Gpu, String>> = OnceLock::new();
        G.get_or_init(|| unsafe { Gpu::init() }).as_ref().map_err(|e| CudaError(e.clone()))
    }

    /// Is a usable CUDA GPU present?
    pub fn available() -> bool {
        Gpu::get().is_ok()
    }

    unsafe fn init() -> std::result::Result<Gpu, String> {
        let api = Api::load()?;
        let chk = |r: CuResult, what: &str| if r == 0 { Ok(()) } else { Err(format!("{what} failed ({r})")) };
        chk((api.cuInit)(0), "cuInit")?;
        let mut n = 0;
        chk((api.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
        if n == 0 {
            return Err("no CUDA device".into());
        }
        let mut dev = 0;
        chk((api.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
        let mut name = [0 as c_char; 256];
        chk((api.cuDeviceGetName)(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
        let attr = |a: c_int| {
            let mut v = 0;
            (api.cuDeviceGetAttribute)(&mut v, a, dev);
            v
        };
        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16, COMPUTE_CAPABILITY_MAJOR/MINOR = 75/76
        let (sm, major, minor) = (attr(16), attr(75), attr(76));
        let mut ctx = std::ptr::null_mut();
        chk((api.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
        Ok(Gpu { name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(), sm_count: sm as usize, compute_capability: (major, minor), api, ctx, dev, pool: std::sync::Mutex::new(Vec::new()) })
    }

    fn check(&self, r: CuResult, what: &str) -> Result<()> {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        // SAFETY: cuGetErrorString writes a static string or leaves the pointer null.
        unsafe { (self.api.cuGetErrorString)(r, &mut s) };
        let msg = if s.is_null() { format!("error {r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
        Err(CudaError(format!("{what}: {msg}")))
    }

    /// Make the context current on the calling thread (cheap; needed once per thread).
    fn bind(&self) -> Result<()> {
        // SAFETY: ctx is a valid retained primary context.
        self.check(unsafe { (self.api.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }

    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        // every launch counted before this point was queued before the wait below: done after it
        let target = LAUNCHED.load(std::sync::atomic::Ordering::Acquire);
        self.check(unsafe { (self.api.cuCtxSynchronize)() }, "cuCtxSynchronize")?;
        SYNCED.fetch_max(target, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }

    /// Allocate `n` f32 on the device (uninitialised).
    pub fn alloc(&'static self, n: usize) -> Result<DevBuf> {
        self.bind()?;
        {
            let mut pool = self.pool.lock().unwrap();
            if let Some(i) = pool.iter().position(|&(len, _)| len == n) {
                let (_, ptr) = pool.swap_remove(i);
                return Ok(DevBuf { gpu: self, ptr, len: n });
            }
        }
        let mut p = 0;
        self.check(unsafe { (self.api.cuMemAlloc)(&mut p, n.max(1) * 4) }, "cuMemAlloc")?;
        Ok(DevBuf { gpu: self, ptr: p, len: n })
    }

    pub fn alloc_zeroed(&'static self, n: usize) -> Result<DevBuf> {
        let b = self.alloc(n)?;
        self.check(unsafe { (self.api.cuMemsetD32)(b.ptr, 0, n.max(1)) }, "cuMemsetD32")?;
        Ok(b)
    }

    pub fn upload(&'static self, data: &[f32]) -> Result<DevBuf> {
        let b = self.alloc(data.len())?;
        b.write(data)?;
        Ok(b)
    }

    /// Load a PTX module (the driver JIT-compiles it for this GPU).
    pub fn load_ptx(&'static self, ptx: &str) -> Result<Module> {
        self.bind()?;
        let src = CString::new(ptx).map_err(|_| CudaError("PTX contains NUL".into()))?;
        let mut m = std::ptr::null_mut();
        // Ask the JIT for its error log (and, with VANILLA_CUDA_JIT_LOG=1, its info log with
        // registers and spills per kernel), so a bad or slow kernel says why.
        let mut log = vec![0u8; 16384];
        let mut info = vec![0u8; 65536];
        let verbose = std::env::var("VANILLA_CUDA_JIT_LOG").as_deref() == Ok("1");
        // CU_JIT_INFO_LOG_BUFFER = 3, _SIZE_BYTES = 4, CU_JIT_ERROR_LOG_BUFFER = 5, _SIZE_BYTES = 6,
        // CU_JIT_LOG_VERBOSE = 12
        let mut opts: Vec<c_int> = vec![5, 6];
        let mut vals: Vec<*mut c_void> = vec![log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        if verbose {
            opts.extend([3, 4, 12]);
            vals.extend([info.as_mut_ptr() as *mut c_void, info.len() as *mut c_void, 1usize as *mut c_void]);
        }
        let r = unsafe { (self.api.cuModuleLoadDataEx)(&mut m, src.as_ptr() as *const c_void, opts.len() as c_uint, opts.as_mut_ptr(), vals.as_mut_ptr()) };
        let text = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned();
        if verbose {
            eprintln!("[cuda jit] {}", text(&info));
        }
        if r != 0 {
            return Err(CudaError(format!("{}: {}", self.check(r, "cuModuleLoadDataEx").unwrap_err().0, text(&log))));
        }
        Ok(Module { gpu: self, m })
    }

    /// GPU time of `f` in milliseconds (CUDA events on the default stream).
    pub fn time_ms(&self, f: impl FnOnce() -> Result<()>) -> Result<f32> {
        self.bind()?;
        let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            self.check((self.api.cuEventCreate)(&mut a, 0), "cuEventCreate")?;
            self.check((self.api.cuEventCreate)(&mut b, 0), "cuEventCreate")?;
            self.check((self.api.cuEventRecord)(a, std::ptr::null_mut()), "cuEventRecord")?;
            f()?;
            self.check((self.api.cuEventRecord)(b, std::ptr::null_mut()), "cuEventRecord")?;
            self.check((self.api.cuEventSynchronize)(b), "cuEventSynchronize")?;
            let mut ms = 0.0;
            self.check((self.api.cuEventElapsedTime)(&mut ms, a, b), "cuEventElapsedTime")?;
            (self.api.cuEventDestroy)(a);
            (self.api.cuEventDestroy)(b);
            Ok(ms)
        }
    }
}

/// Device memory holding `len` f32, freed on drop.
pub struct DevBuf {
    gpu: &'static Gpu,
    pub ptr: DevPtr,
    pub len: usize,
}

impl DevBuf {
    pub fn write(&self, data: &[f32]) -> Result<()> {
        assert!(data.len() <= self.len, "DevBuf::write: {} > {}", data.len(), self.len);
        self.gpu.bind()?;
        self.gpu.check(unsafe { (self.gpu.api.cuMemcpyHtoD)(self.ptr, data.as_ptr() as *const c_void, data.len() * 4) }, "cuMemcpyHtoD")
    }
    pub fn read(&self, out: &mut [f32]) -> Result<()> {
        assert!(out.len() <= self.len);
        self.gpu.bind()?;
        self.gpu.check(unsafe { (self.gpu.api.cuMemcpyDtoH)(out.as_mut_ptr() as *mut c_void, self.ptr, out.len() * 4) }, "cuMemcpyDtoH")
    }
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut v = vec![0.0; self.len];
        self.read(&mut v)?;
        Ok(v)
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        // Back to the pool: work already queued on the stream that uses this memory finishes
        // before any later work that reuses it (one in-order stream).
        self.gpu.pool.lock().unwrap().push((self.len, self.ptr));
    }
}

impl Gpu {
    /// Free every pooled buffer.
    pub fn empty_cache(&self) -> Result<()> {
        self.synchronize()?;
        for (_, p) in self.pool.lock().unwrap().drain(..) {
            // SAFETY: pooled pointers came from cuMemAlloc and are not in use.
            unsafe { (self.api.cuMemFree)(p) };
        }
        Ok(())
    }
}

/// GPU work queued (counted after it is queued) and waited for (the count a wait started from): the host waits before
/// touching managed memory while any queued work may still run. Counts, not a flag, so threads cannot lose each other's work.
static LAUNCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SYNCED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Wait for queued GPU work before the host touches managed memory (cheap when nothing is queued).
#[inline]
pub fn host_sync() {
    if SYNCED.load(std::sync::atomic::Ordering::Acquire) < LAUNCHED.load(std::sync::atomic::Ordering::Acquire) {
        if let Ok(g) = Gpu::get() {
            g.synchronize().expect("CUDA error in queued work");
        }
    }
}

impl Gpu {
    /// Managed memory, reachable from host and device at one address (zeroed, asynchronously).
    pub fn alloc_managed(&self, n: usize) -> Result<DevPtr> {
        self.bind()?;
        let mut p = 0;
        // CU_MEM_ATTACH_GLOBAL = 1
        let bytes = n.max(1) * 4;
        self.check(unsafe { (self.api.cuMemAllocManaged)(&mut p, bytes, 1) }, "cuMemAllocManaged")?;
        // live on the GPU (CU_MEM_ADVISE_SET_PREFERRED_LOCATION = 3), placed there now rather than page by page on
        // first touch; the host still reaches it (its reads map or migrate pages as needed)
        unsafe {
            (self.api.cuMemAdvise)(p, bytes, 3, self.dev);
            (self.api.cuMemPrefetchAsync)(p, bytes, self.dev, std::ptr::null_mut());
        }
        self.memset_zero(p, n.max(1))?;
        Ok(p)
    }

    /// # Safety
    /// `p` came from `alloc_managed` and no queued work uses it.
    pub unsafe fn free_managed(&self, p: DevPtr) {
        let _ = self.bind();
        (self.api.cuMemFree)(p);
    }

    /// Queue a copy of `n` f32 between device (or managed) addresses.
    pub fn copy_async(&self, dst: DevPtr, src: DevPtr, n: usize) -> Result<()> {
        self.bind()?;
        let r = self.check(unsafe { (self.api.cuMemcpyDtoDAsync)(dst, src, n * 4, std::ptr::null_mut()) }, "cuMemcpyDtoDAsync");
        LAUNCHED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        r
    }

    /// Copy `n` f32 from the host to a device (or managed) address, queued after the work before it. `src` may be
    /// reused once this returns: pageable memory is staged by the driver before the call returns, without waiting
    /// for the queued kernels (a plain cuMemcpyHtoD would wait for all of them).
    pub fn copy_from_host(&self, dst: DevPtr, src: &[f32]) -> Result<()> {
        self.bind()?;
        let r = self.check(unsafe { (self.api.cuMemcpyHtoDAsync)(dst, src.as_ptr() as *const c_void, src.len() * 4, std::ptr::null_mut()) }, "cuMemcpyHtoDAsync");
        LAUNCHED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        r
    }

    /// Copy from a device (or managed) address to the host, after the queued work.
    pub fn copy_to_host(&self, dst: &mut [f32], src: DevPtr) -> Result<()> {
        self.bind()?;
        self.check(unsafe { (self.api.cuMemcpyDtoH)(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4) }, "cuMemcpyDtoH")
    }

    /// Queue zeroing of `n` f32.
    pub fn memset_zero(&self, p: DevPtr, n: usize) -> Result<()> {
        self.bind()?;
        let r = self.check(unsafe { (self.api.cuMemsetD32Async)(p, 0, n, std::ptr::null_mut()) }, "cuMemsetD32Async");
        LAUNCHED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        r
    }
}

/// A loaded PTX module.
pub struct Module {
    gpu: &'static Gpu,
    m: CuModule,
}
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    pub fn function(&self, name: &str) -> Result<Kernel> {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        self.gpu.check(unsafe { (self.gpu.api.cuModuleGetFunction)(&mut f, self.m, c.as_ptr()) }, "cuModuleGetFunction")?;
        Ok(Kernel { gpu: self.gpu, f })
    }
}

/// A kernel argument, passed by value.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Ptr(DevPtr),
    U32(u32),
    U64(u64),
    F32(f32),
}

pub struct Kernel {
    gpu: &'static Gpu,
    f: CuFunction,
}
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    /// Launch asynchronously on the default stream.
    pub fn launch(&self, grid: [u32; 3], block: [u32; 3], shared_bytes: u32, args: &[Arg]) -> Result<()> {
        self.gpu.bind()?;
        // Each argument lives in its own 8-byte slot; the driver copies by the kernel's
        // declared parameter sizes.
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::Ptr(p) | Arg::U64(p) => p,
                Arg::U32(v) => v as u64,
                Arg::F32(v) => v.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = slots.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        let r = unsafe { (self.gpu.api.cuLaunchKernel)(self.f, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_bytes, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut()) };
        LAUNCHED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.gpu.check(r, "cuLaunchKernel")
    }
}
