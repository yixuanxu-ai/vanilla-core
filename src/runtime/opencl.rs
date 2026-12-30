//! GPUs through OpenCL (AMD Radeon including Vega iGPUs, Intel, and others), loaded at run time like the CUDA driver:
//! no SDK or headers at build time. Kernels are OpenCL C, compiled by the driver when first used.
//!
//! One in-order command queue: kernels run in the order they are enqueued, each seeing the writes of the ones before;
//! [`Cl::finish`] waits for all of them. On an integrated GPU (`host_unified`) buffers are allocated host-visible.

use std::ffi::{c_char, c_void, CString};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct ClError(pub String);

impl std::fmt::Display for ClError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "opencl: {}", self.0)
    }
}
impl std::error::Error for ClError {}

pub type Result<T> = std::result::Result<T, ClError>;

type Handle = *mut c_void;
type ClInt = i32;

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    pub const NAMES: &[&str] = &["libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL"];
    pub unsafe fn open(name: *const c_char) -> *mut c_void {
        dlopen(name, 2)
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
    pub const NAMES: &[&str] = &["OpenCL.dll"];
    pub unsafe fn open(name: *const c_char) -> *mut c_void {
        LoadLibraryA(name)
    }
    pub unsafe fn sym(h: *mut c_void, name: *const c_char) -> *mut c_void {
        GetProcAddress(h, name)
    }
}

macro_rules! cl_api {
    ($($field:ident : fn($($arg:ty),*) -> $ret:ty;)*) => {
        #[allow(non_snake_case)]
        struct Api {
            $($field: unsafe extern "system" fn($($arg),*) -> $ret,)*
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
                    return Err("OpenCL library not found".into());
                }
                Ok(Api {
                    $($field: {
                        let c = CString::new(stringify!($field)).unwrap();
                        let p = dl::sym(h, c.as_ptr());
                        if p.is_null() {
                            return Err(format!("missing OpenCL symbol {}", stringify!($field)));
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) -> $ret>(p)
                    },)*
                })
            }
        }
    };
}

cl_api! {
    clGetPlatformIDs: fn(u32, *mut Handle, *mut u32) -> ClInt;
    clGetPlatformInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> ClInt;
    clGetDeviceIDs: fn(Handle, u64, u32, *mut Handle, *mut u32) -> ClInt;
    clGetDeviceInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> ClInt;
    clCreateContext: fn(*const isize, u32, *const Handle, *const c_void, *mut c_void, *mut ClInt) -> Handle;
    clCreateCommandQueue: fn(Handle, Handle, u64, *mut ClInt) -> Handle;
    clCreateBuffer: fn(Handle, u64, usize, *mut c_void, *mut ClInt) -> Handle;
    clReleaseMemObject: fn(Handle) -> ClInt;
    clEnqueueWriteBuffer: fn(Handle, Handle, u32, usize, usize, *const c_void, u32, *const Handle, *mut Handle) -> ClInt;
    clEnqueueReadBuffer: fn(Handle, Handle, u32, usize, usize, *mut c_void, u32, *const Handle, *mut Handle) -> ClInt;
    clEnqueueFillBuffer: fn(Handle, Handle, *const c_void, usize, usize, usize, u32, *const Handle, *mut Handle) -> ClInt;
    clEnqueueCopyBuffer: fn(Handle, Handle, Handle, usize, usize, usize, u32, *const Handle, *mut Handle) -> ClInt;
    clCreateProgramWithSource: fn(Handle, u32, *const *const c_char, *const usize, *mut ClInt) -> Handle;
    clBuildProgram: fn(Handle, u32, *const Handle, *const c_char, *const c_void, *mut c_void) -> ClInt;
    clGetProgramBuildInfo: fn(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> ClInt;
    clCreateKernel: fn(Handle, *const c_char, *mut ClInt) -> Handle;
    clSetKernelArg: fn(Handle, u32, usize, *const c_void) -> ClInt;
    clGetKernelWorkGroupInfo: fn(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> ClInt;
    clEnqueueNDRangeKernel: fn(Handle, Handle, u32, *const usize, *const usize, *const usize, u32, *const Handle, *mut Handle) -> ClInt;
    clFinish: fn(Handle) -> ClInt;
    clReleaseKernel: fn(Handle) -> ClInt;
    clReleaseProgram: fn(Handle) -> ClInt;
    clWaitForEvents: fn(u32, *const Handle) -> ClInt;
    clReleaseEvent: fn(Handle) -> ClInt;
    clGetEventProfilingInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> ClInt;
}

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_VENDOR: u32 = 0x102C;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
const CL_DEVICE_LOCAL_MEM_SIZE: u32 = 0x1023;
const CL_DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;
const CL_DEVICE_EXTENSIONS: u32 = 0x1030;
const CL_PLATFORM_NAME: u32 = 0x0902;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
const CL_MEM_READ_WRITE: u64 = 1;
const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1;
const CL_KERNEL_WORK_GROUP_SIZE: u32 = 0x11B0;
const CL_PROFILING_COMMAND_START: u32 = 0x1282;
const CL_PROFILING_COMMAND_END: u32 = 0x1283;

fn check(code: ClInt, what: &str) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(ClError(format!("{what} failed ({code})"))) }
}

/// The first OpenCL GPU, its context and one in-order queue.
pub struct Cl {
    api: Api,
    pub device: Handle,
    ctx: Handle,
    queue: Handle,
    pub name: String,
    pub platform: String,
    pub compute_units: u32,
    pub global_mem: u64,
    pub local_mem: u64,
    pub host_unified: bool,
    pub fp16: bool,
}

unsafe impl Send for Cl {}
unsafe impl Sync for Cl {}

unsafe fn info_str(f: unsafe extern "system" fn(Handle, u32, usize, *mut c_void, *mut usize) -> ClInt, h: Handle, what: u32) -> String {
    let mut n = 0usize;
    if f(h, what, 0, std::ptr::null_mut(), &mut n) != 0 || n == 0 {
        return String::new();
    }
    let mut b = vec![0u8; n];
    f(h, what, n, b.as_mut_ptr() as *mut c_void, std::ptr::null_mut());
    String::from_utf8_lossy(&b).trim_end_matches('\0').trim().to_string()
}

unsafe fn info_val<T: Default + Copy>(f: unsafe extern "system" fn(Handle, u32, usize, *mut c_void, *mut usize) -> ClInt, h: Handle, what: u32) -> T {
    let mut v = T::default();
    f(h, what, std::mem::size_of::<T>(), &mut v as *mut T as *mut c_void, std::ptr::null_mut());
    v
}

impl Cl {
    /// The GPU, initialised on first use (`VANILLA_OPENCL_DEVICE=n` picks the n-th GPU over all platforms).
    pub fn get() -> Result<&'static Cl> {
        static G: OnceLock<std::result::Result<Cl, String>> = OnceLock::new();
        G.get_or_init(|| unsafe { Cl::init() }).as_ref().map_err(|e| ClError(e.clone()))
    }

    pub fn available() -> bool {
        Cl::get().is_ok()
    }

    unsafe fn init() -> std::result::Result<Cl, String> {
        let api = Api::load()?;
        let mut np = 0u32;
        if (api.clGetPlatformIDs)(0, std::ptr::null_mut(), &mut np) != 0 || np == 0 {
            return Err("no OpenCL platform".into());
        }
        let mut ps = vec![std::ptr::null_mut(); np as usize];
        (api.clGetPlatformIDs)(np, ps.as_mut_ptr(), std::ptr::null_mut());
        let mut gpus = Vec::new();
        for &p in &ps {
            let mut nd = 0u32;
            if (api.clGetDeviceIDs)(p, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut nd) != 0 || nd == 0 {
                continue;
            }
            let mut ds = vec![std::ptr::null_mut(); nd as usize];
            (api.clGetDeviceIDs)(p, CL_DEVICE_TYPE_GPU, nd, ds.as_mut_ptr(), std::ptr::null_mut());
            gpus.extend(ds.into_iter().map(|d| (p, d)));
        }
        let pick: usize = std::env::var("VANILLA_OPENCL_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let &(plat, device) = gpus.get(pick).ok_or_else(|| format!("no OpenCL GPU (found {})", gpus.len()))?;
        let mut err = 0;
        let ctx = (api.clCreateContext)(std::ptr::null(), 1, &device, std::ptr::null(), std::ptr::null_mut(), &mut err);
        if err != 0 {
            return Err(format!("clCreateContext failed ({err})"));
        }
        let queue = (api.clCreateCommandQueue)(ctx, device, CL_QUEUE_PROFILING_ENABLE, &mut err);
        if err != 0 {
            return Err(format!("clCreateCommandQueue failed ({err})"));
        }
        let exts = info_str(api.clGetDeviceInfo, device, CL_DEVICE_EXTENSIONS);
        Ok(Cl {
            name: info_str(api.clGetDeviceInfo, device, CL_DEVICE_NAME) + " (" + &info_str(api.clGetDeviceInfo, device, CL_DEVICE_VENDOR) + ")",
            platform: info_str(api.clGetPlatformInfo, plat, CL_PLATFORM_NAME),
            compute_units: info_val(api.clGetDeviceInfo, device, CL_DEVICE_MAX_COMPUTE_UNITS),
            global_mem: info_val(api.clGetDeviceInfo, device, CL_DEVICE_GLOBAL_MEM_SIZE),
            local_mem: info_val(api.clGetDeviceInfo, device, CL_DEVICE_LOCAL_MEM_SIZE),
            host_unified: info_val::<u32>(api.clGetDeviceInfo, device, CL_DEVICE_HOST_UNIFIED_MEMORY) != 0,
            fp16: exts.contains("cl_khr_fp16"),
            api,
            device,
            ctx,
            queue,
        })
    }

    pub fn alloc(&'static self, n: usize) -> Result<ClBuf> {
        let mut err = 0;
        let m = unsafe { (self.api.clCreateBuffer)(self.ctx, CL_MEM_READ_WRITE, n.max(1) * 4, std::ptr::null_mut(), &mut err) };
        check(err, "clCreateBuffer")?;
        Ok(ClBuf { mem: m, n, cl: self })
    }

    pub fn upload(&'static self, data: &[f32]) -> Result<ClBuf> {
        let b = self.alloc(data.len())?;
        b.write(data)?;
        Ok(b)
    }

    pub fn alloc_zeroed(&'static self, n: usize) -> Result<ClBuf> {
        let b = self.alloc(n)?;
        let z = 0f32;
        check(unsafe { (self.api.clEnqueueFillBuffer)(self.queue, b.mem, &z as *const f32 as *const c_void, 4, 0, n.max(1) * 4, 0, std::ptr::null(), std::ptr::null_mut()) }, "clEnqueueFillBuffer")?;
        Ok(b)
    }

    /// Compile OpenCL C.
    pub fn program(&'static self, src: &str, opts: &str) -> Result<Program> {
        unsafe {
            let c = CString::new(src).unwrap();
            let p = c.as_ptr();
            let len = src.len();
            let mut err = 0;
            let prog = (self.api.clCreateProgramWithSource)(self.ctx, 1, &p, &len, &mut err);
            check(err, "clCreateProgramWithSource")?;
            let o = CString::new(opts).unwrap();
            let r = (self.api.clBuildProgram)(prog, 1, &self.device, o.as_ptr(), std::ptr::null(), std::ptr::null_mut());
            if r != 0 {
                let mut n = 0usize;
                (self.api.clGetProgramBuildInfo)(prog, self.device, CL_PROGRAM_BUILD_LOG, 0, std::ptr::null_mut(), &mut n);
                let mut b = vec![0u8; n.max(1)];
                (self.api.clGetProgramBuildInfo)(prog, self.device, CL_PROGRAM_BUILD_LOG, n, b.as_mut_ptr() as *mut c_void, std::ptr::null_mut());
                (self.api.clReleaseProgram)(prog);
                return Err(ClError(format!("build failed ({r}): {}", String::from_utf8_lossy(&b))));
            }
            Ok(Program { h: prog, cl: self })
        }
    }

    /// Wait for everything enqueued.
    pub fn finish(&self) -> Result<()> {
        check(unsafe { (self.api.clFinish)(self.queue) }, "clFinish")
    }

    /// Copy `n` floats between buffers (in queue order).
    pub fn copy(&self, src: &ClBuf, so: usize, dst: &ClBuf, d0: usize, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        check(unsafe { (self.api.clEnqueueCopyBuffer)(self.queue, src.mem, dst.mem, so * 4, d0 * 4, n * 4, 0, std::ptr::null(), std::ptr::null_mut()) }, "clEnqueueCopyBuffer")
    }
}

/// A device buffer of f32.
pub struct ClBuf {
    mem: Handle,
    pub n: usize,
    cl: &'static Cl,
}

unsafe impl Send for ClBuf {}
unsafe impl Sync for ClBuf {}

impl ClBuf {
    /// Blocking write (after the queued work).
    pub fn write(&self, data: &[f32]) -> Result<()> {
        assert!(data.len() <= self.n);
        check(unsafe { (self.cl.api.clEnqueueWriteBuffer)(self.cl.queue, self.mem, 1, 0, data.len() * 4, data.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut()) }, "clEnqueueWriteBuffer")
    }
    /// Blocking read (after the queued work).
    pub fn read(&self, out: &mut [f32]) -> Result<()> {
        assert!(out.len() <= self.n);
        check(unsafe { (self.cl.api.clEnqueueReadBuffer)(self.cl.queue, self.mem, 1, 0, out.len() * 4, out.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut()) }, "clEnqueueReadBuffer")
    }
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut v = vec![0.0; self.n];
        self.read(&mut v)?;
        Ok(v)
    }
}

impl Drop for ClBuf {
    fn drop(&mut self) {
        unsafe { (self.cl.api.clReleaseMemObject)(self.mem) };
    }
}

pub struct Program {
    h: Handle,
    cl: &'static Cl,
}
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Program {
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let c = CString::new(name).unwrap();
        let mut err = 0;
        let k = unsafe { (self.cl.api.clCreateKernel)(self.h, c.as_ptr(), &mut err) };
        check(err, &format!("clCreateKernel {name}"))?;
        let mut wg = 0usize;
        unsafe { (self.cl.api.clGetKernelWorkGroupInfo)(k, self.cl.device, CL_KERNEL_WORK_GROUP_SIZE, std::mem::size_of::<usize>(), &mut wg as *mut usize as *mut c_void, std::ptr::null_mut()) };
        Ok(Kernel { h: k, cl: self.cl, max_wg: wg.max(1), lock: std::sync::Mutex::new(()) })
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        unsafe { (self.cl.api.clReleaseProgram)(self.h) };
    }
}

/// A kernel argument.
pub enum Arg<'a> {
    Buf(&'a ClBuf),
    U32(u32),
    F32(f32),
    Bytes(&'a [u8]),
    /// local memory of this many bytes
    Local(usize),
}

pub struct Kernel {
    h: Handle,
    cl: &'static Cl,
    pub max_wg: usize,
    /// args and enqueue together (a kernel object's arguments are shared state)
    lock: std::sync::Mutex<()>,
}
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    /// Enqueue over `global` work items in groups of `local` (each a multiple: rounded up here).
    pub fn launch(&self, global: [usize; 3], local: [usize; 3], args: &[Arg]) -> Result<()> {
        self.enqueue(global, local, args, false).map(|_| ())
    }

    /// Enqueue and wait; the kernel's device time in ms.
    pub fn launch_timed(&self, global: [usize; 3], local: [usize; 3], args: &[Arg]) -> Result<f64> {
        self.enqueue(global, local, args, true)
    }

    fn enqueue(&self, global: [usize; 3], local: [usize; 3], args: &[Arg], timed: bool) -> Result<f64> {
        let _g = self.lock.lock().unwrap();
        let api = &self.cl.api;
        unsafe {
            for (i, a) in args.iter().enumerate() {
                let i = i as u32;
                let r = match a {
                    Arg::Buf(b) => (api.clSetKernelArg)(self.h, i, std::mem::size_of::<Handle>(), &b.mem as *const Handle as *const c_void),
                    Arg::U32(v) => (api.clSetKernelArg)(self.h, i, 4, v as *const u32 as *const c_void),
                    Arg::F32(v) => (api.clSetKernelArg)(self.h, i, 4, v as *const f32 as *const c_void),
                    Arg::Bytes(b) => (api.clSetKernelArg)(self.h, i, b.len(), b.as_ptr() as *const c_void),
                    Arg::Local(n) => (api.clSetKernelArg)(self.h, i, *n, std::ptr::null()),
                };
                check(r, &format!("clSetKernelArg {i}"))?;
            }
            let g: [usize; 3] = std::array::from_fn(|k| global[k].max(1).div_ceil(local[k].max(1)) * local[k].max(1));
            let l: [usize; 3] = std::array::from_fn(|k| local[k].max(1));
            let mut ev: Handle = std::ptr::null_mut();
            check((api.clEnqueueNDRangeKernel)(self.cl.queue, self.h, 3, std::ptr::null(), g.as_ptr(), l.as_ptr(), 0, std::ptr::null(), if timed { &mut ev } else { std::ptr::null_mut() }), "clEnqueueNDRangeKernel")?;
            if !timed {
                return Ok(0.0);
            }
            check((api.clWaitForEvents)(1, &ev), "clWaitForEvents")?;
            let (mut s, mut e) = (0u64, 0u64);
            (api.clGetEventProfilingInfo)(ev, CL_PROFILING_COMMAND_START, 8, &mut s as *mut u64 as *mut c_void, std::ptr::null_mut());
            (api.clGetEventProfilingInfo)(ev, CL_PROFILING_COMMAND_END, 8, &mut e as *mut u64 as *mut c_void, std::ptr::null_mut());
            (api.clReleaseEvent)(ev);
            Ok((e.saturating_sub(s)) as f64 / 1e6)
        }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe { (self.cl.api.clReleaseKernel)(self.h) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axpy_round_trip() {
        let cl = match Cl::get() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("no OpenCL GPU ({e}): skipped");
                return;
            }
        };
        eprintln!("opencl: {} on {}, {} CUs, {} MB, local {} KB, unified {}, fp16 {}", cl.name, cl.platform, cl.compute_units, cl.global_mem >> 20, cl.local_mem >> 10, cl.host_unified, cl.fp16);
        let p = cl.program("__kernel void axpy(__global const float* x, __global float* y, float a, uint n) { uint i = get_global_id(0); if (i < n) y[i] = a * x[i] + y[i]; }", "").unwrap();
        let k = p.kernel("axpy").unwrap();
        let n = 1000;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let xb = cl.upload(&x).unwrap();
        let yb = cl.upload(&vec![1.0; n]).unwrap();
        k.launch([n, 1, 1], [64, 1, 1], &[Arg::Buf(&xb), Arg::Buf(&yb), Arg::F32(2.0), Arg::U32(n as u32)]).unwrap();
        let y = yb.to_vec().unwrap();
        for i in 0..n {
            assert_eq!(y[i], 2.0 * i as f32 + 1.0);
        }
    }
}
