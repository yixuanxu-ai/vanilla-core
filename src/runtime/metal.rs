//! Apple GPU (Metal), through the Objective-C runtime: no bindings crate, no Xcode. Kernels are Metal Shading Language
//! source, compiled by the Metal framework when first used (`newLibraryWithSource`).
//!
//! Buffers are `MTLStorageModeShared`: Apple GPUs share memory with the CPU, so an upload or download is a `memcpy`
//! into the buffer's `contents`. Work is encoded into one command buffer ([`Batch`]) and committed once: a model's
//! steps go to the GPU together, as consecutive dispatches of one serial compute encoder (each sees the writes of the
//! one before it).

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct MetalError(pub String);

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "metal: {}", self.0)
    }
}
impl std::error::Error for MetalError {}

pub type Result<T> = std::result::Result<T, MetalError>;

fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(MetalError(s.into()))
}

/// An Objective-C object pointer.
pub type Id = *mut c_void;
type Sel = *const c_void;

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(p: *mut c_void);
}
#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}

fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    unsafe { sel_registerName(c.as_ptr()) }
}

fn class(name: &str) -> Id {
    let c = CString::new(name).unwrap();
    unsafe { objc_getClass(c.as_ptr()) }
}

/// `objc_msgSend` with a typed signature: `msg!(ret; obj, "selector:with:", a: A, b: B)`.
macro_rules! msg {
    ($ret:ty; $obj:expr, $sel:expr $(, $a:expr => $t:ty)*) => {{
        let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> $ret = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f($obj, sel($sel) $(, $a)*)
    }};
}

/// `MTLSize`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Size {
    pub w: u64,
    pub h: u64,
    pub d: u64,
}

/// An autorelease pool for the scope (command buffers, encoders and strings are autoreleased).
pub struct Pool(*mut c_void);
impl Pool {
    pub fn new() -> Pool {
        Pool(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Default for Pool {
    fn default() -> Self {
        Pool::new()
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}

unsafe fn ns_string(s: &str) -> Id {
    let c = CString::new(s).unwrap();
    msg!(Id; class("NSString"), "stringWithUTF8String:", c.as_ptr() => *const c_char)
}

unsafe fn describe(e: Id) -> String {
    if e.is_null() {
        return "unknown error".into();
    }
    let d: Id = msg!(Id; e, "localizedDescription");
    let p: *const c_char = msg!(*const c_char; d, "UTF8String");
    if p.is_null() { "unknown error".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
}

/// The system's default GPU and one command queue. All engine Metal work goes through it.
pub struct Gpu {
    dev: Id,
    queue: Id,
    pub name: String,
}

// SAFETY: MTLDevice and MTLCommandQueue are thread-safe; the engine encodes from one thread at a time per batch.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// The GPU, initialised on first use.
    pub fn get() -> Result<&'static Gpu> {
        static G: OnceLock<std::result::Result<Gpu, String>> = OnceLock::new();
        G.get_or_init(|| unsafe { Gpu::init() }).as_ref().map_err(|e| MetalError(e.clone()))
    }

    pub fn available() -> bool {
        Gpu::get().is_ok()
    }

    unsafe fn init() -> std::result::Result<Gpu, String> {
        let _p = Pool::new();
        let dev = MTLCreateSystemDefaultDevice();
        if dev.is_null() {
            return Err("no Metal device".into());
        }
        let queue: Id = msg!(Id; dev, "newCommandQueue");
        if queue.is_null() {
            return Err("cannot create a command queue".into());
        }
        let n: Id = msg!(Id; dev, "name");
        let p: *const c_char = msg!(*const c_char; n, "UTF8String");
        Ok(Gpu { dev, queue, name: CStr::from_ptr(p).to_string_lossy().into_owned() })
    }

    /// A buffer of `n` floats (uninitialised).
    pub fn alloc(&'static self, n: usize) -> Result<Buf> {
        let bytes = (n.max(1) * 4) as u64;
        // MTLResourceStorageModeShared (0) | hazard tracking default
        let b: Id = unsafe { msg!(Id; self.dev, "newBufferWithLength:options:", bytes => u64, 0u64 => u64) };
        if b.is_null() {
            return err(format!("cannot allocate {bytes} bytes"));
        }
        let ptr: *mut f32 = unsafe { msg!(*mut f32; b, "contents") };
        Ok(Buf { obj: b, ptr, n })
    }

    pub fn alloc_zeroed(&'static self, n: usize) -> Result<Buf> {
        let b = self.alloc(n)?;
        unsafe { std::ptr::write_bytes(b.ptr, 0, n) };
        Ok(b)
    }

    pub fn upload(&'static self, data: &[f32]) -> Result<Buf> {
        let b = self.alloc(data.len())?;
        b.write(data);
        Ok(b)
    }

    /// Compile Metal Shading Language source.
    pub fn library(&'static self, src: &str) -> Result<Library> {
        unsafe {
            let _p = Pool::new();
            let opts: Id = msg!(Id; class("MTLCompileOptions"), "new");
            // fast math off: the kernels' rounding is what they say (no reassociation, IEEE division and sqrt)
            msg!((); opts, "setFastMathEnabled:", false => bool);
            let mut e: Id = std::ptr::null_mut();
            let lib: Id = msg!(Id; self.dev, "newLibraryWithSource:options:error:", ns_string(src) => Id, opts => Id, &mut e => *mut Id);
            msg!((); opts, "release");
            if lib.is_null() {
                return err(format!("compile: {}", describe(e)));
            }
            Ok(Library { obj: lib })
        }
    }

    /// A batch of GPU work (one command buffer, one serial compute encoder).
    pub fn batch(&'static self) -> Batch {
        unsafe {
            let pool = Pool::new();
            let cb: Id = msg!(Id; self.queue, "commandBuffer");
            let enc: Id = msg!(Id; cb, "computeCommandEncoder");
            Batch { cb, enc, _pool: pool }
        }
    }
}

/// A shared-memory GPU buffer of f32.
pub struct Buf {
    obj: Id,
    ptr: *mut f32,
    pub n: usize,
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn write(&self, data: &[f32]) {
        assert!(data.len() <= self.n);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, data.len()) };
    }
    pub fn read(&self, out: &mut [f32]) {
        assert!(out.len() <= self.n);
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, out.as_mut_ptr(), out.len()) };
    }
    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = vec![0.0; self.n];
        self.read(&mut v);
        v
    }
    /// The contents (shared with the GPU: read only when no batch writing it is in flight).
    pub fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.n) }
    }
    pub fn as_mut_ptr(&self) -> *mut f32 {
        self.ptr
    }
    pub fn obj(&self) -> Id {
        self.obj
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { msg!((); self.obj, "release") }
    }
}

pub struct Library {
    obj: Id,
}
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    /// The compute pipeline for kernel `name`.
    pub fn pipeline(&self, name: &str) -> Result<Pipeline> {
        unsafe {
            let _p = Pool::new();
            let f: Id = msg!(Id; self.obj, "newFunctionWithName:", ns_string(name) => Id);
            if f.is_null() {
                return err(format!("no kernel {name}"));
            }
            let g = Gpu::get()?;
            let mut e: Id = std::ptr::null_mut();
            let p: Id = msg!(Id; g.dev, "newComputePipelineStateWithFunction:error:", f => Id, &mut e => *mut Id);
            msg!((); f, "release");
            if p.is_null() {
                return err(format!("pipeline {name}: {}", describe(e)));
            }
            let max: u64 = msg!(u64; p, "maxTotalThreadsPerThreadgroup");
            let simd: u64 = msg!(u64; p, "threadExecutionWidth");
            Ok(Pipeline { obj: p, max_threads: max as usize, simd: simd as usize })
        }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { msg!((); self.obj, "release") }
    }
}

pub struct Pipeline {
    obj: Id,
    pub max_threads: usize,
    pub simd: usize,
}
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { msg!((); self.obj, "release") }
    }
}

/// A kernel argument: a buffer (at an offset in floats) or small constant bytes.
pub enum Arg<'a> {
    Buf(&'a Buf, usize),
    U32(u32),
    F32(f32),
    Bytes(&'a [u8]),
}

/// One command buffer being encoded. [`Batch::run`] commits it and waits.
pub struct Batch {
    cb: Id,
    enc: Id,
    _pool: Pool,
}

impl Batch {
    /// Dispatch `groups` threadgroups of `threads` threads.
    pub fn dispatch(&mut self, p: &Pipeline, groups: [usize; 3], threads: [usize; 3], args: &[Arg]) {
        unsafe {
            msg!((); self.enc, "setComputePipelineState:", p.obj => Id);
            for (i, a) in args.iter().enumerate() {
                let i = i as u64;
                match a {
                    Arg::Buf(b, off) => msg!((); self.enc, "setBuffer:offset:atIndex:", b.obj => Id, (*off * 4) as u64 => u64, i => u64),
                    Arg::U32(v) => msg!((); self.enc, "setBytes:length:atIndex:", v as *const u32 as *const c_void => *const c_void, 4u64 => u64, i => u64),
                    Arg::F32(v) => msg!((); self.enc, "setBytes:length:atIndex:", v as *const f32 as *const c_void => *const c_void, 4u64 => u64, i => u64),
                    Arg::Bytes(b) => msg!((); self.enc, "setBytes:length:atIndex:", b.as_ptr() as *const c_void => *const c_void, b.len() as u64 => u64, i => u64),
                }
            }
            let g = Size { w: groups[0] as u64, h: groups[1] as u64, d: groups[2] as u64 };
            let t = Size { w: threads[0] as u64, h: threads[1] as u64, d: threads[2] as u64 };
            msg!((); self.enc, "dispatchThreadgroups:threadsPerThreadgroup:", g => Size, t => Size);
        }
    }

    /// One thread per item, `tpg` threads per group.
    pub fn dispatch_n(&mut self, p: &Pipeline, n: usize, args: &[Arg]) {
        let t = p.max_threads.min(256);
        self.dispatch(p, [n.div_ceil(t).max(1), 1, 1], [t, 1, 1], args);
    }

    /// Commit and wait; the GPU's error, if any.
    pub fn run(self) -> Result<()> {
        unsafe {
            msg!((); self.enc, "endEncoding");
            msg!((); self.cb, "commit");
            msg!((); self.cb, "waitUntilCompleted");
            let status: u64 = msg!(u64; self.cb, "status");
            // MTLCommandBufferStatusError = 5
            if status == 5 {
                let e: Id = msg!(Id; self.cb, "error");
                return err(format!("command buffer failed: {}", describe(e)));
            }
        }
        Ok(())
    }

    /// GPU time of the batch in ms (commit, wait, GPUEndTime - GPUStartTime).
    pub fn run_timed(self) -> Result<f64> {
        let cb = self.cb;
        unsafe { msg!((); cb, "retain") };
        let r = self.run();
        let t = unsafe {
            let s: f64 = msg!(f64; cb, "GPUStartTime");
            let e: f64 = msg!(f64; cb, "GPUEndTime");
            msg!((); cb, "release");
            (e - s) * 1e3
        };
        r.map(|_| t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_kernel_round_trip() {
        let Ok(g) = Gpu::get() else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let lib = g
            .library("#include <metal_stdlib>\nusing namespace metal;\nkernel void axpy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant float& a [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) { if (i < n) y[i] = a * x[i] + y[i]; }")
            .unwrap();
        let p = lib.pipeline("axpy").unwrap();
        let n = 1000;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let xb = g.upload(&x).unwrap();
        let yb = g.upload(&vec![1.0; n]).unwrap();
        let mut b = g.batch();
        b.dispatch_n(&p, n, &[Arg::Buf(&xb, 0), Arg::Buf(&yb, 0), Arg::F32(2.0), Arg::U32(n as u32)]);
        b.run().unwrap();
        let y = yb.to_vec();
        for i in 0..n {
            assert_eq!(y[i], 2.0 * i as f32 + 1.0);
        }
        eprintln!("metal device: {}", g.name);
    }
}
