//! Execution runtime: the thread pool, CPU feature detection / kernel dispatch, and the
//! CUDA driver (loaded at run time).

pub mod cuda;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod opencl;
pub mod parallel;
pub mod simd;
