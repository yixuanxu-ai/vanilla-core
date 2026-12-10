//! Execution runtime: the thread pool, CPU feature detection / kernel dispatch, and the
//! CUDA driver (loaded at run time).

pub mod cuda;
pub mod parallel;
pub mod simd;
