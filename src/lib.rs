//! # vanilla-core 🍦
//!
//! The underlying tensor and ML engine for the vanilla ML framework: zero-dependency,
//! high-performance CNN training and inference in pure Rust.

// Numeric kernels index several arrays in lockstep and take many raw arguments.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::excessive_precision, clippy::missing_safety_doc)]

pub mod autograd;
pub mod device;
pub mod gemm;
pub mod io;
pub mod nn;
pub mod ops;
pub mod optim;
pub mod memory;
pub mod parallel;
pub mod rng;
pub mod shape;
pub mod simd;
pub mod tensor;

pub use autograd::{no_grad, Var};
pub use device::{DType, Device};
pub use shape::Shape;
pub use tensor::Tensor;
