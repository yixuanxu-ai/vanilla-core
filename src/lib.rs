//! # vanilla-core 🍦
//!
//! A zero-dependency, high-performance CNN training and inference engine in pure Rust.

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
