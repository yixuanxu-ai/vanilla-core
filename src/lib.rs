//! # vanilla-core 🍦
//!
//! The underlying tensor and ML engine for the vanilla ML framework: zero-dependency,
//! high-performance CNN training and inference in pure Rust.

// Numeric kernels index several arrays in lockstep and take many raw arguments.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::excessive_precision, clippy::missing_safety_doc)]

pub mod autograd;
pub mod graph;
pub mod kernels;
pub mod nn;
pub mod runtime;
pub mod tensor;

pub use autograd::{no_grad, Var};
pub use tensor::device::{DType, Device};
pub use tensor::shape::Shape;
pub use tensor::Tensor;
