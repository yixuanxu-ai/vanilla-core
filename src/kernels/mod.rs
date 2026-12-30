//! Tensor kernels (no autograd). Everything here is multithreaded and SIMD-dispatched.

pub mod activation;
pub mod blocked;
pub mod conv;
pub mod deform;
pub mod cuda;
pub mod cuda_train;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod opencl;
pub mod elementwise;
pub mod gemm;
pub mod linalg;
pub mod loss;
pub mod norm;
pub mod pool;
pub mod reduce;
pub mod gptq;
pub mod quant;
pub mod vmath;

pub use activation::{activation, log_softmax, relu, softmax, Activation};
pub use conv::{conv_backward, conv_forward, conv_forward_fused, ConvParams, PackedConvWeights};
pub use elementwise::{add, div, mul, sub};
pub use linalg::{linear, matmul};
pub use pool::PoolParams;
