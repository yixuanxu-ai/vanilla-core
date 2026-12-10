//! Devices and data types.
//!
//! Only the CPU backend exists today. Tensors carry their `Device` so that GPU
//! backends (CUDA, Metal) can be added behind the same API: kernels dispatch on
//! the device of their inputs, and `Tensor::to(device)` is the transfer point.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Device {
    #[default]
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum DType {
    #[default]
    F32,
}

impl DType {
    pub fn size_of(self) -> usize {
        match self {
            DType::F32 => 4,
        }
    }
}
