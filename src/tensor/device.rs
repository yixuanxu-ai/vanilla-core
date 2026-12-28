//! Devices and data types.
//!
//! A tensor on [`Device::Cuda`] lives in CUDA managed memory: GPU kernels read and write it in place, and
//! any op without a GPU kernel still works on it (the host waits for queued GPU work first). Kernels
//! dispatch on the device of their inputs; `Tensor::to(device)` is the transfer point.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Device {
    #[default]
    Cpu,
    Cuda,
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
