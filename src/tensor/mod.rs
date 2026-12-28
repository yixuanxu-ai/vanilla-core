//! The `Tensor` type: a shape plus a reference-counted, pooled, aligned buffer.
//!
//! Tensors are always dense and contiguous (row-major / NCHW). That keeps every
//! kernel simple and fast; views like `reshape` are free (they share storage),
//! layout changes like `permute` materialise. Mutation is copy-on-write.


pub mod device;
pub mod io;
pub mod memory;
pub mod rng;
pub mod shape;

use crate::tensor::device::{DType, Device};
use crate::tensor::memory::AlignedBuf;
use crate::tensor::rng::Rng;
use crate::tensor::shape::Shape;
use std::fmt;
use std::sync::Arc;

#[derive(Clone)]
pub struct Tensor {
    storage: Arc<AlignedBuf>,
    shape: Shape,
    device: Device,
}

impl Tensor {
    // ----- construction ---------------------------------------------------

    /// A tensor with unspecified (but initialised) contents, for kernels that overwrite every element.
    pub fn empty(shape: impl Into<Shape>) -> Tensor {
        let shape = shape.into();
        Tensor { storage: Arc::new(AlignedBuf::new_uninit(shape.numel())), shape, device: Device::Cpu }
    }

    pub fn zeros(shape: impl Into<Shape>) -> Tensor {
        let shape = shape.into();
        Tensor { storage: Arc::new(AlignedBuf::zeros(shape.numel())), shape, device: Device::Cpu }
    }

    pub fn full(shape: impl Into<Shape>, v: f32) -> Tensor {
        let mut t = Tensor::empty(shape);
        t.data_mut().fill(v);
        t
    }

    pub fn ones(shape: impl Into<Shape>) -> Tensor {
        Tensor::full(shape, 1.0)
    }

    pub fn scalar(v: f32) -> Tensor {
        Tensor::full(Shape::scalar(), v)
    }

    pub fn from_slice(data: &[f32], shape: impl Into<Shape>) -> Tensor {
        let shape = shape.into();
        assert_eq!(data.len(), shape.numel(), "data length {} != numel of {:?}", data.len(), shape);
        let mut t = Tensor::empty(shape);
        t.data_mut().copy_from_slice(data);
        t
    }

    pub fn from_vec(data: Vec<f32>, shape: impl Into<Shape>) -> Tensor {
        Tensor::from_slice(&data, shape)
    }

    /// Standard-normal samples.
    pub fn randn(shape: impl Into<Shape>, rng: &mut Rng) -> Tensor {
        let mut t = Tensor::empty(shape);
        for v in t.data_mut() {
            *v = rng.normal();
        }
        t
    }

    /// Uniform samples in [lo, hi).
    pub fn rand_uniform(shape: impl Into<Shape>, lo: f32, hi: f32, rng: &mut Rng) -> Tensor {
        let mut t = Tensor::empty(shape);
        for v in t.data_mut() {
            *v = rng.uniform_range(lo, hi);
        }
        t
    }

    /// `0, 1, 2, ...` reshaped.
    pub fn arange(shape: impl Into<Shape>) -> Tensor {
        let mut t = Tensor::empty(shape);
        for (i, v) in t.data_mut().iter_mut().enumerate() {
            *v = i as f32;
        }
        t
    }

    // ----- metadata ---------------------------------------------------------

    #[inline]
    pub fn shape(&self) -> Shape {
        self.shape
    }
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
    #[inline]
    pub fn dim(&self, i: isize) -> usize {
        self.shape.dim(i)
    }
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }
    #[inline]
    pub fn device(&self) -> Device {
        if self.storage.is_managed() {
            Device::Cuda
        } else {
            Device::Cpu
        }
    }

    #[inline]
    pub fn is_cuda(&self) -> bool {
        self.storage.is_managed()
    }

    /// Address of the data for GPU kernels (managed memory; no wait for queued work).
    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.storage.dev_ptr()
    }

    /// Mutable address for GPU kernels; copies first if the buffer is shared (copy-on-write, on the GPU).
    #[inline]
    pub fn dev_ptr_mut(&mut self) -> u64 {
        Arc::make_mut(&mut self.storage).dev_ptr()
    }

    /// A tensor on the GPU with unspecified contents, for kernels that overwrite every element.
    pub fn empty_cuda(shape: impl Into<Shape>) -> Tensor {
        let shape = shape.into();
        Tensor { storage: Arc::new(AlignedBuf::new_managed(shape.numel()).expect("CUDA allocation failed")), shape, device: Device::Cuda }
    }

    /// A zero tensor on the GPU.
    pub fn zeros_cuda(shape: impl Into<Shape>) -> Tensor {
        let t = Tensor::empty_cuda(shape);
        crate::runtime::cuda::Gpu::get().and_then(|g| g.memset_zero(t.dev_ptr(), t.numel())).expect("CUDA memset failed");
        t
    }

    /// An empty tensor on the same device as `self`.
    pub fn empty_like_dev(&self, shape: impl Into<Shape>) -> Tensor {
        if self.is_cuda() {
            Tensor::empty_cuda(shape)
        } else {
            Tensor::empty(shape)
        }
    }
    #[inline]
    pub fn dtype(&self) -> DType {
        DType::F32
    }

    // ----- data access ------------------------------------------------------

    #[inline]
    pub fn data(&self) -> &[f32] {
        self.storage.as_slice()
    }

    /// Mutable access; copies the buffer first if it is shared (copy-on-write).
    #[inline]
    pub fn data_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.storage).as_mut_slice()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.storage.as_ptr()
    }

    /// Whether this handle is the only owner of its buffer (in-place updates are free).
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.storage) == 1
    }

    /// Do two tensors share the same buffer?
    pub fn shares_storage(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.data().to_vec()
    }

    /// The single value of a one-element tensor.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() on a tensor with {} elements", self.numel());
        self.data()[0]
    }

    /// Transfer to a device (only the CPU exists today; this is the hook for GPU backends).
    pub fn to(&self, device: Device) -> Tensor {
        match (device, self.device()) {
            (Device::Cpu, Device::Cpu) | (Device::Cuda, Device::Cuda) => self.clone(),
            // driver copies: the pages stay where the work is (no host writes into GPU memory, no faults later)
            (Device::Cuda, Device::Cpu) => {
                let t = Tensor::empty_cuda(self.shape.clone());
                crate::runtime::cuda::Gpu::get().and_then(|g| g.copy_from_host(t.dev_ptr(), self.data())).expect("CUDA copy failed");
                t
            }
            (Device::Cpu, Device::Cuda) => {
                let mut t = Tensor::empty(self.shape.clone());
                crate::runtime::cuda::Gpu::get().and_then(|g| g.copy_to_host(t.data_mut(), self.dev_ptr())).expect("CUDA copy failed");
                t
            }
        }
    }

    // ----- shape manipulation ----------------------------------------------

    /// Free reshape (shares storage). One dimension may be `usize::MAX` to infer it.
    pub fn reshape(&self, dims: &[usize]) -> Tensor {
        let mut d = dims.to_vec();
        if let Some(pos) = d.iter().position(|&x| x == usize::MAX) {
            let known: usize = d.iter().filter(|&&x| x != usize::MAX).product();
            d[pos] = self.numel() / known.max(1);
        }
        let shape = Shape::new(&d);
        assert_eq!(shape.numel(), self.numel(), "cannot reshape {:?} to {:?}", self.shape, shape);
        Tensor { storage: self.storage.clone(), shape, device: self.device }
    }

    /// Flatten dims `[start..]` into one.
    pub fn flatten_from(&self, start: usize) -> Tensor {
        let d = self.dims();
        let mut nd: Vec<usize> = d[..start].to_vec();
        nd.push(d[start..].iter().product());
        self.reshape(&nd)
    }

    /// Materialising permutation of the axes.
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        let nd = self.ndim();
        assert_eq!(perm.len(), nd);
        let src_dims = self.dims();
        let src_strides = self.shape.strides();
        let out_dims: Vec<usize> = perm.iter().map(|&p| src_dims[p]).collect();
        let mut out = Tensor::empty(Shape::new(&out_dims));
        let st: Vec<usize> = perm.iter().map(|&p| src_strides[p]).collect();
        let src = self.data();
        // Iterate output in order; the innermost axis is a strided gather.
        let inner = *out_dims.last().unwrap_or(&1);
        let inner_st = *st.last().unwrap_or(&1);
        let outer: usize = out_dims[..nd.saturating_sub(1)].iter().product();
        let o = out.data_mut();
        let mut idx = vec![0usize; nd.saturating_sub(1)];
        for ob in 0..outer {
            let mut base = 0;
            for (i, &x) in idx.iter().enumerate() {
                base += x * st[i];
            }
            let dst = &mut o[ob * inner..(ob + 1) * inner];
            for (j, v) in dst.iter_mut().enumerate() {
                *v = src[base + j * inner_st];
            }
            for ax in (0..idx.len()).rev() {
                idx[ax] += 1;
                if idx[ax] < out_dims[ax] {
                    break;
                }
                idx[ax] = 0;
            }
        }
        if nd == 0 {
            out.data_mut()[0] = src[0];
        }
        out
    }

    /// Transpose of a 2-d tensor.
    pub fn t(&self) -> Tensor {
        assert_eq!(self.ndim(), 2);
        self.permute(&[1, 0])
    }

    // ----- comparisons -------------------------------------------------------

    pub fn max_abs_diff(&self, other: &Tensor) -> f32 {
        assert_eq!(self.dims(), other.dims());
        self.data().iter().zip(other.data()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    }

    /// `|a-b| <= atol + rtol*|b|` element-wise.
    pub fn allclose(&self, other: &Tensor, rtol: f32, atol: f32) -> bool {
        self.dims() == other.dims() && self.data().iter().zip(other.data()).all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.data();
        let show = d.len().min(8);
        write!(f, "Tensor{:?} {:?}{}", self.shape, &d[..show], if d.len() > show { " ..." } else { "" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reshape_shares_and_cow() {
        let a = Tensor::arange([2, 3]);
        let b = a.reshape(&[3, 2]);
        assert!(a.shares_storage(&b));
        let mut c = b.clone();
        c.data_mut()[0] = 42.0;
        assert_eq!(a.data()[0], 0.0);
        assert_eq!(c.data()[0], 42.0);
        assert_eq!(a.reshape(&[usize::MAX]).dims(), &[6]);
    }
    #[test]
    fn permute_works() {
        let a = Tensor::arange([2, 3, 4]);
        let p = a.permute(&[2, 0, 1]);
        assert_eq!(p.dims(), &[4, 2, 3]);
        // p[k][i][j] = a[i][j][k]
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    assert_eq!(p.data()[k * 6 + i * 3 + j], a.data()[i * 12 + j * 4 + k]);
                }
            }
        }
    }
}
