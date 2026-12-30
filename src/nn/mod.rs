//! Neural-network building blocks.
//!
//! Parameter and buffer names follow PyTorch's `state_dict` naming, so weights
//! exported from an equivalent PyTorch model load directly (see [`crate::tensor::io`]).
//!
//! Two execution modes:
//! * `forward(&Var)` records a graph for training;
//! * `infer(&Tensor)` is the inference path. After [`Module::prepare_inference`],
//!   Conv→BatchNorm(→ReLU) chains are folded into a single convolution with
//!   pre-packed weights and a fused epilogue, and ResNet blocks fuse the residual
//!   add + ReLU into the second convolution.

pub mod init;
pub mod layers;
pub mod models;
pub mod optim;

pub use layers::*;

use crate::autograd::{no_grad, Var};
use crate::tensor::Tensor;
use std::any::Any;
use std::sync::Mutex;

pub trait Module: Send + Sync + Any {
    /// Differentiable forward pass.
    fn forward(&self, x: &Var) -> Var;

    /// Inference forward pass (no graph). Modules override this with fused fast paths.
    fn infer(&self, x: &Tensor) -> Tensor {
        no_grad(|| self.forward(&Var::constant(x.clone())).value())
    }

    /// Visit trainable parameters with their PyTorch-style names.
    fn visit_params(&self, _prefix: &str, _f: &mut dyn FnMut(&str, &Var)) {}

    /// Visit non-trainable state (BatchNorm running statistics).
    fn visit_buffers(&self, _prefix: &str, _f: &mut dyn FnMut(&str, &Mutex<Tensor>)) {}

    /// Switch between training and evaluation behaviour (BatchNorm, Dropout).
    fn set_training(&self, _training: bool) {}

    /// Build inference caches (BN folding, weight packing). Call after loading
    /// weights / finishing training and before `infer`. Cleared by `set_training(true)`.
    fn prepare_inference(&self) {}

    fn as_any(&self) -> &dyn Any;
}

/// Join a prefix and a name the way PyTorch does (`layer1.0.conv1.weight`).
pub fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// All trainable parameters of a module.
pub fn parameters(m: &dyn Module) -> Vec<Var> {
    let mut v = Vec::new();
    m.visit_params("", &mut |_, p| v.push(p.clone()));
    v
}

/// Move every parameter and buffer of `m` to `device` (the GPU: train there; gradients and optimizer state follow).
pub fn to_device(m: &dyn Module, device: crate::tensor::device::Device) {
    m.visit_params("", &mut |_, p| p.set_value(p.value().to(device)));
    m.visit_buffers("", &mut |_, b| {
        let mut g = b.lock().unwrap();
        *g = g.to(device);
    });
}

/// Number of trainable scalars.
pub fn num_parameters(m: &dyn Module) -> usize {
    parameters(m).iter().map(|p| p.value().numel()).sum()
}

/// `(name, tensor)` for every parameter and buffer — the equivalent of `state_dict()`.
pub fn state_dict(m: &dyn Module) -> Vec<(String, Tensor)> {
    let mut v = Vec::new();
    m.visit_params("", &mut |n, p| v.push((n.to_string(), p.value())));
    m.visit_buffers("", &mut |n, b| v.push((n.to_string(), b.lock().unwrap().clone())));
    v
}

/// Load tensors by name. Returns what was not loaded: the names in `m` not found in `tensors`, and entries whose
/// shape differs from the model's (as `"name: shape [..] given, [..] in the model"`; that parameter keeps its value).
/// Extra entries in `tensors` (e.g. `num_batches_tracked`) are ignored.
pub fn load_state_dict(m: &dyn Module, tensors: &[(String, Tensor)]) -> Vec<String> {
    let map: std::collections::HashMap<&str, &Tensor> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut missing = Vec::new();
    let mismatch = |n: &str, given: &[usize], have: &[usize]| format!("{n}: shape {given:?} given, {have:?} in the model");
    m.visit_params("", &mut |n, p| match map.get(n) {
        Some(t) if t.dims() == &p.dims()[..] => p.set_value((*t).clone()),
        Some(t) => missing.push(mismatch(n, t.dims(), &p.dims())),
        None => missing.push(n.to_string()),
    });
    m.visit_buffers("", &mut |n, b| match map.get(n) {
        Some(t) => {
            let mut b = b.lock().unwrap();
            if t.dims() == b.dims() {
                *b = (*t).clone();
            } else {
                missing.push(mismatch(n, t.dims(), b.dims()));
            }
        }
        None => missing.push(n.to_string()),
    });
    missing
}

/// Zero every parameter gradient.
pub fn zero_grad(m: &dyn Module) {
    m.visit_params("", &mut |_, p| p.zero_grad());
}
