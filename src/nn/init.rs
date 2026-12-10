//! Parameter initialisers (PyTorch defaults).

use crate::tensor::rng::with_rng;
use crate::tensor::shape::Shape;
use crate::tensor::Tensor;

/// `U(-bound, bound)` from the thread RNG.
pub fn uniform(shape: impl Into<Shape>, bound: f32) -> Tensor {
    with_rng(|r| Tensor::rand_uniform(shape, -bound, bound, r))
}

/// PyTorch's default for Conv/Linear weights: kaiming_uniform(a=√5) == U(±1/√fan_in).
pub fn default_weight(shape: impl Into<Shape>, fan_in: usize) -> Tensor {
    uniform(shape, 1.0 / (fan_in.max(1) as f32).sqrt())
}

/// He/Kaiming normal (fan_out, ReLU), as torchvision ResNets use for convs.
pub fn kaiming_normal_fan_out(shape: impl Into<Shape>, fan_out: usize) -> Tensor {
    let std = (2.0 / fan_out.max(1) as f32).sqrt();
    let mut t = with_rng(|r| Tensor::randn(shape, r));
    for v in t.data_mut() {
        *v *= std;
    }
    t
}
