//! Standard layers.

use super::{init, join, Module};
use crate::autograd::{functions as F, Var};
use crate::kernels::gemm::Act;
use crate::kernels::blocked::{self, BlockedConv, Feat};
use crate::kernels::{self, activation::Activation, conv::ConvParams, conv::PackedConvWeights, pool::PoolParams};
use crate::tensor::Tensor;
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Fused inference convolution (Conv [+ folded BN] [+ act])
// ---------------------------------------------------------------------------

/// A convolution ready for inference: BN folded in, weights pre-packed, activation fused.
pub struct FusedConv {
    pub weight: Tensor,
    pub bias: Tensor,
    pub params: ConvParams,
    pub act: Act,
    /// GEMM-packed weights for the plain path, built on its first use: models whose convs all run blocked never
    /// pay for (or hold) them. `None` inside: depthwise (direct kernel).
    packed: std::sync::OnceLock<Option<PackedConvWeights>>,
    /// The same conv for the channel-blocked inference path (x86), when it applies.
    blocked: Option<BlockedConv>,
    /// The same conv on the GPU, uploaded on first use (`None` if unsupported there).
    gpu: std::sync::OnceLock<Option<crate::kernels::cuda::GpuConv>>,
}

impl FusedConv {
    pub fn new(conv: &Conv, bn: Option<&BatchNorm>, act: Act) -> FusedConv {
        let w = conv.weight.value();
        let cout = w.dim(0);
        let per = w.numel() / cout;
        let b0 = conv.bias.as_ref().map(|b| b.value());
        let (weight, bias) = match bn {
            None => (w.clone(), b0.unwrap_or_else(|| Tensor::zeros([cout]))),
            Some(bn) => {
                let g = bn.weight.as_ref().map(|v| v.value());
                let be = bn.bias.as_ref().map(|v| v.value());
                let rm = bn.running_mean.lock().unwrap().clone();
                let rv = bn.running_var.lock().unwrap().clone();
                let mut wf = Tensor::empty(w.shape());
                let mut bf = Tensor::empty([cout]);
                {
                    let (wd, wo, bo) = (w.data(), wf.data_mut(), bf.data_mut());
                    for c in 0..cout {
                        // y = (conv + b0 - mean) * gamma/sqrt(var+eps) + beta, in f64
                        let s = g.as_ref().map(|g| g.data()[c] as f64).unwrap_or(1.0) / (rv.data()[c] as f64 + bn.eps as f64).sqrt();
                        for k in 0..per {
                            wo[c * per + k] = (wd[c * per + k] as f64 * s) as f32;
                        }
                        let b = b0.as_ref().map(|b| b.data()[c] as f64).unwrap_or(0.0);
                        bo[c] = ((b - rm.data()[c] as f64) * s + be.as_ref().map(|b| b.data()[c] as f64).unwrap_or(0.0)) as f32;
                    }
                }
                (wf, bf)
            }
        };
        FusedConv::from_parts(weight, bias, conv.params, act)
    }

    /// From already-folded weights `[cout, cin/groups, k..]` and bias `[cout]`.
    pub fn from_parts(weight: Tensor, bias: Tensor, params: ConvParams, act: Act) -> FusedConv {
        // Depthwise convs run a direct kernel and never use packed weights.
        let blocked = if blocked::enabled() { BlockedConv::new(&weight, &bias, &params, act) } else { None };
        FusedConv { weight, bias, params, act, packed: std::sync::OnceLock::new(), blocked, gpu: std::sync::OnceLock::new() }
    }

    /// Like [`FusedConv::run_feat`], borrowing its operands (they may have other users).
    pub fn run_feat_ref(&self, x: &Feat, residual: Option<&Feat>) -> Feat {
        if let (Some(bc), Feat::Plain(t)) = (&self.blocked, x) {
            if bc.reads_plain() && t.ndim() == 4 {
                // a stem reads its plain input in place
                let rb = residual.map(|r| match r {
                    Feat::Blocked(b) => std::borrow::Cow::Borrowed(b),
                    Feat::Plain(t) => std::borrow::Cow::Owned(blocked::to_blocked(t)),
                });
                return Feat::Blocked(bc.run_plain(t, rb.as_deref()));
            }
        }
        if let Some(bc) = &self.blocked {
            if x.is_blocked() || bc.cin >= blocked::CB || bc.small_cin_stem() {
                let xb = match x {
                    Feat::Blocked(b) => std::borrow::Cow::Borrowed(b),
                    Feat::Plain(t) => std::borrow::Cow::Owned(blocked::to_blocked(t)),
                };
                let rb = residual.map(|r| match r {
                    Feat::Blocked(b) => std::borrow::Cow::Borrowed(b),
                    Feat::Plain(t) => std::borrow::Cow::Owned(blocked::to_blocked(t)),
                });
                return Feat::Blocked(bc.run(&xb, rb.as_deref()));
            }
        }
        let xp = x.to_plain();
        let rp = residual.map(Feat::to_plain);
        Feat::Plain(self.run(&xp, rp.as_ref()))
    }

    /// Run on either layout. Blocked input stays blocked; plain input switches to the blocked
    /// layout when there are enough input channels to fill a block (a 3-channel stem runs on
    /// the plain path and hands a plain result to the next layer, which converts it once).
    pub fn run_feat(&self, x: Feat, residual: Option<Feat>) -> Feat {
        if let (Some(bc), Feat::Plain(t)) = (&self.blocked, &x) {
            if bc.reads_plain() && t.ndim() == 4 {
                // a stem reads its plain input in place
                let r = residual.map(|r| match r.into_blocked() {
                    Feat::Blocked(b) => b,
                    Feat::Plain(_) => unreachable!("blocked conv residual is 4-d"),
                });
                return Feat::Blocked(bc.run_plain(t, r.as_ref()));
            }
        }
        if let Some(bc) = &self.blocked {
            if x.is_blocked() || bc.cin >= blocked::CB || bc.small_cin_stem() {
                let as_blocked = |f: Feat| match f.into_blocked() {
                    Feat::Blocked(b) => b,
                    Feat::Plain(_) => unreachable!("blocked conv input is 4-d"),
                };
                let r = residual.map(as_blocked);
                return Feat::Blocked(bc.run(&as_blocked(x), r.as_ref()));
            }
        }
        Feat::Plain(self.run(&x.into_plain(), residual.map(Feat::into_plain).as_ref()))
    }

    /// Run on the GPU (weights are uploaded on the first call).
    pub fn run_cuda(&self, x: &crate::kernels::cuda::GpuTensor, residual: Option<&crate::kernels::cuda::GpuTensor>) -> crate::runtime::cuda::Result<crate::kernels::cuda::GpuTensor> {
        let g = self.gpu.get_or_init(|| crate::kernels::cuda::GpuConv::new(&self.weight, &self.bias, &self.params, self.act).ok().flatten());
        match g {
            Some(g) => g.run(x, residual),
            None => Err(crate::runtime::cuda::CudaError(format!("conv {:?} is not supported on the GPU yet", self.weight.dims()))),
        }
    }

    /// Does [`FusedConv::run_feat`] run this conv in the blocked layout for blocked input?
    pub fn has_blocked(&self) -> bool {
        self.blocked.is_some()
    }

    pub fn run(&self, x: &Tensor, residual: Option<&Tensor>) -> Tensor {
        let packed = self.packed.get_or_init(|| {
            // depthwise convs run a direct kernel and never use packed weights
            let p = &self.params;
            let depthwise = p.groups > 1 && self.weight.dim(1) == 1 && (self.weight.ndim() < 5 || self.weight.dim(2) == 1);
            (!depthwise).then(|| PackedConvWeights::new(&self.weight, p.groups))
        });
        kernels::conv::conv_forward_fused(x, &self.weight, Some(&self.bias), residual, &self.params, self.act, packed.as_ref())
    }
}

/// Map a layer activation to a GEMM-epilogue activation when possible.
pub fn fusable(a: Activation) -> Option<Act> {
    match a {
        Activation::Relu => Some(Act::Relu),
        Activation::Relu6 => Some(Act::Relu6),
        Activation::LeakyRelu(s) => Some(Act::LeakyRelu(s)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Conv
// ---------------------------------------------------------------------------

/// N-d convolution layer (`Conv1d`/`Conv2d`/`Conv3d` are constructors of this type).
pub struct Conv {
    pub weight: Var,
    pub bias: Option<Var>,
    pub params: ConvParams,
    cache: Mutex<Option<Arc<FusedConv>>>,
}

impl Conv {
    /// `nd`-dimensional conv with square kernels and PyTorch default init.
    pub fn new(nd: usize, cin: usize, cout: usize, k: usize, stride: usize, padding: usize) -> Conv {
        Conv::with(nd, cin, cout, k, stride, padding, 1, 1, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with(nd: usize, cin: usize, cout: usize, k: usize, stride: usize, padding: usize, dilation: usize, groups: usize, bias: bool) -> Conv {
        assert!(cin % groups == 0 && cout % groups == 0);
        let mut wd = vec![cout, cin / groups];
        wd.extend(std::iter::repeat(k).take(nd));
        let fan_in = (cin / groups) * k.pow(nd as u32);
        let weight = Var::param(init::default_weight(wd, fan_in));
        let bias = bias.then(|| Var::param(init::uniform([cout], 1.0 / (fan_in as f32).sqrt())));
        Conv { weight, bias, params: ConvParams::uniform(nd, stride, padding, dilation, groups), cache: Mutex::new(None) }
    }

    pub fn no_bias(mut self) -> Conv {
        self.bias = None;
        self
    }
}

#[allow(non_snake_case)]
pub fn Conv1d(cin: usize, cout: usize, k: usize, stride: usize, padding: usize) -> Conv {
    Conv::new(1, cin, cout, k, stride, padding)
}
#[allow(non_snake_case)]
pub fn Conv2d(cin: usize, cout: usize, k: usize, stride: usize, padding: usize) -> Conv {
    Conv::new(2, cin, cout, k, stride, padding)
}
#[allow(non_snake_case)]
pub fn Conv3d(cin: usize, cout: usize, k: usize, stride: usize, padding: usize) -> Conv {
    Conv::new(3, cin, cout, k, stride, padding)
}

impl Module for Conv {
    fn forward(&self, x: &Var) -> Var {
        F::conv(x, &self.weight, self.bias.as_ref(), self.params)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        let cached = self.cache.lock().unwrap().clone();
        match cached {
            Some(fc) => fc.run(x, None),
            None => kernels::conv::conv_forward(x, &self.weight.value(), self.bias.as_ref().map(|b| b.value()).as_ref(), &self.params),
        }
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        f(&join(prefix, "weight"), &self.weight);
        if let Some(b) = &self.bias {
            f(&join(prefix, "bias"), b);
        }
    }
    fn set_training(&self, training: bool) {
        if training {
            *self.cache.lock().unwrap() = None;
        }
    }
    fn prepare_inference(&self) {
        *self.cache.lock().unwrap() = Some(Arc::new(FusedConv::new(self, None, Act::None)));
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Linear
// ---------------------------------------------------------------------------

pub struct Linear {
    pub weight: Var,
    pub bias: Option<Var>,
}

impl Linear {
    pub fn new(inf: usize, outf: usize) -> Linear {
        Linear { weight: Var::param(init::default_weight([outf, inf], inf)), bias: Some(Var::param(init::uniform([outf], 1.0 / (inf as f32).sqrt()))) }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Var) -> Var {
        F::linear(x, &self.weight, self.bias.as_ref())
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        kernels::linalg::linear(x, &self.weight.value(), self.bias.as_ref().map(|b| b.value()).as_ref(), Act::None)
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        f(&join(prefix, "weight"), &self.weight);
        if let Some(b) = &self.bias {
            f(&join(prefix, "bias"), b);
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Normalisation layers
// ---------------------------------------------------------------------------

/// BatchNorm over channel axis 1 (works as BatchNorm1d/2d/3d).
pub struct BatchNorm {
    pub weight: Option<Var>,
    pub bias: Option<Var>,
    pub running_mean: Mutex<Tensor>,
    pub running_var: Mutex<Tensor>,
    pub num_batches_tracked: Mutex<Tensor>,
    pub eps: f32,
    pub momentum: f32,
    training: AtomicBool,
    /// Fuse a ReLU into this BN (used by composite blocks).
    pub fused_relu: bool,
}

impl BatchNorm {
    pub fn new(c: usize) -> BatchNorm {
        BatchNorm {
            weight: Some(Var::param(Tensor::ones([c]))),
            bias: Some(Var::param(Tensor::zeros([c]))),
            running_mean: Mutex::new(Tensor::zeros([c])),
            running_var: Mutex::new(Tensor::ones([c])),
            num_batches_tracked: Mutex::new(Tensor::zeros([1])),
            eps: 1e-5,
            momentum: 0.1,
            training: AtomicBool::new(true),
            fused_relu: false,
        }
    }
    pub fn is_training(&self) -> bool {
        self.training.load(Ordering::Relaxed)
    }
    pub(crate) fn forward_act(&self, x: &Var, relu: bool) -> Var {
        use crate::autograd::{phase, Phase};
        let mut rm = self.running_mean.lock().unwrap();
        let mut rv = self.running_var.lock().unwrap();
        let training = self.is_training();
        let ph = phase();
        if training && ph != Phase::Recompute && (crate::autograd::is_grad_enabled() || ph == Phase::CheckpointForward) {
            let mut nb = self.num_batches_tracked.lock().unwrap();
            nb.data_mut()[0] += 1.0;
        }
        if ph == Phase::Recompute {
            // a checkpoint's rerun: the statistics were updated in its first pass
            let (mut m2, mut v2) = (rm.clone(), rv.clone());
            return F::batch_norm(x, self.weight.as_ref(), self.bias.as_ref(), &mut m2, &mut v2, training, self.momentum, self.eps, relu);
        }
        F::batch_norm(x, self.weight.as_ref(), self.bias.as_ref(), &mut rm, &mut rv, training, self.momentum, self.eps, relu)
    }
}

#[allow(non_snake_case)]
pub fn BatchNorm2d(c: usize) -> BatchNorm {
    BatchNorm::new(c)
}

impl Module for BatchNorm {
    fn forward(&self, x: &Var) -> Var {
        self.forward_act(x, self.fused_relu)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        if self.is_training() {
            return crate::autograd::no_grad(|| self.forward(&Var::constant(x.clone())).value());
        }
        let g = self.weight.as_ref().map(|v| v.value());
        let b = self.bias.as_ref().map(|v| v.value());
        kernels::norm::batch_norm_eval(x, g.as_ref(), b.as_ref(), &self.running_mean.lock().unwrap(), &self.running_var.lock().unwrap(), self.eps, self.fused_relu)
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        if let Some(w) = &self.weight {
            f(&join(prefix, "weight"), w);
        }
        if let Some(b) = &self.bias {
            f(&join(prefix, "bias"), b);
        }
    }
    fn visit_buffers(&self, prefix: &str, f: &mut dyn FnMut(&str, &Mutex<Tensor>)) {
        f(&join(prefix, "running_mean"), &self.running_mean);
        f(&join(prefix, "running_var"), &self.running_var);
    }
    fn set_training(&self, t: bool) {
        self.training.store(t, Ordering::Relaxed);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct LayerNorm {
    pub weight: Var,
    pub bias: Var,
    pub normalized: usize,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(normalized: usize) -> LayerNorm {
        LayerNorm { weight: Var::param(Tensor::ones([normalized])), bias: Var::param(Tensor::zeros([normalized])), normalized, eps: 1e-5 }
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Var) -> Var {
        F::layer_norm(x, self.normalized, Some(&self.weight), Some(&self.bias), self.eps)
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        f(&join(prefix, "weight"), &self.weight);
        f(&join(prefix, "bias"), &self.bias);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct GroupNorm {
    pub weight: Var,
    pub bias: Var,
    pub groups: usize,
    pub eps: f32,
}

impl GroupNorm {
    pub fn new(groups: usize, c: usize) -> GroupNorm {
        GroupNorm { weight: Var::param(Tensor::ones([c])), bias: Var::param(Tensor::zeros([c])), groups, eps: 1e-5 }
    }
}

impl Module for GroupNorm {
    fn forward(&self, x: &Var) -> Var {
        F::group_norm(x, self.groups, Some(&self.weight), Some(&self.bias), self.eps)
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        f(&join(prefix, "weight"), &self.weight);
        f(&join(prefix, "bias"), &self.bias);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Parameter-free layers
// ---------------------------------------------------------------------------

pub struct Act_(pub Activation);

#[allow(non_snake_case)]
pub fn ReLU() -> Act_ {
    Act_(Activation::Relu)
}

impl Module for Act_ {
    fn forward(&self, x: &Var) -> Var {
        F::activation(x, self.0)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        kernels::activation::activation(x, self.0)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct MaxPool(pub PoolParams);

impl MaxPool {
    /// Max-pool on the GPU (square 2-d windows, floor mode).
    pub fn infer_cuda(&self, x: &crate::kernels::cuda::GpuTensor) -> crate::runtime::cuda::Result<crate::kernels::cuda::GpuTensor> {
        let p = &self.0;
        if p.ceil_mode || p.kernel[1] != p.kernel[2] || p.stride[1] != p.stride[2] || p.padding[1] != p.padding[2] || p.kernel[0] != 1 {
            return Err(crate::runtime::cuda::CudaError("this max-pool is not supported on the GPU yet".into()));
        }
        crate::kernels::cuda::max_pool(x, p.kernel[1], p.stride[1], p.padding[1])
    }

    /// Max-pool in whichever layout `x` is in.
    pub fn infer_feat(&self, x: Feat) -> Feat {
        match x {
            Feat::Blocked(b) if blocked::pool_supported(&self.0) => Feat::Blocked(blocked::max_pool(&b, &self.0)),
            x => Feat::Plain(self.infer(&x.into_plain())),
        }
    }
}

#[allow(non_snake_case)]
pub fn MaxPool2d(k: usize, s: usize, p: usize) -> MaxPool {
    MaxPool(PoolParams::uniform(2, k, s, p))
}

impl Module for MaxPool {
    fn forward(&self, x: &Var) -> Var {
        F::max_pool(x, self.0)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        kernels::pool::max_pool_forward(x, &self.0, false).0
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct AvgPool(pub PoolParams);

impl Module for AvgPool {
    fn forward(&self, x: &Var) -> Var {
        F::avg_pool(x, self.0)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        kernels::pool::avg_pool_forward(x, &self.0)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `AdaptiveAvgPool(1)`.
pub struct GlobalAvgPool;

impl Module for GlobalAvgPool {
    fn forward(&self, x: &Var) -> Var {
        F::global_avg_pool(x)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        kernels::pool::global_avg_pool(x)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct Flatten;

impl Module for Flatten {
    fn forward(&self, x: &Var) -> Var {
        F::flatten(x)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        x.flatten_from(1)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct Dropout {
    pub p: f32,
    training: AtomicBool,
}

impl Dropout {
    pub fn new(p: f32) -> Dropout {
        Dropout { p, training: AtomicBool::new(true) }
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Var) -> Var {
        F::dropout(x, self.p, self.training.load(Ordering::Relaxed))
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        x.clone()
    }
    fn set_training(&self, t: bool) {
        self.training.store(t, Ordering::Relaxed);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Activation checkpointing of a module ([`crate::autograd::checkpoint`]): its intermediate values are not kept for
/// backward but recomputed there. Wrap blocks of a network (residual blocks, stages) to train with less memory at
/// the cost of one more forward pass of each wrapped block.
pub struct Checkpoint {
    pub inner: Arc<dyn Module>,
}

impl Checkpoint {
    pub fn new(m: impl Module + 'static) -> Checkpoint {
        Checkpoint { inner: Arc::new(m) }
    }
    pub fn boxed(m: Box<dyn Module>) -> Checkpoint {
        Checkpoint { inner: Arc::from(m) }
    }
}

impl Module for Checkpoint {
    fn forward(&self, x: &Var) -> Var {
        let mut ps = Vec::new();
        self.inner.visit_params("", &mut |_, p| ps.push(p.clone()));
        let m = self.inner.clone();
        crate::autograd::checkpoint(x, &ps, Arc::new(move |v: &Var| m.forward(v)))
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        self.inner.infer(x)
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        self.inner.visit_params(prefix, f)
    }
    fn visit_buffers(&self, prefix: &str, f: &mut dyn FnMut(&str, &Mutex<Tensor>)) {
        self.inner.visit_buffers(prefix, f)
    }
    fn set_training(&self, t: bool) {
        self.inner.set_training(t)
    }
    fn prepare_inference(&self) {
        self.inner.prepare_inference()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct Identity;

impl Module for Identity {
    fn forward(&self, x: &Var) -> Var {
        x.clone()
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        x.clone()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Sequential (with automatic Conv-BN-ReLU fusion for inference)
// ---------------------------------------------------------------------------

enum Step {
    Fused(Box<FusedConv>),
    Layer(usize),
}

pub struct Sequential {
    pub layers: Vec<Box<dyn Module>>,
    plan: Mutex<Option<Arc<Vec<Step>>>>,
}

impl Sequential {
    pub fn new(layers: Vec<Box<dyn Module>>) -> Sequential {
        Sequential { layers, plan: Mutex::new(None) }
    }

    /// Prepared inference on the GPU: convs and max-pools run there; from the first other
    /// layer on (e.g. flatten + classifier) the activation comes back and runs on the CPU.
    pub fn infer_cuda(&self, x: &Tensor) -> crate::runtime::cuda::Result<Tensor> {
        use crate::kernels::cuda::GpuTensor;
        let plan = self.plan.lock().unwrap().clone().ok_or_else(|| crate::runtime::cuda::CudaError("call prepare_inference first".into()))?;
        let mut g = Some(GpuTensor::from_host(x)?);
        let mut h = x.clone();
        for s in plan.iter() {
            match (&g, s) {
                (Some(gx), Step::Fused(fc)) => g = Some(fc.run_cuda(gx, None)?),
                (Some(gx), Step::Layer(i)) if self.layers[*i].as_any().downcast_ref::<MaxPool>().is_some() => {
                    g = Some(self.layers[*i].as_any().downcast_ref::<MaxPool>().unwrap().infer_cuda(gx)?)
                }
                (Some(gx), Step::Layer(i)) => {
                    h = self.layers[*i].infer(&gx.to_host()?);
                    g = None;
                }
                (None, Step::Fused(fc)) => h = fc.run(&h, None),
                (None, Step::Layer(i)) => h = self.layers[*i].infer(&h),
            }
        }
        match g {
            Some(gx) => gx.to_host(),
            None => Ok(h),
        }
    }
}

/// `seq![a, b, c]` builds a [`Sequential`].
#[macro_export]
macro_rules! seq {
    ($($m:expr),* $(,)?) => {
        $crate::nn::Sequential::new(vec![$(Box::new($m) as Box<dyn $crate::nn::Module>),*])
    };
}

impl Module for Sequential {
    fn forward(&self, x: &Var) -> Var {
        let mut h = x.clone();
        for l in &self.layers {
            h = l.forward(&h);
        }
        h
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        let plan = self.plan.lock().unwrap().clone();
        match plan {
            Some(plan) => {
                // Activations stay in the channel-blocked layout between layers that support it.
                let mut h = Feat::Plain(x.clone());
                for s in plan.iter() {
                    h = match s {
                        Step::Fused(fc) => fc.run_feat(h, None),
                        Step::Layer(i) => match self.layers[*i].as_any().downcast_ref::<MaxPool>() {
                            Some(mp) => mp.infer_feat(h),
                            None => Feat::Plain(self.layers[*i].infer(&h.into_plain())),
                        },
                    };
                }
                h.into_plain()
            }
            None => {
                let mut h = x.clone();
                for l in &self.layers {
                    h = l.infer(&h);
                }
                h
            }
        }
    }
    fn visit_params(&self, prefix: &str, f: &mut dyn FnMut(&str, &Var)) {
        for (i, l) in self.layers.iter().enumerate() {
            l.visit_params(&join(prefix, &i.to_string()), f);
        }
    }
    fn visit_buffers(&self, prefix: &str, f: &mut dyn FnMut(&str, &Mutex<Tensor>)) {
        for (i, l) in self.layers.iter().enumerate() {
            l.visit_buffers(&join(prefix, &i.to_string()), f);
        }
    }
    fn set_training(&self, t: bool) {
        for l in &self.layers {
            l.set_training(t);
        }
        if t {
            *self.plan.lock().unwrap() = None;
        }
    }
    fn prepare_inference(&self) {
        self.set_training(false);
        let mut steps = Vec::new();
        let mut i = 0;
        while i < self.layers.len() {
            if let Some(conv) = self.layers[i].as_any().downcast_ref::<Conv>() {
                let mut j = i + 1;
                let bn = self.layers.get(j).and_then(|l| l.as_any().downcast_ref::<BatchNorm>()).filter(|b| !b.fused_relu);
                if bn.is_some() {
                    j += 1;
                }
                let mut act = Act::None;
                if let Some(a) = self.layers.get(j).and_then(|l| l.as_any().downcast_ref::<Act_>()).and_then(|a| fusable(a.0)) {
                    act = a;
                    j += 1;
                }
                steps.push(Step::Fused(Box::new(FusedConv::new(conv, bn, act))));
                i = j;
                continue;
            }
            self.layers[i].prepare_inference();
            steps.push(Step::Layer(i));
            i += 1;
        }
        *self.plan.lock().unwrap() = Some(Arc::new(steps));
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::optim::{backward_and_step, Adam, Optimizer};
    use crate::tensor::rng::{manual_seed, Rng};

    fn block(cin: usize, cout: usize) -> Sequential {
        Sequential::new(vec![Box::new(Conv2d(cin, cout, 3, 1, 1)), Box::new(BatchNorm2d(cout)), Box::new(ReLU()), Box::new(Dropout::new(0.2)), Box::new(Conv2d(cout, cout, 3, 1, 1)), Box::new(BatchNorm2d(cout))])
    }

    fn net(ckpt: bool) -> Sequential {
        manual_seed(11);
        let (a, b) = (block(3, 8), block(8, 8));
        let wrap = |s: Sequential| -> Box<dyn Module> { if ckpt { Box::new(Checkpoint::new(s)) } else { Box::new(s) } };
        Sequential::new(vec![wrap(a), Box::new(ReLU()), wrap(b), Box::new(MaxPool2d(2, 2, 0))])
    }

    fn params(m: &dyn Module) -> Vec<Var> {
        let mut v = Vec::new();
        m.visit_params("", &mut |_, p| v.push(p.clone()));
        v
    }

    fn buffers(m: &dyn Module) -> Vec<Vec<f32>> {
        let mut v = Vec::new();
        m.visit_buffers("", &mut |_, b| v.push(b.lock().unwrap().data().to_vec()));
        v
    }

    /// Checkpointed blocks train exactly as plain ones: the same losses, parameters, BatchNorm statistics and
    /// counters over several Adam steps with dropout; also with the update inside backward.
    #[test]
    fn checkpoint_trains_like_plain() {
        let mut r = Rng::new(3);
        let xs: Vec<Tensor> = (0..3).map(|_| Tensor::randn([2, 3, 8, 8], &mut r)).collect();
        let run = |ckpt: bool, fused: bool| {
            let m = net(ckpt);
            let ps = params(&m);
            let mut opt = Adam::new(ps.clone(), 1e-2);
            let mut losses = Vec::new();
            for (t, x) in xs.iter().enumerate() {
                manual_seed(100 + t as u64);
                let y = m.forward(&Var::constant(x.clone()));
                let loss = F::mul(&y, &y).mean();
                losses.push(loss.item());
                if fused {
                    backward_and_step(&loss, &mut opt);
                } else {
                    opt.zero_grad();
                    loss.backward();
                    opt.step();
                }
            }
            let nb: Vec<f32> = {
                let mut v = Vec::new();
                for l in &m.layers {
                    let inner: &dyn Module = match l.as_any().downcast_ref::<Checkpoint>() {
                        Some(c) => c.inner.as_ref(),
                        None => l.as_ref(),
                    };
                    if let Some(s) = inner.as_any().downcast_ref::<Sequential>() {
                        for b in &s.layers {
                            if let Some(bn) = b.as_any().downcast_ref::<BatchNorm>() {
                                v.push(bn.num_batches_tracked.lock().unwrap().data()[0]);
                            }
                        }
                    }
                }
                v
            };
            (losses, ps.iter().map(|p| p.value().data().to_vec()).collect::<Vec<_>>(), buffers(&m), nb)
        };
        let base = run(false, false);
        assert_eq!(base.3, vec![3.0; 4], "batch norm counters");
        for (ckpt, fused) in [(true, false), (false, true), (true, true)] {
            let got = run(ckpt, fused);
            assert_eq!(got.0, base.0, "losses, checkpoint {ckpt} fused {fused}");
            assert_eq!(got.1, base.1, "parameters, checkpoint {ckpt} fused {fused}");
            assert_eq!(got.2, base.2, "running statistics, checkpoint {ckpt} fused {fused}");
            assert_eq!(got.3, base.3, "batch counters, checkpoint {ckpt} fused {fused}");
        }
    }
}
