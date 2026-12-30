//! Reference CNNs with PyTorch-compatible parameter names.
//!
//! * [`ResNet::resnet18`] — torchvision's ResNet-18 (ImageNet stem).
//! * [`ResNet::cifar`] — the classic CIFAR ResNet-(6n+2) (ResNet-20 for n = 3), with
//!   1x1-conv+BN projection shortcuts.
//! * [`simple_cnn`] — a small VGG-style net for 28x28 / 32x32 inputs.

use super::layers::*;
use super::{join, Module};
use crate::autograd::{functions as F, Var};
use crate::kernels::gemm::Act;
use crate::kernels::blocked::{self, Feat};
use crate::tensor::Tensor;
use std::any::Any;
use std::sync::{Arc, Mutex};

fn conv_k(cin: usize, cout: usize, k: usize, stride: usize, pad: usize) -> Conv {
    Conv::with(2, cin, cout, k, stride, pad, 1, 1, false)
}

struct BlockFused {
    c1: FusedConv,
    c2: FusedConv,
    ds: Option<FusedConv>,
}

pub struct BasicBlock {
    pub conv1: Conv,
    pub bn1: BatchNorm,
    pub conv2: Conv,
    pub bn2: BatchNorm,
    pub downsample: Option<(Conv, BatchNorm)>,
    fused: Mutex<Option<Arc<BlockFused>>>,
}

impl BasicBlock {
    pub fn new(cin: usize, cout: usize, stride: usize) -> BasicBlock {
        let downsample = (stride != 1 || cin != cout).then(|| (conv_k(cin, cout, 1, stride, 0), BatchNorm::new(cout)));
        BasicBlock {
            conv1: conv_k(cin, cout, 3, stride, 1),
            bn1: BatchNorm::new(cout),
            conv2: conv_k(cout, cout, 3, 1, 1),
            bn2: BatchNorm::new(cout),
            downsample,
            fused: Mutex::new(None),
        }
    }
}

impl BasicBlock {
    /// Prepared inference in either layout (`None` before `prepare_inference`).
    pub fn infer_feat(&self, x: Feat) -> Option<Feat> {
        let f = self.fused.lock().unwrap().clone()?;
        // Convert once up front, so the shortcut and conv1 share the blocked copy.
        let x = if f.c1.has_blocked() { x.into_blocked() } else { x };
        let h = f.c1.run_feat(x.clone(), None);
        let sc = match &f.ds {
            Some(d) => d.run_feat(x, None),
            None => x,
        };
        // conv2 + folded bn2 + residual add + ReLU in one epilogue
        Some(f.c2.run_feat(h, Some(sc)))
    }
}

impl BasicBlock {
    /// Prepared inference on the GPU.
    pub fn infer_cuda(&self, x: crate::kernels::cuda::GpuTensor) -> crate::runtime::cuda::Result<crate::kernels::cuda::GpuTensor> {
        let f = self.fused.lock().unwrap().clone().ok_or_else(|| crate::runtime::cuda::CudaError("call prepare_inference first".into()))?;
        let h = f.c1.run_cuda(&x, None)?;
        let sc = match &f.ds {
            Some(d) => d.run_cuda(&x, None)?,
            None => x,
        };
        f.c2.run_cuda(&h, Some(&sc))
    }
}

impl Module for BasicBlock {
    fn forward(&self, x: &Var) -> Var {
        let h = self.bn1.forward_act(&self.conv1.forward(x), true);
        let h = self.bn2.forward_act(&self.conv2.forward(&h), false);
        let sc = match &self.downsample {
            Some((c, b)) => b.forward_act(&c.forward(x), false),
            None => x.clone(),
        };
        F::relu(&F::add(&h, &sc))
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        match self.infer_feat(Feat::Plain(x.clone())) {
            Some(y) => y.into_plain(),
            None => crate::autograd::no_grad(|| self.forward(&Var::constant(x.clone())).value()),
        }
    }
    fn visit_params(&self, p: &str, f: &mut dyn FnMut(&str, &Var)) {
        self.conv1.visit_params(&join(p, "conv1"), f);
        self.bn1.visit_params(&join(p, "bn1"), f);
        self.conv2.visit_params(&join(p, "conv2"), f);
        self.bn2.visit_params(&join(p, "bn2"), f);
        if let Some((c, b)) = &self.downsample {
            c.visit_params(&join(p, "downsample.0"), f);
            b.visit_params(&join(p, "downsample.1"), f);
        }
    }
    fn visit_buffers(&self, p: &str, f: &mut dyn FnMut(&str, &Mutex<Tensor>)) {
        self.bn1.visit_buffers(&join(p, "bn1"), f);
        self.bn2.visit_buffers(&join(p, "bn2"), f);
        if let Some((_, b)) = &self.downsample {
            b.visit_buffers(&join(p, "downsample.1"), f);
        }
    }
    fn set_training(&self, t: bool) {
        self.bn1.set_training(t);
        self.bn2.set_training(t);
        if let Some((_, b)) = &self.downsample {
            b.set_training(t);
        }
        if t {
            *self.fused.lock().unwrap() = None;
        }
    }
    fn prepare_inference(&self) {
        self.set_training(false);
        let f = BlockFused {
            c1: FusedConv::new(&self.conv1, Some(&self.bn1), Act::Relu),
            c2: FusedConv::new(&self.conv2, Some(&self.bn2), Act::Relu),
            ds: self.downsample.as_ref().map(|(c, b)| FusedConv::new(c, Some(b), Act::None)),
        };
        *self.fused.lock().unwrap() = Some(Arc::new(f));
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct ResNet {
    pub conv1: Conv,
    pub bn1: BatchNorm,
    pub maxpool: Option<MaxPool>,
    pub layers: Vec<Vec<Arc<BasicBlock>>>,
    pub fc: Linear,
    stem: Mutex<Option<Arc<FusedConv>>>,
    /// recompute each residual block in backward instead of keeping its activations ([`ResNet::set_checkpoint`])
    checkpoint: std::sync::atomic::AtomicBool,
}

impl ResNet {
    fn build(stem_k: usize, stem_s: usize, stem_c: usize, maxpool: bool, widths: &[usize], blocks: &[usize], classes: usize) -> ResNet {
        let conv1 = conv_k(3, stem_c, stem_k, stem_s, stem_k / 2);
        let mut cin = stem_c;
        let mut layers = Vec::new();
        for (i, (&w, &n)) in widths.iter().zip(blocks).enumerate() {
            let mut stage = Vec::new();
            for b in 0..n {
                let stride = if b == 0 && i > 0 { 2 } else { 1 };
                stage.push(Arc::new(BasicBlock::new(cin, w, stride)));
                cin = w;
            }
            layers.push(stage);
        }
        ResNet {
            conv1,
            bn1: BatchNorm::new(stem_c),
            maxpool: maxpool.then(|| MaxPool2d(3, 2, 1)),
            layers,
            fc: Linear::new(cin, classes),
            stem: Mutex::new(None),
            checkpoint: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Activation checkpointing of every residual block in training (see [`crate::autograd::checkpoint`]): only each
    /// block's input is kept for backward, and the block is rerun there.
    pub fn set_checkpoint(&self, on: bool) {
        self.checkpoint.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// torchvision `resnet18` (224x224 inputs).
    pub fn resnet18(classes: usize) -> ResNet {
        ResNet::build(7, 2, 64, true, &[64, 128, 256, 512], &[2, 2, 2, 2], classes)
    }

    /// CIFAR ResNet-(6n+2): `n = 3` gives ResNet-20.
    pub fn cifar(n: usize, classes: usize) -> ResNet {
        ResNet::build(3, 1, 16, false, &[16, 32, 64], &[n, n, n], classes)
    }

    /// The CIFAR ResNet-(6n+2) with every width times `k` (the stem too), as wide ResNets scale it.
    pub fn cifar_wide(n: usize, k: usize, classes: usize) -> ResNet {
        ResNet::build(3, 1, 16 * k, false, &[16 * k, 32 * k, 64 * k], &[n, n, n], classes)
    }
}

impl ResNet {
    /// Prepared inference on the GPU: everything up to global pooling runs there; the
    /// `[n, c]` features come back for the (tiny) classifier.
    pub fn infer_cuda(&self, x: &Tensor) -> crate::runtime::cuda::Result<Tensor> {
        use crate::kernels::cuda::{global_avg_pool, GpuTensor};
        let stem = self.stem.lock().unwrap().clone().ok_or_else(|| crate::runtime::cuda::CudaError("call prepare_inference first".into()))?;
        let mut h = stem.run_cuda(&GpuTensor::from_host(x)?, None)?;
        if let Some(mp) = &self.maxpool {
            h = mp.infer_cuda(&h)?;
        }
        for stage in &self.layers {
            for b in stage {
                h = b.infer_cuda(h)?;
            }
        }
        let pooled = global_avg_pool(&h)?.to_host()?;
        Ok(self.fc.infer(&pooled))
    }
}

impl Module for ResNet {
    fn forward(&self, x: &Var) -> Var {
        let mut h = self.bn1.forward_act(&self.conv1.forward(x), true);
        if let Some(mp) = &self.maxpool {
            h = mp.forward(&h);
        }
        let ckpt = self.checkpoint.load(std::sync::atomic::Ordering::Relaxed);
        for stage in &self.layers {
            for b in stage {
                h = if ckpt {
                    let mut ps = Vec::new();
                    b.visit_params("", &mut |_, p| ps.push(p.clone()));
                    let blk = b.clone();
                    crate::autograd::checkpoint(&h, &ps, Arc::new(move |v: &Var| blk.forward(v)))
                } else {
                    b.forward(&h)
                };
            }
        }
        let h = F::flatten(&F::global_avg_pool(&h));
        self.fc.forward(&h)
    }
    fn infer(&self, x: &Tensor) -> Tensor {
        let stem = self.stem.lock().unwrap().clone();
        let Some(stem) = stem else {
            return crate::autograd::no_grad(|| self.forward(&Var::constant(x.clone())).value());
        };
        let mut h = stem.run_feat(Feat::Plain(x.clone()), None);
        if let Some(mp) = &self.maxpool {
            h = mp.infer_feat(h);
        }
        for stage in &self.layers {
            for b in stage {
                h = b.infer_feat(h).expect("prepared");
            }
        }
        let h = match h {
            Feat::Blocked(b) => blocked::global_avg_pool(&b),
            Feat::Plain(t) => crate::kernels::pool::global_avg_pool(&t).flatten_from(1),
        };
        self.fc.infer(&h)
    }
    fn visit_params(&self, p: &str, f: &mut dyn FnMut(&str, &Var)) {
        self.conv1.visit_params(&join(p, "conv1"), f);
        self.bn1.visit_params(&join(p, "bn1"), f);
        for (i, stage) in self.layers.iter().enumerate() {
            for (j, b) in stage.iter().enumerate() {
                b.visit_params(&join(p, &format!("layer{}.{}", i + 1, j)), f);
            }
        }
        self.fc.visit_params(&join(p, "fc"), f);
    }
    fn visit_buffers(&self, p: &str, f: &mut dyn FnMut(&str, &Mutex<Tensor>)) {
        self.bn1.visit_buffers(&join(p, "bn1"), f);
        for (i, stage) in self.layers.iter().enumerate() {
            for (j, b) in stage.iter().enumerate() {
                b.visit_buffers(&join(p, &format!("layer{}.{}", i + 1, j)), f);
            }
        }
    }
    fn set_training(&self, t: bool) {
        self.bn1.set_training(t);
        for stage in &self.layers {
            for b in stage {
                b.set_training(t);
            }
        }
        if t {
            *self.stem.lock().unwrap() = None;
        }
    }
    fn prepare_inference(&self) {
        self.set_training(false);
        *self.stem.lock().unwrap() = Some(Arc::new(FusedConv::new(&self.conv1, Some(&self.bn1), Act::Relu)));
        for stage in &self.layers {
            for b in stage {
                b.prepare_inference();
            }
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Small VGG-style CNN: `[conv3x3-BN-ReLU] x2 -> maxpool` twice, then a classifier.
/// Matches `bench/models.py::SimpleCNN`.
pub fn simple_cnn(in_ch: usize, classes: usize, spatial: usize) -> Sequential {
    let s = spatial / 4;
    crate::seq![
        Conv2d(in_ch, 32, 3, 1, 1),
        BatchNorm2d(32),
        ReLU(),
        Conv2d(32, 32, 3, 1, 1),
        BatchNorm2d(32),
        ReLU(),
        MaxPool2d(2, 2, 0),
        Conv2d(32, 64, 3, 1, 1),
        BatchNorm2d(64),
        ReLU(),
        Conv2d(64, 64, 3, 1, 1),
        BatchNorm2d(64),
        ReLU(),
        MaxPool2d(2, 2, 0),
        Flatten,
        Linear::new(64 * s * s, 128),
        ReLU(),
        Linear::new(128, classes),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    fn randomize_bn(m: &dyn Module, seed: u64) {
        let mut rng = Rng::new(seed);
        m.visit_buffers("", &mut |n, b| {
            let mut t = b.lock().unwrap();
            let c = t.numel();
            *t = if n.ends_with("running_var") { Tensor::rand_uniform([c], 0.5, 2.0, &mut rng) } else { Tensor::randn([c], &mut rng) };
        });
        m.visit_params("", &mut |n, p| {
            if n.contains("bn") || n.contains("downsample.1") {
                let c = p.value().numel();
                p.set_value(Tensor::rand_uniform([c], 0.5, 1.5, &mut rng));
            }
        });
    }

    #[test]
    fn fused_inference_matches_eval_forward() {
        crate::tensor::rng::manual_seed(1);
        let m = ResNet::cifar(1, 10);
        randomize_bn(&m, 2);
        m.set_training(false);
        let x = Tensor::randn([2, 3, 16, 16], &mut Rng::new(3));
        let reference = crate::autograd::no_grad(|| m.forward(&Var::constant(x.clone())).value());
        m.prepare_inference();
        let fast = m.infer(&x);
        assert!(fast.allclose(&reference, 1e-4, 1e-4), "max diff {}", fast.max_abs_diff(&reference));

        let s = simple_cnn(3, 10, 16);
        randomize_bn(&s, 4);
        s.set_training(false);
        let reference = crate::autograd::no_grad(|| s.forward(&Var::constant(x.clone())).value());
        s.prepare_inference();
        let fast = s.infer(&x);
        assert!(fast.allclose(&reference, 1e-4, 1e-4), "max diff {}", fast.max_abs_diff(&reference));
    }

    /// Runs only where a CUDA GPU is present.
    #[test]
    fn cuda_inference_matches_cpu() {
        if crate::runtime::cuda::Gpu::get().is_err() {
            return;
        }
        let x = Tensor::randn([2, 3, 32, 32], &mut Rng::new(3));
        let m = ResNet::cifar(1, 10);
        randomize_bn(&m, 2);
        m.prepare_inference();
        let (cpu, gpu) = (m.infer(&x), m.infer_cuda(&x).unwrap());
        assert!(gpu.allclose(&cpu, 1e-4, 1e-4), "resnet max diff {}", gpu.max_abs_diff(&cpu));
        let s = simple_cnn(3, 10, 32);
        randomize_bn(&s, 4);
        s.prepare_inference();
        let (cpu, gpu) = (s.infer(&x), s.infer_cuda(&x).unwrap());
        assert!(gpu.allclose(&cpu, 1e-4, 1e-4), "simple_cnn max diff {}", gpu.max_abs_diff(&cpu));
    }

    #[test]
    fn names_match_torchvision() {
        let m = ResNet::resnet18(1000);
        let names: Vec<String> = super::super::state_dict(&m).into_iter().map(|(n, _)| n).collect();
        for want in ["conv1.weight", "bn1.running_var", "layer1.0.conv1.weight", "layer2.0.downsample.0.weight", "layer4.1.bn2.bias", "fc.weight", "fc.bias"] {
            assert!(names.iter().any(|n| n == want), "missing {want}");
        }
        assert_eq!(super::super::num_parameters(&m), 11_689_512); // torchvision resnet18
    }
}
