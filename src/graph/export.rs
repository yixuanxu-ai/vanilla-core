//! Turn the engine's own `nn` models into [`Graph`]s (and from there `.vn` files).
//!
//! Weights are exported unfolded (Conv, then BatchNorm with its running statistics), exactly
//! as trained; the runtime does the folding when it loads the model.

use super::{Graph, Node, Op};
use crate::kernels::activation::Activation;
use crate::nn::layers::*;
use crate::nn::models::{BasicBlock, ResNet};
use crate::nn::Module;
use crate::tensor::Tensor;

struct B {
    g: Graph,
    n: usize,
}

impl B {
    fn fresh(&mut self, what: &str) -> String {
        self.n += 1;
        format!("{what}_{}", self.n)
    }
    fn node(&mut self, name: &str, op: Op, inputs: Vec<String>) -> String {
        let out = self.fresh(op.name());
        self.g.nodes.push(Node { name: name.to_string(), op, inputs, outputs: vec![out.clone()] });
        out
    }
    fn weight(&mut self, name: String, t: Tensor) -> String {
        self.g.weights.push((name.clone(), t));
        name
    }

    fn conv(&mut self, prefix: &str, c: &Conv, x: String) -> String {
        let w = c.weight.value();
        let nd = w.ndim() - 2;
        let p = &c.params;
        let sp = |a: [usize; 3]| a[3 - nd..].to_vec();
        let mut pads = sp(p.padding);
        pads.extend(sp(p.padding));
        let wn = self.weight(format!("{prefix}.weight"), w);
        let bn = match &c.bias {
            Some(b) => self.weight(format!("{prefix}.bias"), b.value()),
            None => String::new(),
        };
        self.node(prefix, Op::Conv { strides: sp(p.stride), pads, dilations: sp(p.dilation), groups: p.groups, act: super::Act::None }, vec![x, wn, bn])
    }

    fn bn(&mut self, prefix: &str, b: &BatchNorm, x: String) -> String {
        let c = b.running_mean.lock().unwrap().numel();
        let g = b.weight.as_ref().map(|v| v.value()).unwrap_or_else(|| Tensor::ones([c]));
        let be = b.bias.as_ref().map(|v| v.value()).unwrap_or_else(|| Tensor::zeros([c]));
        let ins = vec![
            x,
            self.weight(format!("{prefix}.weight"), g),
            self.weight(format!("{prefix}.bias"), be),
            self.weight(format!("{prefix}.running_mean"), b.running_mean.lock().unwrap().clone()),
            self.weight(format!("{prefix}.running_var"), b.running_var.lock().unwrap().clone()),
        ];
        let y = self.node(prefix, Op::BatchNorm { eps: b.eps }, ins);
        if b.fused_relu {
            self.node(&format!("{prefix}.relu"), Op::Relu, vec![y])
        } else {
            y
        }
    }

    fn block(&mut self, prefix: &str, b: &BasicBlock, x: String) -> Result<String, String> {
        let h = self.conv(&format!("{prefix}.conv1"), &b.conv1, x.clone());
        let h = self.bn(&format!("{prefix}.bn1"), &b.bn1, h);
        let h = self.node(&format!("{prefix}.relu1"), Op::Relu, vec![h]);
        let h = self.conv(&format!("{prefix}.conv2"), &b.conv2, h);
        let h = self.bn(&format!("{prefix}.bn2"), &b.bn2, h);
        let sc = match &b.downsample {
            Some((c, bn)) => {
                let s = self.conv(&format!("{prefix}.downsample.0"), c, x);
                self.bn(&format!("{prefix}.downsample.1"), bn, s)
            }
            None => x,
        };
        let y = self.node(&format!("{prefix}.add"), Op::Add, vec![h, sc]);
        Ok(self.node(&format!("{prefix}.relu2"), Op::Relu, vec![y]))
    }

    fn module(&mut self, prefix: &str, m: &dyn Module, x: String) -> Result<String, String> {
        let a = m.as_any();
        let pool = |p: &crate::kernels::PoolParams| {
            let nd = 3 - p.kernel.iter().take_while(|&&k| k == 1).count().min(2);
            let nd = nd.max(1);
            let sp = |v: [usize; 3]| v[3 - nd..].to_vec();
            let mut pads = sp(p.padding);
            pads.extend(sp(p.padding));
            (sp(p.kernel), sp(p.stride), pads)
        };
        if let Some(c) = a.downcast_ref::<Conv>() {
            return Ok(self.conv(prefix, c, x));
        }
        if let Some(b) = a.downcast_ref::<BatchNorm>() {
            return Ok(self.bn(prefix, b, x));
        }
        if let Some(l) = a.downcast_ref::<Linear>() {
            let wn = self.weight(format!("{prefix}.weight"), l.weight.value());
            let bn = match &l.bias {
                Some(b) => self.weight(format!("{prefix}.bias"), b.value()),
                None => String::new(),
            };
            return Ok(self.node(prefix, Op::Gemm { alpha: 1.0, beta: 1.0, trans_a: false, trans_b: true }, vec![x, wn, bn]));
        }
        if let Some(Act_(act)) = a.downcast_ref::<Act_>() {
            let op = match *act {
                Activation::Relu => Op::Relu,
                Activation::Relu6 => Op::Clip { min: 0.0, max: 6.0 },
                Activation::LeakyRelu(s) => Op::LeakyRelu { alpha: s },
                Activation::Sigmoid => Op::Sigmoid,
                Activation::Tanh => Op::Tanh,
                Activation::Gelu => Op::Gelu,
                Activation::Silu => Op::Silu,
            };
            return Ok(self.node(prefix, op, vec![x]));
        }
        if let Some(MaxPool(p)) = a.downcast_ref::<MaxPool>() {
            let (kernel, strides, pads) = pool(p);
            return Ok(self.node(prefix, Op::MaxPool { kernel, strides, pads, ceil: p.ceil_mode }, vec![x]));
        }
        if let Some(AvgPool(p)) = a.downcast_ref::<AvgPool>() {
            let (kernel, strides, pads) = pool(p);
            return Ok(self.node(prefix, Op::AvgPool { kernel, strides, pads, ceil: p.ceil_mode, count_include_pad: p.count_include_pad }, vec![x]));
        }
        if a.downcast_ref::<GlobalAvgPool>().is_some() {
            return Ok(self.node(prefix, Op::GlobalAvgPool, vec![x]));
        }
        if a.downcast_ref::<Flatten>().is_some() {
            return Ok(self.node(prefix, Op::Flatten { axis: 1 }, vec![x]));
        }
        if a.downcast_ref::<Dropout>().is_some() || a.downcast_ref::<Identity>().is_some() {
            return Ok(x);
        }
        if let Some(s) = a.downcast_ref::<Sequential>() {
            let mut h = x;
            for (i, l) in s.layers.iter().enumerate() {
                h = self.module(&crate::nn::join(prefix, &i.to_string()), l.as_ref(), h)?;
            }
            return Ok(h);
        }
        if let Some(b) = a.downcast_ref::<BasicBlock>() {
            return self.block(prefix, b, x);
        }
        if let Some(r) = a.downcast_ref::<ResNet>() {
            let mut h = self.conv(&crate::nn::join(prefix, "conv1"), &r.conv1, x);
            h = self.bn(&crate::nn::join(prefix, "bn1"), &r.bn1, h);
            h = self.node(&crate::nn::join(prefix, "relu"), Op::Relu, vec![h]);
            if let Some(mp) = &r.maxpool {
                h = self.module(&crate::nn::join(prefix, "maxpool"), mp, h)?;
            }
            for (i, stage) in r.layers.iter().enumerate() {
                for (j, b) in stage.iter().enumerate() {
                    h = self.block(&crate::nn::join(prefix, &format!("layer{}.{j}", i + 1)), b, h)?;
                }
            }
            h = self.node(&crate::nn::join(prefix, "avgpool"), Op::GlobalAvgPool, vec![h]);
            h = self.node(&crate::nn::join(prefix, "flatten"), Op::Flatten { axis: 1 }, vec![h]);
            return self.module(&crate::nn::join(prefix, "fc"), &r.fc, h);
        }
        Err(format!("{prefix}: this module type cannot be exported yet"))
    }
}

/// Export a model (in eval mode) with one input of shape `input` (-1 for any size).
pub fn export(m: &dyn Module, input: &[i64]) -> Result<Graph, String> {
    let mut b = B { g: Graph::default(), n: 0 };
    b.g.inputs.push(("input".into(), input.to_vec()));
    b.g.meta.push(("producer".into(), format!("vanilla-core {}", env!("CARGO_PKG_VERSION"))));
    let y = b.module("", m, "input".into())?;
    // name the output
    let last = b.g.nodes.iter_mut().rev().find(|n| n.outputs[0] == y);
    let out = match last {
        Some(n) => {
            n.outputs[0] = "output".into();
            "output".to_string()
        }
        None => y,
    };
    b.g.outputs.push(out);
    Ok(b.g)
}
