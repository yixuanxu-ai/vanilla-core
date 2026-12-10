//! Train a small ResNet on a toy task, then run fused inference and save the weights.
//!
//!     cargo run --release --example quickstart

use vanilla_core::autograd::functions as F;
use vanilla_core::nn::{self, models::ResNet, Module};
use vanilla_core::optim::{Optimizer, Sgd};
use vanilla_core::{rng::Rng, Tensor, Var};

fn main() -> std::io::Result<()> {
    let mut rng = Rng::new(0);
    let model = ResNet::cifar(1, 2); // ResNet-8 for 16x16 RGB images, 2 classes
    println!("parameters: {}", nn::num_parameters(&model));

    // Toy task: is the image brighter on the left or on the right half?
    let batch = 32;
    let make_batch = |rng: &mut Rng| {
        let mut x = Tensor::randn([batch, 3, 16, 16], rng);
        let labels: Vec<usize> = (0..batch).map(|_| rng.below(2) as usize).collect();
        let d = x.data_mut();
        for (b, &label) in labels.iter().enumerate() {
            for c in 0..3 {
                for y in 0..16 {
                    for xx in 0..16 {
                        let right_half = xx >= 8;
                        if right_half == (label == 1) {
                            d[((b * 3 + c) * 16 + y) * 16 + xx] += 0.15;
                        }
                    }
                }
            }
        }
        (x, labels)
    };

    let mut opt = Sgd::new(nn::parameters(&model), 0.05, 0.9, 5e-4, false);
    model.set_training(true);
    for step in 1..=60 {
        let (x, labels) = make_batch(&mut rng);
        let loss = F::cross_entropy(&model.forward(&Var::constant(x)), &labels, 0.0);
        opt.zero_grad();
        loss.backward();
        opt.step();
        if step % 10 == 0 {
            println!("step {step:3}  loss {:.4}", loss.item());
        }
    }

    // Inference: fold BatchNorm into the convs, prepack weights, fuse residual + ReLU.
    model.set_training(false);
    model.prepare_inference();
    let (x, labels) = make_batch(&mut rng);
    let logits = model.infer(&x);
    let predictions = vanilla_core::ops::reduce::argmax_last(&logits);
    let correct = predictions.iter().zip(&labels).filter(|(p, l)| p == l).count();
    println!("held-out accuracy: {correct}/{batch}");

    // PyTorch-compatible parameter names (conv1.weight, layer1.0.bn1.running_mean, ...).
    let path = std::env::temp_dir().join("quickstart_resnet8.vt");
    vanilla_core::io::save(&path, &nn::state_dict(&model))?;
    println!("saved weights to {}", path.display());
    Ok(())
}
