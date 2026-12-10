"""Generate PyTorch reference results for vanilla-core's cross-check (`cargo run --release --example xcheck -- <dir>`).

Every case stores inputs, weights and PyTorch's outputs/gradients in a .vt file.
Usage:  python bench/xcheck.py <out_dir>
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import randomize_bn, resnet18, resnet_cifar, simple_cnn, state  # noqa: E402
from vt import write_vt  # noqa: E402

torch.manual_seed(0)
torch.use_deterministic_algorithms(False)
out = sys.argv[1] if len(sys.argv) > 1 else "bench/out/xcheck"
os.makedirs(out, exist_ok=True)

# ---- convolutions: (input dims, weight dims, stride, padding, dilation, groups) ----
convs = [
    ([4, 3, 32, 32], [16, 3, 3, 3], 1, 1, 1, 1),
    ([2, 3, 64, 64], [64, 3, 7, 7], 2, 3, 1, 1),
    ([2, 64, 28, 28], [64, 64, 3, 3], 1, 1, 1, 1),
    ([2, 64, 28, 28], [128, 64, 3, 3], 2, 1, 1, 1),
    ([2, 64, 28, 28], [128, 64, 1, 1], 2, 0, 1, 1),
    ([2, 128, 14, 14], [256, 128, 1, 1], 1, 0, 1, 1),
    ([2, 32, 20, 20], [32, 1, 3, 3], 1, 1, 1, 32),
    ([2, 32, 20, 20], [32, 1, 3, 3], 2, 1, 1, 32),
    ([2, 32, 16, 16], [64, 8, 3, 3], 1, 1, 1, 4),
    ([2, 16, 17, 17], [16, 16, 3, 3], 1, 2, 2, 1),
    ([4, 16, 200], [32, 16, 5], 1, 2, 1, 1),
    ([2, 8, 12, 12, 12], [16, 8, 3, 3, 3], 1, 1, 1, 1),
]
for i, (xd, wd, s, p, d, g) in enumerate(convs):
    x = torch.randn(xd, requires_grad=True)
    w = (torch.randn(wd) / (wd[1] * (wd[2] ** (len(wd) - 2))) ** 0.5).requires_grad_()
    b = torch.randn(wd[0], requires_grad=True)
    conv = {3: F.conv1d, 4: F.conv2d, 5: F.conv3d}[len(xd)]
    y = conv(x, w, b, s, p, d, g)
    dy = torch.randn_like(y)
    y.backward(dy)
    write_vt(f"{out}/conv_{i:02d}.vt", {
        "cfg": torch.tensor([len(xd) - 2, s, p, d, g], dtype=torch.float32),
        "x": x, "w": w, "b": b, "dy": dy, "y": y, "dx": x.grad, "dw": w.grad, "db": b.grad,
    })

# ---- pooling: (kind, dims, k, s, p, ceil) ----
pools = [("max", [2, 8, 33, 33], 3, 2, 1, False), ("max", [2, 8, 32, 32], 2, 2, 0, False),
         ("avg", [2, 8, 15, 15], 3, 2, 1, True), ("max", [2, 4, 9, 9, 9], 3, 2, 1, False)]
for i, (kind, xd, k, s, p, ceil) in enumerate(pools):
    x = torch.randn(xd, requires_grad=True)
    nd = len(xd) - 2
    fn = {("max", 2): F.max_pool2d, ("max", 3): F.max_pool3d, ("avg", 2): F.avg_pool2d}[(kind, nd)]
    y = fn(x, k, s, p, ceil_mode=ceil)
    dy = torch.randn_like(y)
    y.backward(dy)
    write_vt(f"{out}/pool_{i:02d}.vt", {
        "cfg": torch.tensor([0 if kind == "max" else 1, nd, k, s, p, int(ceil)], dtype=torch.float32),
        "x": x, "dy": dy, "y": y, "dx": x.grad,
    })

# ---- one SGD training step of a ResNet-20 and the SimpleCNN (train-mode BN) ----
def train_case(name, model, x, t, lr=0.1, momentum=0.9, wd=5e-4):
    model.train()
    sd = state(model)
    init = {k: v.clone() for k, v in sd.items()}
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    logits = model(x)
    loss = F.cross_entropy(logits, t)
    opt.zero_grad()
    loss.backward()
    grads = {f"grad.{n}": p.grad for n, p in model.named_parameters()}
    opt.step()
    after = {f"after.{k}": v for k, v in state(model).items()}
    write_vt(f"{out}/{name}.vt", {**init, "x": x, "targets": t.float(), "logits": logits, "loss": loss.reshape(1), **grads, **after})

train_case("train_resnet20", resnet_cifar(3, 10), torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,)))
train_case("train_simplecnn", simple_cnn(3, 10, 32), torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,)))

# ---- eval-mode inference ----
for name, model, xshape in [("infer_resnet18", resnet18(1000), [2, 3, 224, 224]), ("infer_resnet20", resnet_cifar(3, 10), [8, 3, 32, 32])]:
    randomize_bn(model, 1)
    model.eval()
    x = torch.randn(xshape)
    with torch.no_grad():
        y = model(x)
    write_vt(f"{out}/{name}.vt", {**state(model), "x": x, "logits": y})

print("wrote cross-check cases to", out)
