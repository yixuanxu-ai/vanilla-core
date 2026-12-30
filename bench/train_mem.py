# Peak memory of training in PyTorch: the models of examples/train_mem.rs (same layers, same sizes), a few steps on
# random data, the process's peak resident memory after them.
# usage: python bench/train_mem.py MODEL SIZE BATCH OPT [--ckpt] [--steps N] [--threads T]
#   MODEL mlp (784 -> SIZE x3 -> 10) | wrn (CIFAR ResNet-20, widths x SIZE); OPT sgd | adam | adamw | adafactor (Adam/AdamW single-tensor: the foreach path dies on AVX-only CPUs)
import argparse, json, resource, statistics, sys, time
import torch, torch.nn as nn, torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("size", type=int); ap.add_argument("batch", type=int); ap.add_argument("opt")
ap.add_argument("--ckpt", action="store_true"); ap.add_argument("--steps", type=int, default=3); ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)

class Block(nn.Module):
    def __init__(s, cin, cout, stride):
        super().__init__()
        s.c1, s.b1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)
        s.c2, s.b2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout)
        s.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, 0, bias=False), nn.BatchNorm2d(cout)) if stride != 1 or cin != cout else None
    def forward(s, x):
        h = s.b2(s.c2(Fn.relu(s.b1(s.c1(x)))))
        return Fn.relu(h + (s.down(x) if s.down is not None else x))

class WRN(nn.Module):
    def __init__(s, n, k, classes=10):
        super().__init__()
        s.c1, s.b1 = nn.Conv2d(3, 16 * k, 3, 1, 1, bias=False), nn.BatchNorm2d(16 * k)
        blocks, cin = [], 16 * k
        for i, w in enumerate([16 * k, 32 * k, 64 * k]):
            for b in range(n):
                blocks.append(Block(cin, w, 2 if b == 0 and i > 0 else 1)); cin = w
        s.blocks, s.fc = nn.ModuleList(blocks), nn.Linear(cin, classes)
    def forward(s, x):
        h = Fn.relu(s.b1(s.c1(x)))
        for b in s.blocks:
            h = checkpoint(b, h, use_reentrant=False) if a.ckpt else b(h)
        return s.fc(torch.flatten(Fn.adaptive_avg_pool2d(h, 1), 1))

if a.model == "mlp":
    m = nn.Sequential(nn.Linear(784, a.size), nn.ReLU(), nn.Linear(a.size, a.size), nn.ReLU(), nn.Linear(a.size, a.size), nn.ReLU(), nn.Linear(a.size, 10))
    x = torch.randn(a.batch, 784)
else:
    m = WRN(3, a.size)
    x = torch.randn(a.batch, 3, 32, 32)
y = torch.tensor([(i * 7 + 3) % 10 for i in range(a.batch)])
ps = list(m.parameters())
opt = {"sgd": lambda: torch.optim.SGD(ps, lr=0.01, momentum=0.9), "adam": lambda: torch.optim.Adam(ps, lr=1e-3, foreach=False), "adamw": lambda: torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-2, foreach=False), "adafactor": lambda: torch.optim.Adafactor(ps, lr=1e-2)}[a.opt]()
times = []
for _ in range(a.steps):
    t = time.perf_counter()
    loss = Fn.cross_entropy(m(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    times.append((time.perf_counter() - t) * 1e3)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
print(json.dumps({"framework": f"pytorch {torch.__version__}", "model": a.model, "size": a.size, "batch": a.batch, "opt": a.opt, "ckpt": a.ckpt, "params": sum(p.numel() for p in ps), "peak_mb": round(peak, 1), "step_ms": round(statistics.median(times), 1), "loss": round(loss.item(), 4)}))
