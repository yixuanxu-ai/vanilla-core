"""Fine-tuning benchmark: pretrained ResNet-18 -> 10 Imagenette classes, PyTorch side.

    python bench/finetune.py prep IMAGENETTE_DIR OUT_DIR [train_n] [val_n] [size]
    python bench/finetune.py run OUT_DIR [threads] [batch] [epochs] [cpu|cuda|cuda-benchmark]

`prep` writes OUT_DIR/{train,val}.vt ("input", "label" 0..9) and OUT_DIR/init.vt (ImageNet
ResNet-18 weights with a freshly initialised 10-class head, seeded), shared with
`cargo run --release --example finetune`. `run` trains with exactly the same data order, init
and hyper-parameters (SGD momentum 0.9, lr 0.01, wd 1e-4, BN in train mode) and prints one
JSON line: median step time and validation accuracy after training.
"""

import json
import os
import random
import statistics
import sys
import time

import torch
import torchvision.models as tvm
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt import read_vt, write_vt  # noqa: E402

WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]


def images(root, n, size, seed):
    files = sorted((os.path.join(root, w, f), c) for c, w in enumerate(WNIDS) for f in os.listdir(os.path.join(root, w)))
    random.Random(seed).shuffle(files)
    tf = T.Compose([T.Resize(size, antialias=True), T.CenterCrop(size), T.ToDtype(torch.float32, scale=True),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    files = files[:n]
    return torch.stack([tf(read_image(f, ImageReadMode.RGB)) for f, _ in files]), torch.tensor([float(c) for _, c in files])


def prep(src, out, ntr, nva, size):
    os.makedirs(out, exist_ok=True)
    x, y = images(os.path.join(src, "train"), ntr, size, 1)
    write_vt(os.path.join(out, "train.vt"), {"input": x, "label": y})
    x, y = images(os.path.join(src, "val"), nva, size, 2)
    write_vt(os.path.join(out, "val.vt"), {"input": x, "label": y})
    m = tvm.resnet18(weights="DEFAULT")
    torch.manual_seed(0)
    m.fc = torch.nn.Linear(512, 10)
    sd = {k: v for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
    write_vt(os.path.join(out, "init.vt"), sd)


def run(out, threads, batch, epochs, device="cpu"):
    torch.set_num_threads(threads)
    dev = "cuda" if device.startswith("cuda") else "cpu"
    torch.backends.cudnn.benchmark = device == "cuda-benchmark"
    tr, va, init = read_vt(os.path.join(out, "train.vt")), read_vt(os.path.join(out, "val.vt")), read_vt(os.path.join(out, "init.vt"))
    m = tvm.resnet18(num_classes=10)
    m.load_state_dict(init, strict=False)
    m.to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    x, y = tr["input"].to(dev), tr["label"].long().to(dev)
    steps, losses = [], []
    m.train()
    for _ in range(epochs):
        for i in range(0, x.shape[0] - batch + 1, batch):
            t = time.perf_counter()
            loss = torch.nn.functional.cross_entropy(m(x[i:i + batch]), y[i:i + batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            lv = loss.item()  # waits for the step (on a GPU the work is otherwise still queued), as the vanilla side does
            steps.append(time.perf_counter() - t)
            losses.append(round(lv, 4))
    m.eval()
    with torch.no_grad():
        pred = torch.cat([m(va["input"][i:i + 50].to(dev)).argmax(1).cpu() for i in range(0, va["input"].shape[0], 50)])
    acc = (pred == va["label"].long()).float().mean().item() * 100
    print(json.dumps({"framework": "pytorch " + torch.__version__, "device": device, "threads": threads, "batch": batch, "steps": len(steps),
                      "median_step_ms": statistics.median(steps[1:]) * 1e3, "final_loss": loss.item(), "val_top1": acc, "losses": losses}))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        a = sys.argv[2:]
        prep(a[0], a[1], int(a[2]) if len(a) > 2 else 512, int(a[3]) if len(a) > 3 else 500, int(a[4]) if len(a) > 4 else 128)
    else:
        a = sys.argv[2:]
        run(a[0], int(a[1]) if len(a) > 1 else 1, int(a[2]) if len(a) > 2 else 16, int(a[3]) if len(a) > 3 else 1, a[4] if len(a) > 4 else "cpu")
