"""Export real-world CNN architectures (torchvision) to ONNX for the .vn quality/speed checks.

    python bench/zoo.py OUT_DIR [model ...]

For each model writes OUT_DIR/<name>.onnx and OUT_DIR/<name>.ref.vt holding the input, the
float32 PyTorch output and a float64 PyTorch output (the "true" answer both are measured
against). Weights are random but BatchNorm statistics are randomized too, so BN folding is
exercised like it is with trained weights. Needs torch, torchvision and onnx.
"""
import os
import sys
import warnings

import numpy as np
import torch
import torchvision.models as tvm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt import write_vt  # noqa: E402

warnings.filterwarnings("ignore")

ZOO = {
    "resnet18": (tvm.resnet18, 224),
    "resnet50": (tvm.resnet50, 224),
    "mobilenet_v2": (tvm.mobilenet_v2, 224),
    "mobilenet_v3_small": (tvm.mobilenet_v3_small, 224),
    "mobilenet_v3_large": (tvm.mobilenet_v3_large, 224),
    "efficientnet_b0": (tvm.efficientnet_b0, 224),
    "squeezenet1_1": (tvm.squeezenet1_1, 224),
    "densenet121": (tvm.densenet121, 224),
    "regnet_y_400mf": (tvm.regnet_y_400mf, 224),
    "mnasnet1_0": (tvm.mnasnet1_0, 224),
    "vgg11_bn": (tvm.vgg11_bn, 224),
    "alexnet": (tvm.alexnet, 224),
}


def randomize_bn(m, g):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            c = mod.num_features
            mod.running_mean.copy_(torch.randn(c, generator=g) * 0.5)
            mod.running_var.copy_(torch.rand(c, generator=g) * 1.5 + 0.5)
            mod.weight.data.copy_(torch.rand(c, generator=g) + 0.5)
            mod.bias.data.copy_(torch.randn(c, generator=g) * 0.2)


def main():
    out = sys.argv[1]
    names = sys.argv[2:] or list(ZOO)
    os.makedirs(out, exist_ok=True)
    for name in names:
        ctor, s = ZOO[name]
        g = torch.Generator().manual_seed(0)
        torch.manual_seed(0)
        m = ctor().eval()
        with torch.no_grad():
            randomize_bn(m, g)
        x = torch.randn(1, 3, s, s, generator=g)
        with torch.no_grad():
            y32 = m(x)
            y64 = m.double()(x.double()).float()
        m = m.float()
        torch.onnx.export(m, x, os.path.join(out, name + ".onnx"), dynamo=False, opset_version=17,
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "n"}, "output": {0: "n"}})
        write_vt(os.path.join(out, name + ".ref.vt"), {"input": x, "torch32": y32, "torch64": y64})
        print(name, "ok", flush=True)


if __name__ == "__main__":
    main()
