"""Real-world accuracy data: pretrained torchvision models and real labelled photos.

    python bench/real.py IMAGENETTE_VAL_DIR OUT_DIR [N]

Imagenette (https://github.com/fastai/imagenette) is a 10-class subset of ImageNet, so a
pretrained ImageNet classifier is scored on it with no retraining: its prediction counts as
correct when it is the ImageNet class of the photo's folder. Writes, to OUT_DIR:

  images.vt          "input" [N, 3, 224, 224] (ImageNet preprocessing), "label" [N]
  MODEL.onnx         pretrained model (eval mode, opset 17)
  MODEL.torch.vt     "logits" [N, 1000]: PyTorch float32 outputs for the same images

    python bench/real.py --calib IMAGENETTE_TRAIN_DIR OUT_DIR [N]

writes OUT_DIR/calib.vt: N (default 128) *training* photos, preprocessed the same way, for
calibrated quantization (`vn quantize ... --calib`), so no evaluation image is ever seen.

Downloads pretrained weights from download.pytorch.org on first use.
"""

import os
import random
import sys

import torch
import torchvision.models as tvm
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt import write_vt  # noqa: E402

# Imagenette folder (WordNet id) -> ImageNet-1k class index
CLASSES = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
    "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701,
}
MODELS = ["resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0", "regnet_y_400mf"]


def load(src, n, seed):
    files = sorted((os.path.join(src, w, f), c) for w, c in CLASSES.items() for f in os.listdir(os.path.join(src, w)))
    random.Random(seed).shuffle(files)
    files = files[:n]
    tf = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224), T.ToDtype(torch.float32, scale=True),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return torch.stack([tf(read_image(f, ImageReadMode.RGB)) for f, _ in files]), torch.tensor([float(c) for _, c in files])


def main():
    if sys.argv[1] == "--calib":
        x, _ = load(sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 else 128, 7)
        write_vt(os.path.join(sys.argv[3], "calib.vt"), {"input": x})
        return
    src, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    os.makedirs(out, exist_ok=True)
    x, y = load(src, n, 0)
    write_vt(os.path.join(out, "images.vt"), {"input": x, "label": y})
    torch.set_num_threads(os.cpu_count())
    for name in MODELS:
        m = getattr(tvm, name)(weights="DEFAULT").eval()
        with torch.no_grad():
            logits = torch.cat([m(x[i:i + 50]) for i in range(0, n, 50)])
        acc = (logits.argmax(1) == y.long()).float().mean().item()
        print(f"{name}: torch fp32 top-1 {acc * 100:.1f}% on {n} images")
        torch.onnx.export(m, x[:1], os.path.join(out, f"{name}.onnx"), opset_version=17, dynamo=False,
                          input_names=["input"], output_names=["logits"], dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}})
        write_vt(os.path.join(out, f"{name}.torch.vt"), {"logits": logits})


if __name__ == "__main__":
    main()
