"""PyTorch twins of vanilla-core's reference models (identical structure and parameter names)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, 0, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        sc = x if self.downsample is None else self.downsample(x)
        return F.relu(h + sc)


class ResNet(nn.Module):
    def __init__(self, stem_k, stem_s, stem_c, maxpool, widths, blocks, classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, stem_c, stem_k, stem_s, stem_k // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_c)
        self.maxpool = nn.MaxPool2d(3, 2, 1) if maxpool else None
        cin = stem_c
        for i, (w, n) in enumerate(zip(widths, blocks)):
            stage = []
            for b in range(n):
                stage.append(BasicBlock(cin, w, 2 if (b == 0 and i > 0) else 1))
                cin = w
            setattr(self, f"layer{i + 1}", nn.Sequential(*stage))
        self.n_stages = len(widths)
        self.fc = nn.Linear(cin, classes)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        if self.maxpool is not None:
            h = self.maxpool(h)
        for i in range(self.n_stages):
            h = getattr(self, f"layer{i + 1}")(h)
        h = torch.flatten(F.adaptive_avg_pool2d(h, 1), 1)
        return self.fc(h)


def resnet18(classes=1000):
    return ResNet(7, 2, 64, True, [64, 128, 256, 512], [2, 2, 2, 2], classes)


def resnet_cifar(n=3, classes=10):
    return ResNet(3, 1, 16, False, [16, 32, 64], [n, n, n], classes)


def simple_cnn(in_ch=3, classes=10, spatial=32):
    s = spatial // 4
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(64 * s * s, 128), nn.ReLU(),
        nn.Linear(128, classes),
    )


def randomize_bn(model, seed=0):
    """Give BN layers non-trivial statistics/affine params so inference tests are meaningful."""
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            c = m.num_features
            m.running_mean.copy_(torch.randn(c, generator=g) * 0.1)
            m.running_var.copy_(torch.rand(c, generator=g) * 0.5 + 0.75)
            m.weight.data.copy_(torch.rand(c, generator=g) * 0.5 + 0.75)
            m.bias.data.copy_(torch.randn(c, generator=g) * 0.1)


def state(model):
    return {k: v for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked")}
