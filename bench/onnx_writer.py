"""A minimal ONNX model writer: hand-rolled protobuf encoding, no `onnx` package needed.

Supports what the benchmarks use: float tensors, int/ints/float attributes, opset 17.
Also converts the PyTorch twin models in models.py (Conv/BN/ReLU/MaxPool/Add/GAP/Gemm) to ONNX.
"""
import struct

import numpy as np


# ---------------------------------------------------------------- protobuf wire format
def _varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint((field << 3) | wire)


def f_int(field, v):
    return _key(field, 0) + _varint(int(v))


def f_bytes(field, b):
    if isinstance(b, str):
        b = b.encode()
    return _key(field, 2) + _varint(len(b)) + b


def f_float(field, v):
    return _key(field, 5) + struct.pack("<f", v)


# ---------------------------------------------------------------- ONNX messages
FLOAT = 1


def tensor_proto(name, arr):
    arr = np.ascontiguousarray(arr, dtype="<f4")
    b = b"".join(f_int(1, d) for d in arr.shape)  # dims
    b += f_int(2, FLOAT) + f_bytes(8, name) + f_bytes(9, arr.tobytes())  # data_type, name, raw_data
    return b


def attr(name, v):
    b = f_bytes(1, name)
    if isinstance(v, float):
        return b + f_float(2, v) + f_int(20, 1)
    if isinstance(v, int):
        return b + f_int(3, v) + f_int(20, 2)
    if isinstance(v, (list, tuple)):
        return b + b"".join(f_int(8, x) for x in v) + f_int(20, 7)
    raise TypeError(v)


def node(op, inputs, outputs, name="", **attrs):
    b = b"".join(f_bytes(1, i) for i in inputs) + b"".join(f_bytes(2, o) for o in outputs)
    b += f_bytes(3, name or outputs[0]) + f_bytes(4, op)
    b += b"".join(f_bytes(5, attr(k, v)) for k, v in attrs.items())
    return b


def value_info(name, shape):
    dims = b"".join(f_bytes(1, f_int(1, d) if isinstance(d, int) else f_bytes(2, d)) for d in shape)
    tensor_type = f_int(1, FLOAT) + f_bytes(2, dims)
    return f_bytes(1, name) + f_bytes(2, f_bytes(1, tensor_type))


class Graph:
    def __init__(self):
        self.nodes, self.inits, self.inputs, self.outputs = [], [], [], []
        self.n = 0

    def tmp(self, prefix="t"):
        self.n += 1
        return f"{prefix}{self.n}"

    def init(self, arr, prefix="w"):
        name = self.tmp(prefix)
        self.inits.append(tensor_proto(name, arr))
        return name

    def add(self, op, inputs, **attrs):
        out = self.tmp(op.lower())
        self.nodes.append(node(op, inputs, [out], **attrs))
        return out

    def serialize(self, name="vanilla_bench"):
        g = b"".join(f_bytes(1, n) for n in self.nodes) + f_bytes(2, name)
        g += b"".join(f_bytes(5, t) for t in self.inits)
        g += b"".join(f_bytes(11, v) for v in self.inputs) + b"".join(f_bytes(12, v) for v in self.outputs)
        opset = f_bytes(1, "") + f_int(2, 17)
        return f_int(1, 8) + f_bytes(2, "vanilla-core-bench") + f_bytes(7, g) + f_bytes(8, opset)


def single_op_model(op, input_shapes, output_name="y", initializers=(), **attrs):
    """One node; `input_shapes` are fed at run time (names x0, x1, ...); initializers appended as inputs."""
    g = Graph()
    names = []
    for i, s in enumerate(input_shapes):
        names.append(f"x{i}")
        g.inputs.append(value_info(f"x{i}", s))
    for arr in initializers:
        names.append(g.init(arr))
    g.nodes.append(node(op, names, [output_name], **attrs))
    g.outputs.append(value_info(output_name, ["?"]))
    return g.serialize()


# ---------------------------------------------------------------- torch twin -> ONNX
def _np(t):
    return t.detach().cpu().float().numpy()


def _conv(g, x, conv):
    ins = [x, g.init(_np(conv.weight))]
    if conv.bias is not None:
        ins.append(g.init(_np(conv.bias)))
    k = list(conv.kernel_size)
    p = list(conv.padding)
    return g.add("Conv", ins, kernel_shape=k, strides=list(conv.stride), pads=p + p, dilations=list(conv.dilation), group=conv.groups)


def _bn(g, x, bn):
    return g.add("BatchNormalization", [x, g.init(_np(bn.weight)), g.init(_np(bn.bias)), g.init(_np(bn.running_mean)), g.init(_np(bn.running_var))], epsilon=float(bn.eps))


def _block(g, x, blk):
    h = g.add("Relu", [_bn(g, _conv(g, x, blk.conv1), blk.bn1)])
    h = _bn(g, _conv(g, h, blk.conv2), blk.bn2)
    sc = x if blk.downsample is None else _bn(g, _conv(g, x, blk.downsample[0]), blk.downsample[1])
    return g.add("Relu", [g.add("Add", [h, sc])])


def model_to_onnx(model, input_shape):
    """Convert models.ResNet or the SimpleCNN nn.Sequential (eval mode) to ONNX bytes."""
    import torch.nn as nn

    from models import ResNet

    g = Graph()
    g.inputs.append(value_info("input", input_shape))
    x = "input"
    if isinstance(model, ResNet):
        x = g.add("Relu", [_bn(g, _conv(g, x, model.conv1), model.bn1)])
        if model.maxpool is not None:
            x = g.add("MaxPool", [x], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
        for i in range(model.n_stages):
            for blk in getattr(model, f"layer{i + 1}"):
                x = _block(g, x, blk)
        x = g.add("Flatten", [g.add("GlobalAveragePool", [x])], axis=1)
        x = g.add("Gemm", [x, g.init(_np(model.fc.weight)), g.init(_np(model.fc.bias))], transB=1)
    else:
        for m in model:
            if isinstance(m, nn.Conv2d):
                x = _conv(g, x, m)
            elif isinstance(m, nn.BatchNorm2d):
                x = _bn(g, x, m)
            elif isinstance(m, nn.ReLU):
                x = g.add("Relu", [x])
            elif isinstance(m, nn.MaxPool2d):
                k, s = m.kernel_size, m.stride
                x = g.add("MaxPool", [x], kernel_shape=[k, k], strides=[s, s], pads=[0, 0, 0, 0])
            elif isinstance(m, nn.Flatten):
                x = g.add("Flatten", [x], axis=1)
            elif isinstance(m, nn.Linear):
                x = g.add("Gemm", [x, g.init(_np(m.weight)), g.init(_np(m.bias))], transB=1)
            else:
                raise TypeError(type(m))
    g.nodes.append(node("Identity", [x], ["output"]))
    g.outputs.append(value_info("output", ["?"]))
    return g.serialize()
