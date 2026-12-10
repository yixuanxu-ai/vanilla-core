"""Benchmark PyTorch / ONNX Runtime / TensorFlow on bench/workloads.txt (same methodology as examples/bench.rs).

python bench/run_py.py --fw torch|ort|tf --threads N [--workloads bench/workloads.txt] [--min-time 1.0] [--filter s]

Notes on equivalence:
* PyTorch runs eager mode (the way it is normally used) under torch.inference_mode() for inference.
* ONNX Runtime gets graph optimisation level ALL (BN folding, Conv+ReLU fusion, weight prepacking).
* TensorFlow runs inside tf.function (graph mode) in NHWC — TF's CPU convolutions only support
  channels-last, so this is its native, fastest layout. Workloads are otherwise identical.
* All frameworks: intra-op threads = N, inter-op threads = 1.
* --fw mps runs PyTorch on the Apple GPU (Metal Performance Shaders), as a reference point
  (vanilla-core has no GPU backend yet). Each timed call ends with torch.mps.synchronize().
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--fw", required=True, choices=["torch", "ort", "tf", "mps"])
ap.add_argument("--threads", type=int, required=True)
ap.add_argument("--workloads", default=os.path.join(HERE, "workloads.txt"))
ap.add_argument("--min-time", type=float, default=1.0)
ap.add_argument("--filter", default=None)
args = ap.parse_args()
T = args.threads

if args.fw == "tf":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(T)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import keras
    from keras import layers as L

import numpy as np
import torch

torch.set_num_threads(T)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from models import resnet18, resnet_cifar, simple_cnn  # noqa: E402

rng = np.random.default_rng(42)


def timeit(fn):
    t0 = time.perf_counter()
    w = 0
    while w < 2 or time.perf_counter() - t0 < 0.25:
        fn()
        w += 1
    v = []
    start = time.perf_counter()
    while (len(v) < 5 or time.perf_counter() - start < args.min_time) and len(v) < 500:
        t = time.perf_counter()
        fn()
        v.append((time.perf_counter() - t) * 1e3)
    v.sort()
    return v[len(v) // 2], v[0], len(v)


def randn(*shape):
    return rng.standard_normal(shape, dtype=np.float32)


def torch_model(name):
    return {"resnet18": (lambda: resnet18(1000), 224), "resnet20": (lambda: resnet_cifar(3, 10), 32), "simplecnn": (lambda: simple_cnn(3, 10, 32), 32)}[name]


# ------------------------------------------------------------------ TensorFlow model twins (NHWC)
def tf_conv(x, cout, k, s, p, use_bias=False):
    if p:
        x = L.ZeroPadding2D(p)(x)
    return L.Conv2D(cout, k, s, padding="valid", use_bias=use_bias)(x)


def tf_bn(x):
    return L.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)


def tf_resnet(stem_k, stem_s, stem_c, maxpool, widths, blocks, classes, hw):
    inp = keras.Input((hw, hw, 3))
    x = L.ReLU()(tf_bn(tf_conv(inp, stem_c, stem_k, stem_s, stem_k // 2)))
    if maxpool:
        x = L.MaxPooling2D(3, 2)(L.ZeroPadding2D(1)(x))  # zero pad is safe after ReLU (>= 0)
    cin = stem_c
    for i, (w, n) in enumerate(zip(widths, blocks)):
        for b in range(n):
            s = 2 if (b == 0 and i > 0) else 1
            h = L.ReLU()(tf_bn(tf_conv(x, w, 3, s, 1)))
            h = tf_bn(tf_conv(h, w, 3, 1, 1))
            sc = tf_bn(tf_conv(x, w, 1, s, 0)) if (s != 1 or cin != w) else x
            x = L.ReLU()(L.Add()([h, sc]))
            cin = w
    x = L.GlobalAveragePooling2D()(x)
    return keras.Model(inp, L.Dense(classes)(x))


def tf_simplecnn(hw=32, classes=10):
    inp = keras.Input((hw, hw, 3))
    x = inp
    for c in (32, 32, None, 64, 64, None):
        if c is None:
            x = L.MaxPooling2D(2, 2)(x)
        else:
            x = L.ReLU()(tf_bn(tf_conv(x, c, 3, 1, 1, use_bias=True)))
    x = L.Dense(128, activation="relu")(L.Flatten()(x))
    return keras.Model(inp, L.Dense(classes)(x))


def tf_model(name):
    if name == "resnet18":
        return tf_resnet(7, 2, 64, True, [64, 128, 256, 512], [2, 2, 2, 2], 1000, 224), 224
    if name == "resnet20":
        return tf_resnet(3, 1, 16, False, [16, 32, 64], [3, 3, 3], 10, 32), 32
    return tf_simplecnn(), 32


# ------------------------------------------------------------------ ORT helpers
def ort_session(model_bytes):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = T
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])


def run_mps(kind, name, f):
    dev = torch.device("mps")
    sync = torch.mps.synchronize

    def timed(fn):
        def g():
            fn()
            sync()
        return timeit(g)

    if kind == "gemm":
        m, n, k = int(f[2]), int(f[3]), int(f[4])
        ta, tb = torch.from_numpy(randn(m, k)).to(dev), torch.from_numpy(randn(k, n)).to(dev)
        return timed(lambda: torch.mm(ta, tb))
    if kind in ("conv", "convtr"):
        xd, wd = [int(v) for v in f[2].split(",")], [int(v) for v in f[3].split(",")]
        s, p, g = int(f[4]), int(f[5]), int(f[6])
        if len(xd) != 4:
            return None  # MPS: conv1d/conv3d coverage varies across versions; skip
        conv = torch.nn.functional.conv2d
        x, w, b = (torch.from_numpy(v).to(dev) for v in (randn(*xd), randn(*wd) * 0.1, randn(wd[0])))
        if kind == "conv":
            def fwd():
                with torch.inference_mode():
                    conv(x, w, b, s, p, 1, g)
            return timed(fwd)
        x, w, b = (v.requires_grad_() for v in (x, w, b))

        def step():
            y = conv(x, w, b, s, p, 1, g)
            y.backward(torch.ones_like(y))
        return timed(step)
    if kind == "pool":
        xd = [int(v) for v in f[2].split(",")]
        k, s, p = int(f[3]), int(f[4]), int(f[5])
        x = torch.from_numpy(randn(*xd)).to(dev)

        def fwd():
            with torch.inference_mode():
                torch.nn.functional.max_pool2d(x, k, s, p)
        return timed(fwd)
    batch = int(f[2])
    ctor, hw = torch_model(name)
    torch.manual_seed(0)
    if kind == "infer":
        m = ctor().eval().to(dev)
        x = torch.from_numpy(randn(batch, 3, hw, hw)).to(dev)

        def fwd():
            with torch.inference_mode():
                m(x)
        return timed(fwd)
    classes = 1000 if name == "resnet18" else 10
    m = ctor().train().to(dev)
    x, tt = torch.from_numpy(randn(batch, 3, hw, hw)).to(dev), torch.from_numpy(rng.integers(0, classes, batch)).to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

    def step():
        loss = torch.nn.functional.cross_entropy(m(x), tt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return timed(step)


def run_workload(kind, name, f):
    fw = args.fw
    if fw == "mps":
        return run_mps(kind, name, f)
    if kind == "gemm":
        m, n, k = int(f[2]), int(f[3]), int(f[4])
        a, b = randn(m, k), randn(k, n)
        if fw == "torch":
            ta, tb = torch.from_numpy(a), torch.from_numpy(b)
            return timeit(lambda: torch.mm(ta, tb))
        if fw == "ort":
            from onnx_writer import single_op_model

            s = ort_session(single_op_model("MatMul", [[m, k], [k, n]]))
            feeds = {"x0": a, "x1": b}
            return timeit(lambda: s.run(None, feeds))
        ta, tb = tf.constant(a), tf.constant(b)
        fn = tf.function(lambda: tf.matmul(ta, tb))
        return timeit(lambda: fn().numpy())

    if kind in ("conv", "convtr"):
        xd, wd = [int(v) for v in f[2].split(",")], [int(v) for v in f[3].split(",")]
        s, p, g = int(f[4]), int(f[5]), int(f[6])
        nd = len(xd) - 2
        x, w, b = randn(*xd), randn(*wd) * 0.1, randn(wd[0])
        if fw == "torch":
            conv = {1: torch.nn.functional.conv1d, 2: torch.nn.functional.conv2d, 3: torch.nn.functional.conv3d}[nd]
            if kind == "conv":
                tx, tw, tb = map(torch.from_numpy, (x, w, b))

                def fwd():
                    with torch.inference_mode():
                        conv(tx, tw, tb, s, p, 1, g)
                return timeit(fwd)
            tx, tw, tb = (torch.from_numpy(v).requires_grad_() for v in (x, w, b))
            dy = torch.randn_like(conv(tx, tw, tb, s, p, 1, g))

            def step():
                y = conv(tx, tw, tb, s, p, 1, g)
                y.backward(dy)
                tx.grad = tw.grad = tb.grad = None
            return timeit(step)
        if fw == "ort":
            if kind == "convtr":
                return None  # ORT is an inference engine
            from onnx_writer import single_op_model

            k = wd[2:]
            sess = ort_session(single_op_model("Conv", [xd], "y", [w, b], kernel_shape=k, strides=[s] * nd, pads=[p] * (2 * nd), group=g))
            feeds = {"x0": x}
            return timeit(lambda: sess.run(None, feeds))
        # TensorFlow, channels-last
        perm_x = [0] + list(range(2, 2 + nd)) + [1]
        xt = tf.constant(np.ascontiguousarray(x.transpose(perm_x)))
        k = wd[2:]
        bt = tf.constant(b)
        pads = [[0, 0]] + [[p, p]] * nd + [[0, 0]]
        # 'SAME' gives the same output size and FLOPs when p == k//2 and avoids a separate pad op
        same = all(p == kk // 2 for kk in k) and p > 0

        def padded(xx):
            if same or not p:
                return xx, ("SAME" if same else "VALID")
            return tf.pad(xx, pads), "VALID"
        if g == 1:
            wt = tf.Variable(np.ascontiguousarray(w.transpose(list(range(2, 2 + nd)) + [1, 0])))  # k..., cin, cout
            conv = {1: tf.nn.conv1d, 2: tf.nn.conv2d, 3: tf.nn.conv3d}[nd]

            def op(xx, bias=bt):
                xx, mode = padded(xx)
                strides = s if nd < 3 else [1] + [s] * 3 + [1]
                return tf.nn.bias_add(conv(xx, wt, strides, mode), bias)
        elif g == xd[1] == wd[0] and nd == 2:
            wt = tf.Variable(np.ascontiguousarray(w.transpose(2, 3, 0, 1)))  # kh, kw, c, 1

            def op(xx, bias=bt):
                xx, mode = padded(xx)
                return tf.nn.bias_add(tf.nn.depthwise_conv2d(xx, wt, [1, s, s, 1], mode), bias)
        else:
            return None
        if kind == "conv":
            fn = tf.function(lambda: op(xt))
            return timeit(lambda: fn().numpy())
        xv = tf.Variable(xt)
        dy = tf.constant(randn(*op(xt).shape))
        bv = tf.Variable(bt)

        @tf.function
        def step():
            with tf.GradientTape() as tape:
                y = op(xv, bv)
            return tape.gradient(y, [xv, wt, bv], output_gradients=dy)
        return timeit(lambda: [t.numpy() for t in step()])

    if kind == "pool":
        xd = [int(v) for v in f[2].split(",")]
        k, s, p = int(f[3]), int(f[4]), int(f[5])
        x = randn(*xd)
        if fw == "torch":
            tx = torch.from_numpy(x)

            def fwd():
                with torch.inference_mode():
                    torch.nn.functional.max_pool2d(tx, k, s, p)
            return timeit(fwd)
        if fw == "ort":
            from onnx_writer import single_op_model

            sess = ort_session(single_op_model("MaxPool", [xd], "y", kernel_shape=[k, k], strides=[s, s], pads=[p] * 4))
            return timeit(lambda: sess.run(None, {"x0": x}))
        xt = tf.constant(np.ascontiguousarray(x.transpose(0, 2, 3, 1)))
        fn = tf.function(lambda: tf.nn.max_pool2d(xt, k, s, "SAME" if p == k // 2 else "VALID"))
        return timeit(lambda: fn().numpy())

    if kind == "infer":
        batch = int(f[2])
        if fw == "tf":
            m, hw = tf_model(name)
            xt = tf.constant(randn(batch, hw, hw, 3))
            fn = tf.function(lambda: m(xt, training=False))
            return timeit(lambda: fn().numpy())
        ctor, hw = torch_model(name)
        torch.manual_seed(0)
        m = ctor().eval()
        x = randn(batch, 3, hw, hw)
        if fw == "torch":
            tx = torch.from_numpy(x)

            def fwd():
                with torch.inference_mode():
                    m(tx)
            return timeit(fwd)
        from onnx_writer import model_to_onnx

        sess = ort_session(model_to_onnx(m, [batch, 3, hw, hw]))
        return timeit(lambda: sess.run(None, {"input": x}))

    if kind == "train":
        batch = int(f[2])
        classes = 1000 if name == "resnet18" else 10
        t = rng.integers(0, classes, batch)
        if fw == "ort":
            return None
        if fw == "torch":
            ctor, hw = torch_model(name)
            torch.manual_seed(0)
            m = ctor().train()
            x, tt = torch.from_numpy(randn(batch, 3, hw, hw)), torch.from_numpy(t)
            opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

            def step():
                loss = torch.nn.functional.cross_entropy(m(x), tt)
                opt.zero_grad()
                loss.backward()
                opt.step()
            return timeit(step)
        m, hw = tf_model(name)
        x, tt = tf.constant(randn(batch, hw, hw, 3)), tf.constant(t)
        opt = keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, weight_decay=5e-4)
        lossf = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

        @tf.function
        def step():
            with tf.GradientTape() as tape:
                loss = lossf(tt, m(x, training=True))
            grads = tape.gradient(loss, m.trainable_variables)
            opt.apply_gradients(zip(grads, m.trainable_variables))
            return loss
        return timeit(lambda: step().numpy())
    raise ValueError(kind)


versions = {"torch": torch.__version__}
if args.fw == "ort":
    import onnxruntime

    versions["ort"] = onnxruntime.__version__
if args.fw == "tf":
    versions["tf"] = tf.__version__

for line in open(args.workloads):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    f = line.split()
    kind, name = f[0], f[1]
    full = {"infer": f"infer_{name}_b{f[2] if len(f) > 2 else ''}", "train": f"train_{name}_b{f[2] if len(f) > 2 else ''}"}.get(kind, name)
    if args.filter and args.filter not in full:
        continue
    r = run_workload(kind, name, f)
    if r is None:
        continue
    med, mn, n = r
    fwname = {"torch": "pytorch", "ort": "onnxruntime", "tf": "tensorflow", "mps": "pytorch-mps (GPU)"}[args.fw]
    print(json.dumps({"framework": fwname, "workload": full, "threads": T, "median_ms": round(med, 4), "min_ms": round(mn, 4), "iters": n, "version": versions.get(args.fw)}), flush=True)
