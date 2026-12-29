"""Fine-tuning benchmark, TensorFlow side: the same run as bench/finetune.py (PyTorch) and examples/finetune.rs (vanilla).

    python bench/finetune_tf.py OUT_DIR [threads] [batch] [epochs]

ResNet-18 built in Keras layer for layer as torchvision's (explicit symmetric padding, BatchNorm eps 1e-5 and momentum
0.1), loaded from OUT_DIR/init.vt (the same ImageNet weights and seeded 10-class head), trained on OUT_DIR/train.vt in the
same order with PyTorch's SGD rule (momentum 0.9, lr 0.01, weight decay 1e-4 added to the gradient, BatchNorm in train
mode), then evaluated on OUT_DIR/val.vt. Prints one JSON line like the other two.
"""
import json
import os
import statistics
import struct
import sys
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402


def read_vt(path):
    b = open(path, "rb").read()
    assert b[:4] == b"VTNS"
    _, n = struct.unpack_from("<II", b, 4)
    p, out = 12, {}
    for _ in range(n):
        (nl,) = struct.unpack_from("<I", b, p); p += 4
        name = b[p:p + nl].decode(); p += nl
        (nd,) = struct.unpack_from("<I", b, p); p += 4
        dims = struct.unpack_from("<" + "Q" * nd, b, p); p += 8 * nd
        cnt = int(np.prod(dims)) if nd else 1
        out[name] = np.frombuffer(b, "<f4", cnt, p).reshape(dims); p += 4 * cnt
    return out


L = tf.keras.layers


def resnet18(init):
    """Keras ResNet-18 with torchvision's structure and the weights of `init` (a torchvision state dict)."""
    names = []  # (keras layer, torch prefix, kind)

    def conv(x, prefix, cout, k, s, p):
        if p:
            x = L.ZeroPadding2D(p)(x)
        layer = L.Conv2D(cout, k, s, use_bias=False)
        names.append((layer, prefix, "conv"))
        return layer(x)

    def bn(x, prefix):
        layer = L.BatchNormalization(epsilon=1e-5, momentum=0.9)
        names.append((layer, prefix, "bn"))
        return layer(x)

    inp = tf.keras.Input((None, None, 3))
    x = L.ReLU()(bn(conv(inp, "conv1", 64, 7, 2, 3), "bn1"))
    x = L.MaxPooling2D(3, 2)(L.ZeroPadding2D(1)(x))  # after ReLU, zero padding equals -inf padding
    cin = 64
    for li, cout in enumerate([64, 128, 256, 512], 1):
        for bi in range(2):
            s = 2 if (li > 1 and bi == 0) else 1
            pre = f"layer{li}.{bi}"
            y = L.ReLU()(bn(conv(x, f"{pre}.conv1", cout, 3, s, 1), f"{pre}.bn1"))
            y = bn(conv(y, f"{pre}.conv2", cout, 3, 1, 1), f"{pre}.bn2")
            if s != 1 or cin != cout:
                x = bn(conv(x, f"{pre}.downsample.0", cout, 1, s, 0), f"{pre}.downsample.1")
            x = L.ReLU()(L.Add()([x, y]))
            cin = cout
    x = L.GlobalAveragePooling2D()(x)
    fc = L.Dense(10)
    out = fc(x)
    m = tf.keras.Model(inp, out)
    for layer, pre, kind in names:
        if kind == "conv":
            layer.set_weights([init[pre + ".weight"].transpose(2, 3, 1, 0)])
        else:
            layer.set_weights([init[pre + ".weight"], init[pre + ".bias"], init[pre + ".running_mean"], init[pre + ".running_var"]])
    fc.set_weights([init["fc.weight"].T, init["fc.bias"]])
    return m


def run(out, threads, batch, epochs):
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tr, va, init = read_vt(os.path.join(out, "train.vt")), read_vt(os.path.join(out, "val.vt")), read_vt(os.path.join(out, "init.vt"))
    m = resnet18(init)
    x = tf.constant(tr["input"].transpose(0, 2, 3, 1))
    y = tf.constant(tr["label"].astype(np.int64))
    params = m.trainable_variables
    bufs = [tf.Variable(tf.zeros_like(p), trainable=False) for p in params]
    started = tf.Variable(False, trainable=False)
    lr, mom, wd = 0.01, 0.9, 1e-4

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(yb, m(xb, training=True), from_logits=True))
        grads = tape.gradient(loss, params)
        for p, g, b in zip(params, grads, bufs):
            g = g + wd * p  # PyTorch SGD: weight decay into the gradient, then momentum (the first step's buffer is the gradient)
            b.assign(tf.cond(started, lambda: mom * b + g, lambda: g))
            p.assign_sub(lr * b)
        started.assign(True)
        return loss

    steps, losses = [], []
    for _ in range(epochs):
        for i in range(0, x.shape[0] - batch + 1, batch):
            t = time.perf_counter()
            lv = float(step(x[i:i + batch], y[i:i + batch]))
            steps.append(time.perf_counter() - t)
            losses.append(round(lv, 4))
    xv = va["input"].transpose(0, 2, 3, 1)
    pred = np.concatenate([np.argmax(m(xv[i:i + 50], training=False).numpy(), 1) for i in range(0, xv.shape[0], 50)])
    acc = float((pred == va["label"].astype(np.int64)).mean() * 100)
    print(json.dumps({"framework": "tensorflow " + tf.__version__, "device": "cpu", "threads": threads, "batch": batch, "steps": len(steps),
                      "median_step_ms": statistics.median(steps[1:]) * 1e3, "final_loss": losses[-1], "val_top1": acc, "losses": losses}))


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], int(a[1]) if len(a) > 1 else 1, int(a[2]) if len(a) > 2 else 16, int(a[3]) if len(a) > 3 else 1)
