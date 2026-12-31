"""Training checkpoints: save, and load to the point of the next step, vanilla vs PyTorch vs TensorFlow.

    python bench/resume_vs_rivals.py DIR [runs]        (driver: runs each side in fresh processes)

Each checkpoint holds ResNet-50's parameters four times: the weights, their running average (EMA), and Adam's two
moments, as vanilla's checkpoints and Ultralytics-style PyTorch ones do. vanilla: the ResNet-50 convs and batch
norms as a vanilla model (no classifier), saved by the training code's own writer; PyTorch 2.x: torchvision
ResNet-50, torch.save({"model", "ema", "optimizer"}); TensorFlow 2.x: Keras ResNet50 with an Adam optimizer and an
EMA copy, tf.train.Checkpoint.write. Resume = read the file and put every tensor into a fresh model and
optimizer. The file is in the OS page cache for every side (read once before timing). vanilla fsyncs and renames
(atomic); the others are timed both without and with a flush to disk (save_ms, save_flushed_ms).
"""
import json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PIECES = {"vanilla": None, "torch": None, "tf": None}


def peak_mb():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmHWM:"):
                return int(l.split()[1]) / 1024
    except OSError:
        pass
    return 0


def durable(path):
    """Flush a checkpoint to disk (what vanilla's save always does, so that a crash cannot leave half a file)."""
    d = os.path.dirname(path) or "."
    for f in os.listdir(d):
        if f.startswith(os.path.basename(path)):
            fd = os.open(os.path.join(d, f), os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)


def vanilla_model():
    import torchvision
    import vanilla
    from vanilla import nn

    # ResNet-50 itself (torchvision's convolutions, in order): stem, then bottleneck blocks with their shortcuts
    convs = [m for m in torchvision.models.resnet50().modules() if m.__class__.__name__ == "Conv2d"]

    def cb(c, act=True):
        parts = [nn.Conv2D(c.in_channels, c.out_channels, kernel_size=c.kernel_size[0], stride=c.stride[0], bias=False), nn.BatchNorm(c.out_channels)]
        return nn.Sequential(*(parts + [nn.ReLU()] if act else parts))

    class R50(nn.Model):
        def __init__(self):
            super().__init__(name="r50", input=[3, 64, 64])
            it = iter(convs)
            self.stem = cb(next(it))
            blocks = []
            for n in (3, 4, 6, 3):
                for i in range(n):
                    a, b, c = cb(next(it)), cb(next(it)), cb(next(it), act=False)
                    blocks.append(nn.Sequential(a, b, c, cb(next(it), act=False)) if i == 0 else nn.Sequential(a, b, c))
            self.blocks = nn.Sequential(*blocks)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.stem(x)
            for blk in self.blocks:
                parts = list(blk)
                y = parts[2](parts[1](parts[0](x)))
                x = self.relu(y + (parts[3](x) if len(parts) == 4 else x))
            return x

    return vanilla, R50()


def side_vanilla(mode, path):
    vanilla, m = vanilla_model()
    from vanilla import vnfile
    params = [(n, t) for n, t in m._state()]
    if mode == "save":
        m.predict(vanilla.randn(1, 3, 64, 64))  # traces the flow once (as training has, before it saves)
        tensors = {}
        for n, t in params:
            for k in ("raw", "m", "v"):
                tensors[f"{k}/{n}"] = vanilla.randn(*t.shape) if t.shape else t.detach()
        state = {"epoch": 3, "batch": 0, "step": 100, "epochs": 10, "finished": False, "history": []}
        t0 = time.perf_counter()
        vnfile.save(m, path, {"state": state, "tensors": tensors}, engine=False)
        t = time.perf_counter() - t0
        return t, t  # always flushed to disk and renamed into place
    t0 = time.perf_counter()
    loaded = vanilla.load(path)
    # what training does to continue: every saved tensor into the live weights and the optimizer's state
    fresh = {n: t.detach() for n, t in params}
    for n, t in fresh.items():
        t._take(loaded._resume["tensors"][f"raw/{n}"])
        for k in ("m", "v"):
            fresh_k = t.detach()
            fresh_k._take(loaded._resume["tensors"][f"{k}/{n}"])
    return time.perf_counter() - t0


def side_torch(mode, path):
    import copy
    import torch, torchvision
    torch.set_num_threads(4)
    m = torchvision.models.resnet50()
    opt = torch.optim.Adam(m.parameters())
    if mode == "save":
        m(torch.randn(1, 3, 64, 64)).sum().backward()
        opt.step()  # creates exp_avg, exp_avg_sq
        ema = copy.deepcopy(m)
        t0 = time.perf_counter()
        torch.save({"model": m.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(), "epoch": 3}, path)
        t1 = time.perf_counter()
        durable(path)
        return t1 - t0, time.perf_counter() - t0
    ema = copy.deepcopy(m)
    t0 = time.perf_counter()
    ck = torch.load(path, weights_only=True)
    m.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["optimizer"])
    return time.perf_counter() - t0


def side_tf(mode, path):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    m = tf.keras.applications.ResNet50(weights=None)
    opt = tf.keras.optimizers.Adam()
    opt.build(m.trainable_variables)
    ema = tf.Module()
    ema.v = [tf.Variable(v) for v in m.variables]
    ck = tf.train.Checkpoint(model=m, optimizer=opt, ema=ema)
    if mode == "save":
        t0 = time.perf_counter()
        ck.write(path)
        t1 = time.perf_counter()
        durable(path)
        return t1 - t0, time.perf_counter() - t0
    t0 = time.perf_counter()
    ck.read(path).assert_consumed()
    return time.perf_counter() - t0


def child():
    side, mode, path = sys.argv[2:5]
    t = {"vanilla": side_vanilla, "torch": side_torch, "tf": side_tf}[side](mode, path)
    cached, flushed = t if isinstance(t, tuple) else (t, t)
    print(json.dumps({"side": side, "mode": mode, "ms": cached * 1e3, "flushed_ms": flushed * 1e3, "peak_mb": peak_mb()}))


def size(path):
    if os.path.isdir(path) or not os.path.exists(path):
        d = os.path.dirname(path)
        return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.startswith(os.path.basename(path)))
    return os.path.getsize(path)


def driver():
    out, runs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs(out, exist_ok=True)
    py = {"vanilla": os.environ.get("VANILLA_PY", sys.executable), "torch": os.environ.get("TORCH_PY", sys.executable), "tf": os.environ.get("TF_PY", sys.executable)}
    for side, ext in (("vanilla", ".vn"), ("torch", ".pt"), ("tf", ".ckpt")):
        path = os.path.join(out, "r50" + ext)
        rows = {}
        for mode in ("save", "load"):
            rows[mode] = []
            for _ in range(runs):
                if mode == "load":
                    for f in os.listdir(out):
                        if f.startswith("r50" + ext):
                            open(os.path.join(out, f), "rb").read()
                r = subprocess.run([py[side], __file__, "--child", side, mode, path], capture_output=True, text=True)
                if r.returncode:
                    raise SystemExit(f"{side} {mode} failed:\n{r.stderr[-3000:]}")
                rows[mode].append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(json.dumps({"side": side, "file_mb": round(size(path) / 1e6, 1), "save_ms": round(statistics.median(x["ms"] for x in rows["save"]), 1), "save_flushed_ms": round(statistics.median(x["flushed_ms"] for x in rows["save"]), 1),
                          "resume_ms": round(statistics.median(x["ms"] for x in rows["load"]), 1), "resume_peak_mb": round(statistics.median(x["peak_mb"] for x in rows["load"]))}), flush=True)


if __name__ == "__main__":
    child() if len(sys.argv) > 1 and sys.argv[1] == "--child" else driver()
