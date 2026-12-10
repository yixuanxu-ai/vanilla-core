"""Interleaved speed comparison on the zoo models: vanilla-core (.vn) vs ONNX Runtime (.onnx).

    python bench/zoo_bench.py ZOO_DIR VN_BINARY --threads 2 [--batch 1] [--rounds 3] [--models a,b]

Each round runs every model once per framework (order alternating between rounds); the
reported number is the median over rounds of each round's median latency (ms).
ORT runs with all graph optimizations and the same intra-op thread count.
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np
import onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument("zoo")
p.add_argument("vn")
p.add_argument("--threads", type=int, default=2)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--min-time", type=float, default=1.0)
p.add_argument("--models", default="")
p.add_argument("--out", default="")
a = p.parse_args()

models = [m for m in a.models.split(",") if m] or sorted(f[:-5] for f in os.listdir(a.zoo) if f.endswith(".onnx") and os.path.exists(os.path.join(a.zoo, f[:-5] + ".vn")))


def ort_ms(name):
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(os.path.join(a.zoo, name + ".onnx"), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((a.batch, 3, 224, 224)).astype(np.float32)
    feed = {s.get_inputs()[0].name: x}
    for _ in range(3):
        s.run(None, feed)
    ts = []
    t0 = time.perf_counter()
    while len(ts) < 5 or time.perf_counter() - t0 < a.min_time:
        t = time.perf_counter()
        s.run(None, feed)
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def vn_ms(name):
    out = subprocess.run([a.vn, "bench", os.path.join(a.zoo, name + ".vn"), f"{a.batch},3,224,224", "--threads", str(a.threads), "--min-time", str(a.min_time)], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])["median_ms"]


res = {m: {"vanilla-core": [], "onnxruntime": []} for m in models}
for r in range(a.rounds):
    for m in models:
        order = [("vanilla-core", vn_ms), ("onnxruntime", ort_ms)]
        if (r + models.index(m)) % 2:
            order.reverse()
        for fw, f in order:
            res[m][fw].append(f(m))
    print(f"round {r + 1}/{a.rounds} done", flush=True)

lines = [f"threads={a.threads} batch={a.batch} rounds={a.rounds} onnxruntime {ort.__version__}", "", "| model | vanilla-core (ms) | onnxruntime (ms) | speedup |", "|---|---:|---:|---:|"]
for m in models:
    v, o = statistics.median(res[m]["vanilla-core"]), statistics.median(res[m]["onnxruntime"])
    lines.append(f"| {m} | {v:.2f} | {o:.2f} | {'**' if v < o else ''}{o / v:.2f}x{'**' if v < o else ''} |")
print("\n".join(lines))
if a.out:
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    with open(a.out + ".jsonl", "w") as f:
        for m in models:
            for fw in res[m]:
                f.write(json.dumps({"model": m, "framework": fw, "threads": a.threads, "batch": a.batch, "round_ms": res[m][fw]}) + "\n")
