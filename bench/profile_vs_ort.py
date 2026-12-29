"""Where the time goes: vanilla-core and onnxruntime on the same model, the same input and the same threads, step by step.

    python bench/profile_vs_ort.py MODEL.vn MODEL.onnx N,C,H,W [--threads 2] [--reps 30]

vanilla-core's steps come from `vn profile --all` (convolutions with their BatchNorm, activation and residual fused); onnxruntime's
from its own profiler (per node, after its own fusions). Steps are matched by the layer name both keep (`backbone.3.0`, ...), so a
vanilla step and the onnxruntime nodes of the same layer are compared side by side. Times are the mean per run, in ms.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort

a = argparse.ArgumentParser()
a.add_argument("vn")
a.add_argument("onnx")
a.add_argument("shape")
a.add_argument("--threads", type=int, default=2)
a.add_argument("--reps", type=int, default=30)
a.add_argument("--top", type=int, default=25)
args = a.parse_args()
dims = [int(d) for d in args.shape.split(",")]
here = os.path.dirname(os.path.abspath(__file__))
vn = os.environ.get("VN_BIN") or os.path.join(here, "..", "target", "release", "examples", "vn")  # VN_BIN: another build (Windows: vn.exe)

# vanilla-core
env = dict(os.environ, VANILLA_NUM_THREADS=str(args.threads))
out = subprocess.run([vn, "profile", args.vn, args.shape, "--all", "--reps", str(args.reps)], env=env, capture_output=True, text=True, check=True).stdout
ours = []
for line in out.splitlines():
    if line.startswith("STEP\t"):
        _, name, ms, desc = line.split("\t", 3)
        ours.append((name, float(ms), desc))

# onnxruntime, the same number of threads, one inference at a time
so = ort.SessionOptions()
so.intra_op_num_threads = args.threads
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
x = np.random.default_rng(0).standard_normal(dims).astype(np.float32)
warm = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
feed = {warm.get_inputs()[0].name: x}
for _ in range(5):
    warm.run(None, feed)
so.enable_profiling = True
so.profile_file_prefix = os.path.join(tempfile.mkdtemp(), "ort")
sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
for _ in range(5):
    sess.run(None, feed)
prof = sess.end_profiling()
sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
for _ in range(args.reps):
    sess.run(None, feed)
prof = sess.end_profiling()
events = json.load(open(prof))
theirs = collections.defaultdict(float)
kinds = collections.defaultdict(float)
runs = sum(1 for e in events if e.get("name") == "model_run")
for e in events:
    if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
        node = e["name"][: -len("_kernel_time")]
        theirs[node] += e["dur"] / 1000 / max(runs, 1)
        kinds[e["args"].get("op_name", "?")] += e["dur"] / 1000 / max(runs, 1)


def layer(name):
    """The layer path both sides keep: 'backbone.3.0#12' and 'backbone.3.0/Conv' -> 'backbone.3.0'."""
    name = name.split("#")[0]
    name = re.sub(r"^/", "", name).replace("/", ".")
    return re.sub(r"(\.(conv|Conv|bn|act|Add|Mul|Sigmoid|Relu|Concat|Resize|MaxPool|AveragePool))+(_\d+)?$", "", name)


ours_by = collections.defaultdict(float)
desc_by = {}
for n, ms, d in ours:
    ours_by[layer(n)] += ms
    desc_by.setdefault(layer(n), d)
# onnxruntime names a node it rewrote (NCHWc convs) after its output tensor: map that back to the layer that made it
import onnx

nodes = onnx.load(args.onnx).graph.node
producer = {o: n for n in nodes for o in n.output}
made_by = {}
for o, n in producer.items():
    while n.op_type == "BatchNormalization" and n.input[0] in producer:  # a conv folded into its BatchNorm keeps the BN's output
        n = producer[n.input[0]]
    made_by[o] = n.name
theirs_by = collections.defaultdict(float)
for n, ms in theirs.items():
    base = re.sub(r"_nchwc$", "", n)
    theirs_by[layer(made_by.get(base, n))] += ms

t_ours, t_theirs = sum(ours_by.values()), sum(theirs_by.values())
print(f"{args.vn}  input {args.shape}  {args.threads} threads  {args.reps} runs")
print(f"total: vanilla-core {t_ours:.2f} ms, onnxruntime {t_theirs:.2f} ms (kernels only, from each profiler)\n")
rows = []
for k in set(ours_by) | set(theirs_by):
    o, t = ours_by.get(k, 0.0), theirs_by.get(k, 0.0)
    rows.append((o - t, k, o, t))
rows.sort(reverse=True)
print(f"{'layer':<34}{'vanilla':>9}{'onnxrt':>9}{'gap':>9}  vanilla's step")
for gap, k, o, t in rows[: args.top]:
    print(f"{k[:33]:<34}{o:9.3f}{t:9.3f}{gap:+9.3f}  {desc_by.get(k, '')[:70]}")
matched = sum(1 for k in ours_by if k in theirs_by)
print(f"\n{matched} of {len(ours_by)} vanilla layers matched an onnxruntime node by name")
print("onnxruntime by op:", ", ".join(f"{k} {v:.2f}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])[:8]))
