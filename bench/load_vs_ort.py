"""Open-to-first-result and warm latency: vanilla-core on .vn vs ONNX Runtime on the same model's .onnx.

    python bench/load_vs_ort.py [threads] [runs] MODEL...     (models from bench/out/zoo)

Each measurement is a fresh process (median of `runs` processes), batch 1, the same thread count; the file is
in the OS page cache for both (each is read once before timing). Prints one JSON line per model and engine.
"""
import json, os, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ZOO = os.path.join(HERE, "out", "zoo")
VN = os.path.join(HERE, "..", "target", "release", "examples", "load_time")

ORT = r"""
import os, sys, time, json
t0 = time.perf_counter()
import numpy as np, onnxruntime as ort
t1 = time.perf_counter()
o = ort.SessionOptions(); o.intra_op_num_threads = int(sys.argv[2]); o.inter_op_num_threads = 1
s = ort.InferenceSession(sys.argv[1], o, providers=["CPUExecutionProvider"])
t2 = time.perf_counter()
i = s.get_inputs()[0]; shp = [1 if not isinstance(d, int) else d for d in i.shape]
x = np.random.default_rng(0).standard_normal(shp, dtype=np.float32)
s.run(None, {i.name: x}); t3 = time.perf_counter()
w = []
for _ in range(10):
    a = time.perf_counter(); s.run(None, {i.name: x}); w.append(time.perf_counter() - a)
w.sort()
hwm = 0
for l in open("/proc/self/status"):
    if l.startswith("VmHWM:"): hwm = int(l.split()[1]) / 1024
print(json.dumps({"import_ms": (t1 - t0) * 1e3, "open_ms": (t2 - t1) * 1e3, "first_ms": (t3 - t2) * 1e3, "warm_ms": w[len(w) // 2] * 1e3, "peak_mb": hwm}))
"""

def med(rows, k):
    return statistics.median(r[k] for r in rows)

def main():
    a = sys.argv[1:]
    threads, runs, models = int(a[0]), int(a[1]), a[2:]
    for m in models:
        vn, onnx = os.path.join(ZOO, m + ".vn"), os.path.join(ZOO, m + ".onnx")
        for p in (vn, onnx):
            open(p, "rb").read()
        v = [json.loads(subprocess.check_output([VN, vn, "--threads", str(threads)], text=True).strip().splitlines()[-1]) for _ in range(runs)]
        for r in v:
            r["open_ms"] = r["read_ms"] + r["parse_ms"] + r["optimize_ms"] + r["prepare_ms"]
        o = [json.loads(subprocess.check_output([sys.executable, "-c", ORT, onnx, str(threads)], text=True).strip().splitlines()[-1]) for _ in range(runs)]
        for name, rows in (("vanilla .vn", v), ("onnxruntime", o)):
            d = {"model": m, "engine": name, **{k: round(med(rows, k), 1) for k in ("open_ms", "first_ms" if "first_ms" in rows[0] else "first_run_ms", "warm_ms", "peak_mb")}}
            d["to_first_ms"] = round(med(rows, "open_ms") + med(rows, "first_ms" if "first_ms" in rows[0] else "first_run_ms"), 1)
            print(json.dumps(d), flush=True)

main()
