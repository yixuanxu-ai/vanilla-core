"""The engines vanilla-core's GPU path has to beat, on the same models, inputs and GPU.

    python bench/gpu_rivals.py MODEL.onnx [MODEL.onnx ...] [--batches 1,8] [--out rivals.jsonl] --only torch|ort [--refs DIR]

Run it once with --only torch (in an environment with PyTorch and onnx2torch: it also writes the float64 references to
DIR) and once with --only ort (onnxruntime-gpu, possibly another environment: it reads them). The same input is used.

For every ONNX file: onnxruntime with its CUDA provider (cuDNN, exhaustive algorithm search) and PyTorch (the ONNX graph
converted by onnx2torch when that is installed, else skipped), float32, cudnn.benchmark on. Each is timed with CUDA
synchronisation after warm-up (median of runs over ~2 s), and its output is compared with a float64 run of the same
graph on the CPU (onnxruntime's reference of the float64-cast model is not available, so float64 PyTorch-on-CPU is used
when PyTorch can run the model; otherwise the float32 CPU run of onnxruntime).
"""
import argparse, json, os, statistics, sys, time

import numpy as np
import onnx
try:
    import onnxruntime as ort
except ImportError:
    ort = None

a = argparse.ArgumentParser()
a.add_argument("models", nargs="+")
a.add_argument("--batches", default="1,8")
a.add_argument("--out", default="rivals.jsonl")
a.add_argument("--seconds", type=float, default=2.0)
a.add_argument("--only", choices=["torch", "ort"], required=True)
a.add_argument("--refs", default="refs")
args = a.parse_args()
os.makedirs(args.refs, exist_ok=True)
try:
    ort.preload_dlls()  # the CUDA and cuDNN libraries that came with PyTorch's wheels
except Exception:
    pass


def timed(run, sync, seconds):
    for _ in range(5):
        run()
    sync()
    ts, t_end = [], time.perf_counter() + seconds
    while time.perf_counter() < t_end or len(ts) < 10:
        t0 = time.perf_counter(); run(); sync(); ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts)


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


out = open(args.out, "a")
for path in args.models:
    m = onnx.load(path)
    inp = m.graph.input[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    name = os.path.basename(path).rsplit(".", 1)[0]
    for b in map(int, args.batches.split(",")):
        shape = [b] + [d or 1 for d in dims[1:]]
        x = np.random.default_rng(0).random(shape, dtype=np.float32)
        # reference: float64 on the CPU
        ref_path = os.path.join(args.refs, f"{name}-b{b}.npy")
        if args.only == "torch":
            import torch
            from onnx2torch import convert
            try:
                tm = convert(m).eval().double()
                with torch.no_grad():
                    ref = tm(torch.from_numpy(x).double())
                    ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
            except Exception as err:
                print(json.dumps({"framework": "pytorch-f64-ref", "model": name, "batch": b, "error": repr(err)[:300]}))
                continue
            np.save(ref_path, ref)
            # the same input and reference as raw files, for `vn cuda MODEL SHAPE --input X --ref R`
            x.tofile(os.path.join(args.refs, f"{name}-b{b}.in.f32"))
            np.asarray(ref, np.float64).tofile(os.path.join(args.refs, f"{name}-b{b}.ref.f64"))
        else:
            if not os.path.exists(ref_path):
                print(json.dumps({"framework": "onnxruntime", "model": name, "batch": b, "error": "no reference"}))
                continue
            ref = np.load(ref_path)
        ref_kind = "torch-cpu-f64"
        if args.only == "ort":
          so = ort.SessionOptions()
          so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
          s = ort.InferenceSession(path, so, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "EXHAUSTIVE"})])
          assert s.get_providers()[0] == "CUDAExecutionProvider", s.get_providers()
          # bind the input and output on the GPU, so the timing is the model, not the copies
          io = s.io_binding()
          xg = ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
          io.bind_ortvalue_input(inp.name, xg)
          for o in s.get_outputs():
              io.bind_output(o.name, "cuda")
          run = lambda: s.run_with_iobinding(io)
          med, mn = timed(run, lambda: io.synchronize_outputs(), args.seconds)
          y = io.copy_outputs_to_cpu()[0]
          rec = {"framework": f"onnxruntime-gpu {ort.__version__}", "model": name, "batch": b, "median_ms": round(med, 3), "min_ms": round(mn, 3), "rel_err_vs_ref": rel(y, ref), "ref": ref_kind}
          print(json.dumps(rec)); out.write(json.dumps(rec) + "\n")
        if args.only == "torch":
          try:
            import torch
            from onnx2torch import convert
            torch.backends.cudnn.benchmark = True
            tm = convert(m).eval().cuda()
            xt = torch.from_numpy(x).cuda()
            with torch.no_grad():
                f = lambda: tm(xt)
                med, mn = timed(f, torch.cuda.synchronize, args.seconds)
                yt = f()
                yt = (yt[0] if isinstance(yt, (list, tuple)) else yt).float().cpu().numpy()
            rec = {"framework": f"pytorch {torch.__version__} cudnn {torch.backends.cudnn.version()}", "model": name, "batch": b, "median_ms": round(med, 3), "min_ms": round(mn, 3), "rel_err_vs_ref": rel(yt, ref), "ref": ref_kind}
            print(json.dumps(rec)); out.write(json.dumps(rec) + "\n")
          except Exception as err:  # one model failing must not stop the rest
            print(json.dumps({"framework": "pytorch", "model": name, "batch": b, "error": repr(err)[:300]}))
        out.flush()
