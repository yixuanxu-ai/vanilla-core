"""PyTorch side of the GPU benchmark (same workloads as examples/gpu.rs), fp32, TF32 off."""
import json, torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)
for m, n, k in [(512,512,512),(1024,1024,1024),(2048,2048,2048),(4096,4096,4096),(64,3136,576),(256,196,2304),(512,49,4608)]:
    a = torch.zeros(m, k, device=dev); b = torch.zeros(k, n, device=dev)
    for _ in range(3): a @ b
    torch.cuda.synchronize()
    reps = int(min(200, max(5, 2e10 / (2*m*n*k))))
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps): a @ b
        e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / reps)
    ms = sorted(ts)[2]
    print(json.dumps({"framework": "pytorch", "workload": f"sgemm_{m}x{n}x{k}", "ms": round(ms, 4), "tflops": round(2*m*n*k/ms/1e9, 3)}), flush=True)

import time, sys
sys.path.insert(0, "/root/bin")  # models.py is copied next to this script
import models as M
torch.backends.cudnn.benchmark = True
def wall_ms(f):
    for _ in range(5): f()
    t = time.perf_counter(); f(); one = time.perf_counter() - t
    reps = int(min(300, max(5, 0.5 / max(one, 1e-6))))
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append((time.perf_counter() - t) * 1e3)
    return sorted(ts)[reps // 2]
for name, batch, spatial in [("resnet18", 1, 224), ("resnet18", 8, 224), ("resnet20", 1, 32), ("resnet20", 64, 32), ("simplecnn", 64, 32)]:
    m = {"resnet18": lambda: M.resnet18(1000), "resnet20": lambda: M.resnet_cifar(3, 10), "simplecnn": lambda: M.simple_cnn(3, 10, 32)}[name]().cuda().eval()
    x = torch.randn(batch, 3, spatial, spatial)
    def f():
        with torch.inference_mode():
            m(x.cuda()).cpu()
    print(json.dumps({"framework": "pytorch", "workload": f"infer_{name}_b{batch}", "ms": round(wall_ms(f), 4)}), flush=True)
