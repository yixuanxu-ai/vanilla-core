"""Run the CUDA tests and GPU benchmarks on Modal GPUs, optionally with PyTorch on the same GPU.

    cargo build --release --example gpu && cargo test --release --no-run
    mkdir -p bench/out/gpu_bin && cp target/release/examples/gpu bench/out/gpu_bin/
    cp <test binary> bench/out/gpu_bin/vc_test && cp bench/models.py bench/torch_gpu.py bench/out/gpu_bin/
    modal run bench/gpu_modal.py --gpus T4,L4,A10 --budget 0.10 [--bench-only A10] [--torch] [--seconds 60]

Each GPU runs in its own container, all at once. Before anything starts, the worst case (every container
running until its timeout, at the GPU's per-second price) is checked against --budget, so a hung run cannot cost
more than that. The app is ephemeral: it stops when the run finishes.
"""
import os
import subprocess
import time

import modal

BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "gpu_bin")
# USD per GPU-second (Modal's rates as of Dec 2026; the higher of the published figures, so estimates err high).
PRICE = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "L40S": 0.000553, "A100-40GB": 0.000608, "A100-80GB": 0.000747, "H100": 0.001192,
         "H200": 0.001386, "B200": 0.002081}
# CPU and memory of the container, per second, on top of the GPU (generous: 2 cores + 8 GiB).
OVERHEAD = 2 * 0.0000131 + 8 * 0.00000222

image = modal.Image.from_registry("python:3.12-slim-trixie")
if os.environ.get("VANILLA_MODAL_TORCH"):
    image = image.pip_install("torch")
image = image.add_local_dir(BIN, "/root/bin")
app = modal.App("vanilla-core-gpu-bench")


def body(do_torch, seconds, tests=True):
    t0 = time.time()
    out = []

    def sh(cmd, limit):
        left = seconds - (time.time() - t0)
        if left < 5:
            out.append(f"$ {cmd}\n(skipped: time limit)")
            return
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=min(limit, left))
            out.append(f"$ {cmd}\n{r.stdout}{r.stderr}")
        except subprocess.TimeoutExpired:
            out.append(f"$ {cmd}\n(timed out)")

    sh("chmod +x /root/bin/*; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader", 20)
    if tests:
        sh("/root/bin/vc_test --test-threads=1 cuda 2>&1 | grep -E 'test result|FAILED|panicked|failed' | head -20", 200)
    sh("/root/bin/gpu 2>&1 | tail -40", 200)
    if do_torch:
        sh("python /root/bin/torch_gpu.py 2>&1 | tail -30", 200)
    return "\n".join(out), time.time() - t0


@app.function(image=image, timeout=300, gpu="T4", cpu=2, memory=8192)
def run(do_torch: bool = False, seconds: int = 240, tests: bool = True):
    return body(do_torch, seconds, tests)


@app.local_entrypoint()
def main(gpus: str = "T4", budget: float = 0.05, torch: bool = False, seconds: int = 120, bench_only: str = "", bench_seconds: int = 40):
    names = [g.strip() for g in gpus.split(",") if g.strip()]
    quick = {g.strip() for g in bench_only.split(",") if g.strip()}  # these skip the test suite (bench checks only)
    unknown = [g for g in names if g not in PRICE]
    if unknown:
        raise SystemExit(f"no price for {unknown}; known: {', '.join(PRICE)}")
    limit = {g: bench_seconds if g in quick else seconds for g in names}
    # worst case: every container running until Modal stops it (its timeout: the time limit + 20 s)
    worst = sum((PRICE[g] + OVERHEAD) * (limit[g] + 20) for g in names)
    print(f"worst case ${worst:.3f} for {', '.join(f'{g} {limit[g]} s' for g in names)} (budget ${budget:.2f})")
    if worst > budget:
        raise SystemExit("over budget: fewer GPUs or a shorter --seconds")
    calls = {g: run.with_options(gpu=g, timeout=limit[g] + 20).spawn(torch, limit[g], g not in quick) for g in names}
    total = 0.0
    for g, c in calls.items():
        try:
            text, secs = c.get()
        except Exception as e:  # noqa: BLE001 - report and go on with the other GPUs
            print(f"######## {g}: failed: {e}")
            continue
        cost = (PRICE[g] + OVERHEAD) * (secs + 15)
        total += cost
        print(f"######## {g} ({secs:.0f} s in the function, ~${cost:.4f})\n{text}")
    print(f"estimated total ~${total:.3f} (Modal's usage page has the billed amount)")
