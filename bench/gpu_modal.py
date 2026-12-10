"""Run the CUDA tests and GPU benchmarks on a Modal GPU, with PyTorch on the same GPU.

    cargo build --release --example gpu && cargo test --release --no-run
    mkdir -p bench/out/gpu_bin && cp target/release/examples/gpu <test binary> bench/out/gpu_bin/
    cp <test binary> bench/out/gpu_bin/vc_test && cp bench/models.py bench/torch_gpu.py bench/out/gpu_bin/
    modal run bench/gpu_modal.py            # add --no-torch to skip PyTorch, --gpu L4 etc.

The Modal app is ephemeral: it stops as soon as the run finishes.
"""
import os
import subprocess

import modal

BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "gpu_bin")
image = modal.Image.from_registry("python:3.12-slim-trixie").pip_install("torch").add_local_dir(BIN, "/root/bin")
app = modal.App("vanilla-core-gpu-bench")


@app.function(gpu=os.environ.get("VANILLA_MODAL_GPU", "T4"), image=image, timeout=600)
def run(do_torch: bool = True):
    out = []

    def sh(cmd):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=500)
        out.append(f"$ {cmd}\n{r.stdout}{r.stderr}")

    sh("chmod +x /root/bin/*; nvidia-smi --query-gpu=name,driver_version --format=csv")
    sh("/root/bin/vc_test --test-threads=1 cuda 2>&1 | tail -15")
    sh("/root/bin/gpu")
    if do_torch:
        sh("python /root/bin/torch_gpu.py")
    return "\n".join(out)


@app.local_entrypoint()
def main(torch: bool = True):
    print(run.remote(torch))
