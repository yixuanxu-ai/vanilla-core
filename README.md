<p align="center">
  <img src="assets/vanilla-banner.png" alt="vanilla" width="420">
</p>

<p align="center">
  <b>vanilla-core</b> 🍦 the underlying tensor &amp; ML engine of the <b>vanilla</b> ML framework.<br>
  zero dependencies · training + inference · CPU (x86-64 & ARM) + NVIDIA GPU · Linux, Windows, macOS
</p>

---

vanilla-core is the engine inside the vanilla ML framework: tensors, kernels, autograd,
layers and the threading runtime that everything else is built on. This repo is the
engine's source; it is not meant to be used as an ML framework on its own.

Its job is to run **convolutional networks on CPUs and GPUs**, for training and inference, as
fast as possible without losing accuracy. There are no BLAS bindings, no C++, no CUDA toolkit
and no crates: just Rust `std`, hand-written SIMD (and hand-encoded Apple AMX instructions),
GPU kernels the engine writes itself in PTX, and a lot of benchmarking. 🧁

## ⚡ speed

Measured against PyTorch, ONNX Runtime and TensorFlow on the same machine, with the same
thread count and workloads, in interleaved rounds.

### tl;dr 🍦

* 🍎 **Apple M2: vanilla-core is the fastest CPU engine on 20 of 26 workloads at 4 threads**,
  including every whole-model inference (1.05–2.1x) and training (1.1–1.8x) run. Single-image
  ResNet-18/20 even beat PyTorch on the M2's *GPU*. Still behind: max-pool (0.27x vs ONNX
  Runtime), and small GEMMs and 1×1 convs vs PyTorch, which calls Apple's Accelerate (that
  ignores the thread setting, so PyTorch's "1 thread" GEMM numbers use the AMX unit at full speed).
* 🧁 **Whole models through the `.vn` runtime vs ONNX Runtime 1.32** (12 torchvision
  models, batch 1, interleaved; the same `.vn` files, made on x86, run unchanged everywhere):
  * 🍎 **Apple M2: faster on 7 of 11 at 4 threads** (ResNet-18 **2.27x**, ResNet-50 2.02x,
    DenseNet-121 1.54x, AlexNet 1.53x, SqueezeNet 1.51x; MobileNets/EfficientNet/RegNet
    0.81–0.95x) and **9 of 11 at 1 thread** (ResNet-18 **4.39x**, DenseNet-121 3.68x).
  * 💻 **Ryzen 5 4650U** (AVX2+FMA): behind, 0.60–1.08x at 6 threads and 0.46–0.94x at
    1 thread. Convs reach only ~35–50 GFLOP/s per core there (of ~128 peak) and depthwise
    convs ~6: the blocked tiles are tuned for AVX without FMA so far. Next on the list.
  * Fine-tuning ResNet-18 is faster than PyTorch on all three machines: **1.81x on the M2**
    (158 vs 286 ms/step), **1.28x on the Ryzen** (6 threads), 1.37x on the Ivy Bridge.
  * Quantized batch-1 linear layers beat fp32 on every machine and format at full thread
    count: 1.7–5.1x on the Ryzen, 1.9–2.6x on the M2 (NEON kernels), 2.0–3.4x on Ivy Bridge.
    Tables: `bench/results/zoo-*.md`, `finetune-*.jsonl`, `qgemv-*.txt`.
* 🖥️ **x86, local Intel Ivy Bridge (4 cores, AVX without FMA)**, 12 torchvision models
  through the new graph runtime vs ONNX Runtime 1.32, batch 1, interleaved: at 4 threads
  vanilla-core **wins on ResNet-18 (1.04x), ResNet-50 (1.02x), VGG-11 (1.04x),
  MobileNetV2 (1.02x) and RegNetY (1.09x)** and is 0.95–1.00x on AlexNet, EfficientNet-B0,
  MnasNet and MobileNetV3; still behind on DenseNet-121 (0.85x) and SqueezeNet (0.79x).
  Single-threaded it is 0.65–0.93x (`bench/results/zoo-local-ivybridge-t{1,4}.md`).
* 💻 **x86 (Ryzen 5 PRO 4650U)**: vanilla-core wins GEMM (1.07–1.29x) and model *training*
  (1.20–1.21x) at 6 threads. In the run below ONNX Runtime was 1.3–1.5x faster at inference.
  Since then the **channel-blocked inference path** landed (see architecture), which in
  alternating A/B runs takes ResNet-20 from 0.90 to 0.49 ms (batch 1) and 35 to ~21 ms
  (batch 64), and ResNet-18 from ~20 to ~17 ms (batch 1): ahead of ONNX Runtime's numbers
  in that run. A fresh interleaved run will replace the table.

* 🟩 **NVIDIA GPU (Tesla T4)**, new and early: whole-model inference runs on the GPU and
  matches the CPU to 6e-8. Single-image inference is already competitive with PyTorch + cuDNN
  (ResNet-20 **4.0x faster**, ResNet-18 0.88x), but cuDNN is 2.2–3.6x faster at larger batches:

  | T4, host → host (ms) | vanilla-core | PyTorch 2.15 + cuDNN | speedup |
  |---|---:|---:|---:|
  | ResNet-20, batch 1 | 0.44 | 1.77 | **4.02x** |
  | ResNet-18, batch 1 | 2.94 | 2.58 | 0.88x |
  | ResNet-18, batch 8 | 20.9 | 9.01 | 0.43x |
  | ResNet-20, batch 64 | 10.2 | 2.87 | 0.28x |
  | SimpleCNN, batch 64 | 4.75 | 1.66 | 0.35x |
  | SGEMM 4096³ | 3.79 TFLOP/s | 5.80 TFLOP/s | 0.65x |

  Both sides upload the input, run the model in fp32 (TF32 off; cuDNN autotuning on) and copy
  the logits back; median of ≥5 runs, one session on a Modal T4 (`bench/gpu_modal.py`).

* 🏋️ **Fine-tuning** (pretrained ResNet-18 → 10 real Imagenette classes, 128×128 photos,
  batch 16, SGD; identical init, data order and hyper-parameters, loss curves match step for
  step): vanilla-core **1.17 s/step vs PyTorch 1.60 s (1.37x) at 4 threads**, 1.91 s vs
  2.35 s (1.23x) at 1 thread, on the local Intel Ivy Bridge (`bench/finetune.py`,
  `examples/finetune.rs`).
* 🪶 **Low-precision weights** on real photos (1000 Imagenette validation images,
  pretrained torchvision models, ImageNet top-1; calibrated = GPTQ on 128 *training* photos):

  | top-1 % | fp32 | f16 | q8 | q4 calibrated | q2 calibrated | q1 |
  |---|---:|---:|---:|---:|---:|---:|
  | ResNet-18 (47 MB → 7.6 MB at q4) | 64.8 | 64.8 | 64.9 | **64.9** | 59.9 | 0 |
  | ResNet-50 | 79.4 | 79.4 | 79.2 | 78.2 | 51.5 | 0 |
  | EfficientNet-B0 | 77.0 | 77.0 | 76.8 | 75.0 | 30.7 | 0 |
  | RegNetY-400MF | 71.3 | 71.3 | 71.2 | 69.8 | 31.7 | 0 |
  | MobileNetV3-L | 71.6 | 71.6 | 71.3 | 67.4 | 12.4 | 0 |
  | MobileNetV2 | 64.7 | 64.7 | 64.6 | 58.5 | 2.1 | 0 |

  f16 and q8 are lossless; q4 is lossless on ResNet-18 and costs 1–6 points elsewhere;
  q2 and q1 are not usable without quantization-aware training (full table, including
  plain rounding: `bench/results/formats-accuracy-imagenette.md`). Batch-1 linear layers
  read the compact weights directly (AVX/F16C and NEON kernels): **2.4–3.4x faster than
  fp32** on Ivy Bridge for every format
  (e.g. a 4096×25088 layer: 35.4 ms fp32 → 10.6 ms q8, 12.0 ms q4 at 4 threads). Convs run
  on decoded weights at fp32 speed.

**No quality loss.** Every kernel and both training models are cross-checked against PyTorch,
and training-step gradients against a **float64** run of the same step (comparing two float32
programs only says they disagree similarly; comparing both with float64 says which one is
right). 264 checks per machine, covering 12 convs, 4 pools, 2 inference models and one training
step each of ResNet-20 and a small CNN, including every gradient and updated weight:

| machine / kernel | failed | vanilla-core grad err (geo-mean / worst) | PyTorch grad err (geo-mean / worst) | vanilla-core at least as accurate |
|---|---|---|---|---|
| Ryzen 5 PRO 4650U, AVX2+FMA | **0** / 264 | 2.41e-6 / 9.19e-6 | 2.72e-6 / 1.09e-5 | 59 / 81 tensors |
| Ryzen 5 PRO 4650U, scalar fallback | **0** / 264 | (worst normalised 7.48e-6) | | |
| Apple M2, AMX | **0** / 264 | 2.64e-6 / 8.53e-6 | 2.73e-6 / 1.02e-5 | 50 / 81 tensors |
| Apple M2, NEON | **0** / 264 | 2.45e-6 / 8.18e-6 | 2.73e-6 / 1.02e-5 | 53 / 81 tensors |
| Core i5-3210M (Ivy Bridge), AVX | **0** / 264 | 1.94e-6 / 5.99e-6 | 2.73e-6 / 1.02e-5 | 72 / 81 tensors |

vanilla-core's gradients are on average a little *closer* to the exact answer than PyTorch's 🎯

<details>
<summary><b>How the numbers are measured</b></summary>

* **vanilla-core**: `examples/bench.rs`.
* **PyTorch**: eager mode, `inference_mode` for inference.
* **ONNX Runtime**: models exported with all graph optimisations enabled (BN folding,
  Conv+ReLU fusion, weight prepacking). Inference only.
* **TensorFlow**: `tf.function` graph mode in NHWC, TF's native CPU layout, run with and
  without oneDNN, best per workload (TF 2.22 on Windows takes ~2 s for a batch-1 conv with oneDNN).
* Intra-op threads = N, inter-op = 1. Each workload: warm-up, then the median of ≥0.5 s of runs.
* Frameworks run in **interleaved rounds** with a rotating order, so drift in the laptop's
  state (turbo, heat, battery) hits everyone alike. Reported: median over rounds.
* Accuracy: inputs are drawn so that no pre-activation lands within float32 rounding of zero,
  where *any* two correct implementations may take different ReLU branches.

Workloads are in [`bench/workloads.txt`](bench/workloads.txt); raw results (JSON lines +
tables) in [`bench/results/`](bench/results/).

```sh
cargo build --release --example bench --example xcheck
pip install torch onnxruntime tensorflow numpy
python bench/run_all.py --threads 6 1 --rounds 3 --min-time 0.5 --out bench/out/results
python bench/xcheck.py bench/out/xcheck && cargo run --release --example xcheck -- bench/out/xcheck
# GPU (on a Modal GPU, PyTorch on the same GPU): see bench/gpu_modal.py
```

</details>

Numbers are milliseconds, lower is better; **bold** = vanilla-core is the fastest CPU engine.
The PyTorch-MPS column is a GPU reference, not part of the speedup.

<details>
<summary><b>🍎 MacBook Air M2</b> (AMX kernels), 4 threads and 1 thread</summary>

Machine: Apple M2 (Darwin 27.2.0), 3 interleaved rounds, median of per-round medians (ms, lower is better).

Versions: onnxruntime 1.19.2, pytorch 2.8.0, tensorflow 2.20.0, vanilla-core 0.1.0

#### 4 threads

| workload | vanilla-core | pytorch | onnxruntime | tensorflow | pytorch-mps (GPU) | speedup vs best other CPU |
|---|---:|---:|---:|---:|---:|---:|
| gemm_256 | 0.050 | 0.031 | 0.100 | 0.204 | 0.296 | 0.62x |
| gemm_512 | 0.239 | 0.233 | 0.764 | 0.879 | 0.411 | 0.97x |
| gemm_1024 | 2.010 | 1.948 | 6.081 | 6.229 | 1.223 | 0.97x |
| conv_stem_7x7s2 | 0.407 | 0.834 | 0.940 | 1.534 | 0.660 | **2.05x** |
| conv3x3_56x56_c64 | 0.260 | 0.279 | 0.803 | 1.034 | 0.389 | **1.07x** |
| conv3x3_28x28_c128 | 0.328 | 0.258 | 0.792 | 1.029 | 0.396 | 0.79x |
| conv3x3_14x14_c256 | 0.303 | 0.331 | 0.873 | 1.141 | 0.455 | **1.09x** |
| conv3x3_7x7_c512 | 0.385 | 0.459 | 0.976 | 1.132 | 0.540 | **1.19x** |
| conv3x3s2_56_c64 | 0.222 | 0.249 | 0.432 | 0.576 | 0.410 | **1.12x** |
| conv1x1_56x56_64to256 | 0.174 | 0.163 | 0.385 | 0.479 | 0.404 | 0.94x |
| dwconv3x3_56x56_c128 | 0.145 | 0.188 | 0.612 | 0.391 | 0.333 | **1.30x** |
| conv3x3_cifar_b32 | 0.771 | 4.422 | 2.442 | 3.030 | 0.538 | **3.17x** |
| conv1d_k3_l1024 | 0.218 | 0.292 | 0.705 | 0.964 | – | **1.34x** |
| conv3d_k3_16x32x32 | 0.951 | 7.754 | 3.724 | 4.906 | – | **3.92x** |
| convtrain3x3_b8_28_c128 | 7.743 | 10.205 | – | 17.995 | 3.169 | **1.32x** |
| convtrain3x3_b32_cifar | 4.638 | 20.120 | – | 7.691 | 1.569 | **1.66x** |
| convtrain7x7s2_b8_stem | 16.361 | 29.082 | – | 37.213 | 17.983 | **1.78x** |
| maxpool3x3s2_112_c64 | 0.190 | 0.839 | 0.050 | 0.349 | 0.333 | 0.27x |
| infer_resnet18_b1 | 6.432 | 10.089 | 14.300 | 17.994 | 6.704 | **1.57x** |
| infer_resnet18_b8 | 46.081 | 96.931 | 111.541 | 130.235 | 22.563 | **2.10x** |
| infer_resnet20_b1 | 0.422 | 2.096 | 0.443 | 1.286 | 3.187 | **1.05x** |
| infer_resnet20_b64 | 17.466 | 51.252 | 26.830 | 29.964 | 7.955 | **1.54x** |
| infer_simplecnn_b64 | 6.318 | 21.229 | 13.074 | 16.795 | 3.759 | **2.07x** |
| train_resnet20_b64 | 100.478 | 302.091 | – | 111.545 | 27.395 | **1.11x** |
| train_simplecnn_b64 | 37.849 | 107.242 | – | 63.097 | 17.534 | **1.67x** |
| train_resnet18_b8 | 217.839 | 260.162 | – | 460.659 | 93.723 | **1.19x** |

#### 1 thread

| workload | vanilla-core | pytorch | onnxruntime | tensorflow | pytorch-mps (GPU) | speedup vs best other CPU |
|---|---:|---:|---:|---:|---:|---:|
| gemm_256 | 0.065 | 0.031 | 0.327 | 0.423 | 0.295 | 0.47x |
| gemm_512 | 0.304 | 0.233 | 2.549 | 2.690 | 0.411 | 0.77x |
| gemm_1024 | 1.936 | 2.027 | 20.441 | 20.784 | 1.218 | **1.05x** |
| conv_stem_7x7s2 | 0.860 | 2.160 | 3.229 | 5.096 | 0.656 | **2.51x** |
| conv3x3_56x56_c64 | 0.415 | 0.436 | 2.630 | 3.327 | 0.393 | **1.05x** |
| conv3x3_28x28_c128 | 0.475 | 0.370 | 2.450 | 3.224 | 0.397 | 0.78x |
| conv3x3_14x14_c256 | 0.467 | 0.517 | 2.441 | 3.167 | 0.457 | **1.11x** |
| conv3x3_7x7_c512 | 0.525 | 0.654 | 2.948 | 3.537 | 0.540 | **1.25x** |
| conv3x3s2_56_c64 | 0.381 | 0.545 | 1.334 | 1.665 | 0.412 | **1.43x** |
| conv1x1_56x56_64to256 | 0.387 | 0.169 | 1.066 | 1.238 | 0.404 | 0.44x |
| dwconv3x3_56x56_c128 | 0.478 | 0.602 | 0.612 | 0.948 | 0.334 | **1.26x** |
| conv3x3_cifar_b32 | 1.584 | 5.301 | 8.231 | 9.941 | 0.545 | **3.35x** |
| conv1d_k3_l1024 | 0.520 | 0.360 | 2.269 | 2.960 | – | 0.69x |
| conv3d_k3_16x32x32 | 1.574 | 14.922 | 12.342 | 16.351 | – | **7.84x** |
| convtrain3x3_b8_28_c128 | 12.582 | 13.352 | – | 52.596 | 3.168 | **1.06x** |
| convtrain3x3_b32_cifar | 7.945 | 27.602 | – | 21.130 | 1.570 | **2.66x** |
| convtrain7x7s2_b8_stem | 36.925 | 58.362 | – | 91.485 | 18.004 | **1.58x** |
| maxpool3x3s2_112_c64 | 0.516 | 3.064 | 0.149 | 0.349 | 0.332 | 0.29x |
| infer_resnet18_b1 | 9.923 | 16.248 | 43.756 | 55.779 | 6.708 | **1.64x** |
| infer_resnet18_b8 | 73.842 | 142.633 | 341.617 | 422.148 | 22.652 | **1.93x** |
| infer_resnet20_b1 | 0.586 | 1.336 | 1.292 | 1.789 | 3.199 | **2.21x** |
| infer_resnet20_b64 | 35.578 | 76.060 | 81.881 | 96.796 | 7.969 | **2.14x** |
| infer_simplecnn_b64 | 13.898 | 34.984 | 42.002 | 55.361 | 3.754 | **2.52x** |
| train_resnet20_b64 | 210.679 | 350.487 | – | 337.365 | 28.299 | **1.60x** |
| train_simplecnn_b64 | 81.113 | 138.793 | – | 192.124 | 18.102 | **1.71x** |
| train_resnet18_b8 | 377.491 | 382.859 | – | 1377.704 | 92.848 | **1.01x** |

</details>

<details>
<summary><b>💻 ThinkPad, Ryzen 5 PRO 4650U</b> (AVX2+FMA), 6 threads and 1 thread</summary>

Machine: AMD Ryzen 5 PRO 4650U with Radeon Graphics (Windows 11), 3 interleaved rounds, median of per-round medians (ms, lower is better).

Versions: onnxruntime 1.32.0, pytorch 2.12.0+cpu, tensorflow 2.22.0, vanilla-core 0.1.0

#### 6 threads

| workload | vanilla-core | pytorch | onnxruntime | tensorflow | speedup vs best other CPU |
|---|---:|---:|---:|---:|---:|
| gemm_256 | 0.180 | 0.234 | 0.231 | 0.627 | **1.29x** |
| gemm_512 | 1.273 | 1.640 | 1.706 | 1.981 | **1.29x** |
| gemm_1024 | 10.623 | 15.018 | 17.307 | 11.405 | **1.07x** |
| conv_stem_7x7s2 | 1.438 | 1.776 | 1.563 | 2.901 | **1.09x** |
| conv3x3_56x56_c64 | 1.494 | 1.594 | 1.303 | 2.068 | 0.87x |
| conv3x3_28x28_c128 | 1.370 | 1.599 | 1.326 | 1.921 | 0.97x |
| conv3x3_14x14_c256 | 1.582 | 1.817 | 1.275 | 2.096 | 0.81x |
| conv3x3_7x7_c512 | 1.847 | 3.048 | 1.384 | 3.012 | 0.75x |
| conv3x3s2_56_c64 | 0.843 | 1.087 | 0.776 | 1.199 | 0.92x |
| conv1x1_56x56_64to256 | 0.844 | 1.220 | 0.830 | 1.520 | 0.98x |
| dwconv3x3_56x56_c128 | 0.344 | 0.480 | 0.293 | 0.862 | 0.85x |
| conv3x3_cifar_b32 | 3.800 | 4.457 | 4.141 | 4.639 | **1.09x** |
| conv1d_k3_l1024 | 1.165 | 1.635 | 1.772 | 1.974 | **1.40x** |
| conv3d_k3_16x32x32 | 6.231 | 47.761 | 7.504 | 5.411 | 0.87x |
| convtrain3x3_b8_28_c128 | 33.497 | 34.441 | – | 24.048 | 0.72x |
| convtrain3x3_b32_cifar | 13.033 | 14.183 | – | 10.264 | 0.79x |
| convtrain7x7s2_b8_stem | 52.287 | 77.563 | – | 54.902 | **1.05x** |
| maxpool3x3s2_112_c64 | 0.551 | 3.415 | 0.335 | 0.935 | 0.61x |
| infer_resnet18_b1 | 25.844 | 42.108 | 19.823 | 35.409 | 0.77x |
| infer_resnet18_b8 | 225.334 | 262.991 | 156.107 | 195.358 | 0.69x |
| infer_resnet20_b1 | 1.038 | 4.187 | 0.756 | 3.972 | 0.73x |
| infer_resnet20_b64 | 42.745 | 56.228 | 27.868 | 49.529 | 0.65x |
| infer_simplecnn_b64 | 25.354 | 38.619 | 17.828 | 24.756 | 0.70x |
| train_resnet20_b64 | 177.975 | 215.672 | – | 270.709 | **1.21x** |
| train_simplecnn_b64 | 93.614 | 112.269 | – | 133.059 | **1.20x** |
| train_resnet18_b8 | 699.251 | 846.431 | – | 863.120 | **1.21x** |

#### 1 thread

| workload | vanilla-core | pytorch | onnxruntime | tensorflow | speedup vs best other CPU |
|---|---:|---:|---:|---:|---:|
| gemm_256 | 0.442 | 0.501 | 0.426 | 0.741 | 0.96x |
| gemm_512 | 3.792 | 4.128 | 3.353 | 4.384 | 0.88x |
| gemm_1024 | 28.318 | 37.558 | 29.458 | 27.074 | 0.96x |
| conv_stem_7x7s2 | 3.859 | 3.436 | 3.392 | 5.457 | 0.88x |
| conv3x3_56x56_c64 | 3.550 | 3.026 | 2.877 | 3.687 | 0.81x |
| conv3x3_28x28_c128 | 3.594 | 3.154 | 2.724 | 3.433 | 0.76x |
| conv3x3_14x14_c256 | 3.693 | 3.711 | 2.802 | 3.695 | 0.76x |
| conv3x3_7x7_c512 | 4.436 | 5.497 | 3.610 | 3.964 | 0.81x |
| conv3x3s2_56_c64 | 2.010 | 1.839 | 1.465 | 1.948 | 0.73x |
| conv1x1_56x56_64to256 | 2.054 | 2.173 | 1.976 | 2.392 | 0.96x |
| dwconv3x3_56x56_c128 | 0.861 | 0.810 | 0.713 | 0.919 | 0.83x |
| conv3x3_cifar_b32 | 9.819 | 8.863 | 8.259 | 8.263 | 0.84x |
| conv1d_k3_l1024 | 3.251 | 3.165 | 3.116 | 3.032 | 0.93x |
| conv3d_k3_16x32x32 | 13.524 | 106.427 | 17.527 | 10.872 | 0.80x |
| convtrain3x3_b8_28_c128 | 87.482 | 73.838 | – | 54.938 | 0.63x |
| convtrain3x3_b32_cifar | 28.715 | 30.121 | – | 18.810 | 0.66x |
| convtrain7x7s2_b8_stem | 115.204 | 171.195 | – | 118.657 | **1.03x** |
| maxpool3x3s2_112_c64 | 1.479 | 11.232 | 0.850 | 0.996 | 0.57x |
| infer_resnet18_b1 | 69.694 | 82.932 | 44.818 | 56.737 | 0.64x |
| infer_resnet18_b8 | 487.588 | 599.210 | 360.818 | 415.060 | 0.74x |
| infer_resnet20_b1 | 1.735 | 3.953 | 1.175 | 3.172 | 0.68x |
| infer_resnet20_b64 | 113.699 | 120.600 | 73.571 | 92.412 | 0.65x |
| infer_simplecnn_b64 | 57.765 | 86.619 | 39.094 | 50.144 | 0.68x |
| train_resnet20_b64 | 417.113 | 379.579 | – | 410.967 | 0.91x |
| train_simplecnn_b64 | 196.029 | 240.966 | – | 231.838 | **1.18x** |
| train_resnet18_b8 | 1603.895 | 1640.494 | – | 1671.499 | **1.02x** |

</details>

## 🏗️ architecture

```mermaid
flowchart TD
    GR["graph/ 🧁<br/>ONNX import + export, graph optimizer,<br/>.vn model files, runtime (exec), calibrated quantization"]
    NN["nn/<br/>layers, models (ResNet, CNNs), optimizers,<br/>inference plans (prepare_inference)"]
    AG["autograd/<br/>Var, dynamic graph, backward functions"]
    K["kernels/<br/>conv, blocked inference kernels, pooling, norm,<br/>activations (SIMD exp/sigmoid/SiLU), low-precision<br/>weights (f16/q8/q4/q2/q1) + GPTQ, reductions, losses"]
    G["kernels/gemm/<br/>packed GEMM driver + microkernels<br/>(AVX2+FMA, AVX, NEON, Apple AMX, scalar)"]
    T["tensor/<br/>Tensor, shapes, aligned memory pool,<br/>RNG, .vt file I/O"]
    R["runtime/<br/>thread pool, CPU feature detection,<br/>per-ISA dispatch, CUDA driver (loaded at run time)"]
    CU["kernels/cuda.rs<br/>engine-written PTX: SGEMM (tiled, split-K),<br/>im2col, pooling; GPU tensors and convs"]
    GR --> K
    GR --> NN
    NN --> AG
    NN --> K
    AG --> K
    K --> G
    K --> CU
    CU --> R
    K --> T
    G --> R
    T --> R
```

| | |
|---|---|
| 🧮 **GEMM** | BLIS-style packed SGEMM with runtime-dispatched microkernels: AVX2+FMA 6×16, AVX 6×16, NEON 8×12, **Apple AMX 32×32** (the M1/M2/M3 matrix coprocessor, driven directly with hand-encoded instructions, no Accelerate), plus a portable fallback. Fused epilogues (bias, residual add, ReLU/ReLU6/LeakyReLU). |
| 🌀 **convolutions** | 1D / 2D / 3D, stride, padding, dilation, groups, depthwise. Picks per layer between a **direct (packing-free) conv** (an indirect microkernel reads straight from the input; strided convs go through a space-to-depth split), implicit-im2col GEMM, and dedicated depthwise kernels. |
| 🧊 **blocked inference** | On x86, inference keeps activations in a channel-blocked layout (8 channels per pixel side by side) from the first conv to global pooling: convs run as direct 6-pixel × 16-channel register tiles with no padding or im2col copies; depthwise convs, max-pool and pooling are plain 8-wide vector ops. |
| 🧁 **graph runtime** | Any supported ONNX model (own protobuf reader, constant folding of shape subgraphs) is imported into a small graph IR, then **optimized**: BatchNorm folded into convs in float64, conv + residual add + ReLU/ReLU6/LeakyReLU fused into one kernel call, `x·sigmoid(x)` → SiLU, `x·hardsigmoid(x)` → HardSwish, `erf` GELU patterns → GELU, Gemm/MatMul with constant weights → Linear. The executor lowers the result one-to-one onto the kernels, keeps activations channel-blocked between convs, and works in place on a value's last use. Graphs export back to standard ONNX (fused ops expanded again), verified in ONNX Runtime. |
| 💾 **.vn model files** | vanilla's own binary format, not a re-wrapped ONNX: a header and named chunks (meta, values, weight table, I/O map, program, data) holding the **already optimized** graph, so loading does no graph work. Every chunk and every weight carries a CRC-32 (any single flipped byte is caught), payloads are 64-byte aligned, and every count, rank, reference and size is bounds-checked on load. Weights are stored as f32 or as **f16 / q8 / q4 / q2 / q1** blocks. |
| 🪶 **low-precision weights** | Blocks of 32 weights with half-precision scales (q8: `d·q`; q4/q2: `d·q + m` with an error-minimising range search; q1: `m ± d`). `vn quantize --calib` runs **GPTQ** on real calibration images: each layer's rounding error is pushed onto the weights not yet rounded, weighted by the inverse input covariance, using blocked Cholesky and triangular inverses on the engine's own GEMM. Below 8 bits, stems, classifiers and depthwise convs stay at q8. Batch-1 linear layers read the compact blocks directly with AVX/F16C kernels; convs run on decoded weights at full fp32 speed. |
| 🔁 **autograd** | Dynamic graph, gradients only where needed, saved tensors freed as soon as backward has used them. Conv weight gradients use their own packing-free kernel. |
| 🧱 **layers** | Conv, Linear, BatchNorm, LayerNorm, GroupNorm, Max/Avg/GlobalAvg pooling, Dropout, ReLU, GELU, SiLU, Sigmoid, Tanh, softmax, cross-entropy (with label smoothing), MSE. ResNet-18 and CIFAR ResNets. |
| 🏋️ **optimizers** | SGD (momentum, Nesterov, weight decay), Adam, AdamW, with PyTorch semantics. |
| 🟩 **CUDA** | The NVIDIA driver library is opened at run time (nothing linked at build time, no toolkit, no cuBLAS/cuDNN). The engine generates its own PTX, which the driver compiles for the installed GPU: a register-tiled, double-buffered SGEMM with deterministic split-K and a fused bias + residual + ReLU epilogue, im2col, NaN-propagating max-pool and global pooling. ResNets and sequential CNNs run inference on the GPU via `infer_cuda`. |
| 🧵 **runtime** | A persistent thread pool (spin-then-park) defaulting to physical cores; CPU features detected once, kernels dispatched per ISA. |
| 🧠 **memory** | 64-byte-aligned buffers recycled through a size-class pool; copy-on-write tensors. |
| 💾 **interop** | PyTorch-compatible parameter names (`layer1.0.bn1.running_mean`, ...) and a simple `.vt` tensor file format (Python reader/writer in `bench/vt.py`). |

**What happens when you call a conv** (forward, training or inference):

```mermaid
flowchart TD
    A["conv(x, w)"] --> B{"depthwise?"}
    B -- yes --> DW["depthwise kernel<br/>(per-channel SIMD)"]
    B -- no --> C{"direct conv efficient?<br/>(few output channels per group,<br/>enough useful SIMD lanes)"}
    C -- yes --> P["pad + split by stride phase<br/>(per image, stays in L2)"]
    P --> D["direct conv<br/>indirect microkernel reads<br/>straight from the input"]
    C -- no --> I["implicit im2col<br/>(patches packed on the fly,<br/>never materialised)"]
    I --> G["packed GEMM"]
    D --> E["fused epilogue<br/>+ residual, + bias, activation<br/>(one pass over the output)"]
    G --> E
    DW --> E
    E --> Y["output"]
```

**Inside the GEMM** (BLIS-style blocking, picks a strategy from the matrix shape):

```mermaid
flowchart TD
    S["gemm(A, B)"] --> K{"small M×N,<br/>very long K?"}
    K -- yes --> SK["split K across threads,<br/>sum partial results"]
    K -- no --> M{"shape"}
    SK --> M
    M -- "A block fits in L1" --> F["fused mode:<br/>pack a panel, use it at once"]
    M -- "few columns, long K" --> WB["whole-B mode:<br/>pack B once,<br/>threads split rows of A"]
    M -- otherwise --> ST["standard mode:<br/>K blocks × column blocks × row blocks"]
    F --> U["microkernel<br/>(picked at startup)"]
    WB --> U
    ST --> U
    U --> X1["AVX2+FMA 6×16"]
    U --> X2["AVX 6×16"]
    U --> X3["NEON 8×12"]
    U --> X4["Apple AMX 32×32"]
    U --> X5["scalar 4×8"]
```

**Training step:**

```mermaid
flowchart TD
    FW["forward<br/>ops record themselves on the tape<br/>only if a gradient is needed"] --> L["loss"]
    L --> BW["backward<br/>walk the graph in reverse"]
    BW --> GI["input grads<br/>(conv with flipped weights,<br/>or GEMM + col2im when strided)"]
    BW --> GW["weight grads<br/>(packing-free kernel or GEMM)"]
    GI --> FR["saved tensors freed<br/>as soon as they are used"]
    GW --> FR
    FR --> OP["optimizer step<br/>SGD / Adam / AdamW"]
```

**`prepare_inference()`** turns a trained model into an inference plan once, ahead of time:

```mermaid
flowchart TD
    T["trained model"] --> BN["fold BatchNorm into conv<br/>weights and bias (in f64)"]
    BN --> PK["prepack weights for the GEMM<br/>and the blocked conv kernels"]
    PK --> FU["fuse residual add + ReLU<br/>into the conv epilogue"]
    FU --> R["inference plan:<br/>one kernel call per conv"]
    R --> X{"x86?"}
    X -- yes --> BL["convert to the blocked layout after the stem,<br/>stay blocked until global pooling"]
    X -- no --> PL["plain layout<br/>(AMX / NEON GEMM path)"]
```

Engine knobs (environment variables, for benchmarking and debugging): `VANILLA_NUM_THREADS`,
`VANILLA_ISA=scalar|avx|neon`, `VANILLA_BLOCKED=0|1`, `VANILLA_CONV_ALGO=direct|im2col`,
`VANILLA_DW_ALGO=direct|gemm`, `VANILLA_SPIN_US`, `VANILLA_CUDA_JIT_LOG=1`.

## 🗺️ roadmap

* q1 (and better q2) through quantization-aware fine-tuning: post-training 1-bit is unusable
  on every model tested. int8-activation conv kernels (VNNI / dot-product ISAs).
* x86 inference: the remaining ONNX Runtime lead on this old Ivy Bridge box is mostly
  1×1 convs, stem convs (3 input channels) and depthwise convs.

* CUDA: implicit-GEMM convs (no im2col buffer) and larger GEMM tiles to close the batch gap
  to cuDNN; GPU training.
* Apple GPU (Metal) backend.
* Plan-ahead `prepare_inference()`: per-layer kernel and tile choices for the exact shapes,
  optionally autotuned, with every buffer preallocated.
* Faster max-pool, 1×1 convs and small GEMMs on Apple silicon; the blocked layout for NEON.
* Winograd for 3×3 convs, but only if it passes the float64 accuracy gate.

## 🤝 license

[AGPL-3.0-or-later](LICENSE). Made with 🍦 and an unreasonable number of benchmark runs.
