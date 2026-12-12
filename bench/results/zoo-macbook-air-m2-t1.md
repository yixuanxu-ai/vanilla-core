threads=1 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 9.76 | 19.57 | **2.01x** |
| densenet121 | 19.64 | 72.33 | **3.68x** |
| efficientnet_b0 | 22.81 | 23.19 | **1.02x** |
| mnasnet1_0 | 12.75 | 15.35 | **1.20x** |
| mobilenet_v2 | 11.38 | 10.25 | 0.90x |
| mobilenet_v3_large | 9.97 | 11.14 | **1.12x** |
| mobilenet_v3_small | 4.41 | 4.86 | **1.10x** |
| regnet_y_400mf | 9.27 | 12.78 | **1.38x** |
| resnet18 | 9.95 | 43.72 | **4.39x** |
| resnet50 | 21.68 | 92.25 | **4.26x** |
| squeezenet1_1 | 4.09 | 8.28 | **2.03x** |
