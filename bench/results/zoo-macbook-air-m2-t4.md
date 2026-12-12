threads=4 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 5.85 | 8.94 | **1.53x** |
| densenet121 | 15.54 | 23.98 | **1.54x** |
| efficientnet_b0 | 9.04 | 7.43 | 0.82x |
| mnasnet1_0 | 4.68 | 4.84 | **1.04x** |
| mobilenet_v2 | 4.26 | 3.63 | 0.85x |
| mobilenet_v3_large | 4.13 | 3.94 | 0.95x |
| mobilenet_v3_small | 2.00 | 1.81 | 0.90x |
| regnet_y_400mf | 5.86 | 4.75 | 0.81x |
| resnet18 | 6.49 | 14.76 | **2.27x** |
| resnet50 | 15.20 | 30.73 | **2.02x** |
| squeezenet1_1 | 1.99 | 3.01 | **1.51x** |
