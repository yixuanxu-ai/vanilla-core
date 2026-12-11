threads=4 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 41.66 | 41.33 | 0.99x |
| densenet121 | 120.38 | 102.28 | 0.85x |
| efficientnet_b0 | 27.34 | 27.21 | 1.00x |
| mnasnet1_0 | 13.23 | 12.55 | 0.95x |
| mobilenet_v2 | 13.61 | 13.88 | **1.02x** |
| mobilenet_v3_large | 11.48 | 11.29 | 0.98x |
| mobilenet_v3_small | 4.19 | 4.08 | 0.97x |
| regnet_y_400mf | 15.51 | 16.84 | **1.09x** |
| resnet18 | 52.31 | 54.40 | **1.04x** |
| resnet50 | 128.93 | 132.05 | **1.02x** |
| squeezenet1_1 | 15.71 | 12.36 | 0.79x |
| vgg11_bn | 259.56 | 269.80 | **1.04x** |
