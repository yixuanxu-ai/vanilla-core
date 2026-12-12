threads=6 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 16.77 | 13.07 | 0.78x |
| densenet121 | 49.07 | 33.55 | 0.68x |
| efficientnet_b0 | 10.33 | 9.68 | 0.94x |
| mnasnet1_0 | 5.17 | 4.48 | 0.87x |
| mobilenet_v2 | 5.81 | 4.89 | 0.84x |
| mobilenet_v3_large | 4.95 | 4.90 | 0.99x |
| mobilenet_v3_small | 2.08 | 2.25 | **1.08x** |
| regnet_y_400mf | 6.83 | 6.49 | 0.95x |
| resnet18 | 17.12 | 15.45 | 0.90x |
| resnet50 | 44.44 | 36.59 | 0.82x |
| squeezenet1_1 | 6.51 | 3.91 | 0.60x |
