threads=1 batch=1 rounds=3 onnxruntime 1.32.0

| model | vanilla-core (ms) | onnxruntime (ms) | speedup |
|---|---:|---:|---:|
| alexnet | 73.15 | 50.43 | 0.69x |
| densenet121 | 191.14 | 149.50 | 0.78x |
| efficientnet_b0 | 46.08 | 40.49 | 0.88x |
| mnasnet1_0 | 23.14 | 18.62 | 0.80x |
| mobilenet_v2 | 22.44 | 19.93 | 0.89x |
| mobilenet_v3_large | 17.84 | 15.55 | 0.87x |
| mobilenet_v3_small | 6.15 | 5.26 | 0.86x |
| regnet_y_400mf | 25.56 | 23.72 | 0.93x |
| resnet18 | 106.12 | 83.37 | 0.79x |
| resnet50 | 238.48 | 195.53 | 0.82x |
| squeezenet1_1 | 27.73 | 18.11 | 0.65x |
| vgg11_bn | 485.11 | 378.71 | 0.78x |
