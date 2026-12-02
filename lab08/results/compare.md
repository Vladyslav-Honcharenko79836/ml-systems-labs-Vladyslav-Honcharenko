| Variant | Precision | Params | MACs (M) | Test acc (%) | Δ acc (pp) | File (MB) | Size × | Latency 1 thr (ms) | Speed-up × | Latency 8 thr (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | fp32 | 1,044,490 | 58.83 | 92.72 ± 0.15 | +0.00 | 4.183 | 1.0 | 2.536 | 1.00 | 1.373 |
| pruned | fp32 | 463,050 | 14.97 | 92.36 ± 0.08 | -0.36 | 1.857 | 2.3 | 0.937 | 2.71 | 0.731 |
| distilled | fp32 | 102,482 | 2.91 | 92.20 ± 0.17 | -0.52 | 0.414 | 10.1 | 0.336 | 7.54 | 0.375 |
| dynamic quant | dynamic int8 | 1,044,490 | 58.83 | 92.71 ± 0.17 | -0.01 | 1.772 | 2.4 | 2.609 | 0.97 | 1.524 |
| static quant | static int8 | 1,044,490 | 58.83 | 92.71 ± 0.12 | -0.01 | 1.066 | 3.9 | 0.838 | 3.03 | 0.710 |
| pruned+quant | static int8 | 463,050 | 14.97 | 92.41 ± 0.12 | -0.30 | 0.482 | 8.7 | 0.540 | 4.69 | 0.624 |
| distilled+quant | static int8 | 102,482 | 2.91 | 92.19 ± 0.19 | -0.53 | 0.116 | 36.0 | 0.360 | 7.04 | 0.492 |
| pruned+dynamic * | dynamic int8 | 463,050 | 14.97 | 92.36 ± 0.11 | -0.36 | 0.650 | 6.4 | 1.033 | 2.45 | 0.886 |
| distilled+dynamic * | dynamic int8 | 102,482 | 2.91 | 92.20 ± 0.24 | -0.52 | 0.151 | 27.8 | 0.433 | 5.86 | 0.540 |
| baseline ONNX Runtime * | fp32 (ORT) | 1,044,490 | 58.83 | 92.55 (seed 42) | +0.00 | 4.180 | 1.0 | 1.182 | 2.15 | 0.346 |

\* extra rows, not required by the lab. ONNX Runtime: the exported fp32 baseline of seed 42 (accuracy from results/onnx_export.csv, Δ against the PyTorch seed-42 model), timed in the same benchmark as the other rows.
