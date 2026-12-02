# Lab 8 — Quantization and export

## 1. Goal

Quantize the Lab 7 models (oversized CNN, filters −50 %, KD student) after training, export them to
ONNX, and measure what int8 really changes: accuracy, file size and latency, alone and combined with
pruning and distillation. Then commit the project milestone (Lab 4 data pipeline, trained baseline,
`metrics.json`).

| Learning outcome | Evidence in this report |
|---|---|
| Quantize and reconstruct tensors by hand at several bit widths and measure the error | §3.1; `results/manual_quant.txt`, `manual_quant.png` |
| Apply and evaluate dynamic and static quantization with an appropriate backend | §3.2, §3.3; `results/dynamic_quant.txt`, `static_quant.txt` |
| Export to ONNX and verify numerical agreement with the original model | §3.4; `results/onnx_export.txt` |
| Select a deployment variant from accuracy, latency, size and platform constraints | §3.5; `results/compare.md`, `compare.png` |
| Project milestone | §3.6; `project/metrics.json`, `project/baseline_logreg.joblib` |

## 2. Method

**Hardware.** Laptop: AMD Ryzen 7 7445HS (6 cores / 12 threads), NVIDIA GeForce RTX 3050 6 GB Laptop
GPU, Windows 11 Home, on mains power. This is a different machine from Lab 7 (Ryzen 7 2700X, GTX 1060),
so absolute times are not comparable with Lab 7; the ratios are. Normal desktop programs were open.

**Software.** The pinned course environment of the root README: Python 3.11.8, torch 2.3.1 and
torchvision 0.18.1 (CUDA 12.1 build), onnx 1.16.1, onnxruntime 1.18.0. Quantized engines available:
`none, onednn, x86, fbgemm`. **Backend: `fbgemm`** (x86, the one the manual asks for on Intel/AMD).

**Models.** Lab 8 does not copy the Lab 7 code: `src/common.py` puts `lab07/src` on the path, and the Lab 7
data pipeline (`data.py`), both CNNs (`models.py`), the training loop (`engine.py`), filter removal
(`prune.py`, `prune_study.finetune`), the KD loss and student training (`distill.py`) and the latency
harness (`bench.py`) are imported unchanged. The checkpoints of Lab 7 are git-ignored, so the three
models were retrained with the Lab 7 settings, 3 seeds each (`src/train_variants.py`):

| variant | how | params | MACs | test acc (42 / 43 / 44) | mean ± std | Lab 7 |
|---|---|---|---|---|---|---|
| baseline | TeacherCNN, 15 epochs, SGD 0.02 cosine | 1 044 490 | 58.83 M | 92.55 / 92.83 / 92.77 % | **92.72 ± 0.15 %** | 92.73 ± 0.24 % |
| pruned | 50 % of the filters of every conv removed (L2 norm), 3-epoch fine-tune | 463 050 | 14.97 M | 92.35 / 92.44 / 92.29 % | **92.36 ± 0.08 %** | 92.30 ± 0.09 % |
| distilled | StudentCNN, `kd` loss (T = 4, α = 0.5), lr 0.04, clip 5, teacher = baseline seed 42 | 102 482 | 2.91 M | 92.22 / 92.02 / 92.36 % | **92.20 ± 0.17 %** | 92.18 ± 0.14 % |

All three reproduce Lab 7 within one standard deviation. Pruning drops the accuracy to 88.6–90.3 %
before fine-tuning; 3 epochs bring it back.

**Measurement.** Accuracy: full 10 000-image test set, mean ± std over seeds 42–44 (each seed's model
quantized separately). Test-set sampling error is about 0.26 pp at 92.5 %. Size: bytes of the saved
`state_dict` (or `.onnx` file). Latency: batch 1, CPU, the Lab 7 harness — 5 rounds × 200 runs after 100
warm-up runs per round, models in shuffled order in every round, median reported, 1 and 8 threads. In §3.5
all models are timed in **one** benchmark; separate runs of the same model differed by up to 50 %
(baseline fp32 at 1 thread: 2.11, 3.13, 2.12, 2.54 ms in four runs), so only ratios inside one table
should be compared. 8 threads is more than the 6 physical cores.

| File | Step | What it does |
|---|---|---|
| `config.yaml` | — | all settings (Lab 7 data/model/training settings + quantization, ONNX, latency) |
| `src/common.py`, `variants.py`, `quant.py` | — | config, paths, Lab 7 import, save/load of the variants, PTQ helpers |
| `src/train_variants.py` | 0 | retrain baseline / pruned / distilled, 3 seeds |
| `src/manual_quant.py` | 1 | symmetric int8 / int4 / int2, per-tensor vs per-channel |
| `src/dynamic_quant.py` | 2 | `quantize_dynamic` of the baseline |
| `src/static_quant.py` | 3 | fuse + calibrate on 500 training images + convert; calibration-set ablation |
| `src/onnx_export.py` | 4 | `torch.onnx.export`, 1e-4 check on the whole test set, ONNX Runtime latency |
| `src/compare.py` | 5 | all variants in one table and two plots |
| `project/train_baseline.py` | 6 | Lab 4 pipeline → baseline → `metrics.json` |

Run from the repository root, in this order:

```bash
python lab08/src/train_variants.py      # ~7 min on the GPU, downloads Fashion-MNIST
python lab08/src/manual_quant.py        # ~2 min
python lab08/src/dynamic_quant.py       # ~1 min
python lab08/src/static_quant.py        # ~2 min
python lab08/src/onnx_export.py         # ~1 min
python lab08/src/compare.py             # ~2 min
python lab08/project/train_baseline.py  # ~1 min, downloads UCI Adult
```

Checkpoints and ONNX files go to `data/lab08_ckpt/` (git-ignored).

**Reproducibility check.** All seven commands were run again in a fresh clone of the repository (no `data/`,
no checkpoints). Every accuracy, MSE, file size, calibration-ablation row and ONNX difference came out
identical to the committed results (training is deterministic on the same GPU); only the timings differ.

## 3. Results

### 3.1 Manual quantization of one weight tensor [20]

`results/manual_quant.{txt,csv}`, `manual_quant_model.csv`, `manual_quant.png`. Tensor: `conv3.weight` of the
seed-42 baseline, 128 × 64 × 3 × 3 = 73 728 weights, range [−0.149, 0.181].

Symmetric quantization with zero-point 0: scale = max|W| / qmax with qmax = 2^(b−1) − 1 (127, 7, 1);
q = clamp(round(W / scale), −qmax, qmax); Ŵ = q · scale. For int8 per-tensor, scale = 0.1813 / 127 =
0.001427; for example W = +0.021971 → q = +15 → Ŵ = +0.021409 (error 5.6e-4). The manual code matches
`torch.fake_quantize_per_tensor_affine` and `torch.fake_quantize_per_channel_affine` exactly (max
difference 0.0).

| bits | scheme | MSE | SQNR | max abs error | weights → 0 | levels used |
|---|---|---|---|---|---|---|
| 8 | per-tensor | 1.70e-7 | 35.1 dB | 0.0007 | 2.1 % | 187 / 255 |
| 8 | per-channel | **4.34e-8** | **41.1 dB** | 0.0007 | 1.0 % | 255 / 255 |
| 4 | per-tensor | 5.39e-5 | 10.1 dB | 0.0129 | 38.5 % | 14 / 15 |
| 4 | per-channel | **1.44e-5** | **15.9 dB** | 0.0129 | 17.9 % | 15 / 15 |
| 2 | per-tensor | 5.40e-4 | 0.1 dB | 0.0905 | **99.8 %** | 3 / 3 |
| 2 | per-channel | 4.30e-4 | 1.1 dB | 0.0893 | 89.2 % | 3 / 3 |

The same weight-only quantization applied to every conv and linear layer (biases and activations fp32),
test accuracy over 3 seeds:

| | fp32 | 8 bit | 4 bit | 2 bit |
|---|---|---|---|---|
| per-tensor | 92.72 ± 0.15 % | 92.71 ± 0.12 % | 92.61 ± 0.11 % | **10.69 ± 0.61 %** |
| per-channel | 92.72 ± 0.15 % | 92.72 ± 0.15 % | 92.65 ± 0.06 % | **73.28 ± 3.06 %** |

![manual quantization](results/manual_quant.png)

* **The error follows the uniform-quantizer model** MSE ≈ Δ²/12 with Δ = scale ∝ 1/qmax: from 8 to 4 bits it
  should grow (127/7)² = 329×; measured 317×. Each bit removed costs about 6 dB of SQNR.
* **Per-channel is 4× better here** (−6 dB at 8 and 4 bits), because the output channels of conv3 have very
  different ranges: max|W| per channel goes from 0.030 to 0.181 (6.0×). With one scale, a narrow channel
  uses only a few of the levels; at 8 bits per-tensor only 187 of the 255 levels occur at all. The maximum
  error is the same in both schemes because it comes from the widest channel, whose scale is identical.
* **4 bits are almost free for accuracy** (−0.1 pp) although 38.5 % of conv3's weights become zero per-tensor:
  the weights are concentrated near 0 (panel b), and the network tolerates that noise.
* **2 bits break post-training quantization.** The levels are {−scale, 0, +scale}: every |W| < scale/2 = 0.091
  becomes 0, which is 99.8 % of conv3 per-tensor, and the model falls to chance (10.7 %). Per-channel keeps
  10.8 % of the weights and 73 % accuracy, still far too low. This bit width needs quantization-aware
  training (§10.5.5.2), not PTQ.

### 3.2 Dynamic quantization [20]

`results/dynamic_quant.{txt,csv}`. `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, torch.qint8)`,
backend **fbgemm**. Only `fc1` and `fc2` are replaced (by `torch.ao.nn.quantized.dynamic.Linear`): int8
weights stored ahead of time, the activation scale computed for every input at run time. The four
convolutions stay fp32 — PyTorch's dynamic quantization covers only Linear / RNN layers.

| model | test acc | file | CPU 1 thread | CPU 8 threads |
|---|---|---|---|---|
| baseline fp32 | 92.72 ± 0.15 % | 4.183 MB | 2.112 ms | 1.266 ms |
| dynamic int8 | 92.71 ± 0.17 % | **1.772 MB (2.36× smaller)** | 2.189 ms (**0.96×**) | 1.361 ms (0.93×) |

Per-seed accuracy changes: −0.03, +0.00, +0.01 pp.

**Size improves, latency does not, and the Lab 7 layer table says why.** The Linear layers hold 804 096 of
the 1 044 490 parameters (77.0 %), so quantizing them shrinks the file 2.36×. But they do 0.80 M of the 58.83 M
MACs (1.4 %). Dynamic quantization leaves the 98.6 % of the work that is in the convolutions in fp32 and adds
a quantize step to every Linear call, so the model is 4–7 % slower. Dynamic PTQ is the right tool for
Linear-dominated models (LSTMs, Transformers, MLPs); for this CNN it is only a storage method.

### 3.3 Static quantization and calibration [20]

`results/static_quant.{txt,csv}`, `calibration_ablation.csv`. Conv+ReLU (×4) and Linear+ReLU fused,
`QuantStub`/`DeQuantStub` added with `QuantWrapper`, `get_default_qconfig("fbgemm")` (weights int8
per-channel symmetric with a min/max observer; activations quint8 per-tensor with a histogram observer and
`reduce_range=True`, i.e. 7-bit, 0…127), calibration on **500 random training images** (seed 0; 38–67
images per class), then `convert`. Every layer runs on int8 kernels.

| model | test acc | file | CPU 1 thread | CPU 8 threads |
|---|---|---|---|---|
| baseline fp32 | 92.72 ± 0.15 % | 4.183 MB | 3.129 ms | 1.848 ms |
| static int8 | 92.71 ± 0.12 % | **1.066 MB (3.92× smaller)** | **1.078 ms (2.90×)** | 0.908 ms (2.03×) |

Per-seed accuracy changes: +0.02, −0.04, −0.01 pp; top-1 agreement with fp32 99.09–99.18 %. The file is
3.92× and not 4× smaller because of the stored scales and zero-points. Unlike §3.2, the convolutions now run
in int8, so the latency falls about 3×.

**Why the calibration subset must represent real data.** Static quantization fixes the scale and
zero-point of every activation tensor during calibration. At inference a value outside the calibrated
range is **clipped**, and a value inside is rounded to a step of `scale`. With real images the input range
comes out as [−0.80, 2.03] (scale 0.0223, zero-point 36), which is exactly the range of a normalized
Fashion-MNIST pixel: black = −0.81, white = 2.02. Unrepresentative data moves these ranges. Same weights
(seed 42, fp32 92.55 %), only the calibration data changes:

| calibration set | test acc | input scale | conv1 scale | fc1 scale |
|---|---|---|---|---|
| 500 random training images, 5 different subsets | **92.56 ± 0.05 %** | 0.0223 | 0.029–0.030 | 0.072–0.079 |
| 10 random training images | 92.52 % | 0.0223 | 0.0308 | 0.0613 |
| 500 images of one class (Trouser) | 92.54 % | 0.0223 | 0.0309 | 0.0583 |
| 500 images of one class (Bag) | 92.62 % | 0.0223 | 0.0275 | 0.0718 |
| 500 Gaussian-noise images, std 1 | 92.46 % | 0.0639 | 0.0307 | 0.0517 |
| 500 Gaussian-noise images, std 10 (range too wide) | **87.98 %** | 0.6214 | 0.2740 | 0.5062 |
| 500 black images (range too narrow) | **76.31 %** | 0.0064 | 0.0094 | 0.0078 |
| 500 white images | **52.67 %** | 0.0159 | 0.0241 | 0.0236 |

* **Range too narrow → clipping.** Black images give an input range of about [−0.81, 0]: every brighter pixel
  is cut to 0, and so are the activations later on (fc1 scale 10× too small); −16 pp. White images give
  [0, 2.02]: the black background, most of every image, is moved up to 0; −40 pp.
* **Range too wide → coarse rounding.** Noise with std 10 makes the input step 28× larger (0.62, i.e. only about
  5 levels between black and white): −4.6 pp. Clipping destroys more than rounding.
* **Mild mismatch is tolerated here** — one class, 10 images or unit noise stay within 0.1 pp — because every
  Fashion-MNIST image has a black background and a bright object, so the input range is the same, and the
  histogram observer chooses the range that minimizes the quantization error instead of taking the raw
  min/max. The 5 random subsets differ by only ±0.05 pp.
* In deployment the risk is data the calibration never saw: another camera, lighting, normalization or a
  rare class whose activations are larger. Those values are clipped silently, without any error. The
  calibration set must therefore come from the same distribution and preprocessing as the production
  inputs and cover their variety; 500 random training images do that for this data set.

### 3.4 ONNX export and validation [20]

`results/onnx_export.{txt,csv}`. `torch.onnx.export(model, x, path, opset_version=17, dynamic_axes={batch})`
(as in Lab 7 `latency.py`, with a dynamic batch axis), `onnx.checker.check_model`, then ONNX Runtime 1.18
(CPU execution provider, all graph optimizations). Outputs compared on all 10 000 test images, in batches
of 1 000 (which also tests the dynamic axis).

| model (seed 42) | ONNX file | nodes | max \|torch − ORT\| | ≤ 1e-4 | argmax agreement | acc torch / ORT | 1 thread torch → ORT | 8 threads torch → ORT |
|---|---|---|---|---|---|---|---|---|
| baseline | 4.180 MB | 14 | 1.14e-5 | **PASS** | 100 % | 92.55 / 92.55 % | 2.123 → **1.121 ms** (1.9×) | 1.258 → **0.363 ms** (3.5×) |
| pruned | 1.855 MB | 14 | 1.14e-5 | **PASS** | 100 % | 92.35 / 92.35 % | 0.886 → 0.309 ms (2.9×) | 0.671 → 0.134 ms (5.0×) |
| distilled | 0.412 MB | 12 | 1.14e-5 | **PASS** | 100 % | 92.22 / 92.22 % | 0.330 → 0.077 ms (4.3×) | 0.357 → 0.058 ms (6.2×) |

* The largest difference is 1.1e-5, 9× below the tolerance (mean 5e-7); it is float32 rounding from a
  different order of operations. The graph contains only Conv, Relu, MaxPool, Flatten and Gemm.
* **ONNX Runtime is 1.9–6.2× faster than eager PyTorch for the same fp32 weights**, more for small models:
  eager PyTorch has a fixed per-operator dispatch cost that dominates when the operators are tiny. In the
  common benchmark of §3.5, PyTorch static int8 is still faster on 1 thread (0.84 vs 1.18 ms for the fp32
  baseline in ORT), but on 8 threads the fp32 model in ORT is 2× faster than PyTorch int8 (0.35 vs 0.71 ms).
  The runtime matters about as much as the number format.

### 3.5 Combined variants and deployment choice [20]

`results/compare.{md,csv,txt}`, `compare.png`. Pruned+quant and distilled+quant use static int8 (the only
scheme that quantizes the convolutions, which do 98.6 % of the MACs). One benchmark for all rows.

| Variant | Precision | Params | MACs (M) | Test acc (%) | Δ acc (pp) | File (MB) | Size × | Latency 1 thr (ms) | Speed-up × | Latency 8 thr (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | fp32 | 1,044,490 | 58.83 | 92.72 ± 0.15 | +0.00 | 4.183 | 1.0 | 2.536 | 1.00 | 1.373 |
| pruned | fp32 | 463,050 | 14.97 | 92.36 ± 0.08 | −0.36 | 1.857 | 2.3 | 0.937 | 2.71 | 0.731 |
| distilled | fp32 | 102,482 | 2.91 | 92.20 ± 0.17 | −0.52 | 0.414 | 10.1 | 0.336 | 7.54 | 0.375 |
| dynamic quant | dynamic int8 | 1,044,490 | 58.83 | 92.71 ± 0.17 | −0.01 | 1.772 | 2.4 | 2.609 | 0.97 | 1.524 |
| static quant | static int8 | 1,044,490 | 58.83 | 92.71 ± 0.12 | −0.01 | 1.066 | 3.9 | 0.838 | 3.03 | 0.710 |
| pruned+quant | static int8 | 463,050 | 14.97 | 92.41 ± 0.12 | −0.30 | 0.482 | 8.7 | 0.540 | 4.69 | 0.624 |
| distilled+quant | static int8 | 102,482 | 2.91 | 92.19 ± 0.19 | −0.53 | **0.116** | **36.0** | 0.360 | 7.04 | 0.492 |
| pruned+dynamic * | dynamic int8 | 463,050 | 14.97 | 92.36 ± 0.11 | −0.36 | 0.650 | 6.4 | 1.033 | 2.45 | 0.886 |
| distilled+dynamic * | dynamic int8 | 102,482 | 2.91 | 92.20 ± 0.24 | −0.52 | 0.151 | 27.8 | 0.433 | 5.86 | 0.540 |
| baseline ONNX Runtime * | fp32 (ORT) | 1,044,490 | 58.83 | 92.55 (seed 42) | +0.00 | 4.180 | 1.0 | 1.182 | 2.15 | **0.346** |

\* extra rows. ONNX Runtime: the exported seed-42 baseline, Δ against the PyTorch seed-42 model.

![variants](results/compare.png)

* **Quantization costs nothing in accuracy in any family** (−0.01, +0.05, −0.01 pp, all far inside the seed
  spread). The accuracy of a variant is decided by its architecture: pruning −0.36 pp, distillation −0.52 pp.
* **Size reductions multiply**: static int8 gives 3.9× on top of anything; with pruning 8.7×, with the student
  36× (4.18 MB → 116 kB).
* **Speed-ups do not multiply for small models.** int8 makes the baseline 3.0× faster and the pruned model 1.7×
  faster (0.94 → 0.54 ms), but the student not at all (0.34 → 0.36 ms; at 8 threads it is even slower, 0.38 →
  0.49 ms). With 2.9 M MACs the fixed cost of the quantize / dequantize steps and of each operator call is
  larger than the arithmetic saved.
* **Threads help only the large models**: the baseline gains 1.8× from 8 threads, the student none (and 8 is
  more than the 6 physical cores).

**Deployment choice**

| target | typical constraint | choice | reason |
|---|---|---|---|
| **Cloud** | accuracy first, throughput and cost per request, many cores, no size limit | **baseline, fp32, ONNX Runtime** | full accuracy with no quantization risk, and the fastest row of the table with threads (0.35 ms at 8 threads, 4× faster than PyTorch fp32). Static int8 is the next step if CPU cost dominates. |
| **Edge** (gateway, Raspberry-Pi-class CPU, MBs of RAM, few cores) | real time on a weak CPU, no accuracy loss | **static quant (baseline int8)** | same accuracy as fp32 (92.71 %), 1.07 MB, 3× faster on one thread. If power is tight: pruned+quant. |
| **Mobile** (phone app, battery, app size) | energy per inference, download size, accuracy | **pruned+quant** | 0.48 MB (8.7×), 4.7× faster on one thread (less energy per inference), −0.30 pp. On a phone both pruned+quant and distilled+quant are far below any latency budget, so the higher accuracy decides; int8 also maps to mobile NPUs / DSPs (NNAPI, Core ML). |
| **TinyML** (microcontroller, ~256 kB–1 MB flash, ≤ 256 kB SRAM, often no FPU) | hard memory limit, integer-only arithmetic | **distilled+quant** | the only variant that fits with margin: 116 kB of int8 weights, largest activation 16 × 28 × 28 = 12.5 kB in int8, 2.9 M MACs. Only full-integer static quantization runs on an MCU (dynamic needs float activations). Costs −0.53 pp. |

These latencies are from an x86 laptop. On an ARM phone or a Cortex-M the absolute values (and possibly the
order of close rows) change, so the choice must be confirmed on the device; the size and accuracy columns
carry over directly.

### 3.6 Project milestone [15]

`project/train_baseline.py`, `project/metrics.json`, `project/baseline_logreg.joblib`, `project/train_baseline.txt`.

The script runs the **whole Lab 4 data pipeline** (`lab04/src/pipeline.py`: ingest from OpenML, schema / range
/ missing / duplicate validation, leak-free 70/30 split and cleaning fitted on train, derived features,
label-quality audit, data card, SHA256 of the processed data). It then trains the final Lab 4 baseline (impute
+ clip → `capital_net`, `hours_per_age` → StandardScaler + OneHotEncoder → LogisticRegression C = 1) on the
34 165 training rows, saves the fitted pipeline (15 kB), checks that the reloaded file predicts identically,
and writes `metrics.json`:

| metric (14 653 test rows) | value |
|---|---|
| **F1 (>50K)** | **0.6696** |
| accuracy | 0.8578 (majority class: 0.7607) |
| precision / recall | 0.7537 / 0.6024 |
| ROC AUC | 0.9096 |
| processed data SHA256 | `dd945be0…df41c` (the same as in `lab04/results/data_version.yaml`) |
| config SHA256 (LF line endings) | `ccfc2b59…bd028` (the same as Lab 4) |
| predict 1 row | 15.8 ms median (pandas + scikit-learn overhead, not the linear model) |

**Reproducibility check.** Lab 4 promised that a rerun reproduces every file. On this machine: raw content
hash, processed train / test hashes, accuracy and F1 are identical to the committed Lab 4 results. Three
files differed and were *not* committed: the logistic-regression coefficients in `features.csv` differ in the
6th–11th significant digit (floating point on a different CPU; accuracy and F1 unchanged), the hash of the downloaded `.gz` file differs
(the server compressed the same ARFF differently), and the hash of `config.yaml` differs because git on
Windows (`core.autocrlf=true`) checks it out with CRLF line endings — so `metrics.json` hashes the
LF-normalized text. One environment fix was needed: `api.openml.org` no longer serves the v1 JSON API (it
answers with an HTML 404 page), and scikit-learn 1.5.0 has that host hard-coded, so the script points it to
`https://openml.org/`. The data file and its MD5 check are unchanged.

## 4. Conclusion

1. **8-bit post-training quantization is free for this model**: static int8 keeps the accuracy (92.71 vs 92.72 %),
   makes the file 3.9× smaller and the CPU latency about 3× lower. 4 bits still work for the weights (−0.1 pp
   per-channel); 2 bits do not (10.7 % per-tensor, 73 % per-channel) and would need QAT.
2. **Per-channel scales matter more the lower the bit width**: 4× lower MSE at 8 and 4 bits, and the difference
   between chance and 73 % at 2 bits, because conv3's channels differ 6× in range.
3. **Dynamic quantization is a storage method for a CNN**: it quantizes the 77 % of the parameters that are in
   fc1 but only 1.4 % of the work, so the file is 2.4× smaller and the latency unchanged.
4. **Calibration data sets the activation ranges, so it must look like production data.** Five random 500-image
   subsets agree to ±0.05 pp; a range that is too narrow (black or white images) costs 16–40 pp through clipping,
   one that is too wide (noise × 10) costs 4.6 pp through rounding.
5. **ONNX export is exact** (max difference 1.1e-5 < 1e-4, identical predictions) and ONNX Runtime alone is
   1.9–6.2× faster than eager PyTorch — for the baseline 1.9–3.5×, about as much as int8 (3.0×). For small
   models the runtime overhead, not the arithmetic, sets the latency, which is also why int8 does not speed
   up the student.
6. **The techniques stack for size, not always for speed**: student + int8 is 36× smaller than the baseline for
   −0.53 pp, but no faster than the fp32 student.

Limits: one easy data set and one x86 CPU, no measurement on a phone or MCU; eager-mode PyTorch PTQ only
(ONNX Runtime's own int8 quantization was not tried); 3 seeds for accuracy, one model (seed 42) for size and
latency; laptop timings vary up to 50 % between runs, so only ratios within one benchmark are used.
