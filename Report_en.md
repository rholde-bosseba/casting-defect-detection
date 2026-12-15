# Casting-defect detection — CNN and transfer learning

**Task**: binary classification (`def_front` = defect, `ok_front` = good part) on images
of cast-metal pump impellers.
**Data**: *Real-life industrial dataset of casting product* (Kaggle, ravirajsinh45),
license CC BY-NC-ND 4.0.
**Goal**: automated visual quality control, prioritizing **recall on defects** (a missed
defect costs more than a false alarm).

---

## 1. Dataset

### 1.1 Inventory

8,648 JPEG images, **0 corrupted files**, 3 sources:

| Source | def_front | ok_front | Total | Def. ratio | Image size |
|---|---:|---:|---:|---:|---|
| `300_train` | 3,758 | 2,875 | 6,633 | 0.567 | 300×300 |
| `300_test` | 453 | 262 | 715 | 0.634 | 300×300 |
| `512_orig` | 781 | 519 | 1,300 | 0.601 | 512×512 |

- Each of the 300×300 and 512×512 folders has a single image size.
- All images are stored as RGB but **the 3 channels are identical** (`max |R−G| = 0`,
  `max |R−B| = 0` everywhere): these are grayscale images stored on 3 channels.
- The defect ratio differs between train (0.567) and test (0.634). This does not affect
  recall, but absolute precision is not directly comparable across the two splits.

### 1.2 Exact duplicates and train/test leakage

**64 byte-identical groups** (MD5), i.e. 128 files, all present both in `300_test` and in
`300_train`. All are `ok_front`; no conflicting labels.

Rule: the original test set is **frozen**. The 64 duplicates are removed from train
(step 2).

### 1.3 Augmentation and near-duplicates: two methods tested, neither kept

The 512×512 folder holds 1,300 originals; the 300×300 folder holds 7,348 (≈ 5.7× more).
The Kaggle description confirms that **augmentation techniques** were applied (rotations,
shearing, mirroring, zoom) to diversify the data.

Two methods were tested to recover near-duplicates, each with a **positive control**
(synthetic variants with known source) and a **negative control** (distinct originals):

| Method | Positive control (rank-1) | Negative control (false matches) | Verdict |
|---|---:|---:|---|
| 64-bit pHash, dihedral-invariant | — | 16.38% at distance 0, 52.38% at ≤ 2 | **discarded** |
| ResNet18 embeddings averaged over 8 symmetries | 41.7% | 100% at p5 threshold | **discarded** |

All parts in this dataset are identical impellers, centered, on the same background:
low-frequency signatures (pHash) and ImageNet features (embeddings) cannot distinguish
individual parts. **We therefore cannot confirm nor rule out** that augmented variants of
the same part exist across train, validation and test. This is a documented limitation,
not an absence of leakage.

---

## 2. Frozen split and preprocessing

- **Seed**: `SEED = 42`.
- **Removed from train**: 64 exact copies of test files (see §1.2).
- **Validation**: 15% sampled from train, stratified on class.
- **Final split** (saved in `splits/splits.csv`, MD5 `c07ba0d8603f0afed9faf9f82c990497`):

| Split | def_front | ok_front | Total | Def. ratio |
|---|---:|---:|---:|---:|
| train | 3,194 | 2,389 | 5,583 | 0.572 |
| val | 564 | 422 | 986 | 0.572 |
| test | 453 | 262 | 715 | 0.634 |

**Input contract shared by all 4 models**: grayscale image, resized to 224×224 with PIL
bilinear interpolation, `float32` in `[0, 1]`, NCHW layout. Each model embeds its own
normalisation (train mean/std for the scratch CNN, ImageNet stats for ResNet18, `[-1, 1]`
for MobileNetV2): `predict.py` has a single preprocessing step to apply.

**Augmentation** (train only, NumPy operations shared between PyTorch and Keras):
horizontal and vertical flips (p = 0.5), 90° rotations (k ∈ {0, 1, 2, 3}), mild
contrast (0.9–1.1) and brightness (±0.1) jitter. No zoom or strong crop: the impeller is
rotationally symmetric, and a crop could push a defect outside the frame and invalidate
the label.

---

## 3. Models and training

Four models, same training loop (AdamW, early stopping on validation loss, patience 5,
LR reduction on plateau), same augmentation, same split.

| Model | Framework | Parameters | Epochs run / best | Min val loss | Train time | Unstable epochs |
|---|---|---:|---|---:|---:|---:|
| `pt_scratch_cnn` | PyTorch | 388,577 | 30 / 29 | 0.0054 | 297 s | 6 |
| `pt_resnet18_ft` | PyTorch | 11,177,025 | 14 / 9 | **0.0051** | 164 s | 0 |
| `tf_scratch_cnn` | TensorFlow | 388,577 | 30 / 25 | 0.0091 | 340 s | 6 |
| `tf_mobilenetv2_ft` | TensorFlow | 2,191,041 | 15 / 14 | 0.0058 | 360 s | 0 |

**PyTorch ↔ Keras parity**: `tf_scratch_cnn` has exactly 388,577 parameters, matching
`pt_scratch_cnn`. This is the numerical proof that the same architecture is implemented
on both sides.

**Instability of the scratch CNNs**: both (PyTorch and Keras) show 6 epochs where
validation accuracy drops below 0.9, while PR-AUC stays ≥ 0.998. The ranking of images is
fine; only the logits shift as a whole, making threshold 0.5 unsuitable. Likely cause:
BatchNorm of a scratch network oscillates at LR = 1e-3. Pretrained models show no
unstable epoch.

**Methodological note**: validation is **nearly saturated** (1–2 missed defects out of
986 images depending on the model). It weakly discriminates models; the real comparison
happens on the test set.

---

## 4. Results

### 4.1 Validation (threshold 0.5)

| Model | Accuracy | Recall | Precision | FN | FP |
|---|---:|---:|---:|---:|---:|
| `pt_scratch_cnn` | 0.999 | 0.9982 | 1.0000 | 1 | 0 |
| `pt_resnet18_ft` | 0.999 | 0.9982 | 1.0000 | 1 | 0 |
| `tf_scratch_cnn` | 0.998 | 0.9965 | 1.0000 | 2 | 0 |
| `tf_mobilenetv2_ft` | 0.999 | 0.9982 | 1.0000 | 1 | 0 |

### 4.2 Threshold tuning (validation only)

**Rule**: target recall = 1.0 on validation (zero defect missed). We take the **highest
threshold** that achieves this recall. It is then applied **as-is to test**.

| Model | Tuned threshold | Validation FP at this threshold |
|---|---:|---:|
| `pt_scratch_cnn` | 0.0916 | 3 |
| `pt_resnet18_ft` | 0.1461 | 8 |
| `tf_scratch_cnn` | 0.0633 | 10 |
| `tf_mobilenetv2_ft` | 0.0720 | 7 |

### 4.3 Test (715 images: 453 defects, 262 good parts)

**At threshold 0.5**:

| Model | FN | FP | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| `pt_resnet18_ft` | **0** | **0** | 1.0000 | 1.0000 | **1.0000** |
| `tf_mobilenetv2_ft` | 1 | 0 | 0.9978 | 1.0000 | 0.9989 |
| `pt_scratch_cnn` | 2 | 0 | 0.9956 | 1.0000 | 0.9978 |
| `tf_scratch_cnn` | 2 | 0 | 0.9956 | 1.0000 | 0.9978 |

**At tuned threshold** (recall = 1.0 for all):

| Model | Threshold | FN | FP | Precision | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `pt_scratch_cnn` | 0.0916 | 0 | **1** | 0.9978 | **0.9989** | 0.9986 |
| `tf_mobilenetv2_ft` | 0.0720 | 0 | 7 | 0.9848 | 0.9923 | 0.9902 |
| `pt_resnet18_ft` | 0.1461 | 0 | 10 | 0.9784 | 0.9891 | 0.9860 |
| `tf_scratch_cnn` | 0.0633 | 0 | 11 | 0.9763 | 0.9880 | 0.9846 |

### 4.4 Latency and size

| Model | Size | GPU median | CPU median |
|---|---:|---:|---:|
| `pt_scratch_cnn` | 1.57 MB | 1.27 ms | 25.7 ms |
| `pt_resnet18_ft` | 44.79 MB | 3.60 ms | 32.6 ms |
| `tf_scratch_cnn` | 1.63 MB | 1.74 ms | 14.4 ms |
| `tf_mobilenetv2_ft` | 9.63 MB | 5.26 ms | 25.1 ms |

### 4.5 Shared errors

**10 good-part images** are misclassified by 2 to 3 models
(`cast_ok_0_1022`, `cast_ok_0_16`, `cast_ok_0_2869`, `cast_ok_0_62`: 3 models;
`cast_ok_0_1316`, `cast_ok_0_1426`, `cast_ok_0_259`, `cast_ok_0_2911`, `cast_ok_0_7560`,
`cast_ok_0_9926`: 2 models). These shared **hard negatives** point to ambiguous labels,
not to a model-specific failure.

### 4.6 Three observations

1. **Probability calibration varies strongly across models.**
   `pt_resnet18_ft` is **perfect at 0.5** (0 FN, 0 FP, F1 = 1.0) but makes **10 FP at the
   tuned threshold**. Conversely, `pt_scratch_cnn` has a lower tuned threshold (0.0916)
   and only concedes **1 FP**. Comparing two models by their threshold 0.5 is misleading;
   the Precision-Recall curve is the right tool.

2. **The validation choice remains consistent with test at 0.5.** `pt_resnet18_ft` is the
   best at 0.5. Only at the "recall = 1.0" threshold does `pt_scratch_cnn` win on F1 and
   FP count. This is a **deployment arbitration**, not a contradiction.

3. **Precision at the tuned threshold** is the cost of a perfect recall. Over 453 defects,
   none is missed; over 262 good parts, 1 to 11 are wrongly flagged, depending on model.

---

## 5. Deployment model choice

**Rule declared before looking at test**: in each framework, keep the model with the
lowest validation loss. Result: **`pt_resnet18_ft`** (0.0051) for PyTorch and
**`tf_mobilenetv2_ft`** (0.0066) for TensorFlow. This *a priori* choice is the one used
for ONNX export and Grad-CAM. All 4 models are still evaluated on test (§4.3), for
comparison.

Consequence to acknowledge: at the tuned threshold, `pt_resnet18_ft` makes **10 FP**
versus 1 for `pt_scratch_cnn`. This report documents it; that is the price of a rule set
before seeing the test, which is the methodologically correct practice.

---

## 6. Interpretability — Grad-CAM

Grad-CAM computed on `pt_resnet18_ft`, target layer `backbone.layer4[-1]` (last residual
block). Probabilities reloaded from `test_logits_pt_resnet18_ft.npy` (no re-inference):
the figure matches the table 4.3 metrics exactly. Three examples, fixed seed
(`SEED = 42`):

| Type | File | p(defect) | True class |
|---|---|---:|---|
| True positive | `cast_def_0_138.jpeg` | 1.0000 | def_front |
| False positive | `cast_ok_0_62.jpeg` | 0.1529 | ok_front |
| True negative | `cast_ok_0_5541.jpeg` | 0.0000 | ok_front |

The false positive `cast_ok_0_62.jpeg` is one of the hard negatives shared by 3 models
(§4.5): it is a label-edge case, not an isolated model error. Grad-CAM can help decide
between an unannotated defect and a model confusion.

Figure: `reports/figures/gradcam_pt_resnet18_ft.png` (2×3: raw image and overlay).
Log file: `reports/gradcam_examples.csv`.

---

## 7. Deployment

### 7.1 ONNX export

- **Exported model**: `pt_resnet18_ft`.
- **Operations**: ONNX graph, normalisation (grayscale → 3 channels + ImageNet stats)
  embedded, `sigmoid` embedded. The output is directly `P(defect)` in `[0, 1]`.
- **Opset**: **18** (PyTorch 2.11 cannot downgrade to 17).
- **Batch**: fixed at 1 (single-image, matches `predict.py`).
- **Format**: **external data**. Two files:

| File | Size | Role |
|---|---:|---|
| `defect_detector.onnx` | 0.12 MB | graph + metadata |
| `defect_detector.onnx.data` | 44.69 MB | weights |

Both files must **stay in the same folder**; `onnxruntime` loads the `.data` automatically
from the `.onnx` path.

**Validation**: `onnx.checker.check_model` → OK.

**PyTorch parity** over the 715 test images:

| Metric | Value |
|---|---:|
| max \|ONNX − PyTorch\| | **6×10⁻⁶** |
| mean | 0.000000 |
| p99 | 0.000000 |

ONNX and PyTorch metrics are **strictly identical**: same FN, same FP (FN = 0, FP = 10,
F1 = 0.9891 at threshold 0.1461).

### 7.2 `predict.py`

Standalone script (2.2 KB), dependencies: `numpy`, `onnxruntime`, `PIL`. CLI:

    python predict.py image.jpg
    python predict.py folder/ --csv out.csv

Input contract identical to training: grayscale, PIL bilinear 224×224, `float32` in
`[0, 1]`, NCHW. Threshold frozen at 0.1461 (step 7). Output: file name, probability,
label `def_front` or `ok_front`.

**Smoke test on 3 test images**:

| Source | True class | p(defect) | Prediction |
|---|---|---:|---|
| `cast_def_0_1059.jpeg` | def_front | 0.9998 | def_front |
| `cast_def_0_1547.jpeg` | def_front | 1.0000 | def_front |
| `cast_ok_0_1218.jpeg` | ok_front | 0.0034 | ok_front |

3/3 correct, with wide margins (defects near 1, good part 43× below the threshold).

### 7.3 Shipped files

| File | Size |
|---|---:|
| `models/predict.py` | 2.2 KB |
| `models/defect_detector.onnx` | 117.9 KB |
| `models/defect_detector.onnx.data` | 44,688.9 KB |
| `reports/deployment.json` | 0.5 KB |
| `reports/thresholds.json` | 0.3 KB |

---

## 8. Limitations and lessons

1. **Near-duplicate analysis is not feasible on this dataset.** pHash and ResNet18
   embeddings both fail to distinguish individual parts, which is expected: all parts are
   identical impellers photographed the same way. We cannot rule out that augmented
   variants of the same part exist across train, validation and test. **Documented
   limitation**, not absence of leakage.

2. **Exact train/test leakage**: 64 byte-identical copies, all `ok_front`. Removed from
   train; the original test set remains untouched. Without this removal, 64 test parts
   would have been memorised by the model.

3. **Validation nearly saturated** (1–2 FN / 986). It weakly discriminates models; test
   decides, and comparison must read the Precision-Recall curve, not threshold 0.5.

4. **Instability of the scratch CNNs**: 6 unstable epochs (out of 30) in both frameworks,
   with a stable PR-AUC. Likely cause: BatchNorm + LR 1e-3. Pretrained models show no
   such issue. Early stopping on validation loss protected the result.

5. **Framework choice for transfer learning**: Keras has no ResNet18. The
   PyTorch-vs-TensorFlow comparison is strictly valid only for the scratch CNN (same
   architecture on both sides). For transfer learning, we compare ResNet18 (11.2 M) and
   MobileNetV2 (2.2 M, designed for embedded): a meaningful size/speed compromise, not an
   equal-architecture comparison.

6. **Deployment details to know**:
   - ONNX in **opset 18** (PyTorch 2.11 cannot downgrade to 17);
   - **external data** (two files to ship together);
   - **batch fixed at 1** (the new exporter ignores `dynamic_axes`);
   - Keras fp32 / mixed-precision gap: 0.046 (scratch) and 0.164 (mobilenet) in logit,
     with no metric impact (fp32 weights have been saved).

---

## 9. Reproducibility

- **Seed**: `SEED = 42` (Python, NumPy, PyTorch, TensorFlow).
- **Split**: `splits/splits.csv`, MD5 `c07ba0d8603f0afed9faf9f82c990497`. Verified
  reproducible after a kernel restart.
- **Cache**: `cache/X_{train,val,test}.npy`, `cache/y_{train,val,test}.npy` (uint8).
- **Checkpoints**: `models/pt_scratch_cnn.pt`, `pt_resnet18_ft.pt`,
  `tf_scratch_cnn.keras`, `tf_mobilenetv2_ft.keras` (plus `_fp32.keras` variants).
- **Thresholds**: `reports/thresholds.json`.
- **Training logs**: `reports/history_*.csv`.

**To replay**: run the cells of the public Kaggle notebook
(`casting-defect-cnn-pytorch-tensorflow`) in order, with the dataset
`ravirajsinh45/real-life-industrial-dataset-of-casting-product` as input and a T4 GPU.