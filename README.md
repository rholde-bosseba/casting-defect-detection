# Casting-defect detection — CNN and transfer learning

Binary classification (`def_front` = defect, `ok_front` = good part) on images of
cast-metal pump impellers. Four models (PyTorch and TensorFlow, scratch and
transfer learning), evaluated on a frozen test set, exported to ONNX with a
standalone inference script.

**Dataset**: [Real-life industrial dataset of casting product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (Kaggle, ravirajsinh45, CC BY-NC-ND 4.0).

**Full report**: [REPORT.md](REPORT.md) (français) · [REPORT_en.md](REPORT_en.md) (English)

## Headline results

Test set (n = 715: 453 defects / 262 good parts), tuned threshold (recall = 1.0 on
validation):

| Model               | Framework  |     Params | Threshold |  FN |  FP | Recall | Precision |        F1 |     Size |
| ------------------- | ---------- | ---------: | --------: | --: | --: | -----: | --------: | --------: | -------: |
| `pt_scratch_cnn`    | PyTorch    |    388,577 |    0.0916 |   0 |   1 |  1.000 |     0.998 | **0.999** |  1.57 MB |
| `tf_mobilenetv2_ft` | TensorFlow |  2,191,041 |    0.0720 |   0 |   7 |  1.000 |     0.985 |     0.992 |  9.63 MB |
| `pt_resnet18_ft`    | PyTorch    | 11,177,025 |    0.1461 |   0 |  10 |  1.000 |     0.978 |     0.989 | 44.79 MB |
| `tf_scratch_cnn`    | TensorFlow |    388,577 |    0.0633 |   0 |  11 |  1.000 |     0.976 |     0.988 |  1.63 MB |

**Deployment model**: `pt_resnet18_ft`, chosen on validation (lowest val loss = 0.0051),
exported to ONNX. At threshold 0.5 it is perfect on test (0 FN, 0 FP); at the tuned
threshold (0.1461) it makes 10 FP. See REPORT.md §4.6 for the calibration analysis.

**ONNX parity**: max |ONNX − PyTorch| on test = 6×10⁻⁶, identical FN/FP.

## Repository layout

```text
.
├── models/       # predict.py + defect_detector.onnx (+ .onnx.data) ← deployable
├── reports/      # metrics, thresholds, figures, split
├── data/         # empty (dataset not redistributed; see data/README.md)
├── REPORT.md     # full report (français)
├── REPORT_en.md  # full report (English)
└── README.md     # this file
```

## Run inference

Dependencies: `numpy`, `onnxruntime`, `pillow`.

```bash
cd models
python predict.py path/to/image.jpg
python predict.py path/to/folder/ --csv out.csv

```
