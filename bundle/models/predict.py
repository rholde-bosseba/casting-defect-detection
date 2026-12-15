"""
Defect detector for casting parts -- standalone inference.

Entry contract (identical to training, step 2):
  grayscale, PIL bilinear resize to 224x224, float32 in [0,1], NCHW.
Normalisation is baked into the ONNX model.

Threshold is fixed at 0.146141: the highest value that achieved
recall=1.0 on the validation set.

Model files:
  defect_detector.onnx        graph (opset 18, batch 1)
  defect_detector.onnx.data   weights (external data)
Both files must live in the same directory as this script.

Usage:
  python predict.py image.jpg
  python predict.py folder/ --csv out.csv
"""
import sys
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL = Path(__file__).parent / "defect_detector.onnx"
THRESHOLD = 0.146141
IMG_SIZE = 224


def load_gray(path, size=IMG_SIZE):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR),
                          dtype=np.float32)


def predict_one(sess, path):
    x = load_gray(path) / 255.0
    x = x[None, None].astype(np.float32)
    proba = float(sess.run(None, {"image": x})[0].reshape(-1)[0])
    return proba, proba >= THRESHOLD


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: python predict.py <image.jpg | folder> [--csv out.csv]")
        sys.exit(1)

    src = Path(args[0])
    csv_out = args[args.index("--csv") + 1] if "--csv" in args else None

    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])

    if src.is_file():
        files = [src]
    else:
        files = sorted(p for p in src.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    rows = []
    for f in files:
        proba, pred = predict_one(sess, f)
        label = "def_front" if pred else "ok_front"
        print(f"{f.name}: p={proba:.4f} -> {label}")
        rows.append((f.name, round(proba, 6), label))

    if csv_out:
        with open(csv_out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["filename", "probability", "predicted_label"])
            w.writerows(rows)
        print(f"Wrote {csv_out}")


if __name__ == "__main__":
    main()
