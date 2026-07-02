#!/usr/bin/env python3
"""
python3 predict.py some_image.jpg -> prints a single float in [0, 1]
0 = real photo, 1 = photo of a screen (recapture).

python3 predict.py some_image.jpg --explain -> also prints which
signals drove the score, in order of contribution. Useful for a fraud
product: when you flag someone, you want to be able to say why.

Needs: model.json (trained by train.py) sitting next to this file.
"""
import argparse
import json
import os
import sys
import time
import numpy as np

from features import extract, FEATURE_NAMES


def load_model(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")
    with open(path) as f:
        return json.load(f)


def predict(image_path, model=None, explain=False):
    model = model or load_model()
    x = extract(image_path)
    mean = np.array(model["mean"])
    std = np.array(model["std"])
    selected_features = model["selected_features"]
    coef = np.array(model["coef"])
    intercept = model["intercept"]
    
    # Scale input features
    xs = (x - mean) / std
    xs_sel = xs[selected_features]
    
    # Compute linear decision combination
    z = np.sum(xs_sel * coef) + intercept
    score = 1.0 / (1.0 + np.exp(-z))
    
    if explain:
        names = model.get("feature_names", FEATURE_NAMES)
        contribs = np.zeros(len(x))
        contribs[selected_features] = xs_sel * coef
        ranked = sorted(zip(names, contribs), key=lambda t: -abs(t[1]))
        return float(score), ranked
    return float(score)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--explain", action="store_true", help="print top contributing signals")
    args = ap.parse_args()

    t0 = time.time()
    if args.explain:
        score, ranked = predict(args.image, explain=True)
    else:
        score = predict(args.image)
    ms = (time.time() - t0) * 1000

    print(f"{score:.4f}")
    if args.explain:
        print("# top signals (positive pushes toward SCREEN, negative toward REAL):", file=sys.stderr)
        for name, c in ranked[:5]:
            arrow = "screen" if c > 0 else "real"
            print(f"#   {name:16s} {c:+.3f}  (pushes {arrow})", file=sys.stderr)
    print(f"# {ms:.1f} ms", file=sys.stderr)
