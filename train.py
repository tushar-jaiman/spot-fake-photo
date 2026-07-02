"""
Train the real-vs-screen classifier.

Usage:
    python3 train.py --data dataset      # expects dataset/real/*, dataset/screen/*

Fits a logistic regression on the 10 hand-built features in features.py.
Logistic regression on top of cheap features was picked on purpose:
  - the whole model is 10 floats (weights) + 10 means + 10 stds -> a ~200
    byte JSON file, trivial to ship or re-implement in Swift/Kotlin/JS.
  - no GPU, no framework needed at inference time.
  - it's easy to sanity-check *why* it fired (see feature importances
    printed at the end), which matters for a fraud-flagging product.

Saves model.json next to this script.
"""
import argparse
import glob
import json
import os
import re
import gc
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from features import extract, FEATURE_NAMES


def load_dataset(root):
    X, y, paths = [], [], []
    for label, folder in [(0, "real"), (1, "screen")]:
        files = sorted(glob.glob(os.path.join(root, folder, "*")))
        for p in files:
            try:
                X.append(extract(p))
                y.append(label)
                paths.append(p)
            except Exception as e:
                print(f"skip {p}: {e}")
            finally:
                gc.collect()
    return np.array(X), np.array(y), paths


def update_demo_html(demo_path, model_data):
    if not os.path.exists(demo_path):
        print(f"Demo file not found at {demo_path}")
        return
    with open(demo_path, "r", encoding="utf-8") as f:
        html = f.read()

    # Match script block with id="model-weights"
    pattern = r'(<script id="model-weights">).*?(</script>)'
    replacement = f'\\1\n// Trained model weights injected by train.py\nconst MODEL_JSON = {json.dumps(model_data, indent=2)};\n\\2'
    new_html = re.sub(pattern, replacement, html, flags=re.DOTALL)

    with open(demo_path, "w", encoding="utf-8") as f:
        f.write(new_html)
    print(f"Updated weights in {demo_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="model.json")
    args = ap.parse_args()

    X, y, paths = load_dataset(args.data)
    print(f"loaded {len(y)} images ({(y==0).sum()} real, {(y==1).sum()} screen)")

    # Define robust pipeline to avoid data leakage
    scaler = StandardScaler()
    selector = SelectKBest(score_func=f_classif, k=12)
    clf = LogisticRegression(C=0.05, random_state=0, max_iter=2000)

    pipeline = Pipeline([
        ('scaler', scaler),
        ('selector', selector),
        ('clf', clf)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(pipeline, X, y, cv=cv)
    print(f"5-fold CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

    # Compute out-of-fold predictions to find the optimal decision threshold
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_curve
    proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(y, proba)
    finite_thr_idx = [i for i in range(len(thr)) if np.isfinite(thr[i])]
    if len(finite_thr_idx) > 0:
        best_acc_i = max(finite_thr_idx, key=lambda i: (((proba > thr[i]).astype(int) == y).mean()))
        optimal_threshold = float(thr[best_acc_i])
    else:
        optimal_threshold = 0.5
    print(f"Optimal decision threshold: {optimal_threshold:.3f}")

    # Train final model on entire dataset
    pipeline.fit(X, y)
    train_acc = pipeline.score(X, y)
    print(f"train accuracy: {train_acc:.3f}")

    # Retrieve components
    scaler_fit = pipeline.named_steps['scaler']
    selector_fit = pipeline.named_steps['selector']
    clf_fit = pipeline.named_steps['clf']

    selected_indices = np.where(selector_fit.get_support())[0].tolist()
    selected_names = [FEATURE_NAMES[idx] for idx in selected_indices]
    print("\nSelected Features (sorted by importance/F-score):")
    for idx, name in zip(selected_indices, selected_names):
        print(f"  Index {idx:2d}: {name:20s} (F-score: {selector_fit.scores_[idx]:.4f})")

    # Save details to model.json
    model = {
        "mean": scaler_fit.mean_.tolist(),
        "std": scaler_fit.scale_.tolist(),
        "selected_features": selected_indices,
        "coef": clf_fit.coef_[0].tolist(),
        "intercept": float(clf_fit.intercept_[0]),
        "optimal_threshold": optimal_threshold,
        "feature_names": FEATURE_NAMES,
        "cv_accuracy": float(scores.mean()),
    }

    with open(args.out, "w") as f:
        json.dump(model, f, indent=2)
    print(f"saved {args.out}")

    # Update demo.html embedded weights
    demo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo.html")
    update_demo_html(demo_path, model)


if __name__ == "__main__":
    main()
