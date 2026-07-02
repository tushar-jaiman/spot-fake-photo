"""
Picks an operating threshold the way you'd actually do it for a fraud
product, instead of eyeballing 0.5.

Uses 5-fold out-of-fold predictions (so every score is on data the
model never trained on) and reports:
  - ROC AUC
  - accuracy at 0.5
  - the threshold that maximizes accuracy
  - the threshold that keeps false-positive rate (real users wrongly
    flagged) at or below a target, since blocking a legit user is
    usually costlier than missing a cheat early on

Usage: python3 eval.py --data dataset --max-fpr 0.02
"""
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

from train import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--max-fpr", type=float, default=0.02,
                     help="max acceptable rate of flagging real users")
    args = ap.parse_args()

    X, y, paths = load_dataset(args.data)
    
    # Scaler, selector and LR pipeline
    scaler = StandardScaler()
    selector = SelectKBest(score_func=f_classif, k=12)
    clf = LogisticRegression(C=0.05, random_state=0, max_iter=2000)

    pipeline = Pipeline([
        ('scaler', scaler),
        ('selector', selector),
        ('clf', clf)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]

    auc = roc_auc_score(y, proba)
    acc_05 = ((proba > 0.5).astype(int) == y).mean()
    print(f"out-of-fold ROC AUC:  {auc:.3f}")
    print(f"accuracy @ 0.5:       {acc_05:.3f}")

    fpr, tpr, thr = roc_curve(y, proba)
    # Filter out infinite dummy thresholds for finding best-accuracy threshold
    finite_thr_idx = [i for i in range(len(thr)) if np.isfinite(thr[i])]
    best_acc_i = max(finite_thr_idx, key=lambda i: (((proba > thr[i]).astype(int) == y).mean()))
    print(f"best-accuracy threshold: {thr[best_acc_i]:.3f} "
          f"(acc={((proba > thr[best_acc_i]).astype(int) == y).mean():.3f})")

    # Exclude inf when finding target FPR threshold
    ok = (fpr <= args.max_fpr) & np.isfinite(thr)
    if ok.any():
        i = np.argmax(tpr[ok])
        chosen = thr[ok][i]
        print(f"threshold for <= {args.max_fpr:.0%} false-positive rate: "
              f"{chosen:.3f} (catches {tpr[ok][i]:.0%} of screens at that FPR)")
    else:
        chosen = 0.5
        print(f"no threshold in this data hits <= {args.max_fpr:.0%} FPR; "
              f"falling back to 0.5 - collect more real-world data")

    pred = (proba > chosen).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"\nat threshold={chosen:.3f}: "
          f"TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  false-positive rate (real flagged as fake): {fp/(fp+tn):.1%}")
    print(f"  false-negative rate (cheat missed):          {fn/(fn+tp):.1%}")
    print("\n(Numbers above are on the synthetic sanity set - rerun this on "
          "real photos before using the threshold in production. See NOTE.md.)")


if __name__ == "__main__":
    main()
