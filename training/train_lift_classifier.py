"""Train the lift-type classifier from cached poses (see extract_pose.py) and file-name labels.

    uv run python training/train_lift_classifier.py

Each clip's label comes from its file name; clips with unrecognised names are left out of
training and reported at the end with the model's prediction. Accuracy is estimated by
leaving out one folder (one training day) at a time, so a clip is never judged by a model
that saw other clips from the same session.

Writes models/lift_classifier.npz (plain arrays: classes, mean, scale, coef, intercept).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oly_coach.liftclass import FEATURE_NAMES, features
from oly_coach.types import PoseTrack

# exercise name (as written in file names) -> class. First match wins.
CLASSES = [
    (r"press in split|push press", "press"),
    (r"\b(ext|extension)\b|pull to hip \+ clean ext", "pull"),
    (r"hang snatch|snatch", "snatch"),
    (r"clean\s*(\+|and|&)?\s*jerk", "clean_and_jerk"),
    (r"jerk", "jerk"),
    (r"clean", "clean"),
    (r"front squat", "front_squat"),
    (r"squat", "back_squat"),
]


def label_of(exercise: str) -> str | None:
    for pattern, name in CLASSES:
        if re.search(pattern, exercise):
            return name
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/pose")
    ap.add_argument("--out", default="models/lift_classifier.npz")
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()
    root = Path(args.pose)
    index = json.loads((root / "index.json").read_text())

    X, y, groups, names, unlabelled = [], [], [], [], []
    for tag, info in sorted(index.items()):
        f = root / f"{tag}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        x = features(PoseTrack(z["xy"].astype(float), z["conf"].astype(float)), float(z["fps"]) / int(z["step"]))
        if x is None:
            print(f"skipped (lifter not seen well enough): {Path(info['path']).name}")
            continue
        label = label_of(info["exercise"]) if info["recognised"] else None
        if label is None:
            unlabelled.append((Path(info["path"]).name, x))
            continue
        X.append(x)
        y.append(label)
        groups.append(str(Path(info["path"]).parent))
        names.append(Path(info["path"]).name)
    X, y, groups = np.array(X), np.array(y), np.array(groups)
    print(f"{len(y)} labelled clips, {len(set(groups))} sessions, {X.shape[1]} features")
    print("classes:", dict(Counter(y)))

    models = {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=5000)),
        "extra trees": ExtraTreesClassifier(n_estimators=400, random_state=0, class_weight="balanced"),
    }
    cv = LeaveOneGroupOut()
    for name, model in models.items():
        pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
        acc = float(np.mean(pred == y))
        print(f"\n{name}: leave-one-session-out accuracy {acc:.1%} ({int((pred == y).sum())}/{len(y)})")
        labels = sorted(set(y))
        print("  per class: " + ", ".join(f"{c} {np.mean(pred[y == c] == c):.0%} (n={int((y == c).sum())})" for c in labels))
        wrong = [(names[i], y[i], pred[i]) for i in range(len(y)) if pred[i] != y[i]]
        for n, t, p in wrong:
            print(f"  wrong: {n}: {t} -> {p}")

    final = models["logistic regression"].fit(X, y)
    scaler, lr = final[0], final[1]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, classes=np.array(lr.classes_), mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_,
             intercept=lr.intercept_, features=np.array(FEATURE_NAMES))
    print(f"\nwrote {out}")
    if unlabelled:
        print("\nunlabelled clips:")
        proba = final.predict_proba(np.array([x for _, x in unlabelled]))
        for (n, _), p in zip(unlabelled, proba, strict=True):
            order = np.argsort(-p)
            print(f"  {n}: {lr.classes_[order[0]]} ({p[order[0]]:.0%}), then {lr.classes_[order[1]]} ({p[order[1]]:.0%})")


if __name__ == "__main__":
    main()
