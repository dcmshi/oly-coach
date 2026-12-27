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
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oly_coach.liftclass import FEATURE_NAMES, features
from oly_coach.types import PoseTrack

# exercise name (as written in file names) -> class. First match wins; None leaves the clip out of training.
CLEAN_AND_JERK = r"clean\s*(\+|and|&)?\s*jerk"
CLASSES: list[tuple[str, str | None]] = [
    (r"overhead squat|snatch balance", None),  # too few to learn, and neither a snatch nor a back squat
    (r"press in split|snatch push press", "press"),
    (r"push press", "jerk"),  # the same dip and drive; the knees after it tell the two apart (segment.pressed_out)
    (r"\b(ext|extension|pull)\b", "pull"),
    (r"snatch", "snatch"),
    (r"jerk", "jerk"),
    (r"clean", "clean"),
    (r"front squat", "front_squat"),
    (r"squat", "back_squat"),
]


def label_of(exercise: str) -> str | None:
    if re.search(CLEAN_AND_JERK, exercise):
        return "clean_and_jerk"
    # A complex ("snatch pull + hang snatch") is labelled by its last part: that is where the bar ends up.
    last = exercise.split("+")[-1]
    for pattern, name in CLASSES:
        if re.search(pattern, last):
            return name
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/pose")
    ap.add_argument("--out", default="models/lift_classifier.npz")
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
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "extra trees": ExtraTreesClassifier(n_estimators=400, random_state=0, class_weight="balanced"),
    }
    labels = sorted(set(y))
    # A class filmed in one session only has no training clips left when that session is held out,
    # so holding sessions out can say nothing about it.
    spread = {c: len(set(groups[y == c])) for c in labels}
    testable = np.isin(y, [c for c in labels if spread[c] > 1])
    single = [c for c in labels if spread[c] == 1]

    def per_class(pred: np.ndarray, classes: list[str]) -> str:
        return ", ".join(f"{c} {np.mean(pred[y == c] == c):.0%} (n={int(np.sum(y == c))})" for c in classes)

    for name, model in models.items():
        pred = cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=groups)
        hit = pred == y
        print(f"\n{name}")
        print(f"  held-out sessions, classes seen in 2+ sessions: {hit[testable].mean():.1%} "
              f"({int(hit[testable].sum())}/{int(testable.sum())})")
        print("    " + per_class(pred, [c for c in labels if spread[c] > 1]))
        for i in np.flatnonzero(testable & ~hit):
            print(f"    wrong: {names[i]}: {y[i]} -> {pred[i]}")
        if single:
            print(f"  filmed in one session only, so not measurable this way: {', '.join(single)}")
        loo = cross_val_predict(model, X, y, cv=LeaveOneOut()) == y
        print(f"  held-out clips (flattering: other sets of the same session are in training): {loo.mean():.1%} "
              f"({int(loo.sum())}/{len(y)})")
        print("    " + ", ".join(f"{c} {loo[y == c].mean():.0%} (n={int((y == c).sum())})" for c in labels))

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
