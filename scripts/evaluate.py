"""Recompute results/metrics.json with the original evaluation method.

Fits temporary copies for evaluation only. The saved model is never overwritten.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.prediction import load_model
from utils.preprocessing import COUNTS, METRICS, MODEL, PERCENTS, ROOT, YEARS, load_raw

data = pd.read_csv(ROOT / "data" / "processed_students.csv")
X, y = data.drop(columns="Placement"), data["Placement"]

# Student key of each processed row (same imputation and de-duplication as preprocessing)
raw = load_raw()
numeric = YEARS + PERCENTS + COUNTS
raw[numeric] = raw[numeric].fillna(raw[numeric].median())
groups = raw.drop_duplicates()["Student_Key"].to_numpy()
assert len(groups) == len(data), "processed_students.csv is out of date"

model = load_model()
train, test = train_test_split(np.arange(len(data)), test_size=0.2, random_state=42)
fitted = clone(model).fit(X.iloc[train], y.iloc[train])
assert np.allclose(fitted[-1].coef_, model[-1].coef_, atol=1e-6), "saved model differs from the training split"

pred = model.predict(X.iloc[test])
p, r, f, _ = precision_recall_fscore_support(y.iloc[test], pred, average="binary", zero_division=0)
cv = cross_val_score(clone(model), X, y, cv=5, scoring="accuracy")
grouped = cross_val_score(clone(model), X, y, groups=groups,
                          cv=StratifiedGroupKFold(5), scoring="accuracy")
result = {
    "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
    "test_size": len(test),
    "test": {"Accuracy": accuracy_score(y.iloc[test], pred), "Precision": p, "Recall": r, "F1-score": f},
    "baseline_accuracy": float(max(y.iloc[test].mean(), 1 - y.iloc[test].mean())),
    "confusion_matrix": confusion_matrix(y.iloc[test], pred, labels=[0, 1]).tolist(),
    "cv_scores": cv.tolist(),
    "cv_mean": float(cv.mean()),
    "repeat_check": {"test_rows_with_twin": int(np.isin(groups[test], groups[train]).sum()),
                     "grouped_cv_mean": float(grouped.mean())},
}
METRICS.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
