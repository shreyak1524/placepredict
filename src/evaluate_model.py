# ==========================================
# STUDENT PLACEMENT PREDICTION
# MODEL EVALUATION
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. LOAD PROCESSED DATASET
# ==========================================

df = pd.read_csv("data/processed_students.csv")


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Placement"])
y = df["Placement"]


print("\n==========================================")
print("        MODEL EVALUATION")
print("==========================================")

print("\nFeatures used:")
print(X.columns.tolist())

print("\nDataset Shape:")
print(X.shape)


# ==========================================
# 3. CREATE MODEL PIPELINE
# ==========================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    (
        "model",
        LogisticRegression(max_iter=1000)
    )
])


# ==========================================
# 4. CROSS-VALIDATION
# ==========================================

cv_scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\n==========================================")
print("        CROSS-VALIDATION RESULTS")
print("==========================================")

print("\nIndividual Fold Accuracies:")

for i, score in enumerate(cv_scores, start=1):
    print(
        f"Fold {i}: "
        f"{score * 100:.2f}%"
    )


average_cv_accuracy = cv_scores.mean()

print(
    f"\nAverage Cross-Validation Accuracy: "
    f"{average_cv_accuracy * 100:.2f}%"
)


# ==========================================
# 5. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 6. TRAIN MODEL
# ==========================================

pipeline.fit(
    X_train,
    y_train
)


# ==========================================
# 7. MAKE TEST PREDICTIONS
# ==========================================

y_pred = pipeline.predict(
    X_test
)


# ==========================================
# 8. CALCULATE ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n==========================================")
print("          TEST SET RESULTS")
print("==========================================")

print(
    f"\nTest Set Accuracy: "
    f"{accuracy * 100:.2f}%"
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

print("\n==========================================")
print("       CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Not Placed",
            "Placed"
        ]
    )
)


# ==========================================
# 11. ACTUAL VS PREDICTED
# ==========================================

print("\n==========================================")
print("       ACTUAL VS PREDICTED")
print("==========================================")

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(results.to_string(index=False))


print("\n==========================================")
print("        EVALUATION COMPLETED")
print("==========================================")