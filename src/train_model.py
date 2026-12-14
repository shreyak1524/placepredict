# ==========================================
# STUDENT PLACEMENT PREDICTION
# MODEL TRAINING
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. LOAD PROCESSED DATASET
# ==========================================

df = pd.read_csv("data/processed_students.csv")


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Placement"])
y = df["Placement"]


print("Features used for training:")
print(X.columns)

print("\nFeature Shape:")
print(X.shape)


# ==========================================
# 3. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# ==========================================
# 4. CREATE MODEL PIPELINE
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])


# ==========================================
# 5. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)


# ==========================================
# 6. SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    model,
    "models/placement_model.pkl"
)


print("\n==========================================")
print("Model trained successfully!")
print("Model saved as models/placement_model.pkl")
print("==========================================")