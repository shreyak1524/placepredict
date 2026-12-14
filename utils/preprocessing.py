"""Paths, data loading and the original feature engineering."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student_records.xlsx"
MODEL = ROOT / "models" / "placement_model.pkl"
METRICS = ROOT / "results" / "metrics.json"

YEARS = [f"Year_{i}_CGPA" for i in range(1, 5)]
SKILLS = ["Coding_Score", "Aptitude_Score", "Communication_Score", "Technical_Skill_Score"]
PERCENTS = ["Attendance_Percentage"] + SKILLS
COUNTS = ["Certifications", "Internships", "Projects", "Backlogs", "Hackathons",
          "Extracurricular_Activities", "Internships_Done"]
FEATURES = ["Internships", "Backlogs", "Attendance_Percentage", "Extracurricular_Activities",
            "Internships_Done", "Academic_Score", "Consistency_Score", "Skill_Score",
            "Experience_Score"]


def load_raw() -> pd.DataFrame:
    return pd.read_excel(DATA)


def load_students() -> pd.DataFrame:
    """One row per student, recorded values only (no imputation).

    Repeated rows of a student differ only in which cells are blank, so the first
    non-blank value of each column is used.
    """
    df = load_raw()
    for col in YEARS + PERCENTS + COUNTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[YEARS] = df[YEARS].where((df[YEARS] >= 0) & (df[YEARS] <= 10))
    df[PERCENTS] = df[PERCENTS].where((df[PERCENTS] >= 0) & (df[PERCENTS] <= 100))
    df[COUNTS] = df[COUNTS].where(df[COUNTS] >= 0)
    df = df.groupby("Student_Key", as_index=False).first()
    df["Status"] = df["Placement"].str.strip().str.lower().map({"yes": "Placed", "no": "Not Placed"})
    df["Average_CGPA"] = df[YEARS].mean(axis=1)
    df["Average_Skill"] = df[SKILLS].mean(axis=1)
    return df


def experience_maxima() -> dict:
    raw = load_raw()
    return {c: float(pd.to_numeric(raw[c], errors="coerce").max())
            for c in ["Certifications", "Projects", "Hackathons"]}


def engineer(values: dict, maxima: dict) -> dict:
    """Same formulas as src/predict_test.py."""
    cgpas = [values[c] for c in YEARS]
    parts = []
    for col in ["Certifications", "Projects", "Hackathons"]:
        top = maxima[col]
        parts.append(float(np.clip(values[col] / top * 100, 0, 100)) if top > 0 else 0.0)
    return {
        "Academic_Score": float(np.mean(cgpas)),
        "Consistency_Score": float(np.clip(10 - np.std(cgpas, ddof=1) * 2, 0, 10)),
        "Skill_Score": float(np.mean([values[c] for c in SKILLS])),
        "Experience_Score": sum(parts) / 3,
    }
