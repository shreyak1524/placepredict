# ==========================================
# STUDENT PLACEMENT PREDICTION
# DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_excel("data/student_records.xlsx")

print("Original Dataset:")
print(df)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# 2. CONVERT NUMERIC COLUMNS
# ==========================================

numeric_columns = [
    "Year_1_CGPA",
    "Year_2_CGPA",
    "Year_3_CGPA",
    "Year_4_CGPA",
    "Certifications",
    "Internships",
    "Projects",
    "Backlogs",
    "Attendance_Percentage",
    "Coding_Score",
    "Aptitude_Score",
    "Communication_Score",
    "Technical_Skill_Score",
    "Hackathons",
    "Extracurricular_Activities",
    "Internships_Done"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# ==========================================
# 3. VALIDATE CGPA VALUES
# ==========================================

cgpa_columns = [
    "Year_1_CGPA",
    "Year_2_CGPA",
    "Year_3_CGPA",
    "Year_4_CGPA"
]

for column in cgpa_columns:
    df.loc[
        (df[column] < 0) | (df[column] > 10),
        column
    ] = np.nan


# ==========================================
# 4. VALIDATE SCORE VALUES
# ==========================================

score_columns = [
    "Attendance_Percentage",
    "Coding_Score",
    "Aptitude_Score",
    "Communication_Score",
    "Technical_Skill_Score"
]

for column in score_columns:
    df.loc[
        (df[column] < 0) | (df[column] > 100),
        column
    ] = np.nan


# ==========================================
# 5. VALIDATE COUNT VALUES
# ==========================================

count_columns = [
    "Certifications",
    "Internships",
    "Projects",
    "Backlogs",
    "Hackathons",
    "Extracurricular_Activities",
    "Internships_Done"
]

for column in count_columns:
    df.loc[df[column] < 0, column] = np.nan


# ==========================================
# 6. HANDLE MISSING VALUES
# ==========================================

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())


# ==========================================
# 7. REMOVE DUPLICATE ROWS
# ==========================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates After Cleaning:")
print(df.duplicated().sum())


# ==========================================
# 9. CLEAN PLACEMENT TARGET
# ==========================================

df["Placement"] = (
    df["Placement"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["Placement"] = df["Placement"].map({
    "yes": 1,
    "no": 0
})


# ==========================================
# 10. CREATE ACADEMIC SCORE
# ==========================================

# Average of all four years' CGPA

df["Academic_Score"] = df[cgpa_columns].mean(axis=1)


# ==========================================
# 11. CREATE CONSISTENCY SCORE
# ==========================================

# Lower variation in CGPA = higher consistency

cgpa_std = df[cgpa_columns].std(axis=1)

df["Consistency_Score"] = (
    10 - (cgpa_std * 2)
)

df["Consistency_Score"] = (
    df["Consistency_Score"].clip(0, 10)
)


# ==========================================
# 12. CREATE SKILL SCORE
# ==========================================

skill_columns = [
    "Coding_Score",
    "Aptitude_Score",
    "Communication_Score",
    "Technical_Skill_Score"
]

df["Skill_Score"] = (
    df[skill_columns].mean(axis=1)
)


# ==========================================
# 13. CREATE EXPERIENCE SCORE
# ==========================================

# Normalize Certifications, Projects and Hackathons
# so they can be combined into one score.

certification_max = df["Certifications"].max()
project_max = df["Projects"].max()
hackathon_max = df["Hackathons"].max()


# Certification Score

df["Certification_Score"] = (
    df["Certifications"] / certification_max
) * 100


# Project Score

df["Project_Score"] = (
    df["Projects"] / project_max
) * 100


# Hackathon Score

df["Hackathon_Score"] = (
    df["Hackathons"] / hackathon_max
) * 100


# Keep scores between 0 and 100

df["Certification_Score"] = (
    df["Certification_Score"].clip(0, 100)
)

df["Project_Score"] = (
    df["Project_Score"].clip(0, 100)
)

df["Hackathon_Score"] = (
    df["Hackathon_Score"].clip(0, 100)
)


# Final Experience Score

df["Experience_Score"] = (
    df["Certification_Score"]
    + df["Project_Score"]
    + df["Hackathon_Score"]
) / 3


# ==========================================
# 14. REMOVE UNNECESSARY COLUMNS
# ==========================================

df = df.drop(
    columns=[
        "Student_Key",

        "Year_1_CGPA",
        "Year_2_CGPA",
        "Year_3_CGPA",
        "Year_4_CGPA",

        "Coding_Score",
        "Aptitude_Score",
        "Communication_Score",
        "Technical_Skill_Score",

        "Certifications",
        "Projects",
        "Hackathons",

        "Certification_Score",
        "Project_Score",
        "Hackathon_Score"
    ]
)


# ==========================================
# 15. DISPLAY FINAL COLUMNS
# ==========================================

print("\nFinal Columns:")
print(df.columns)


# ==========================================
# 16. DISPLAY FINAL DATASET
# ==========================================

print("\nFinal Dataset:")
print(df)

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# 17. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Placement"])

y = df["Placement"]


print("\nFeatures (X):")
print(X.columns)

print("\nTarget (y):")
print(y)

print("\nFeature Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)


# ==========================================
# 18. SAVE PROCESSED DATASET
# ==========================================

df.to_csv(
    "data/processed_students.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")