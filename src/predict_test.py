# ==========================================
# STUDENT PLACEMENT PREDICTION
# PREDICTION PROGRAM
# ==========================================

import joblib
import pandas as pd
import numpy as np


# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

model = joblib.load("models/placement_model.pkl")


# ==========================================
# 2. LOAD ORIGINAL DATASET
# ==========================================

df = pd.read_excel("data/student_records.xlsx")


# ==========================================
# 3. GET MAXIMUM VALUES
# ==========================================

certification_max = df["Certifications"].max()
project_max = df["Projects"].max()
hackathon_max = df["Hackathons"].max()


# ==========================================
# 4. TITLE
# ==========================================

print("\n========================================")
print("       STUDENT PLACEMENT PREDICTION")
print("========================================")


# ==========================================
# 5. ACADEMIC INFORMATION
# ==========================================

print("\n----- Academic Information -----")
print("Enter CGPA values between 0 and 10.")

year_1 = float(input("Year 1 CGPA: "))
year_2 = float(input("Year 2 CGPA: "))
year_3 = float(input("Year 3 CGPA: "))
year_4 = float(input("Year 4 CGPA: "))


# Validate CGPA

cgpas = [
    year_1,
    year_2,
    year_3,
    year_4
]

for cgpa in cgpas:

    if cgpa < 0 or cgpa > 10:
        print("\nError: CGPA must be between 0 and 10.")
        exit()


# ==========================================
# 6. STUDENT PROFILE
# ==========================================

print("\n----- Student Profile -----")

certifications = float(
    input("Number of Certifications: ")
)

internships = float(
    input("Number of Internships: ")
)

projects = float(
    input("Number of Projects: ")
)

backlogs = float(
    input("Number of Backlogs: ")
)

attendance = float(
    input("Attendance Percentage (0-100): ")
)

hackathons = float(
    input("Number of Hackathons: ")
)

extracurricular = float(
    input("Extracurricular Activities: ")
)

internships_done = float(
    input("Internships Done: ")
)


# ==========================================
# 7. VALIDATE ATTENDANCE
# ==========================================

if attendance < 0 or attendance > 100:

    print(
        "\nError: Attendance must be between 0 and 100."
    )

    exit()


# ==========================================
# 8. SKILL ASSESSMENTS
# ==========================================

print("\n----- Skill Assessments -----")

print(
    "Enter assessment scores between 0 and 100."
)

print(
    "These scores should come from standardized "
    "assessments."
)

coding_score = float(
    input("Coding Assessment Score: ")
)

aptitude_score = float(
    input("Aptitude Assessment Score: ")
)

communication_score = float(
    input("Communication Assessment Score: ")
)

technical_skill_score = float(
    input("Technical Skill Assessment Score: ")
)


# ==========================================
# 9. VALIDATE SKILL SCORES
# ==========================================

skill_inputs = [
    coding_score,
    aptitude_score,
    communication_score,
    technical_skill_score
]

for score in skill_inputs:

    if score < 0 or score > 100:

        print(
            "\nError: Skill assessment scores "
            "must be between 0 and 100."
        )

        exit()


# ==========================================
# 10. CALCULATE ACADEMIC SCORE
# ==========================================

academic_score = np.mean(cgpas)


# ==========================================
# 11. CALCULATE CONSISTENCY SCORE
# ==========================================

cgpa_std = np.std(
    cgpas,
    ddof=1
)

consistency_score = (
    10 - (cgpa_std * 2)
)

consistency_score = np.clip(
    consistency_score,
    0,
    10
)


# ==========================================
# 12. CALCULATE SKILL SCORE
# ==========================================

skill_score = np.mean(
    skill_inputs
)


# ==========================================
# 13. CALCULATE EXPERIENCE SCORE
# ==========================================

certification_score = (
    certifications / certification_max
) * 100

project_score = (
    projects / project_max
) * 100

hackathon_score = (
    hackathons / hackathon_max
) * 100


# Keep values between 0 and 100

certification_score = np.clip(
    certification_score,
    0,
    100
)

project_score = np.clip(
    project_score,
    0,
    100
)

hackathon_score = np.clip(
    hackathon_score,
    0,
    100
)


experience_score = (
    certification_score
    + project_score
    + hackathon_score
) / 3


# ==========================================
# 14. CREATE MODEL INPUT
# ==========================================

new_student = pd.DataFrame([{

    "Internships": internships,

    "Backlogs": backlogs,

    "Attendance_Percentage": attendance,

    "Extracurricular_Activities":
        extracurricular,

    "Internships_Done":
        internships_done,

    "Academic_Score":
        academic_score,

    "Consistency_Score":
        consistency_score,

    "Skill_Score":
        skill_score,

    "Experience_Score":
        experience_score

}])


# ==========================================
# 15. DISPLAY CALCULATED SCORES
# ==========================================

print("\n========================================")
print("          CALCULATED SCORES")
print("========================================")

print(
    f"Academic Score    : "
    f"{academic_score:.2f} / 10"
)

print(
    f"Consistency Score : "
    f"{consistency_score:.2f} / 10"
)

print(
    f"Skill Score       : "
    f"{skill_score:.2f} / 100"
)

print(
    f"Experience Score  : "
    f"{experience_score:.2f} / 100"
)


# ==========================================
# 16. MAKE PREDICTION
# ==========================================

prediction = model.predict(
    new_student
)[0]


# ==========================================
# 17. GET PREDICTION PROBABILITY
# ==========================================

probabilities = model.predict_proba(
    new_student
)[0]

classes = model.classes_

predicted_index = list(
    classes
).index(prediction)

prediction_probability = (
    probabilities[predicted_index] * 100
)


# ==========================================
# 18. DISPLAY RESULT
# ==========================================

print("\n========================================")
print("                RESULT")
print("========================================")

if prediction == 1:

    print("Prediction : PLACED")

else:

    print("Prediction : NOT PLACED")


print(
    f"Confidence  : "
    f"{prediction_probability:.2f}%"
)

print("========================================")