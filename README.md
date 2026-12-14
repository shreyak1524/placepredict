# PlacePredict: Student Placement Analytics & Prediction Dashboard

A Streamlit dashboard built on a Student Placement Prediction System that uses Logistic Regression.

## Objectives
Explore a student sample, predict Placed / Not Placed for a new profile, and show honestly how well the model performs.

## Features
- Overview: counts, placement rate, CGPA and skill summaries
- Student analytics: filtered Plotly charts for academics, skills, experience and placement by group
- Placement predictor: validated form, four engineered scores, probability for both classes
- Model insights: test metrics, confusion matrix, 5-fold cross-validation, coefficients

## Technology
Python 3.12, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, Joblib, openpyxl.

## Algorithm
Logistic Regression applies a sigmoid to a weighted sum of the features to give a probability. `StandardScaler` puts
the features on a common scale. Both are stored together in `models/placement_model.pkl`. The dashboard never
retrains or overwrites it.

## Dataset
A **sample dataset** of 54 records covering 50 unique students (4 appear twice, differing only in blank cells).
Preprocessing removes 1 exact duplicate after filling blanks, leaving 53 model rows. Names and roll numbers were
replaced with keys (S01, S02, ...).

## Feature engineering
| Score | Formula |
|---|---|
| Academic | Mean of the four yearly CGPAs (0-10) |
| Consistency | 10 - 2 x sample standard deviation of CGPA, limited to 0-10 |
| Skill | Mean of coding, aptitude, communication and technical scores |
| Experience | Mean of certifications, projects and hackathons, each as a % of the dataset maximum, capped at 100 |

Model feature order: Internships, Backlogs, Attendance_Percentage, Extracurricular_Activities, Internships_Done,
Academic_Score, Consistency_Score, Skill_Score, Experience_Score.

## Installation and local run (Windows PowerShell, from the project folder)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Optional: `python scripts/evaluate.py` recomputes the metrics. `src/` holds the original pipeline scripts
(preprocessing is adjusted for the anonymised columns). `src/train_model.py` overwrites the saved model, so run it
only on purpose.

## Deploy on Streamlit Community Cloud
1. Push the contents of this folder to a GitHub repository.
2. At share.streamlit.io choose **Create app**, then select the repository and branch.
3. Set the main file to `app.py`.
4. Under **Advanced settings** choose Python 3.12, then **Deploy**.

## Limitations
- The sample is very small, so metrics are unstable (the test set has 11 rows).
- Repeated students can fall in both training and test data.
- Missing values are filled with medians before the split, which can make scores slightly optimistic.
- The source data does not define how "Internships" differs from "Internships_Done".
- Results show associations in this sample, not causes. Not for real placement decisions.
- Removing names does not guarantee anonymity; publish the data only with permission.
