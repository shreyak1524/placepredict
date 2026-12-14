import streamlit as st
from utils.analytics import require, students
from utils.prediction import load_model, predict
from utils.preprocessing import COUNTS, DATA, MODEL, PERCENTS, YEARS, experience_maxima

require(DATA, MODEL)
df = students()
st.title("Placement predictor")
st.caption("A portfolio demonstration trained on a very small sample. Do not use it for real decisions about anyone.")

try:
    model = st.cache_resource(load_model)()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}. Install the versions in requirements.txt.")
    st.stop()


def field(box, col, text):
    """Numeric input prefilled with the sample median."""
    median = float(df[col].median())
    if col in COUNTS:
        return box.number_input(text, 0, 50, int(round(median)), 1, key=col)
    top = 10.0 if col in YEARS else 100.0
    return box.number_input(text, 0.0, top, round(median, 2), 0.1 if top == 10 else 1.0, key=col)


values = {}
with st.form("student"):
    st.caption("Fields start at the sample median. Replace them with the student's details.")
    st.subheader("Academic information")
    for i, (box, col) in enumerate(zip(st.columns(4), YEARS), 1):
        values[col] = field(box, col, f"Year {i} CGPA")
    st.subheader("Student profile")
    profile = [("Certifications", "Certifications"), ("Internships", "Internships"),
               ("Projects", "Projects"), ("Backlogs", "Backlogs"),
               ("Attendance_Percentage", "Attendance (%)"), ("Hackathons", "Hackathons"),
               ("Extracurricular_Activities", "Extracurricular activities"),
               ("Internships_Done", "Internships done")]
    cols = st.columns(4)
    for i, (col, text) in enumerate(profile):
        values[col] = field(cols[i % 4], col, text)
    st.caption("“Internships” and “Internships done” are separate columns in the source data, so both are asked.")
    st.subheader("Skill assessments")
    for box, col in zip(st.columns(4), PERCENTS[1:]):
        values[col] = field(box, col, col.replace("_", " "))
    submitted = st.form_submit_button("Predict placement", type="primary")

if submitted:
    try:
        result = predict(model, values, experience_maxima())
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    show = st.success if result["label"] == "Placed" else st.warning
    show(f"**Predicted outcome: {result['label']}**")
    for box, name, p in zip(st.columns(2), ["Placed", "Not Placed"], [result["placed"], result["not_placed"]]):
        box.metric(f"Probability: {name}", f"{p:.1%}", border=True)
        box.progress(p)
    st.subheader("Calculated scores")
    for box, (name, score) in zip(st.columns(4), result["scores"].items()):
        top = 10 if name in ("Academic_Score", "Consistency_Score") else 100
        box.metric(name.replace("_", " "), f"{score:.2f} / {top}", border=True)
        box.progress(min(score / top, 1.0))
    outside = [c.replace("_", " ") for c, v in values.items() if not df[c].min() <= v <= df[c].max()]
    if outside:
        st.info("Outside the range seen in the sample, so treat this result with extra caution: "
                + ", ".join(outside) + ".")
