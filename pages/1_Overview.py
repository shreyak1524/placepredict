import plotly.express as px
import streamlit as st
from utils.analytics import COLORS, NAVY, chart, label, students
from utils.preprocessing import SKILLS, load_raw

df = students()
rows = len(load_raw())
st.title("Placement overview")
st.caption(f"Sample dataset: {len(df)} unique students from {rows} records. Not representative of any wider population.")

placed = int((df.Status == "Placed").sum())
for col, name, value in zip(st.columns(4), ["Students", "Placed", "Not placed", "Placement rate"],
                            [len(df), placed, len(df) - placed, f"{placed / len(df):.1%}"]):
    col.metric(name, value, border=True)

a, b = st.columns(2)
with a:
    fig = px.pie(df, names="Status", hole=.62, color="Status", color_discrete_map=COLORS,
                 title="Placement distribution")
    chart(fig)
with b:
    chart(px.histogram(df, x="Average_CGPA", nbins=12, title="Academic performance (average CGPA)",
                       color_discrete_sequence=[NAVY], labels={"Average_CGPA": "Average CGPA"})
          .update_layout(yaxis_title="Students", bargap=.08))

means = df[SKILLS].mean().rename(index=label).reset_index()
means.columns = ["Assessment", "Mean score"]
chart(px.bar(means, x="Mean score", y="Assessment", orientation="h", range_x=[0, 100],
             title="Skill score overview", color_discrete_sequence=[NAVY], text_auto=".1f"), 260)

st.subheader("About the data")
st.write(
    f"The spreadsheet holds {rows} records for {len(df)} students, with four years of CGPA, attendance, "
    "four skill assessments, activity counts and the placement outcome. Some students appear more than once "
    "and some cells are blank. Charts count each student once and skip blank values. Names and roll numbers "
    "have been removed."
)
