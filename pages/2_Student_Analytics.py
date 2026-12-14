import pandas as pd
import plotly.express as px
import streamlit as st
from utils.analytics import COLORS, chart, label, students
from utils.preprocessing import SKILLS, YEARS

df = students()
st.title("Student analytics")
st.caption("Descriptive patterns in a small sample. They do not show that any factor causes placement.")

with st.container(border=True):
    a, b, c = st.columns(3)
    status = a.multiselect("Placement status", list(COLORS), default=list(COLORS))
    low, high = b.slider("Average CGPA", 0.0, 10.0, (0.0, 10.0), 0.1)
    backlog = c.selectbox("Backlogs", ["All", "No backlogs", "One or more"])

df = df[df.Status.isin(status) & df.Average_CGPA.between(low, high)]
if backlog != "All":
    df = df[df.Backlogs == 0] if backlog == "No backlogs" else df[df.Backlogs > 0]
if df.empty:
    st.info("No students match these filters. Widen the CGPA range or select another status.")
    st.stop()
st.write(f"**{len(df)}** students shown")


def box(cols, title, axis, names):
    long = df.melt(id_vars="Status", value_vars=cols, var_name="Measure", value_name=axis).dropna()
    long["Measure"] = long.Measure.map(names)
    chart(px.box(long, x="Measure", y=axis, color="Status", points="all",
                 color_discrete_map=COLORS, title=title).update_layout(xaxis_title=None), 360)


academic, skills, experience, groups = st.tabs(["Academics", "Skills", "Experience", "Placement by group"])
with academic:
    box(YEARS, "CGPA by year", "CGPA", {c: f"Year {i}" for i, c in enumerate(YEARS, 1)})
    chart(px.histogram(df, x="Attendance_Percentage", color="Status", color_discrete_map=COLORS,
                       nbins=14, title="Attendance", labels={"Attendance_Percentage": "Attendance (%)"})
          .update_layout(yaxis_title="Students"))
with skills:
    box(SKILLS, "Assessment scores", "Score", {c: label(c).replace(" Score", "") for c in SKILLS})
with experience:
    for col, name in zip(st.columns(2), ["Internships", "Projects"]):
        with col:
            chart(px.histogram(df.dropna(subset=[name]), x=name, color="Status", barmode="group",
                               color_discrete_map=COLORS, title=f"{name} per student")
                  .update_layout(yaxis_title="Students", bargap=.2, xaxis_dtick=1))
with groups:
    choice = st.selectbox("Group students by", ["Average CGPA", "Average skill score", "Attendance",
                                                "Internships", "Projects", "Backlogs"])
    if choice == "Average CGPA":
        group = pd.cut(df.Average_CGPA, [0, 8, 8.5, 10], labels=["Up to 8.0", "8.0 to 8.5", "Above 8.5"],
                       include_lowest=True)
    elif choice == "Average skill score":
        group = pd.cut(df.Average_Skill, [0, 65, 75, 100], labels=["Up to 65", "65 to 75", "Above 75"],
                       include_lowest=True)
    elif choice == "Attendance":
        group = pd.cut(df.Attendance_Percentage, [0, 75, 85, 100],
                       labels=["Up to 75%", "75 to 85%", "Above 85%"], include_lowest=True)
    else:
        group = df[choice].astype("Int64")
    table = (df.assign(Group=group).dropna(subset=["Group"])
             .groupby(["Group", "Status"], observed=True).size().reset_index(name="Students"))
    table["Share"] = table.Students / table.groupby("Group", observed=True).Students.transform("sum")
    table["Group"] = table.Group.astype(str)
    chart(px.bar(table, x="Group", y="Share", color="Status", color_discrete_map=COLORS,
                 hover_data={"Students": True, "Share": ":.0%"}, title=f"Placement split by {choice.lower()}")
          .update_layout(yaxis_tickformat=".0%", xaxis_title=choice, xaxis_type="category"))
    st.caption("Hover to see how many students are behind each bar. Small groups swing widely.")
