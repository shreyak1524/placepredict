import streamlit as st

st.set_page_config(page_title="PlacePredict", page_icon="🎓", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"]{background:#fff;transition:border-color .2s,box-shadow .2s}
[data-testid="stMetric"]:hover{border-color:#14808C;box-shadow:0 4px 14px rgba(18,38,63,.08)}
.block-container{max-width:1180px;padding-top:3.5rem}
</style>""", unsafe_allow_html=True)

page = st.navigation([
    st.Page("pages/1_Overview.py", title="Overview", default=True),
    st.Page("pages/2_Student_Analytics.py", title="Student analytics"),
    st.Page("pages/3_Placement_Predictor.py", title="Placement predictor"),
    st.Page("pages/4_Model_Insights.py", title="Model insights"),
])
st.sidebar.markdown("### PlacePredict")
st.sidebar.caption("Student placement analytics and prediction. Built on a small sample dataset.")
page.run()
