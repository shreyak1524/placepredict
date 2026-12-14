"""Cached data access and shared chart styling."""
import pandas as pd
import streamlit as st
from .preprocessing import DATA, load_students

NAVY, TEAL, GREY = "#12263F", "#14808C", "#A9B7C6"
COLORS = {"Placed": TEAL, "Not Placed": GREY}


def require(*paths):
    missing = [p for p in paths if not p.exists()]
    if missing:
        st.error("Missing file(s): " + ", ".join(f"{p.parent.name}/{p.name}" for p in missing)
                 + ". Restore them in the project folder and reload.")
        st.stop()


@st.cache_data
def _cached(stamp: float) -> pd.DataFrame:
    return load_students()


def students() -> pd.DataFrame:
    require(DATA)
    return _cached(DATA.stat().st_mtime)


def chart(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=48, b=8), legend_title_text="",
                      legend=dict(orientation="h", y=-0.25), paper_bgcolor="white",
                      plot_bgcolor="white", font_color=NAVY, title_font_size=15)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def label(col: str) -> str:
    return col.replace("_", " ")
