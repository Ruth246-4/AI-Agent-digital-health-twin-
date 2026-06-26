import streamlit as st

from twin_core import (
    get_weekly_summary,
    get_forecast,
    get_correlations
)

summary = get_weekly_summary()
forecast = get_forecast(7)
corrs = get_correlations("mood")


st.set_page_config(
    page_title="Digital Twin Health",
    layout="wide"
)

st.title("🧠 Digital Twin Health Dashboard")

wellness_score = (
    summary["mood"]["avg"]
    + summary["energy"]["avg"]
    + summary["focus"]["avg"]
    - summary["stress"]["avg"]
    - summary["anxiety"]["avg"]
)

st.metric(
    "Overall Wellness Score",
    round(wellness_score, 2)
) 



st.header("Weekly Wellness Summary")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Mood",
    summary["mood"]["avg"],
    summary["mood"]["avg"] - summary["mood"]["prev_avg"]
)

col2.metric(
    "Energy",
    summary["energy"]["avg"],
    summary["energy"]["avg"] - summary["energy"]["prev_avg"]
)

col3.metric(
    "Stress",
    summary["stress"]["avg"],
    summary["stress"]["avg"] - summary["stress"]["prev_avg"]
)

col4.metric(
    "Anxiety",
    summary["anxiety"]["avg"],
    summary["anxiety"]["avg"] - summary["anxiety"]["prev_avg"]
)

col5.metric(
    "Focus",
    summary["focus"]["avg"],
    summary["focus"]["avg"] - summary["focus"]["prev_avg"]
)

st.header("Top Mood Correlations")


st.dataframe(corrs)

st.header("7-Day Forecast")



st.dataframe(forecast)