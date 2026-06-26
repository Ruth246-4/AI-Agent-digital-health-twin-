import streamlit as st
import pandas as pd
import plotly.express as px
import os
import sys

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# Add project root FIRST
sys.path.insert(0, PROJECT_ROOT)

print("PROJECT ROOT =", PROJECT_ROOT)
print("FILES =", os.listdir(PROJECT_ROOT))
print("PATH =", sys.path)

# Now import
import wellness_agent

print("Loaded from:", wellness_agent.__file__)


from database import DailyEntry, get_session
from datetime import date
# -----------------------------
# Imports
# -----------------------------

from twin_core import (
    load_dataframe,
    get_weekly_summary,
    predict_tomorrow,
    get_forecast,
    simulate_scenario,
    get_wellness_score,
    detect_risk,
    get_correlations,
    get_feature_importance
)

from wellness_agent import (
    ask_agent,
    generate_wellness_report,
    get_ai_insight
)
# -----------------------------
# Page Config
# -----------------------------

st.set_page_config(
    page_title="TwinMind",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 TwinMind Digital Twin Health Dashboard")

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("🧠 TwinMind")

page = st.sidebar.radio(
    "Navigation",
    [
        "AI Summary",
        "Daily Entry",
        "Forecast",
        "Simulator",
        "AI Coach",
        "Analytics",
        "Reports"
    ]
)

# -----------------------------
# Load Data
# -----------------------------

df = load_dataframe()

if df.empty:
    st.error("No wellness data found.")
    st.stop()

summary = get_weekly_summary()

# ==================================================
# DASHBOARD PAGE
# ==================================================

if page == "AI Summary":

    st.header("🧠 AI Wellness Summary")

    latest = df.iloc[-1]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Wellness Score",
            get_wellness_score()
        )

    with col2:

        risk = detect_risk()

        if isinstance(risk, list):

            if risk:
                st.warning(
                    ", ".join(risk)
                )
            else:
                st.success(
                    "No major risks detected"
                )

        else:

            if risk:
                st.warning(risk)
            else:
                st.success(
                    "No major risks detected"
                )

    st.divider()

    st.subheader("📊 Current Wellness Status")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Mood", latest["mood"])
    c2.metric("Energy", latest["energy"])
    c3.metric("Stress", latest["stress"])
    c4.metric("Anxiety", latest["anxiety"])
    c5.metric("Focus", latest["focus"])

    st.divider()

    st.subheader("💡 AI Insights")

    st.info(
        get_ai_insight()
    )

    st.divider()

    st.subheader("🎯 Recommended Actions")

    recommendations = []

    if latest["sleep_hours"] < 7:
        recommendations.append(
            "Increase sleep to at least 7 hours."
        )

    if latest["exercise_minutes"] < 30:
        recommendations.append(
            "Increase daily exercise."
        )

    if latest["stress"] > 7:
        recommendations.append(
            "Practice stress management techniques."
        )

    if latest["water_litres"] < 2:
        recommendations.append(
            "Increase water intake."
        )

    if recommendations:

        for item in recommendations:
            st.write("•", item)

    else:

        st.success(
            "Current habits look healthy."
        )

    st.divider()

    st.subheader("🔮 Tomorrow Forecast")

    pred = predict_tomorrow()

    if pred:

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Mood", pred["mood"])
        c2.metric("Energy", pred["energy"])
        c3.metric("Stress", pred["stress"])
        c4.metric("Anxiety", pred["anxiety"])
        c5.metric("Focus", pred["focus"])


# ==================================================
# FORECAST PAGE
# ==================================================

elif page == "Forecast":

    st.header("🔮 Forecast & Predictions")

    st.subheader("Tomorrow Prediction")

    pred = predict_tomorrow()

    if pred:

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Mood", pred["mood"])
        c2.metric("Energy", pred["energy"])
        c3.metric("Stress", pred["stress"])
        c4.metric("Anxiety", pred["anxiety"])
        c5.metric("Focus", pred["focus"])

    st.subheader("7 Day Forecast")

    forecast = get_forecast(7)

    if forecast is not None and len(forecast) > 0:

        forecast_df = pd.DataFrame(
            forecast
        )

        st.dataframe(
            forecast_df
        )

        fig_forecast = px.line(
            forecast_df,
            x="date",
            y=[
                "mood",
                "energy",
                "stress",
                "anxiety",
                "focus"
            ]
        )

        st.plotly_chart(
            fig_forecast,
            use_container_width=True
        )

# ==================================================
# SIMULATOR PAGE
# ==================================================

elif page == "Simulator":

    st.header("🧪 What-If Simulator")

    sleep = st.slider(
        "Sleep Hours",
        4.0,
        10.0,
        7.0
    )

    exercise = st.slider(
        "Exercise Minutes",
        0,
        120,
        30
    )

    water = st.slider(
    "Water Intake (L)",
    0.0,
    5.0,
    2.0
    )

    caffeine = st.slider(
        "Caffeine (mg)",
        0,
        500,
        100
    )

    screen_time = st.slider(
        "Screen Time (hrs)",
        0.0,
        12.0,
        4.0
    )

    social_interactions = st.slider(
        "People Meaningfully Interacted With Today",
        0,
        200,
        1
    )

    if st.button(
        "Run Simulation"
    ):

        result = simulate_scenario(
    {
        "sleep_hours": sleep,
        "exercise_minutes": exercise,
        "water_litres": water,
        "caffeine_mg": caffeine,
        "screen_time_hours": screen_time,
        "social_interactions": social_interactions
    }
    )

        if isinstance(result, dict):

            if "interpretation" in result:

                st.success(
                    result["interpretation"]
                )

            st.json(result)

        else:

            st.write(result)

# ==================================================
# AI COACH PAGE
# ==================================================

elif page == "AI Coach":

    st.header("🤖 AI Wellness Coach")

    question = st.text_area(
        "Ask your Digital Twin",
        height=120
    )

    if st.button(
        "Ask Coach"
    ):

        with st.spinner(
            "Analyzing..."
        ):

            response = ask_agent(
                question
            )

        st.write(response)
# ==================================================
# ANALYTICS PAGE
# ==================================================
elif page == "Analytics":

    st.header("📈 Wellness Analytics")

    st.subheader("📊 Wellness Trends")

    fig = px.line(
        df,
        x="date",
        y=[
            "mood",
            "energy",
            "stress",
            "anxiety",
            "focus"
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("😴 Sleep Trend")

    fig_sleep = px.line(
        df,
        x="date",
        y="sleep_hours"
    )

    st.plotly_chart(
        fig_sleep,
        use_container_width=True
    )

    st.subheader(
        "😊 Factors Influencing Mood"
    )

    corrs = get_correlations(
        "mood",
        5
    )

    if corrs:

        corr_df = pd.DataFrame(
            corrs
        )

        st.dataframe(
            corr_df
        )

    st.subheader(
        "🤖 AI Prediction Factors"
    )

    importance = get_feature_importance(
        "mood"
    )

    if importance:

        importance_df = pd.DataFrame(
            importance
        )

        st.dataframe(
            importance_df
        )

    st.subheader(
        "📋 Recent Wellness Entries"
    )

    st.dataframe(
        df.sort_values(
            by="date",
            ascending=False
        )
    )

# ==================================================
# REPORTS PAGE
# ==================================================

elif page == "Reports":

    st.header("📄 Weekly AI Report")

    report = generate_wellness_report()

    st.markdown(report)

    st.download_button(
        label="⬇ Download Report",
        data=report,
        file_name="weekly_wellness_report.txt",
        mime="text/plain"
    )


elif page == "Daily Entry":

    st.header("📝 Add Daily Wellness Entry")

    mood = st.slider("Mood", 1.0, 10.0, 5.0)
    energy = st.slider("Energy", 1.0, 10.0, 5.0)
    stress = st.slider("Stress", 1.0, 10.0, 5.0)
    anxiety = st.slider("Anxiety", 1.0, 10.0, 5.0)
    focus = st.slider("Focus", 1.0, 10.0, 5.0)
    food_quality = st.slider("Food Quality", 1.0, 10.0, 5.0)
    walk_minutes = st.slider("Walk Minutes", 0.0, 120.0, 0.0)
    reading_minutes = st.slider("Reading Minutes", 0.0, 120.0, 0.0)
    meditation_minutes = st.slider("Meditation Minutes", 0.0, 120.0, 0.0)
    sunlight_minutes = st.slider("Sunlight Minutes", 0.0, 120.0, 0.0)
    work_hours = st.slider("Work Hours", 0.0, 12.0, 0.0)
    
    sleep_hours = st.number_input(
        "Sleep Hours",
        min_value=0.0,
        max_value=24.0,
        value=7.0
    )

    exercise_minutes = st.number_input(
        "Exercise Minutes",
        min_value=0,
        value=30
    )

    if st.button("Save Entry"):

        session = None

        try:

            session = get_session()

            existing_entry = (
                session.query(DailyEntry)
                .filter(
                    DailyEntry.date == date.today()
                )
                .first()
            )

            if existing_entry:
                
                st.write("DEBUG VALUES")
                st.write("mood:", mood, type(mood))
                st.write("energy:", energy, type(energy))
                st.write("stress:", stress, type(stress))
                st.write("anxiety:", anxiety, type(anxiety))
                st.write("focus:", focus, type(focus))
                st.write("sleep_hours:", sleep_hours, type(sleep_hours))
                st.write("exercise_minutes:", exercise_minutes, type(exercise_minutes))

                existing_entry.mood = float(mood[0]) if isinstance(mood, tuple) else float(mood)
                existing_entry.energy = float(energy[0]) if isinstance(energy, tuple) else float(energy)
                existing_entry.stress = float(stress[0]) if isinstance(stress, tuple) else float(stress)
                existing_entry.anxiety = float(anxiety[0]) if isinstance(anxiety, tuple) else float(anxiety)
                existing_entry.focus = float(focus[0]) if isinstance(focus, tuple) else float(focus)
                existing_entry.sleep_hours = float(sleep_hours[0]) if isinstance(sleep_hours, tuple) else float(sleep_hours)
                existing_entry.sleep_quality = 7
                existing_entry.exercise_minutes = float(exercise_minutes[0]) if isinstance(exercise_minutes, tuple) else float(exercise_minutes)

                # Add missing fields
                existing_entry.water_litres = 2.0
                existing_entry.caffeine_mg = 100
                existing_entry.screen_time_hours = 4
                existing_entry.social_interactions = 5
                existing_entry.weather_temp = 30
                existing_entry.weather_condition = "Sunny"

                message = "Today's entry updated successfully!"

            else:

                new_entry = DailyEntry(
                    date=date.today(),
                    mood=mood,
                    energy=energy,
                    stress=stress,
                    anxiety=anxiety,
                    focus=focus,
                    sleep_hours=sleep_hours,
                    sleep_quality=7,
                    exercise_minutes=exercise_minutes,

                    water_litres=2.0,
                    caffeine_mg=100,
                    screen_time_hours=4,
                    social_interactions=5,
                    weather_temp=30,
                    weather_condition="Sunny",
                    journal=""
                )

                session.add(new_entry)

                message = "New entry saved successfully!"

            session.commit()

            st.success(message)

        except Exception as e:

            if session:
                session.rollback()

            st.error(f"Database Error: {e}")

        finally:

            if session:
                session.close() 
