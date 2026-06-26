import streamlit as st

st.title("TwinMind")
st.write("Digital Twin Wellness Dashboard")
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import date
from data.database import init_db, get_session, DailyEntry
from models.twin_core import (
    load_dataframe, get_correlations, simulate_scenario,
    get_weekly_summary, get_forecast, train_models
)
from agent.wellness_agent import WellnessAgent

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wellness Digital Twin",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border-radius: 12px;
    padding: 16px 20px;
    border: 1px solid #e9ecef;
    text-align: center;
}
.metric-label { font-size: 13px; color: #6c757d; margin-bottom: 4px; }
.metric-value { font-size: 28px; font-weight: 600; }
.metric-delta { font-size: 12px; margin-top: 4px; }
.trend-up { color: #28a745; }
.trend-down { color: #dc3545; }
.trend-stable { color: #6c757d; }
</style>
""", unsafe_allow_html=True)

# ── Init ───────────────────────────────────────────────────────────────────────
init_db()

@st.cache_data(ttl=60)
def get_data():
    return load_dataframe()

@st.cache_resource
def get_agent():
    return WellnessAgent()

def get_color(metric):
    colors = {
        "mood": "#7F77DD", "energy": "#1D9E75",
        "stress": "#D85A30", "anxiety": "#BA7517", "focus": "#378ADD"
    }
    return colors.get(metric, "#888780")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 Wellness Digital Twin")
    st.markdown("*A personal ML model of your wellbeing*")
    st.divider()

    page = st.radio("Navigate", [
        "📊 Dashboard",
        "🔮 What-if Explorer",
        "🤖 AI Agent Chat",
        "📝 Log Today"
    ])

    st.divider()
    if st.button("🔄 Retrain Models"):
        with st.spinner("Training..."):
            scores = train_models()
        st.success("Models retrained!")
        for k, v in scores.items():
            st.write(f"{k}: R²={v}")

    if st.button("🌱 Load Sample Data"):
        from data.seed_data import generate_sample_data
        generate_sample_data(60)
        st.cache_data.clear()
        st.success("60 days of sample data loaded!")
        st.rerun()

# ── Load data ──────────────────────────────────────────────────────────────────
df = get_data()
has_data = not df.empty
TARGET_COLS = ["mood", "energy", "stress", "anxiety", "focus"]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Wellness Dashboard")

    if not has_data:
        st.info("No data yet. Click **Load Sample Data** in the sidebar to get started.")
        st.stop()

    summary = get_weekly_summary()
    last = df.iloc[-1]

    # ── Metric cards ──
    st.markdown("#### This week's averages")
    cols = st.columns(5)
    metric_labels = {"mood": "Mood", "energy": "Energy", "stress": "Stress",
                     "anxiety": "Anxiety", "focus": "Focus"}

    for i, (metric, label) in enumerate(metric_labels.items()):
        with cols[i]:
            val = summary[metric]["avg"]
            trend = summary[metric]["trend"]
            prev = summary[metric]["prev_avg"]
            delta = round(val - prev, 1)
            trend_class = "trend-up" if trend == "up" else "trend-down" if trend == "down" else "trend-stable"
            arrow = "↑" if trend == "up" else "↓" if trend == "down" else "→"
            color = get_color(metric)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color:{color}">{val}</div>
                <div class="metric-delta {trend_class}">{arrow} {abs(delta)} vs last week</div>
            </div>""", unsafe_allow_html=True)

    st.markdown(f"**Best day:** {summary.get('best_day', 'N/A')} &nbsp;|&nbsp; "
                f"**Worst day:** {summary.get('worst_day', 'N/A')} &nbsp;|&nbsp; "
                f"**Avg sleep:** {summary.get('avg_sleep', 0)}h &nbsp;|&nbsp; "
                f"**Total exercise:** {summary.get('total_exercise', 0)} min")

    st.divider()

    # ── Timeline chart ──
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("#### Wellness over time")
        selected = st.multiselect(
            "Metrics", TARGET_COLS, default=["mood", "energy"],
            format_func=lambda x: x.capitalize()
        )
        days_back = st.slider("Days to show", 7, len(df), min(30, len(df)))
        plot_df = df.tail(days_back)

        fig = go.Figure()
        for metric in selected:
            fig.add_trace(go.Scatter(
                x=plot_df["date"], y=plot_df[metric],
                name=metric.capitalize(), mode="lines+markers",
                line=dict(color=get_color(metric), width=2),
                marker=dict(size=4)
            ))
        fig.update_layout(
            height=320, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=1.1),
            xaxis_title=None, yaxis=dict(range=[0, 11]),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Correlations with mood")
        corrs = get_correlations("mood", 6)
        if corrs:
            corr_df = pd.DataFrame(corrs)
            fig2 = px.bar(
                corr_df, x="correlation", y="feature",
                orientation="h", color="correlation",
                color_continuous_scale=["#D85A30", "#f5f5f5", "#1D9E75"],
                range_color=[-1, 1]
            )
            fig2.update_layout(
                height=320, margin=dict(l=0, r=0, t=10, b=0),
                yaxis_title=None, xaxis_title="Correlation",
                showlegend=False, coloraxis_showscale=False,
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── 7-day forecast ──
    st.markdown("#### 7-day forecast")
    try:
        forecast = get_forecast(7)
        if forecast:
            fc_df = pd.DataFrame(forecast)
            fig3 = go.Figure()
            for metric in ["mood", "energy"]:
                fig3.add_trace(go.Scatter(
                    x=fc_df["date"], y=fc_df[metric],
                    name=metric.capitalize(),
                    line=dict(color=get_color(metric), dash="dash", width=2)
                ))
            fig3.update_layout(
                height=220, margin=dict(l=0, r=0, t=10, b=0),
                yaxis=dict(range=[0, 11]), legend=dict(orientation="h", y=1.15),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig3, use_container_width=True)
    except Exception as e:
        st.warning(f"Train models first to see forecast. ({e})")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: WHAT-IF EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 What-if Explorer":
    st.title("🔮 What-if Explorer")
    st.markdown("Adjust lifestyle inputs and see how your digital twin predicts your wellbeing would change.")

    if not has_data:
        st.info("Load sample data first.")
        st.stop()

    last = df.iloc[-1]

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### Adjust inputs")
        sleep_h = st.slider("Sleep hours", 4.0, 10.0,
                            float(last["sleep_hours"]), 0.5)
        sleep_q = st.slider("Sleep quality (1-10)", 1.0, 10.0,
                            float(last["sleep_quality"]), 0.5)
        exercise = st.slider("Exercise (minutes)", 0, 120,
                             int(last["exercise_minutes"]), 5)
        caffeine = st.slider("Caffeine (mg)", 0, 400,
                             int(last["caffeine_mg"]), 10)
        water = st.slider("Water (litres)", 0.5, 4.0,
                          float(last["water_litres"]), 0.25)
        screen = st.slider("Screen time (hours)", 0.0, 12.0,
                           float(last["screen_time_hours"]), 0.5)
        social = st.slider("Social interactions", 0, 10,
                           int(last["social_interactions"]))

    with col2:
        st.markdown("#### Predicted impact")
        overrides = {
            "sleep_hours": sleep_h,
            "sleep_quality": sleep_q,
            "exercise_minutes": exercise,
            "caffeine_mg": caffeine,
            "water_litres": water,
            "screen_time_hours": screen,
            "social_interactions": social,
        }

        try:
            result = simulate_scenario(overrides)
            baseline = result["baseline"]
            simulated = result["simulated"]
            delta = result["delta"]

            for metric in TARGET_COLS:
                b = baseline.get(metric, 5)
                s = simulated.get(metric, 5)
                d = delta.get(metric, 0)

                is_good = (
                    (metric not in ("stress", "anxiety") and d > 0) or
                    (metric in ("stress", "anxiety") and d < 0)
                )
                color = "#28a745" if (is_good and abs(d) > 0.2) else \
                        "#dc3545" if (not is_good and abs(d) > 0.2) else "#6c757d"

                st.markdown(f"""
                <div style="display:flex;align-items:center;justify-content:space-between;
                     padding:10px 14px;margin-bottom:8px;border-radius:8px;
                     background:#f8f9fa;border:1px solid #e9ecef">
                  <span style="font-weight:500;color:{get_color(metric)}">
                    {metric.capitalize()}</span>
                  <span style="font-size:13px;color:#6c757d">{b:.1f} → <b style="color:{get_color(metric)}">{s:.1f}</b></span>
                  <span style="font-weight:600;color:{color}">
                    {'↑' if d > 0 else '↓' if d < 0 else '→'} {abs(d):.1f}</span>
                </div>""", unsafe_allow_html=True)

            st.divider()
            st.info(f"**Interpretation:** {result['interpretation']}")

        except Exception as e:
            st.error(f"Train models first (sidebar). Error: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: AI AGENT CHAT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Agent Chat":
    st.title("🤖 Wellness AI Agent")
    st.markdown("Ask anything about your wellness data. The agent uses your personal digital twin to answer.")

    if not has_data:
        st.info("Load sample data first.")
        st.stop()

    agent = get_agent()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Suggested questions
    st.markdown("**Try asking:**")
    suggestions = [
        "How was my mood this week?",
        "What if I slept 8 hours every night?",
        "What factors affect my anxiety the most?",
        "Give me a forecast for the next 7 days.",
        "What should I change to improve my energy?",
    ]
    cols = st.columns(len(suggestions))
    for i, s in enumerate(suggestions):
        if cols[i].button(s, key=f"sug_{i}"):
            st.session_state.messages.append({"role": "user", "content": s})
            with st.spinner("Thinking..."):
                reply = agent.chat(s)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()

    st.divider()

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Input
    if prompt := st.chat_input("Ask about your wellness..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing your data..."):
                reply = agent.chat(prompt)
            st.write(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

    if st.button("Clear conversation"):
        st.session_state.messages = []
        agent.reset()
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LOG TODAY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📝 Log Today":
    st.title("📝 Log Today's Wellness")

    init_db()
    session = get_session()
    today = date.today()
    existing = session.query(DailyEntry).filter(DailyEntry.date == today).first()

    if existing:
        st.info(f"You've already logged today ({today}). Fill in to update.")

    with st.form("log_form"):
        st.markdown("#### How are you feeling?")
        c1, c2, c3 = st.columns(3)
        with c1:
            mood = st.slider("Mood", 1.0, 10.0, float(existing.mood) if existing else 5.0, 0.5)
            energy = st.slider("Energy", 1.0, 10.0, float(existing.energy) if existing else 5.0, 0.5)
        with c2:
            stress = st.slider("Stress", 1.0, 10.0, float(existing.stress) if existing else 5.0, 0.5)
            anxiety = st.slider("Anxiety", 1.0, 10.0, float(existing.anxiety) if existing else 3.0, 0.5)
        with c3:
            focus = st.slider("Focus", 1.0, 10.0, float(existing.focus) if existing else 5.0, 0.5)

        st.markdown("#### Lifestyle inputs")
        c4, c5 = st.columns(2)
        with c4:
            sleep_h = st.number_input("Sleep hours", 0.0, 12.0,
                                      float(existing.sleep_hours) if existing else 7.0, 0.5)
            sleep_q = st.slider("Sleep quality", 1.0, 10.0,
                                float(existing.sleep_quality) if existing else 6.0, 0.5)
            exercise = st.number_input("Exercise (min)", 0, 240,
                                       int(existing.exercise_minutes) if existing else 0)
        with c5:
            caffeine = st.number_input("Caffeine (mg)", 0, 600,
                                       int(existing.caffeine_mg) if existing else 100)
            water = st.number_input("Water (litres)", 0.0, 6.0,
                                    float(existing.water_litres) if existing else 2.0, 0.25)
            screen = st.number_input("Screen time (hrs)", 0.0, 16.0,
                                     float(existing.screen_time_hours) if existing else 4.0, 0.5)
            social = st.number_input("Social interactions", 0, 20,
                                     int(existing.social_interactions) if existing else 1)

        journal = st.text_area("Journal (optional)",
                               value=existing.journal if existing else "",
                               placeholder="How was your day?", height=100)

        submitted = st.form_submit_button("Save Entry", type="primary")

        if submitted:
            if existing:
                existing.mood = mood; existing.energy = energy
                existing.stress = stress; existing.anxiety = anxiety
                existing.focus = focus; existing.sleep_hours = sleep_h
                existing.sleep_quality = sleep_q
                existing.exercise_minutes = exercise
                existing.caffeine_mg = caffeine; existing.water_litres = water
                existing.screen_time_hours = screen
                existing.social_interactions = social; existing.journal = journal
            else:
                entry = DailyEntry(
                    date=today, mood=mood, energy=energy, stress=stress,
                    anxiety=anxiety, focus=focus, sleep_hours=sleep_h,
                    sleep_quality=sleep_q, exercise_minutes=exercise,
                    caffeine_mg=caffeine, water_litres=water,
                    screen_time_hours=screen, social_interactions=social,
                    journal=journal
                )
                session.add(entry)
            session.commit()
            st.success("Entry saved! Go to Dashboard to see your data.")
            st.cache_data.clear()

    session.close()
