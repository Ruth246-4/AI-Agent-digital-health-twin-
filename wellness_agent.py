import warnings
import ollama
import re
import sys
import os

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from twin_core import (
    get_weekly_summary,
    get_correlations,
    get_forecast,
    simulate_scenario
)

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names"
)

SYSTEM_PROMPT = """
You are an AI Digital Twin Wellness Assistant.

Rules:
- Use ONLY the supplied wellness data.
- Base insights on actual user predictions.
- Explain results clearly.
- Keep answers concise.
- Do not give medical advice.
"""


def calculate_wellness_score(summary):

    mood = summary["mood"]["avg"]
    energy = summary["energy"]["avg"]
    focus = summary["focus"]["avg"]

    stress = summary["stress"]["avg"]
    anxiety = summary["anxiety"]["avg"]

    score = (
        mood
        + energy
        + focus
        - stress
        - anxiety
    )

    score = round(((score + 20) / 40) * 100, 1)

    return max(0, min(100, score))


def detect_risk(summary):

    stress = summary["stress"]["avg"]
    anxiety = summary["anxiety"]["avg"]
    mood = summary["mood"]["avg"]

    if stress > 7 and mood < 4:
        return "HIGH RISK"

    if anxiety > 7:
        return "MODERATE RISK"

    return "LOW RISK"


def extract_simulation(question):

    q = question.lower()
    overrides = {}

    sleep = re.search(r"(\d+(\.\d+)?)\s*hours?", q)
    if sleep:
        overrides["sleep_hours"] = float(sleep.group(1))

    exercise = re.search(r"(\d+(\.\d+)?)\s*minutes?", q)
    if exercise:
        overrides["exercise_minutes"] = float(exercise.group(1))

    water = re.search(
        r"(\d+(\.\d+)?)\s*(litre|litres|liter|liters|l)",
        q
    )
    if water:
        overrides["water_litres"] = float(water.group(1))

    caffeine = re.search(
        r"(\d+(\.\d+)?)\s*mg",
        q
    )
    if caffeine:
        overrides["caffeine_mg"] = float(caffeine.group(1))

    return overrides


def generate_wellness_report():

    summary = get_weekly_summary()

    score = calculate_wellness_score(
        summary
    )

    risk = detect_risk(
        summary
    )

    correlations = get_correlations(
        "mood",
        3
    )

    report = f"""
# Weekly Wellness Report

Wellness Score: {score}/100

Risk Level: {risk}

Mood Trend: {summary['mood']['trend']}
Energy Trend: {summary['energy']['trend']}
Focus Trend: {summary['focus']['trend']}

Average Sleep: {summary['avg_sleep']} hours
Total Exercise: {summary['total_exercise']} minutes

Top Mood Drivers:
"""

    for item in correlations:

        report += (
            f"\n- {item['feature']} "
            f"({item['correlation']})"
        )

    return report


def ask_agent(question):

    try:
        summary = get_weekly_summary()
    except Exception as e:
        return f"Error loading weekly summary: {e}"

    try:
        forecast = get_forecast(7)

        if hasattr(forecast, "to_dict"):
            forecast = forecast.to_dict(
                orient="records"
            )

    except Exception as e:
        forecast = f"Forecast unavailable: {e}"

    try:
        correlations = get_correlations(
            "mood",
            5
        )
    except Exception as e:
        correlations = f"Correlation analysis unavailable: {e}"

    wellness_score = calculate_wellness_score(
        summary
    )

    risk_level = detect_risk(
        summary
    )

    simulation_text = ""

    overrides = extract_simulation(question)

    if overrides:
        try:     

            simulation = simulate_scenario(
                overrides
            )

            simulation_text = f"""

SIMULATION RESULTS
==================
{simulation}
"""

        except Exception as e:

            simulation_text = f"""
SIMULATION ERROR
================
{e}
"""
            
    prompt = f"""
    {SYSTEM_PROMPT}

    WELLNESS SCORE
    ==============
    {wellness_score}/100

    RISK LEVEL
    ==========
    {risk_level}

    WEEKLY SUMMARY
    ==============
    {summary}

    7 DAY FORECAST
    ==============
    {forecast}

    TOP MOOD CORRELATIONS
    =====================
    {correlations}

    {simulation_text}

    USER QUESTION
    =============
    {question}
    """            

    try:

        response = ollama.chat(
            model="llama3.2",
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content":prompt
                }
            ]
        )

        return response["message"]["content"]

    except Exception as e:

        return (
            "Unable to contact Ollama.\n\n"
            f"Error: {str(e)}"
        )


if __name__ == "__main__":

    print(
        "\nAdvanced Digital Twin Wellness Agent"
    )

    print(
        "Type 'quit' to exit.\n"
    )

    while True:

        question = input("You: ")

        if question.lower() == "quit":
            break

        print("\nAgent:")

        print(
            ask_agent(question)
        )

        print()

    
def get_ai_insight():

    summary = get_weekly_summary()

    score = calculate_wellness_score(
        summary
    )

    risk = detect_risk(summary)

    if score >= 75:
        return (
            f"Wellness Score: {score}/100. "
            f"Overall wellbeing is strong. "
            f"Risk level: {risk}."
        )

    if score >= 50:
        return (
            f"Wellness Score: {score}/100. "
            f"There is room for improvement. "
            f"Risk level: {risk}."
        )

    return (
        f"Wellness Score: {score}/100. "
        f"Several wellness indicators need attention. "
        f"Risk level: {risk}."
    )