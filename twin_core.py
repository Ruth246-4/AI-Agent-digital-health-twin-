import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import joblib
from datetime import date, timedelta
from database import get_session, DailyEntry


MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURE_COLS = [
    "sleep_hours", "sleep_quality", "exercise_minutes",
    "water_litres", "caffeine_mg", "screen_time_hours",
    "social_interactions", "weather_temp"
]

TARGET_COLS = ["mood", "energy", "stress", "anxiety", "focus"]


def load_dataframe() -> pd.DataFrame:
    session = get_session()
    entries = session.query(DailyEntry).order_by(DailyEntry.date).all()
    session.close()
    if not entries:
        return pd.DataFrame()
    df = pd.DataFrame([e.to_dict() for e in entries])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["dayofweek"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    # Lag features: previous day's mood and exercise
    df["prev_mood"] = df["mood"].shift(1)
    df["prev_exercise"] = df["exercise_minutes"].shift(1)
    df = df.dropna(subset=["prev_mood"])
    return df


def get_correlations(target: str = "mood", top_n: int = 6) -> list[dict]:
    df = load_dataframe()
    if df.empty:
        return []

    features = FEATURE_COLS + ["is_weekend", "prev_mood", "prev_exercise"]
    results = []
    for col in features:
        if col in df.columns and col != target:
            corr, pval = stats.pearsonr(df[col].fillna(0), df[target])
            results.append({
                "feature": col,
                "correlation": round(corr, 3),
                "p_value": round(pval, 4),
                "significant": pval < 0.05,
                "strength": (
                    "strong" if abs(corr) > 0.5
                    else "moderate" if abs(corr) > 0.3
                    else "weak"
                ),
                "direction": "positive" if corr > 0 else "negative"
            })

    results.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return results[:top_n]


def train_models() -> dict:
    df = load_dataframe()
    if len(df) < 10:
        return {}

    feature_cols = FEATURE_COLS + ["is_weekend", "prev_mood", "prev_exercise"]
    X = df[feature_cols].fillna(df[feature_cols].mean())

    models = {}
    scalers = {}
    scores = {}

    for target in TARGET_COLS:
        y = df[target]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = GradientBoostingRegressor(
            n_estimators=100, max_depth=3,
            learning_rate=0.1, random_state=42
        )
        cv_scores = cross_val_score(model, X_scaled, y, cv=3, scoring="r2")
        model.fit(X_scaled, y)

        models[target] = model
        scalers[target] = scaler
        scores[target] = round(float(np.mean(cv_scores)), 3)

        joblib.dump(model, os.path.join(MODEL_DIR, f"model_{target}.pkl"))
        joblib.dump(scaler, os.path.join(MODEL_DIR, f"scaler_{target}.pkl"))

    print(f"Models trained. R² scores: {scores}")
    return scores


def load_models() -> tuple[dict, dict]:
    models, scalers = {}, {}
    for target in TARGET_COLS:
        mpath = os.path.join(MODEL_DIR, f"model_{target}.pkl")
        spath = os.path.join(MODEL_DIR, f"scaler_{target}.pkl")
        if os.path.exists(mpath):
            models[target] = joblib.load(mpath)
            scalers[target] = joblib.load(spath)
    return models, scalers


def predict_tomorrow(custom_inputs: dict = None) -> dict:
    df = load_dataframe()
    if df.empty:
        return {}

    models, scalers = load_models()
    if not models:
        train_models()
        models, scalers = load_models()

    last = df.iloc[-1]
    feature_cols = FEATURE_COLS + ["is_weekend", "prev_mood", "prev_exercise"]

    # Default: use today's values as tomorrow's inputs
    tomorrow = date.today() + timedelta(days=1)
    is_weekend = 1 if tomorrow.weekday() >= 5 else 0

    inputs = {
        "sleep_hours": last["sleep_hours"],
        "sleep_quality": last["sleep_quality"],
        "exercise_minutes": last["exercise_minutes"],
        "water_litres": last["water_litres"],
        "caffeine_mg": last["caffeine_mg"],
        "screen_time_hours": last["screen_time_hours"],
        "social_interactions": last["social_interactions"],
        "weather_temp": last["weather_temp"] if last["weather_temp"] else 28.0,
        "is_weekend": is_weekend,
        "prev_mood": last["mood"],
        "prev_exercise": last["exercise_minutes"],
    }

    # Override with any custom inputs (for simulation)
    if custom_inputs:
        inputs.update(custom_inputs)

    X = np.array([[inputs[c] for c in feature_cols]])
    predictions = {}

    for target, model in models.items():
        scaler = scalers[target]
        X_scaled = scaler.transform(X)
        pred = float(model.predict(X_scaled)[0])
        predictions[target] = round(max(1.0, min(10.0, pred)), 2)

    return predictions


def simulate_scenario(overrides: dict) -> dict:
    """Run a what-if simulation with overridden inputs."""
    baseline = predict_tomorrow()
    simulated = predict_tomorrow(custom_inputs=overrides)

    delta = {
        k: round(simulated[k] - baseline[k], 2)
        for k in simulated
    }

    return {
        "baseline": baseline,
        "simulated": simulated,
        "delta": delta,
        "overrides": overrides,
        "interpretation": _interpret_delta(delta, overrides)
    }


def _interpret_delta(delta: dict, overrides: dict) -> str:
    changes = []
    override_desc = ", ".join(f"{k}={v}" for k, v in overrides.items())

    for metric, d in delta.items():
        if abs(d) >= 0.3:
            direction = "improve" if (
                (metric != "stress" and metric != "anxiety" and d > 0) or
                (metric in ("stress", "anxiety") and d < 0)
            ) else "worsen"
            changes.append(f"{metric} would {direction} by {abs(d):.1f} points")

    if not changes:
        return f"With {override_desc}, minimal change predicted."
    return f"With {override_desc}: {'; '.join(changes)}."


def get_weekly_summary() -> dict:
    df = load_dataframe()
    if df.empty:
        return {}

    last7 = df.tail(7)
    prev7 = df.tail(14).head(7)

    summary = {}
    for col in TARGET_COLS:
        avg_now = round(last7[col].mean(), 2)
        avg_prev = round(prev7[col].mean(), 2) if len(prev7) >= 7 else avg_now
        summary[col] = {
            "avg": avg_now,
            "prev_avg": avg_prev,
            "trend": "up" if avg_now > avg_prev + 0.3 else "down" if avg_now < avg_prev - 0.3 else "stable",
            "min": round(last7[col].min(), 1),
            "max": round(last7[col].max(), 1),
        }

    # Best and worst day
    summary["best_day"] = str(last7.loc[last7["mood"].idxmax(), "date"].date())
    summary["worst_day"] = str(last7.loc[last7["mood"].idxmin(), "date"].date())
    summary["avg_sleep"] = round(last7["sleep_hours"].mean(), 1)
    summary["total_exercise"] = round(last7["exercise_minutes"].sum())

    return summary


def get_forecast(days: int = 7) -> list[dict]:
    """Forecast wellness metrics for the next N days."""
    df = load_dataframe()
    if df.empty:
        return []

    forecasts = []
    last = df.iloc[-1].copy()

    for i in range(1, days + 1):
        future_date = date.today() + timedelta(days=i)
        is_weekend = 1 if future_date.weekday() >= 5 else 0

        overrides = {
            "is_weekend": is_weekend,
            "prev_mood": last["mood"] if i == 1 else forecasts[-1]["mood"],
            "prev_exercise": last["exercise_minutes"],
        }
        pred = predict_tomorrow(overrides)
        pred["date"] = str(future_date)
        pred["is_weekend"] = bool(is_weekend)
        forecasts.append(pred)

    return forecasts


if __name__ == "__main__":
    print("Training models...")
    scores = train_models()
    print("R² scores:", scores)
    print("\nTop correlations with mood:")
    for c in get_correlations("mood"):
        print(f"  {c['feature']}: {c['correlation']} ({c['strength']}, {c['direction']})")
    print("\nTomorrow prediction:", predict_tomorrow())
    print("\nSimulation (sleep=9h):", simulate_scenario({"sleep_hours": 9.0}))

def get_wellness_score():

    summary = get_weekly_summary()

    raw_score = (
        summary["mood"]["avg"]
        + summary["energy"]["avg"]
        + summary["focus"]["avg"]
        - summary["stress"]["avg"]
        - summary["anxiety"]["avg"]
    )

    score = round(
        ((raw_score + 20) / 40) * 100,
        1
    )

    return max(
        0,
        min(100, score)
    )
def detect_risk():

    summary = get_weekly_summary()

    risks = []

    if summary["stress"]["avg"] > 7:
        risks.append("High stress detected")

    if summary["anxiety"]["avg"] > 7:
        risks.append("High anxiety detected")

    if summary["mood"]["avg"] < 4:
        risks.append("Low mood trend")

    if summary["energy"]["avg"] < 4:
        risks.append("Low energy trend")

    return risks
def get_feature_importance(metric="mood"):

    models, _ = load_models()

    if metric not in models:
        return []

    model = models[metric]

    features = FEATURE_COLS + [
        "is_weekend",
        "prev_mood",
        "prev_exercise"
    ]

    importance = []

    for feature, value in zip(
        features,
        model.feature_importances_
    ):
        importance.append({
            "feature": feature,
            "importance": round(float(value), 4)
        })

    importance.sort(
        key=lambda x: x["importance"],
        reverse=True
    )

    return importance
def get_trends():

    df = load_dataframe()

    if df.empty:
        return {}

    trends = {}

    for metric in TARGET_COLS:

        recent = df.tail(7)[metric].mean()
        previous = df.tail(14).head(7)[metric].mean()

        diff = recent - previous

        trends[metric] = round(diff, 2)

    return trends
