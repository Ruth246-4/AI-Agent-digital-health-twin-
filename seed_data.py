import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import math
from datetime import date, timedelta
from database import init_db, get_session, DailyEntry

random.seed(42)

def generate_sample_data(days: int = 60):
    init_db()
    session = get_session()

    # Clear existing data
    session.query(DailyEntry).delete()
    session.commit()

    base_date = date.today() - timedelta(days=days)
    entries = []

    # Simulate a realistic person with patterns:
    # - Sleep strongly drives next-day mood/energy
    # - Stress spikes on weekdays (Mon-Fri)
    # - Exercise improves mood with 1-day lag
    # - Caffeine increases focus but raises anxiety
    # - Weekly rhythm: better mood on weekends

    prev_mood = 6.5
    prev_exercise = 0

    weather_conditions = ["Sunny", "Cloudy", "Rainy", "Humid", "Clear"]

    for i in range(days):
        current_date = base_date + timedelta(days=i)
        weekday = current_date.weekday()  # 0=Mon, 6=Sun
        is_weekend = weekday >= 5

        # Base lifestyle inputs with realistic variation
        sleep_hours = random.gauss(6.8 if not is_weekend else 7.8, 0.9)
        sleep_hours = max(4.0, min(10.0, sleep_hours))

        sleep_quality = (sleep_hours - 4) / 6 * 6 + random.gauss(0, 0.8)
        sleep_quality = max(1.0, min(10.0, sleep_quality))

        exercise_minutes = random.choices(
            [0, 20, 30, 45, 60],
            weights=[0.4, 0.2, 0.2, 0.1, 0.1]
        )[0] + random.gauss(0, 5)
        exercise_minutes = max(0, exercise_minutes)

        caffeine_mg = random.gauss(120 if not is_weekend else 80, 40)
        caffeine_mg = max(0, caffeine_mg)

        water_litres = random.gauss(1.8, 0.4)
        water_litres = max(0.5, min(4.0, water_litres))

        screen_time = random.gauss(5 if not is_weekend else 7, 1.5)
        screen_time = max(1.0, min(12.0, screen_time))

        social = random.randint(0, 3) if not is_weekend else random.randint(1, 6)

        weather_temp = 28 + 3 * math.sin(i / 30 * math.pi) + random.gauss(0, 2)
        weather = random.choice(weather_conditions)

        # Derive wellness metrics based on inputs (with noise)
        # Mood: driven by sleep, exercise lag, weekend, social
        mood_base = (
            4.0
            + (sleep_hours - 6) * 0.5
            + (sleep_quality - 5) * 0.3
            + (prev_exercise / 60) * 0.8
            + (1.5 if is_weekend else 0)
            + (social * 0.2)
            - (screen_time - 5) * 0.1
        )
        mood = mood_base + random.gauss(0, 0.7)
        mood = max(1.0, min(10.0, mood))

        energy = (
            3.5
            + (sleep_hours - 6) * 0.6
            + (sleep_quality - 5) * 0.4
            + (caffeine_mg / 200) * 1.0
            + (exercise_minutes / 60) * 0.5
        ) + random.gauss(0, 0.6)
        energy = max(1.0, min(10.0, energy))

        stress = (
            6.0
            - (1.5 if is_weekend else 0)
            - (sleep_quality - 5) * 0.3
            - (exercise_minutes / 60) * 0.5
            + (screen_time - 5) * 0.2
            + random.gauss(0, 0.8)
        )
        stress = max(1.0, min(10.0, stress))

        anxiety = (
            5.0
            + (caffeine_mg - 100) / 200
            - (sleep_hours - 6) * 0.3
            - (exercise_minutes / 60) * 0.4
            + (1 if not is_weekend else -0.5)
            + random.gauss(0, 0.7)
        )
        anxiety = max(1.0, min(10.0, anxiety))

        focus = (
            4.0
            + (sleep_quality - 5) * 0.5
            + (caffeine_mg / 200) * 0.8
            - (stress - 5) * 0.3
            + (exercise_minutes / 60) * 0.3
            + random.gauss(0, 0.6)
        )
        focus = max(1.0, min(10.0, focus))

        # Sample journal entries
        journals = [
            "Felt pretty good today, got some work done.",
            "Tired in the morning but picked up after lunch.",
            "Stressful day, lots of deadlines.",
            "Great workout, feeling energized.",
            "Lazy day, didn't do much.",
            "Had a good conversation with a friend.",
            "Couldn't focus at all, kept getting distracted.",
            "Slept well, felt refreshed.",
            "Anxious about upcoming presentation.",
            "Really productive today, in a good flow state.",
            "",
        ]

        entry = DailyEntry(
            date=current_date,
            mood=round(mood, 1),
            energy=round(energy, 1),
            stress=round(stress, 1),
            anxiety=round(anxiety, 1),
            focus=round(focus, 1),
            sleep_hours=round(sleep_hours, 1),
            sleep_quality=round(sleep_quality, 1),
            exercise_minutes=round(exercise_minutes),
            water_litres=round(water_litres, 1),
            caffeine_mg=round(caffeine_mg),
            screen_time_hours=round(screen_time, 1),
            social_interactions=social,
            weather_temp=round(weather_temp, 1),
            weather_condition=weather,
            journal=random.choice(journals),
        )
        entries.append(entry)
        prev_mood = mood
        prev_exercise = exercise_minutes

    session.add_all(entries)
    session.commit()
    session.close()
    print(f"Seeded {days} days of sample data.")


if __name__ == "__main__":
    generate_sample_data(60)
