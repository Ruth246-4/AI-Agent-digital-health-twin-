from sqlalchemy import create_engine, Column, Integer, Float, String, Date, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import date
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "wellness.db")

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class DailyEntry(Base):
    __tablename__ = "daily_entries"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(Date, unique=True, nullable=False)

    # Core wellness metrics (all 1-10 unless noted)
    mood = Column(Float, nullable=False)           # 1-10
    energy = Column(Float, nullable=False)          # 1-10
    stress = Column(Float, nullable=False)          # 1-10 (10 = most stressed)
    anxiety = Column(Float, nullable=False)         # 1-10
    focus = Column(Float, nullable=False)           # 1-10

    # Lifestyle inputs
    sleep_hours = Column(Float, nullable=False)     # actual hours
    sleep_quality = Column(Float, nullable=False)   # 1-10
    exercise_minutes = Column(Float, default=0)
    water_litres = Column(Float, default=2.0)
    caffeine_mg = Column(Float, default=0)
    screen_time_hours = Column(Float, default=0)
    social_interactions = Column(Integer, default=0)

    # Context
    weather_temp = Column(Float, nullable=True)     # celsius
    weather_condition = Column(String, nullable=True)

    # Free text
    journal = Column(Text, default="")

    def to_dict(self):
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


def init_db():
    Base.metadata.create_all(bind=engine)


def get_session():
    return SessionLocal()
