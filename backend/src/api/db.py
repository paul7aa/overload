import os
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, UniqueConstraint, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://overload:overload@localhost:5432/overload",
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass

class RawWorkoutLog(Base):
    """A workout exactly as the app stores it. Source data for preprocessing."""
    __tablename__ = "raw_workout_logs"

    # Composite key: the app generates `id`, so it is only unique per device.
    user_id = Column(String, primary_key=True)
    id = Column(String, primary_key=True)

    program_id = Column(String, nullable=False)
    program_name = Column(String, nullable=False)
    day_number = Column(Integer, nullable=False)
    week_number = Column(Integer, nullable=False)
    duration_seconds = Column(Integer, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=False)

    # [{name, muscle, sets: [{weight, reps, rpe}]}], stored as sent
    exercises = Column(JSONB, nullable=False)

    # Sync bookkeeping
    updated_at = Column(DateTime(timezone=True), nullable=False)
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    received_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


    

class WorkoutLog(Base):
    __tablename__ = "workout_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=False)
    logged_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    # Exercise
    exercise = Column(String, nullable=False)
    one_rm = Column(Float)

    # Program context
    week = Column(Integer)
    day = Column(Integer)
    program_length = Column(Integer)
    time_per_workout = Column(Float)
    number_of_exercises = Column(Integer)
    weeks_gap = Column(Integer, default=1)

    # Last session (lag features — inputs to prediction)
    lag_sets = Column(Integer)
    lag_reps = Column(Float)
    lag_rpe = Column(Float)

    # This session (actual outcome — used to compute deltas for retraining)
    sets = Column(Integer)
    reps = Column(Float)
    rpe = Column(Float)

    # Fitness level flags
    level_Advanced = Column(Integer, default=0)
    level_Beginner = Column(Integer, default=0)
    level_Intermediate = Column(Integer, default=0)
    level_Novice = Column(Integer, default=0)

    # Goal flags
    goal_at_home_calisthenics = Column(Integer, default=0)
    goal_athletics = Column(Integer, default=0)
    goal_bodybuilding = Column(Integer, default=0)
    goal_bodyweight_fitness = Column(Integer, default=0)
    goal_muscle_sculpting = Column(Integer, default=0)
    goal_olympic_weightlifting = Column(Integer, default=0)
    goal_powerbuilding = Column(Integer, default=0)
    goal_powerlifting = Column(Integer, default=0)

    # Equipment flags
    equipment_at_home = Column(Integer, default=0)
    equipment_dumbbell_only = Column(Integer, default=0)
    equipment_full_gym = Column(Integer, default=0)
    equipment_garage_gym = Column(Integer, default=0)


class PushToken(Base):
    __tablename__ = "push_tokens"
    __table_args__ = (UniqueConstraint("token"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    token = Column(String, nullable=False)
    registered_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


def create_tables() -> None:
    Base.metadata.create_all(engine)
