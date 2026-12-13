from datetime import datetime

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class PredictRequest(BaseModel):
    # Exercise being performed
    exercise: str          # human-readable name → looked up to exercise_id

    # User's current one-rep max for this exercise (kg)
    # Used only for the absolute weight output — not a model feature
    one_rm: float

    # ── Previous week's performance ─────────────────────────────────────────
    lag_sets: int
    lag_reps: float
    lag_rpe: float         # RPE 6–10; converted to lag_pct_1rm internally

    # ── Two weeks ago (optional — omit or set to 0 on first session) ─────────
    lag2_reps: float = 0
    lag2_rpe: float = 0

    # ── Three weeks ago (optional — omit or set to 0 if fewer than 3 sessions) ─
    lag3_reps: float = 0
    lag3_rpe: float = 0

    # ── Position in the program ─────────────────────────────────────────────
    week: int              # current week number (1-indexed)
    day: int               # day within the week (1-indexed)
    program_length: int    # total weeks in the program
    time_per_workout: float
    number_of_exercises: int

    # ── Weeks since last session on this exercise ────────────────────────────
    weeks_gap: int = 1

    # ── Fitness level (exactly one should be 1) ──────────────────────────────
    level_Advanced: int = 0
    level_Beginner: int = 0
    level_Intermediate: int = 0
    level_Novice: int = 0

    # ── Program goal (at least one should be 1) ──────────────────────────────
    goal_at_home_calisthenics: int = 0   # "goal_At-Home & Calisthenics"
    goal_athletics: int = 0              # "goal_Athletics"
    goal_bodybuilding: int = 0           # "goal_Bodybuilding"
    goal_bodyweight_fitness: int = 0     # "goal_Bodyweight Fitness"
    goal_muscle_sculpting: int = 0       # "goal_Muscle & Sculpting"
    goal_olympic_weightlifting: int = 0  # "goal_Olympic Weightlifting"
    goal_powerbuilding: int = 0          # "goal_Powerbuilding"
    goal_powerlifting: int = 0           # "goal_Powerlifting"

    # ── Equipment (at least one should be 1) ─────────────────────────────────
    equipment_at_home: int = 0           # "At Home"
    equipment_dumbbell_only: int = 0     # "Dumbbell Only"
    equipment_full_gym: int = 0          # "Full Gym"
    equipment_garage_gym: int = 0        # "Garage Gym"

    # ── Periodization intent ─────────────────────────────────────────────────
    is_deload: int = 0                   # 1 if this week is a planned deload
    overload_linear: int = 0            # linear progression (add reps/weight each week)
    overload_undulating: int = 0        # alternating heavy/moderate/light weeks
    overload_block: int = 0             # multi-week blocks with periodic deloads


class PredictResponse(BaseModel):
    delta_reps: float
    delta_pct_1rm: float

    # Absolute prescription for next session
    next_reps: int
    next_weight_kg: float


class LogRequest(BaseModel):
    user_id: str

    # Exercise being logged
    exercise: str
    one_rm: float

    # Program context
    week: int
    day: int
    program_length: int
    time_per_workout: float
    number_of_exercises: int
    weeks_gap: int = 1

    # Last session (lag — what the model was given as input)
    lag_sets: int
    lag_reps: float
    lag_rpe: float

    # This session (actual outcome — what the user actually did)
    sets: int
    reps: float
    rpe: float

    # Fitness level flags
    level_Advanced: int = 0
    level_Beginner: int = 0
    level_Intermediate: int = 0
    level_Novice: int = 0

    # Goal flags
    goal_at_home_calisthenics: int = 0
    goal_athletics: int = 0
    goal_bodybuilding: int = 0
    goal_bodyweight_fitness: int = 0
    goal_muscle_sculpting: int = 0
    goal_olympic_weightlifting: int = 0
    goal_powerbuilding: int = 0
    goal_powerlifting: int = 0

    # Equipment flags
    equipment_at_home: int = 0
    equipment_dumbbell_only: int = 0
    equipment_full_gym: int = 0
    equipment_garage_gym: int = 0

class PushTokenRequest(BaseModel):
    token: str


# ── Sync ─────────────────────────────────────────────────────────────────────
# Mirrors the app's WorkoutRecord (frontend/src/types.ts). The app sends
# camelCase keys; to_camel lets Python use snake_case names for the same fields.

class SyncSet(BaseModel):
    weight: float
    reps: float
    rpe: float


class SyncExercise(BaseModel):
    name: str
    muscle: str
    sets: list[SyncSet]


class SyncRecord(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str
    program_id: str
    program_name: str
    day_number: int
    week_number: int
    duration_seconds: int
    completed_at: datetime
    exercises: list[SyncExercise]
    updated_at: datetime
    deleted_at: datetime | None = None


class SyncRequest(BaseModel):
    user_id: str
    records: list[SyncRecord]


class SyncResponse(BaseModel):
    synced_ids: list[str]


# Maps Pydantic field names -> training DataFrame column names.
# Needed because pandas column names can contain spaces and special characters
# that aren't valid Python identifiers.
_FIELD_TO_COL = {
    "program_length":             "program_length",
    "time_per_workout":           "time_per_workout",
    "week":                       "week",
    "day":                        "day",
    "number_of_exercises":        "number_of_exercises",
    "level_Advanced":             "level_Advanced",
    "level_Beginner":             "level_Beginner",
    "level_Intermediate":         "level_Intermediate",
    "level_Novice":               "level_Novice",
    "goal_at_home_calisthenics":  "goal_At-Home & Calisthenics",
    "goal_athletics":             "goal_Athletics",
    "goal_bodybuilding":          "goal_Bodybuilding",
    "goal_bodyweight_fitness":    "goal_Bodyweight Fitness",
    "goal_muscle_sculpting":      "goal_Muscle & Sculpting",
    "goal_olympic_weightlifting": "goal_Olympic Weightlifting",
    "goal_powerbuilding":         "goal_Powerbuilding",
    "goal_powerlifting":          "goal_Powerlifting",
    "equipment_at_home":          "At Home",
    "equipment_dumbbell_only":    "Dumbbell Only",
    "equipment_full_gym":         "Full Gym",
    "equipment_garage_gym":       "Garage Gym",
    "is_deload":                  "is_deload",
    "overload_linear":            "overload_linear",
    "overload_undulating":        "overload_undulating",
    "overload_block":             "overload_block",
    "lag_sets":                   "lag_sets",
    "lag_reps":                   "lag_reps",
    "weeks_gap":                  "weeks_gap",
}

# matches the exact column order the model was trained on.
_FEATURE_COLS = [
    "program_length", "time_per_workout", "week", "day", "number_of_exercises",
    "level_Advanced", "level_Beginner", "level_Intermediate", "level_Novice",
    "goal_At-Home & Calisthenics", "goal_Athletics", "goal_Bodybuilding",
    "goal_Bodyweight Fitness", "goal_Muscle & Sculpting", "goal_Olympic Weightlifting",
    "goal_Powerbuilding", "goal_Powerlifting",
    "At Home", "Dumbbell Only", "Full Gym", "Garage Gym",
    "is_deload", "overload_linear", "overload_undulating", "overload_block",
    "exercise_id",
    "week_pct", "week_pct2",
    "lag_sets", "lag_reps", "lag_pct_1rm", "lag_volume",
    "lag_delta_reps", "lag2_delta_reps",
    "lag_delta_pct_1rm", "lag2_delta_pct_1rm", "weeks_gap",
]
