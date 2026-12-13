# Next steps

Planned work after on-device → server sync (`/sync` → `raw_workout_logs`) went live.
Order matters: custom exercises come first, because they change what the
prediction model can know about an exercise.

---

## 1. Custom exercises

Let the user add their own exercises (name, muscle group, and the fields below)
and use them in workouts and programs like the built-in ones.

### Where things are today

| Piece | Location | Notes |
|---|---|---|
| App exercise list | `frontend/src/data/exercises.json` | 479 entries `{id, name, muscle, full}`, bundled statically; imported by `ActiveWorkoutScreen` and `AddProgramModal` |
| Server exercise map | `backend/data/exercise_map.json` | `name (lowercase) → exercise_id`, loaded by `load_exercise_map()` |
| Model feature | `exercise_id` | Categorical input to the model, learned from Boostcamp data |
| `/predict`, `/log` | `backend/src/api/app.py` | Both return **422 "Unknown exercise"** for names not in the map |

### Problems to solve

1. **The server doesn't know custom exercises exist.** A custom name sent to
   `/predict` or `/log` is rejected, and the model has never seen an
   `exercise_id` for it.
2. **A new exercise has no history.** The model needs something it *can* use for
   an exercise it has never trained on, so the exercise needs descriptive fields
   beyond its name.

### Decisions to make

- **Fields per exercise.** At minimum: name, muscle group. Worth adding now
  because the per-set model will want them: equipment (barbell, dumbbell,
  machine, cable, bodyweight), compound vs. isolation, maybe movement pattern
  (push / pull / squat / hinge…). Should the built-in 479 get the same fields?
- **IDs.** Client-generated UUIDs (like workout records), so a custom exercise
  works offline and the id never collides with built-in integer ids.
- **Storage on device.** Its own AsyncStorage key (e.g. `custom_exercises`),
  merged with the bundled list wherever the picker reads `EXERCISES`. Same
  `updatedAt` / `syncedAt` / `deletedAt` pattern as workout history if it syncs.
- **Getting them to the server.** Options:
  - send custom exercises with the existing `/sync` request, or
  - a separate `/sync/exercises` endpoint with its own table.
  Either way the server stores them per `user_id`, and the exercise map stops
  being a static JSON file and becomes "built-ins + this user's customs".
- **Deleting a custom exercise that already appears in history.** Tombstone it
  (hide from the picker) rather than removing it, so old workouts still resolve.

### Rough steps

1. Decide the exercise fields; add a `CustomExercise` type in `frontend/src/types.ts`.
2. Load/save helpers in `utils.ts` (mirror `loadHistory` / `writeHistory`).
3. "Create exercise" UI from the exercise picker (name, muscle, equipment, …).
4. Merge custom + built-in lists everywhere `EXERCISES` is used.
5. Backend: table + sync for custom exercises.
6. Until the new model exists (section 2): skip `/predict` for custom exercises
   instead of showing an error.

---

## 2. Prediction refactor: server-side processing, per working set

### Where things are today

- The app computes the model inputs itself and calls `/predict` with **one
  summary per exercise**: `lag_sets`, `lag_reps`, `lag_rpe` (+ `lag2_*`, `lag3_*`).
- `/log` stores one row per exercise per session in `workout_logs`.
- The model predicts `Δreps` and `Δpct_1rm` for the exercise as a whole; the
  next weight comes from `pct_1rm × estimated_1rm` (Tuchscherer table).
- Meanwhile the full raw sessions now arrive on the server via `/sync` →
  `raw_workout_logs` (JSONB `exercises`, every set with weight / reps / RPE).

### Goal

- The server owns the data processing: raw logs → training rows → features.
- Train and predict **per working set** (set 1, set 2, set 3 of an exercise can
  get different targets) instead of one prediction per exercise.
- The app sends only what it knows (raw sessions), asks for a prediction by
  exercise, and the server builds the features from the history it already has.

### Decisions to make

- **What counts as a working set.** Exclude warm-ups? (There's no warm-up flag
  today; low RPE + low weight relative to the top set is one heuristic.)
- **Target per set.** Δreps and Δpct_1rm per set index, or predict each set's
  absolute reps/weight directly?
- **How a set is matched to "the same set last time".** By set index within the
  exercise? What if the number of sets changed between sessions?
- **Training data.** Boostcamp is per exercise (sets × reps × intensity), not
  per set: expand it into identical per-set rows for cold start, then
  fine-tune / retrain on the user's real per-set data as it grows?
- **Exercise representation.** Replace/augment `exercise_id` with the
  descriptive fields from section 1 (muscle, equipment, compound…) so custom
  exercises get sensible predictions.
- **Prediction API shape.** e.g. `POST /predict { user_id, exercise, week, … }`
  → `[{ set: 1, reps, weight_kg }, …]`, with lag features looked up server-side
  from `raw_workout_logs`.

### Rough steps

1. **Preprocessing:** a function that turns `raw_workout_logs` (non-deleted rows)
   into one row per working set, with session date, exercise, set index,
   weight, reps, RPE, pct_1rm.
2. **Feature building** from those rows: lag-1..3 per (exercise, set index),
   trends, week position. Reuse the logic in `/predict`, moved server-side.
3. **Training data:** Boostcamp expanded to per-set rows + user rows; update
   the Prefect flow and `train.py` targets.
4. **New `/predict`** that looks up history itself; app sends only the request
   context.
5. Switch the app over, then **retire `/log` and `workout_logs`**.
6. Keep MLflow champion/challenger: compare the per-set model against the
   current one before promoting it.

---

## Housekeeping (small, any time)

- Delete test rows: `DELETE FROM raw_workout_logs WHERE user_id = 'test-user';`
- Remove `print(key)` in `verify_api_key` (it logs the API key).
- Replace `font-outfit font-semibold` / `font-outfit font-bold` with
  `font-outfit-semibold` / `font-outfit-bold` (28 places): the fake bold makes
  Android clip text.
- Remove unused `loadHistory` imports left over from the sync work.
- Restore from server: the sync is push-only, so a lost phone or a
  reinstall starts empty. A `GET /sync` (pull) endpoint would close that gap.
- Purge tombstones on device once their deletion is synced.
