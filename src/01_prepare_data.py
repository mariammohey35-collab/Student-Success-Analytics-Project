import pandas as pd
from config import *

# ----- System 1: registration -----
info = pd.read_csv(RAW / "studentInfo.csv", na_values="?")
reg = pd.read_csv(RAW / "studentRegistration.csv", na_values="?")
students = info.merge(reg, on=KEY, how="left", validate="one_to_one")
students.to_csv(DATA / "students.csv", index=False)
print("students.csv:", students.shape)

# ----- System 2: LMS clicks up to the cutoff -----
parts = []
repeated = 0
for chunk in pd.read_csv(RAW / "studentVle.csv", chunksize=500000):
    chunk = chunk[chunk["date"] <= CUTOFF]
    repeated += chunk.duplicated().sum()
    part = chunk.groupby(KEY + ["id_site", "date"], as_index=False)["sum_click"].sum()
    parts.append(part)

clicks = pd.concat(parts)
clicks = clicks.groupby(KEY + ["id_site", "date"], as_index=False)["sum_click"].sum()
vle = pd.read_csv(RAW / "vle.csv", usecols=["id_site", "activity_type"])
clicks = clicks.merge(vle, on="id_site", how="left")
print("Repeated raw log rows (within chunks):", repeated)

activity = clicks.groupby(KEY).agg(
    total_clicks=("sum_click", "sum"),
    active_days=("date", "nunique"),
    materials_used=("id_site", "nunique"),
    last_active_day=("date", "max")).reset_index()

lms = students[KEY].merge(activity, on=KEY, how="left")

kinds = {"forum_clicks": "forumng", "quiz_clicks": "quiz", "content_clicks": "oucontent"}
for new_name, kind in kinds.items():
    selected = clicks[clicks["activity_type"] == kind]
    total = selected.groupby(KEY)["sum_click"].sum().rename(new_name).reset_index()
    lms = lms.merge(total, on=KEY, how="left")

# No log rows means zero activity (not an unknown value)
zero_cols = ["total_clicks", "active_days", "materials_used"] + list(kinds)
lms[zero_cols] = lms[zero_cols].fillna(0)
lms["days_since_active"] = (CUTOFF - lms["last_active_day"]).fillna(90)

# ----- Assessments relevant to each registration -----
assess = pd.read_csv(RAW / "assessments.csv", na_values="?")
due = assess[(assess["assessment_type"] != "Exam") & (assess["date"] <= CUTOFF)]
due = due[["code_module", "code_presentation", "id_assessment", "date"]]

work = pd.read_csv(RAW / "studentAssessment.csv", na_values="?")
assert work["score"].dropna().between(0, 100).all(), "Score outside 0-100"
work = work[work["date_submitted"] <= CUTOFF]   # nothing from the future
work = work[["id_assessment", "id_student", "date_submitted", "score"]]

# One row for every (registration, assessment due by the cutoff)
pairs = students[KEY + ["date_registration"]].merge(
    due, on=["code_module", "code_presentation"])
pairs = pairs.merge(work, on=["id_assessment", "id_student"], how="left",
                    validate="one_to_one")

submitted = pairs["date_submitted"].notna()
# Relevant: due on/after registration, or the student did hand it in.
# Unknown registration date: keep the assessment.
on_time = pairs["date_registration"].isna() | (pairs["date"] >= pairs["date_registration"])
print("Assessment pairs removed (due before registration, not submitted):",
      (~(on_time | submitted)).sum())
pairs = pairs[on_time | submitted].copy()

pairs["submitted"] = pairs["date_submitted"].notna().astype(int)
marked = pairs["date_submitted"] <= CUTOFF - MARKING_DAYS
pairs["marked_score"] = pairs["score"].where(marked)

work_summary = pairs.groupby(KEY).agg(
    due_count=("id_assessment", "count"),
    submitted_count=("submitted", "sum"),
    avg_score=("marked_score", "mean")).reset_index()

lms = lms.merge(work_summary, on=KEY, how="left", validate="one_to_one")
lms[["due_count", "submitted_count"]] = lms[["due_count", "submitted_count"]].fillna(0)
lms["missing_count"] = lms["due_count"] - lms["submitted_count"]
lms["has_score"] = lms["avg_score"].notna().astype(int)

assert len(lms) == len(students) and not lms.duplicated(KEY).any()
assert (lms["missing_count"] >= 0).all()
lms.to_csv(DATA / "lms.csv", index=False)
print("lms.csv:", lms.shape)
print(lms.head())