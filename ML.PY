import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score


df_enrollments = pd.read_csv("enrollments.csv")
df_students = pd.read_csv("students.csv")
course_offerings = pd.read_csv("course_offerings.csv")
skills = pd.read_csv("student_skills.csv")
courses = pd.read_csv("courses.csv")
course_skills = pd.read_csv("course_skills.csv")
lms_interactions = pd.read_csv("lms_interactions.csv")
behavior_df = pd.read_csv("behavior_metrics.csv")
targets = pd.read_csv("study_plan_targets.csv")[
    ["student_id", "target_gpa", "risk_tolerance"]
]
student_terms = pd.read_csv("outcomes_semester.csv")
grades = pd.read_csv("grades.csv")
assessments = pd.read_csv("assessments.csv")
attendance = pd.read_csv("attendance.csv")
exam_integrity = pd.read_csv("exam_integrity.csv")


students_selected = df_students[
    [
        "student_id",
        "learning_style",
        "has_scholarship",
        "stress_level",
        "motivation_score",
        "study_hours_per_week",
    ]
]

offerings_selected = course_offerings[
    ["offering_id", "semester_id", "modality", "course_id"]
]

df = df_enrollments.merge(students_selected, on="student_id", how="left")
df = df.merge(offerings_selected, on="offering_id", how="left")
df = df.merge(courses[["course_id", "difficulty"]], on="course_id", how="left")


merged = skills.merge(course_skills, on="skill")
merged["skill_match_score"] = merged["strength"] * merged["weight"]
course_match = (
    merged.groupby(["student_id", "course_id"])["skill_match_score"].sum().reset_index()
)
course_match.rename(columns={"skill_match_score": "total_skill_fit"}, inplace=True)
df = df.merge(course_match, on=["student_id", "course_id"], how="left")


lms = (
    lms_interactions.groupby("enrollment_id")
    .agg(
        {
            "pageviews": "sum",
            "forum_posts": "sum",
            "quiz_attempts": "sum",
            "minutes_watched": "sum",
        }
    )
    .reset_index()
)
lms.columns = [
    "enrollment_id",
    "total_pageviews",
    "total_forum_posts",
    "total_quiz_attempts",
    "total_minutes_watched",
]
df = df.merge(lms, on="enrollment_id", how="left")


# Behavior


behavior = (
    behavior_df.groupby("enrollment_id")
    .agg({"engagement": "mean", "attention": "mean", "inactivity_minutes": "mean"})
    .reset_index()
)
behavior.columns = [
    "enrollment_id",
    "avg_engagement",
    "avg_attention",
    "avg_inactivity_minutes",
]
df = df.merge(behavior, on="enrollment_id", how="left")


logs = (
    exam_integrity.groupby("enrollment_id")
    .agg(
        {
            "similarity_score": ["mean", "max"],
            "proctoring_flags": "sum",
            "sudden_jump_flag": "sum",
        }
    )
    .reset_index()
)
logs.columns = [
    "enrollment_id",
    "similarity_mean",
    "similarity_max",
    "proctoring_flags_sum",
    "sudden_jump_sum",
]
df = df.merge(logs, on="enrollment_id", how="left")


attendance["absent_flag"] = (attendance["status"] == "Absent").astype(int)
attendance["late_flag"] = (attendance["status"] == "Late").astype(int)
attendance["present_flag"] = (attendance["status"] == "Present").astype(int)

att = (
    attendance.groupby("enrollment_id")[["absent_flag", "late_flag", "present_flag"]]
    .sum()
    .reset_index()
)
df = df.merge(att, on="enrollment_id", how="left").fillna(0)


term_order = {"Spring": 1, "Summer": 2, "Fall": 3}
student_terms["sem_order"] = student_terms["semester_id"].apply(
    lambda x: int(x.split("_")[0]) * 10 + term_order[x.split("_")[1]]
)
student_terms = student_terms.sort_values(["student_id", "sem_order"])
student_terms["total_credits_before"] = (
    student_terms.groupby("student_id")["earned_credits"].cumsum().shift(1).fillna(0)
)
student_terms["probation_count_before"] = (
    student_terms.groupby("student_id")["probation_flag"].cumsum().shift(1).fillna(0)
)
df = df.merge(
    student_terms[
        [
            "student_id",
            "semester_id",
            "sem_order",
            "earned_credits",
            "total_credits_before",
            "probation_count_before",
            "probation_flag",
        ]
    ],
    on=["student_id", "semester_id"],
    how="left",
)


cat_cols = ["learning_style", "modality"]
encoder = OneHotEncoder(drop="first", sparse_output=False)
encoded = encoder.fit_transform(df[cat_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))
df = pd.concat(
    [
        df.drop(columns=cat_cols).reset_index(drop=True),
        encoded_df.reset_index(drop=True),
    ],
    axis=1,
)


df = df.merge(targets, on="student_id", how="left").fillna(0)


df_assess = grades.merge(assessments, on="assessment_id").merge(
    df, on="enrollment_id", how="left"
)
df_assess["type_encoded"] = LabelEncoder().fit_transform(df_assess["type"]) + 1


features = [
    "has_scholarship",
    "stress_level",
    "motivation_score",
    "study_hours_per_week",
    "difficulty",
    "total_pageviews",
    "total_forum_posts",
    "total_quiz_attempts",
    "total_minutes_watched",
    "total_skill_fit",
    "avg_engagement",
    "avg_attention",
    "avg_inactivity_minutes",
    "learning_style_kinesthetic",
    "learning_style_reading",
    "learning_style_visual",
    "modality_in_person",
    "modality_online",
    "target_gpa",
    "risk_tolerance",
    "earned_credits",
    "probation_flag",
    "sem_order",
    "total_credits_before",
    "probation_count_before",
    "similarity_mean",
    "similarity_max",
    "proctoring_flags_sum",
    "sudden_jump_sum",
    "absent_flag",
    "late_flag",
    "present_flag",
    "type_encoded",
]
clean_df = df_assess[df_assess['sudden_jump_sum'] == 0].copy()

X = clean_df[features].fillna(0)
y = clean_df["score"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.074,
    max_depth=8,
    subsample=1.0,
    colsample_bytree=0.7,
    min_child_weight=7,
    gamma=0.2,
    random_state=42,
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Clean Model Results:")
print("R2:", r2_score(y_test, y_pred))
print(" MSE:", mean_squared_error(y_test, y_pred))
