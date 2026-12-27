import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import *

students = pd.read_csv(DATA / "students.csv")
lms = pd.read_csv(DATA / "lms.csv")

# Understand
for name, table in [("students", students), ("lms", lms)]:
    print("\n=====", name, table.shape, "=====")
    print(table.dtypes)
    missing = table.isna().sum()
    print("Missing values:\n", missing[missing > 0])
    print("Exact duplicates:", table.duplicated().sum())
    print("Duplicate keys:", table.duplicated(KEY).sum())

# Clean
students = students.drop_duplicates()
lms = lms.drop_duplicates()
print(students["imd_band"].value_counts(dropna=False))
students["imd_band"] = students["imd_band"].replace({"10-20": "10-20%"})
students["imd_band"] = students["imd_band"].fillna("Unknown")
for col in ["highest_education", "age_band", "final_result"]:
    students[col] = students[col].str.strip()

# Integrate
df = students.merge(lms, on=KEY, how="inner", validate="one_to_one")
print("After integration:", df.shape)

# Keep only registrations we could warn on the cutoff day
registered = df["date_registration"].isna() | (df["date_registration"] <= CUTOFF)
not_left = df["date_unregistration"].isna() | (df["date_unregistration"] > CUTOFF)
df = df[registered & not_left].copy()
print("Eligible registrations:", len(df))

# Target
print(df["final_result"].value_counts())
df["fail"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
df = df.drop(columns=["final_result", "date_unregistration", "last_active_day"])

# Every registration is kept: one row per KEY
per_student = df["id_student"].value_counts()
print("Unique students:", len(per_student))
print("Students with several registrations:", (per_student > 1).sum())
print("Their registrations:", per_student[per_student > 1].sum())
print(df["fail"].value_counts(normalize=True))

# Group split: all rows of one student go to the same side (about 80/20)
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_index, test_index = next(splitter.split(df, df["fail"], groups=df["id_student"]))
train, test = df.iloc[train_index], df.iloc[test_index]

assert set(train["id_student"]).isdisjoint(test["id_student"]), "Student in both sets"
assert not df.duplicated(KEY).any()
train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)
print("Train:", train.shape, "Test:", test.shape)
print("Fail share train/test:", round(train["fail"].mean(), 4), round(test["fail"].mean(), 4))