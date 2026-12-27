import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import *

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

summary = train[NUM].describe().T
summary["median"] = train[NUM].median()
print(summary.round(2))
summary.to_csv(TAB / "summary.csv")

train["fail"].value_counts().sort_index().plot(kind="bar", title="0 = success, 1 = fail")
save_plot("class_balance.png")

for col in ["code_module", "highest_education", "age_band"]:
    rate = train.groupby(col)["fail"].mean().sort_values()
    print(rate.round(3))
    rate.plot(kind="barh", title="Fail rate by " + col)
    save_plot("fail_by_" + col + ".png")

for col in ["total_clicks", "active_days", "avg_score", "missing_count"]:
    train[col].plot(kind="hist", bins=30, title=col)
    plt.xlabel(col)
    save_plot("hist_" + col + ".png")
    train.boxplot(column=col, by="fail")
    save_plot("box_" + col + ".png")

# Quartiles as medians of the lower and upper halves (course convention)
def quartiles(series):
    values = np.sort(series.dropna())
    half = len(values) // 2
    return np.median(values[:half]), np.median(values[-half:])

cap_cols = ["total_clicks", "materials_used", "forum_clicks",
            "quiz_clicks", "content_clicks"]
rows = []
for col in cap_cols:
    q1, q3 = quartiles(train[col])
    iqr = q3 - q1
    iqr_count = ((train[col] < q1 - 1.5 * iqr) | (train[col] > q3 + 1.5 * iqr)).sum()
    z = (train[col] - train[col].mean()) / train[col].std(ddof=0)
    rows.append([col, q1, q3, iqr_count, (z.abs() > 3).sum()])
outliers = pd.DataFrame(rows, columns=["column", "Q1", "Q3", "IQR_outliers", "z_outliers"])
print(outliers)
outliers.to_csv(TAB / "outliers.csv", index=False)

# Winsorize: limits come from training data only
for col in cap_cols:
    low, high = train[col].quantile([0.01, 0.99])
    train[col] = train[col].clip(low, high)
    test[col] = test[col].clip(low, high)
train.to_csv(DATA / "train_capped.csv", index=False)
test.to_csv(DATA / "test_capped.csv", index=False)

corr = train[NUM + ["fail"]].corr()
plt.figure(figsize=(11, 9))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
save_plot("correlation.png")
print(corr["fail"].sort_values().round(3))