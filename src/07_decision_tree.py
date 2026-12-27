import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import cross_val_score, StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from config import *

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
assert set(train["id_student"]).isdisjoint(test["id_student"])
X_train, y_train = train[NUM + CAT], train["fail"]
X_test, y_test = test[NUM + CAT], test["fail"]

# Folds also keep each student on one side only
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

def build_model(criterion, depth, use_rfe):
    categories = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prepare = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM),
        ("cat", categories, CAT)], verbose_feature_names_out=False)
    select = "passthrough"
    if use_rfe:
        select = RFE(DecisionTreeClassifier(max_depth=5, random_state=SEED),
                     n_features_to_select=10)
    tree = DecisionTreeClassifier(criterion=criterion, max_depth=depth,
                                  min_samples_leaf=50, class_weight="balanced",
                                  random_state=SEED)
    return Pipeline([("prepare", prepare), ("select", select), ("tree", tree)])

# Choose settings with 5-fold cross-validation on TRAINING data only
rows = []
for criterion in ["entropy", "gini"]:
    for depth in [2, 3, 4, 5, 6, 8, 10, None]:
        for use_rfe in [False, True]:
            model = build_model(criterion, depth, use_rfe)
            cv_f1 = cross_val_score(model, X_train, y_train, cv=folds,
                                    groups=train["id_student"], scoring="f1").mean()
            model.fit(X_train, y_train)
            train_f1 = f1_score(y_train, model.predict(X_train))
            rows.append([criterion, depth, use_rfe, train_f1, cv_f1])
results = pd.DataFrame(rows, columns=["criterion", "depth", "rfe", "train_f1", "cv_f1"])
print(results.round(4).to_string(index=False))
results.to_csv(TAB / "tree_tuning.csv", index=False)

best = results["cv_f1"].idxmax()
criterion, depth, use_rfe = rows[best][0], rows[best][1], rows[best][2]
print("Chosen:", criterion, depth, "RFE =", use_rfe)
final = build_model(criterion, depth, use_rfe)
final.fit(X_train, y_train)

# Final evaluation on unseen students
pred = final.predict(X_test)
print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1       :", f1_score(y_test, pred))
print("Baseline accuracy (predict nobody fails):", 1 - y_test.mean())
matrix = confusion_matrix(y_test, pred, labels=[1, 0])
print("Confusion matrix, order [fail, success]:")
print(matrix)
print(classification_report(y_test, pred))
metrics = pd.Series({
    "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
    "baseline": 1 - y_test.mean(), "TP": matrix[0, 0], "FN": matrix[0, 1],
    "FP": matrix[1, 0], "TN": matrix[1, 1]})
metrics.to_csv(TAB / "metrics.csv", header=["value"])

# Show the tree
names = final.named_steps["prepare"].get_feature_names_out()
if use_rfe:
    names = names[final.named_steps["select"].support_]
tree = final.named_steps["tree"]
plt.figure(figsize=(20, 10))
plot_tree(tree, feature_names=list(names), class_names=["Success", "Fail"],
          filled=True, rounded=True, max_depth=3, fontsize=8)
save_plot("tree.png")
importance = pd.Series(tree.feature_importances_, index=names)
print(importance.sort_values(ascending=False).head(10))

# Check the root split by hand
def entropy(y):
    p = y.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

def gini(y):
    p = y.value_counts(normalize=True)
    return 1 - (p ** 2).sum()

values = final[:-1].transform(X_train)
index = tree.tree_.feature[0]
threshold = tree.tree_.threshold[0]
left = y_train[values[:, index] <= threshold]
right = y_train[values[:, index] > threshold]
n = len(y_train)
for label, measure in [("Entropy", entropy), ("Gini", gini)]:
    after = len(left) / n * measure(left) + len(right) / n * measure(right)
    print(label, "root:", names[index], "<=", round(threshold, 2),
          "before:", round(measure(y_train), 4), "after:", round(after, 4),
          "gain:", round(measure(y_train) - after, 4))

# Recommendations: risk list (one row per registration)
risk = test[KEY + ["total_clicks", "missing_count", "days_since_active"]].copy()
risk["risk_score"] = final.predict_proba(X_test)[:, 1]
risk["flag"] = pred
risk = risk.sort_values("risk_score", ascending=False)
assert not risk.duplicated(KEY).any()
risk.to_csv(TAB / "risk_list.csv", index=False)
print("Students at risk (registrations flagged):", pred.sum(), "of", len(pred))
print(risk.head(10))