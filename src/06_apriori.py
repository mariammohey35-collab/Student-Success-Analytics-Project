import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from config import *

train = pd.read_csv(DATA / "train.csv")
basket = pd.DataFrame(index=train.index)

# Equal-depth discretization of clicks
level = pd.qcut(train["total_clicks"], 3, labels=["Low", "Medium", "High"])
for name in ["Low", "Medium", "High"]:
    basket["Clicks=" + name] = level == name

basket["Missed work"] = train["missing_count"] > 0
basket["No marked score"] = train["has_score"] == 0
basket["Low score"] = train["avg_score"] < 40
basket["High score"] = train["avg_score"] >= 70
basket["Inactive 14+ days"] = train["days_since_active"] > 14
basket["No forum use"] = train["forum_clicks"] == 0
basket["No quiz use"] = train["quiz_clicks"] == 0
basket["Previous attempt"] = train["num_of_prev_attempts"] > 0
basket["Result=Fail"] = train["fail"] == 1
basket["Result=Success"] = train["fail"] == 0

frequent = apriori(basket, min_support=0.05, use_colnames=True, max_len=4)
print("Frequent itemsets:", len(frequent))
rules = association_rules(frequent, num_itemsets=len(basket),
                          metric="confidence", min_threshold=0.6)

for result in ["Result=Fail", "Result=Success"]:
    chosen = rules[(rules["consequents"] == frozenset([result])) & (rules["lift"] > 1)]
    chosen = chosen.sort_values("lift", ascending=False).head(10).copy()
    chosen["antecedents"] = chosen["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    table = chosen[["antecedents", "support", "confidence", "lift"]].round(3)
    print("\nRules for", result, "\n", table.to_string(index=False))
    table.to_csv(TAB / ("rules_" + result.split("=")[1] + ".csv"), index=False)