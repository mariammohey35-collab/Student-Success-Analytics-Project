import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from config import *

K_FINAL = 3

train = pd.read_csv(DATA / "train_capped.csv")
features = ["total_clicks", "active_days", "materials_used", "days_since_active",
            "submitted_count", "missing_count", "avg_score"]
X = SimpleImputer(strategy="median").fit_transform(train[features])
X = StandardScaler().fit_transform(X)

# Compare K with two measures: J (elbow) and silhouette
rows = []
for k in range(2, 9):
    model = KMeans(n_clusters=k, init="random", n_init=10, random_state=SEED)
    labels = model.fit_predict(X)
    sizes = pd.Series(labels).value_counts()
    rows.append([k, model.inertia_, silhouette_score(X, labels),
                 sizes.min(), model.n_iter_])
scores = pd.DataFrame(rows, columns=["K", "J", "silhouette", "smallest_cluster", "iterations"])
scores["J_drop_percent"] = -scores["J"].pct_change() * 100
print(scores.round(3).to_string(index=False))
scores.to_csv(TAB / "kmeans_k.csv", index=False)

for column, label, name in [("J", "Objective J", "kmeans_j.png"),
                            ("silhouette", "Silhouette score", "kmeans_silhouette.png")]:
    plt.plot(scores["K"], scores[column], marker="o")
    plt.xlabel("K")
    plt.ylabel(label)
    save_plot(name)

kmeans = KMeans(n_clusters=K_FINAL, init="random", n_init=10, random_state=SEED)
train["cluster"] = kmeans.fit_predict(X)

# Number the clusters from fewest to most clicks so the labels are stable
order = train.groupby("cluster")["total_clicks"].mean().sort_values().index
train["cluster"] = train["cluster"].map({old: new for new, old in enumerate(order)})

profile = train.groupby("cluster")[features + ["has_score", "fail"]].mean().round(2)
profile["students"] = train["cluster"].value_counts()
print(profile.T)
profile.to_csv(TAB / "cluster_profile.csv")

points = PCA(n_components=2).fit_transform(X)
plt.scatter(points[:, 0], points[:, 1], c=train["cluster"], s=4)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label="cluster")
save_plot("clusters.png")