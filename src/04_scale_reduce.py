import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from config import *

train = pd.read_csv(DATA / "train_capped.csv")
filled = SimpleImputer(strategy="median").fit_transform(train[NUM])
filled = pd.DataFrame(filled, columns=NUM)

# Scaling comparison
minmax = pd.DataFrame(MinMaxScaler().fit_transform(filled), columns=NUM)
zscore = pd.DataFrame(StandardScaler().fit_transform(filled), columns=NUM)
compare = pd.DataFrame({"original": filled["total_clicks"],
                        "minmax": minmax["total_clicks"],
                        "zscore": zscore["total_clicks"]})
print(compare.describe().round(3))

# Filter method: very strong correlations
corr = filled.corr().abs()
for i in range(len(NUM)):
    for j in range(i + 1, len(NUM)):
        if corr.iloc[i, j] > 0.9:
            print("Redundant pair:", NUM[i], NUM[j], round(corr.iloc[i, j], 3))

# Wrapper method: RFE
selector = RFE(DecisionTreeClassifier(max_depth=5, random_state=SEED),
               n_features_to_select=8)
selector.fit(filled, train["fail"])
ranking = pd.Series(selector.ranking_, index=NUM).sort_values()
print("RFE ranking (1 = selected):\n", ranking)

# PCA
pca = PCA()
Z = pca.fit_transform(zscore)
evr = pca.explained_variance_ratio_
total = np.cumsum(evr)
print("Explained variance:", evr.round(3))
print("Cumulative:", total.round(3))
print("Components for 95%:", np.argmax(total >= 0.95) + 1)
loadings = pd.DataFrame(pca.components_[:2], columns=NUM, index=["PC1", "PC2"]).T
print(loadings.round(3))
loadings.to_csv(TAB / "pca_loadings.csv")

plt.plot(range(1, len(total) + 1), total, marker="o")
plt.axhline(0.95, color="red")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
save_plot("pca_variance.png")

plt.scatter(Z[:, 0], Z[:, 1], c=train["fail"], s=4, cmap="coolwarm")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label="fail")
save_plot("pca_scatter.png")