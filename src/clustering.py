from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "output"
VISUALIZATION_DIR = ROOT_DIR / "visualizations"

for directory in [DATASET_DIR, OUTPUT_DIR, VISUALIZATION_DIR]:
    directory.mkdir(exist_ok=True)

iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(
    {index: name for index, name in enumerate(iris.target_names)}
)
df.drop(columns=["target"], inplace=True)
df.to_csv(DATASET_DIR / "iris.csv", index=False)

feature_columns = iris.feature_names
X = df[feature_columns]
true_labels = iris.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
predicted_clusters = kmeans.fit_predict(X_scaled)

results = df.copy()
results["predicted_cluster"] = predicted_clusters
results.to_csv(OUTPUT_DIR / "cluster_results.csv", index=False)

comparison = pd.crosstab(
    results["species"],
    results["predicted_cluster"],
    rownames=["Actual species"],
    colnames=["Predicted cluster"]
)
comparison.to_csv(OUTPUT_DIR / "cluster_comparison.csv")

ari = adjusted_rand_score(true_labels, predicted_clusters)
silhouette = silhouette_score(X_scaled, predicted_clusters)

metrics = {
    "number_of_clusters": 3,
    "number_of_samples": int(len(df)),
    "adjusted_rand_index": float(ari),
    "silhouette_score": float(silhouette)
}

with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=predicted_clusters,
    cmap="viridis",
    s=45,
    alpha=0.8
)
plt.title("Iris Flowers Grouped by K-Means")
plt.xlabel("Standardized sepal length")
plt.ylabel("Standardized sepal width")
plt.colorbar(scatter, label="Predicted cluster")
plt.tight_layout()
plt.savefig(VISUALIZATION_DIR / "kmeans_clusters.png", dpi=300)
plt.close()

species_codes = pd.Categorical(
    results["species"],
    categories=iris.target_names
).codes

plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=species_codes,
    cmap="viridis",
    s=45,
    alpha=0.8
)
plt.title("Iris Flowers by Actual Species")
plt.xlabel("Standardized sepal length")
plt.ylabel("Standardized sepal width")
colorbar = plt.colorbar(scatter, ticks=[0, 1, 2])
colorbar.ax.set_yticklabels(iris.target_names)
colorbar.set_label("Actual species")
plt.tight_layout()
plt.savefig(VISUALIZATION_DIR / "actual_species.png", dpi=300)
plt.close()

print("K-Means clustering completed.")
print(f"Number of clusters: {kmeans.n_clusters}")
print(f"Adjusted Rand Index: {ari:.4f}")
print(f"Silhouette Score: {silhouette:.4f}")
print("\nActual species vs predicted clusters:")
print(comparison)
print(f"Dataset saved to: {DATASET_DIR / 'iris.csv'}")
print(f"Results saved to: {OUTPUT_DIR / 'cluster_results.csv'}")
print(f"Comparison saved to: {OUTPUT_DIR / 'cluster_comparison.csv'}")
print(f"Metrics saved to: {OUTPUT_DIR / 'metrics.json'}")
