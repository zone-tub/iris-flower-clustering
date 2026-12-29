# Iris Flower Clustering

This project uses the K-Means algorithm to group Iris flowers into three clusters based on their measurements. It uses the well-known Iris dataset, which has measurements for 150 flowers from three species.

The aim is to see how an unsupervised learning algorithm groups the flowers and then compare those groups with the species labels already provided in the dataset.

## Dataset

The project uses the Iris dataset available through Scikit-learn. The script saves a copy as `dataset/iris.csv` when it runs, so there is no need to download a separate CSV file.

The dataset includes four measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

It also includes the actual species name, which is used only to compare the clustering result after K-Means has been applied.

## What the project does

The script in `src/clustering.py`:

- Loads the Iris dataset and saves it as a CSV file.
- Standardizes the four measurement columns so they are on a comparable scale.
- Applies K-Means with `k=3`.
- Saves the predicted cluster for each flower.
- Creates a table comparing actual species with predicted cluster numbers.
- Calculates the Adjusted Rand Index and silhouette score.
- Saves two scatter plots: one coloured by predicted cluster and one by actual species.

K-Means is an unsupervised algorithm, so it does not use the species names to form its clusters. The species labels are used only afterwards for comparison. Also, cluster numbers are arbitrary: cluster 0 does not automatically mean Iris setosa, for example.

## Libraries used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project structure

```text
iris-flower-clustering/
├── dataset/
│   └── iris.csv
├── src/
│   └── clustering.py
├── output/
│   ├── cluster_results.csv
│   ├── cluster_comparison.csv
│   └── metrics.json
├── visualizations/
│   ├── kmeans_clusters.png
│   └── actual_species.png
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the clustering script from the project root:

   ```bash
   python src/clustering.py
   ```

The script creates the dataset, output and visualization files if they do not already exist.

## Output files

- `dataset/iris.csv` – the Iris dataset used by the project.
- `output/cluster_results.csv` – each flower's measurements, actual species and predicted cluster.
- `output/cluster_comparison.csv` – a table comparing actual species with predicted cluster numbers.
- `output/metrics.json` – the Adjusted Rand Index and silhouette score.
- `visualizations/kmeans_clusters.png` – scatter plot coloured by predicted K-Means cluster.
- `visualizations/actual_species.png` – scatter plot coloured by actual species.

## Evaluation

The Adjusted Rand Index (ARI) compares the predicted grouping with the known species labels. A value closer to 1 means the two groupings agree more closely.

The silhouette score measures how well samples fit within their own clusters compared with other clusters. Its value ranges from -1 to 1, with higher values generally indicating better-separated clusters.

This is a small learning project focused on applying K-Means, visualizing its clusters and comparing the results with the known Iris species.
