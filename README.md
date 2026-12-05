# Ex 11 - Implementation of K Means Clustering for Customer Segmentation

## AIM:

To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:

1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Import required libraries (`numpy`, `pandas`, `sklearn.cluster`, `sklearn.preprocessing`, and `sklearn.metrics`).
2. Load or create a customer dataset containing behavioral/demographic features such as `Annual_Income_K` and `Spending_Score`.
3. Standardize the features using `StandardScaler` so distance calculations in K-Means are not dominated by larger feature scales.
4. Initialize `KMeans` with a chosen number of clusters `n_clusters` (for example, `4` or `5`), fit it on the scaled features, assign cluster labels to each customer, and inspect cluster summaries and silhouette score.

## Program:

```python
"""
Program to implement the K Means Clustering for Customer Segmentation.
Developed by:
RegisterNumber:
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Sample customer dataset
data = {
    "Customer_ID": range(1, 17),
    "Annual_Income_K": [15, 18, 20, 22, 40, 42, 45, 48, 75, 78, 82, 85, 90, 92, 95, 98],
    "Spending_Score": [82, 78, 85, 75, 48, 52, 50, 46, 84, 88, 80, 90, 18, 22, 15, 20],
}

df = pd.DataFrame(data)

# Select features for clustering
X = df[["Annual_Income_K", "Spending_Score"]]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize and fit K-Means model
k = 4
kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Evaluate clustering quality
score = silhouette_score(X_scaled, df["Cluster"])
print(f"Silhouette Score (k={k}): {score:.4f}\n")

# Display cluster summary
summary = df.groupby("Cluster")[["Annual_Income_K", "Spending_Score"]].mean().round(2)
summary["Customer_Count"] = df.groupby("Cluster")["Customer_ID"].count()
print("Cluster Summary:\n", summary)

print("\nSegmented Customers:\n", df.to_string(index=False))

# Predict segment for a new customer: Annual Income = 80K, Spending Score = 85
new_customer = scaler.transform([[80, 85]])
new_cluster = kmeans.predict(new_customer)[0]
print(f"\nNew Customer (Income=80K, Spending=85) assigned to Cluster: {new_cluster}")

```

## Output:

<img width="552" height="592" alt="image" src="https://github.com/user-attachments/assets/1da604a0-e948-499b-adea-c376982daf73" />

## Result:

Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using Python programming.
