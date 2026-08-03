# ==========================
# Customer Segmentation using K-Means Clustering
# ==========================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------
# Load Dataset
# --------------------------
df = pd.read_csv("data/Mall_Customers.csv")

print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

# --------------------------
# Dataset Information
# --------------------------
print("\nDataset Information\n")
print(df.info())

# --------------------------
# Summary Statistics
# --------------------------
print("\nSummary Statistics\n")
print(df.describe())

# --------------------------
# Missing Values
# --------------------------
print("\nMissing Values\n")
print(df.isnull().sum())

# --------------------------
# Dataset Shape
# --------------------------
print("\nDataset Shape")
print(df.shape)

# --------------------------
# Data Types
# --------------------------
print("\nData Types")
print(df.dtypes)

# =====================================================
# Exploratory Data Analysis (EDA)
# =====================================================

# Age Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Customers")
plt.savefig("outputs/age_distribution.png")
plt.show()

# Annual Income Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Annual Income (k$)"], bins=20, kde=True)
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Customers")
plt.savefig("outputs/income_distribution.png")
plt.show()

# Spending Score Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Spending Score (1-100)"], bins=20, kde=True)
plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Customers")
plt.savefig("outputs/spending_distribution.png")
plt.show()

# Genre Count
plt.figure(figsize=(6,4))
sns.countplot(x="Genre", data=df)
plt.title("Customer Gender Distribution")
plt.savefig("outputs/gender_distribution.png")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

# =====================================================
# Feature Engineering
# =====================================================

# Convert Male/Female into 1/0
df["Genre"] = df["Genre"].map({
    "Male": 1,
    "Female": 0
})

print("\nEncoded Dataset\n")
print(df.head())

# =====================================================
# Feature Selection
# =====================================================

features = df[[
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

# =====================================================
# Feature Scaling
# =====================================================

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# =====================================================
# Elbow Method
# =====================================================

wcss = []

for i in range(1,11):
    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )
    model.fit(scaled_features)
    wcss.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.savefig("outputs/elbow_plot.png")
plt.show()

# =====================================================
# KMeans Clustering
# =====================================================

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(scaled_features)

df["Cluster"] = clusters

print("\nCluster Counts\n")
print(df["Cluster"].value_counts())

# =====================================================
# Cluster Visualization
# =====================================================

plt.figure(figsize=(10,7))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set2",
    s=100
)

plt.scatter(
    kmeans.cluster_centers_[:,1] * scaler.scale_[1] + scaler.mean_[1],
    kmeans.cluster_centers_[:,2] * scaler.scale_[2] + scaler.mean_[2],
    color="black",
    marker="X",
    s=300,
    label="Centroids"
)

plt.title("Customer Segmentation")
plt.legend()

plt.savefig("outputs/customer_clusters.png")
plt.show()

# =====================================================
# Pairplot
# =====================================================

sns.pairplot(
    df,
    vars=[
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ],
    hue="Cluster",
    palette="Set2"
)

plt.savefig("outputs/pairplot.png")
plt.close()

# =====================================================
# Business Insights
# =====================================================

print("\nAverage Values Per Cluster\n")

print(
    df.groupby("Cluster")[[
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]].mean()
)

print("\nBusiness Insights\n")

for cluster in sorted(df["Cluster"].unique()):

    avg_age = df[df["Cluster"] == cluster]["Age"].mean()

    avg_income = df[df["Cluster"] == cluster]["Annual Income (k$)"].mean()

    avg_score = df[df["Cluster"] == cluster]["Spending Score (1-100)"].mean()

    print(f"\nCluster {cluster}")
    print(f"Average Age : {avg_age:.1f}")
    print(f"Average Income : {avg_income:.1f}k$")
    print(f"Average Spending Score : {avg_score:.1f}")

print("\nProject Completed Successfully!")