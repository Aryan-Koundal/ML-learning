import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy.cluster.hierarchy as shc
from sklearn.cluster import AgglomerativeClustering

customer_data = pd.read_csv(
    'csv_files/hierarchical-clustering-with-python-and-scikit-learn-shopping-data.csv'
)

print(customer_data.shape)
print(customer_data.head())

data = customer_data.iloc[:, 3:5].values

# Plot dendrogram
plt.figure(figsize=(10, 7))
plt.title("Customer Dendrogram")
dend = shc.dendrogram(shc.linkage(data, method='ward'))
plt.show()

# Agglomerative Clustering
cluster = AgglomerativeClustering(
    n_clusters=5,
    metric='euclidean',
    linkage='ward'
)

labels_ = cluster.fit_predict(data)
print(labels_)

# Visualize clusters
plt.figure(figsize=(10, 7))
plt.scatter(data[:, 0], data[:, 1], 
            c=cluster.labels_, cmap='rainbow')

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Clusters")
plt.show()