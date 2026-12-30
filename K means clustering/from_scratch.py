from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import pandas as pd
import random
import numpy as np

class KMeans:
    def __init__(self,n_cluster=2,max_iter=100):
        self.n_cluster = n_cluster
        self.max_iter = max_iter
        self.centroids = None

    def fit_predict(self,x):
        random_idx = random.sample(range(0,x.shape[0]),self.n_cluster)
        self.centroids = x[random_idx]

        for i in range(self.max_iter):
           #assign_clusters
           cluster_group = self.assign_clusters(x)
           #move_centroids
           old_centroids = self.centroids
           self.centroids = self.move_centroids(x,cluster_group)
           #check finish
           if (old_centroids==self.centroids).all():
               break
        return cluster_group
    

    def assign_clusters(self,x):
        cluster_group =[]
        distance = []

        for row in x:
            for centroid in self.centroids:
                distance.append(np.sqrt(np.dot(row-centroid,row-centroid)))
            min_distances = min(distance)
            index_pos = distance.index(min_distances)
            cluster_group.append(index_pos)
            distance.clear()
        return np.array(cluster_group)

    def move_centroids(self,x,cluster_group):
        new_centroids = []
        cluster_type = np.unique(cluster_group)

        for type in cluster_type:
           new_centroids.append(x[cluster_group==type].mean(axis=0))

        return np.array(new_centroids)


    
centroids = [(-5,-5),(5,5)]
cluster_std = [1,1]
x,y = make_blobs(n_samples=100,cluster_std=cluster_std,centers=centroids,n_features=2,random_state=2)

km = KMeans(max_iter=100,n_cluster=2)
y_means = km.fit_predict(x)

plt.scatter(x[y_means == 0,0],x[y_means==0,1],color="red")
plt.scatter(x[y_means == 1,0],x[y_means==1,1],color="blue")
plt.show()


df = pd.read_csv("csv_files/student_clustering.csv")
x = df.iloc[:].values
km = KMeans(n_cluster=4,max_iter=10000)
y_means = km.fit_predict(x)
# print(y_means)

# print(x[y_means==0])

plt.scatter(x[y_means==0,0],x[y_means==0,1],color="red")
plt.scatter(x[y_means==1,0],x[y_means==1,1],color="blue")
plt.scatter(x[y_means==2,0],x[y_means==2,1],color="green")
plt.scatter(x[y_means==3,0],x[y_means==3,1],color="yellow")
plt.show()