import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression 
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
# # # ===Manually===
# df = pd.read_csv("csv_files/iris_dataset.csv")

# target = df["species"]

# df.drop("species",axis=1,inplace=True)

# si = StandardScaler()
# df = si.fit_transform(df)

# #finding covariance


# covariance_matrix = np.cov(df,rowvar=False)
# # print(covariance_matrix)

# eigen_value,eigen_vector = np.linalg.eig(covariance_matrix)

# # print(eigen_value)
# # print("-------------")
# # print(eigen_vector)
# idx = np.argsort(eigen_value)[::-1]

# eigen_value = eigen_value[idx]
# eigen_vector = eigen_vector[:, idx]
# eigen_vector = np.real(eigen_vector)
# eigen_value = np.real(eigen_value)
# pc = eigen_vector[:,:3]

# transformed_df = np.dot(df,pc)

# new_df = pd.DataFrame(transformed_df,columns=["PC1","PC2","PC3"])
# new_df["Target"] = target

# x_train,x_test,y_train,y_test = train_test_split(new_df.drop("Target",axis=1),new_df["Target"],test_size=0.1,random_state=0)


# lr = LogisticRegression()
# lr.fit(x_train,y_train)
# prediction = lr.predict(x_test)

# print("Accuracy =",accuracy_score(y_test,prediction))



# # ===============

df = pd.read_csv("csv_files/train.csv")

x_train,x_test,y_train,y_test = train_test_split(df.drop("label",axis=1),df["label"],test_size=0.1,random_state=0)
# print(x_train.head())
# print(y_train.head())

# kn = KNeighborsClassifier()

# x_train = kn.fit(x_train,y_train)

# prediction = kn.predict(x_test)

# print("Accuracy =",accuracy_score(y_test,prediction))


si = StandardScaler()

x_train = si.fit_transform(x_train)
x_test = si.transform(x_test)

pca = PCA(n_components=200)

x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)

# plt.plot(np.cumsum(pca.explained_variance_ratio_))
# plt.show()

kn = KNeighborsClassifier()

kn.fit(x_train,y_train)

prediction = kn.predict(x_test)

print("Accuracy = ",accuracy_score(y_test,prediction))

# for i in range(1,784):
#     pca = PCA(n_components=i)

#     x_train_pca = pca.fit_transform(x_train)
#     x_test_pca = pca.transform(x_test)

#     kn = KNeighborsClassifier()

#     kn.fit(x_train_pca,y_train)

#     prediction = kn.predict(x_test_pca)

#     print("Accuracy = ",accuracy_score(y_test,prediction))