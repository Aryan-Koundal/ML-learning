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

df = pd.read_csv("csv_files/iris_dataset.csv")

target = df["species"]

df.drop("species",axis=1,inplace=True)

si = StandardScaler()
df = si.fit_transform(df)

#finding covariance


covariance_matrix = np.cov(df,rowvar=False)
# print(covariance_matrix)

eigen_value,eigen_vector = np.linalg.eig(covariance_matrix)

# print(eigen_value)
# print("-------------")
# print(eigen_vector)
idx = np.argsort(eigen_value)[::-1]

eigen_value = eigen_value[idx]
eigen_vector = eigen_vector[:, idx]
eigen_vector = np.real(eigen_vector)
eigen_value = np.real(eigen_value)
pc = eigen_vector[:,:3]

transformed_df = np.dot(df,pc)

new_df = pd.DataFrame(transformed_df,columns=["PC1","PC2","PC3"])
new_df["Target"] = target

x_train,x_test,y_train,y_test = train_test_split(new_df.drop("Target",axis=1),new_df["Target"],test_size=0.1,random_state=0)


lr = LogisticRegression()
lr.fit(x_train,y_train)
prediction = lr.predict(x_test)

print("Accuracy =",accuracy_score(y_test,prediction))