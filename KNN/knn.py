import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt


df = pd.read_csv("csv_files/breast_cancer.csv")
# print(data.head())
x_train,x_test,y_train,y_test = train_test_split(df.drop("target",axis=1),df["target"],test_size=0.1)

s = StandardScaler()
x_train = s.fit_transform(x_train)
x_test = s.transform(x_test)

knn = KNeighborsClassifier()
knn.fit(x_train,y_train)
prediciton = knn.predict(x_test)

print("Accuracy = ",accuracy_score(y_test,prediciton))

score = []

for i in range(1,16):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(x_train,y_train)
    prediciton = knn.predict(x_test)
    # score.append()
    score.append((i,accuracy_score(y_test,prediciton)))

print(score)

plt.plot(range(1,16),score)
plt.show()