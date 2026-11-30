# # =================================== Handling Missing Data KNN Imputer ==================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("csv_files/titanic.csv",usecols=["Age","Pclass","Fare","Survived"])

x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0)

knn = KNNImputer()
# knn = KNNImputer(n_neighbors=3,weights='distance')
x_train_trf = knn.fit_transform(x_train)
x_test_trf = knn.transform(x_test)

lr = LogisticRegression()

lr.fit(x_train_trf,y_train)

y_pred = lr.predict(x_test_trf)

print("Accuracy = ",accuracy_score(y_test,y_pred))