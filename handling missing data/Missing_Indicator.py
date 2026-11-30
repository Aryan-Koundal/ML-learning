# # =================================== Handling Missing Data Missing Indicator ==================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.impute import MissingIndicator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("csv_files/titanic.csv",usecols=["Age","Fare","Survived"])

x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0)

mi = MissingIndicator()

x_train_missing = mi.fit_transform(x_train)
x_test_missing = mi.transform(x_test)

x_train["Age_missing"] = x_train_missing
x_test["Age_missing"] = x_test_missing

si = SimpleImputer()

x_train_trf2 = si.fit_transform(x_train)
x_test_trf2 = si.transform(x_test)

lr = LogisticRegression()
lr.fit(x_train_trf2,y_train)
prediction = lr.predict(x_test_trf2)
print("Accuracy = ",accuracy_score(y_test,prediction))