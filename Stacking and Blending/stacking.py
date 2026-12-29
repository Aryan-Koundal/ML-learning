import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("csv_files/heart.csv")
# print(df.head())

x_train,x_test,y_train,y_test = train_test_split(df.drop("target",axis=1),df["target"],test_size=0.1)

# print(x_train.head())

estimators = [
    ("rfc",RandomForestClassifier(n_estimators=10,random_state=42)),
    ("knc",KNeighborsClassifier(n_neighbors=10)),
    ("gbc",GradientBoostingClassifier())
]

clf = StackingClassifier(estimators=estimators,final_estimator=LogisticRegression(),cv=10)

clf.fit_transform(x_train,y_train)

prediction = clf.predict(x_test)

print("Accuracy = ",accuracy_score(y_test,prediction))