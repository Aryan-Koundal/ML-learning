# =================================== without Column Transformer ==================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("csv_files/covid_toy.csv")
# print(df.isnull().sum())

x_train,x_test,y_train,y_test = train_test_split(df.drop("has_covid",axis=1),df["has_covid"],test_size=0.1,random_state=0,stratify=df["has_covid"])
# print(x_train.head())

si = SimpleImputer()

x_fever_train = si.fit_transform(x_train[["fever"]])
x_fever_test = si.transform(x_test[["fever"]])
# print(x_fever_train.shape)

oe = OrdinalEncoder(categories=[["Mild","Strong"]])

x_cough_train = oe.fit_transform(x_train[["cough"]])
x_cough_test = oe.transform(x_test[["cough"]])

ohe = OneHotEncoder(drop="first",sparse_output=False)

x_gender_city_train = ohe.fit_transform(x_train[["gender","city"]])
x_gender_city_test = ohe.transform(x_test[["gender","city"]])

x_age_train = x_train[["age"]]
x_age_test = x_test[["age"]]

x_train_transformed = np.concatenate((x_age_train,x_gender_city_train,x_fever_train,x_cough_train),axis=1)
x_test_transformed = np.concatenate((x_age_test,x_gender_city_test,x_fever_test,x_cough_test),axis=1)

x_train_df = pd.DataFrame(x_train_transformed)
# print(x_train_df)

# # =================================== with Column Transformer ==================================
from sklearn.compose import ColumnTransformer
transformer = ColumnTransformer(transformers=[
    ("tf1",SimpleImputer(),["fever"]),
    ("tf2",OrdinalEncoder(categories=[["Mild","Strong"]]),["cough"]),
    ("tf3",OneHotEncoder(drop="first",sparse_output=False),["gender","city"])
    ],remainder="passthrough")

x_train_transformed_ = transformer.fit_transform(x_train)
x_test_transformed_ = transformer.transform(x_test)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

y_train_ = le.fit_transform(y_train)
y_test_ = le.transform(y_test)


lr = LogisticRegression()
lr.fit(x_train_transformed_,y_train_)

prediction = lr.predict(x_test_transformed_)

print("Accuracy",accuracy_score(y_test_,prediction))
print(confusion_matrix(y_test_,prediction))
print(classification_report(y_test_,prediction))
print(y_train.value_counts())
print(y_test.value_counts())
