# # =================================== without using Pipelines ==================================
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


df = pd.read_csv("csv_files/titanic.csv")

df.drop(columns=["PassengerId","Name","Cabin","Ticket"],inplace=True)

print(df.head())
print(df.isnull().sum())
x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0,stratify=df["Survived"])
print(x_train.head())

from sklearn.impute import SimpleImputer

si_age = SimpleImputer()
si_embarked = SimpleImputer(strategy="most_frequent")

x_age_train = si_age.fit_transform(x_train[["Age"]])
x_age_test = si_age.transform(x_test[["Age"]])

x_emarked_train = si_embarked.fit_transform(x_train[["Embarked"]])
x_emarked_test = si_embarked.transform(x_test[["Embarked"]])

from sklearn.preprocessing import OneHotEncoder

ohe_sex = OneHotEncoder(sparse_output=False,handle_unknown="ignore")
ohe_embarked = OneHotEncoder(sparse_output=False,handle_unknown="ignore")

x_sex_train = ohe_sex.fit_transform(x_train[["Sex"]])
x_sex_test = ohe_sex.transform(x_test[["Sex"]])

x_emarked_train = ohe_embarked.fit_transform(x_emarked_train)
x_emarked_test = ohe_embarked.transform(x_emarked_test)

x_train_rem = x_train.drop(["Age","Sex","Embarked"],axis=1)
x_test_rem = x_test.drop(["Age","Sex","Embarked"],axis=1)

x_train_transformed = np.concatenate((x_train_rem,x_age_train,x_sex_train,x_emarked_train),axis=1)
x_test_transformed = np.concatenate((x_test_rem,x_age_test,x_sex_test,x_emarked_test),axis=1)

from sklearn.tree import DecisionTreeClassifier

dtc = DecisionTreeClassifier()

dtc.fit(x_train_transformed,y_train)
prediction = dtc.predict(x_test_transformed)

print("Accuracy = ",accuracy_score(y_test,prediction))


# # =================================== with using Pipelines ==================================

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,MinMaxScaler
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("csv_files/titanic.csv")

df.drop(columns=["PassengerId","Name","Cabin","Ticket"],inplace=True)
x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0,stratify=df["Survived"])

trf1 = ColumnTransformer([
    ("age_impute",SimpleImputer(),[2]),
    ("embraced_impute",SimpleImputer(strategy="most_frequent"),[6])
    ],remainder="passthrough")

trf2 = ColumnTransformer([
    ("impute_age_ebraced",OneHotEncoder(sparse_output=False,handle_unknown="ignore"),[1,6])
    ],remainder="passthrough")

trf3 = ColumnTransformer([
    ("scale",MinMaxScaler(),slice(0,10))
    ])

trf4 = SelectKBest(score_func=chi2,k=8)

trf5 = DecisionTreeClassifier()

# pipe = Pipeline([
#     ("trf1",trf1),
#     ("trf2",trf2),
#     ("trf3",trf3),
#     ("trf4",trf4),
#     ("trf5",trf5)
# ])

pipe = make_pipeline(trf1,trf2,trf3,trf4,trf5)

pipe.fit(x_train,y_train)

from sklearn import set_config
set_config(display="diagram")

prediction = pipe.predict(x_test)

print("Accuracy = ",accuracy_score(y_test,prediction))

from sklearn.model_selection import cross_val_score

x = cross_val_score(pipe,x_train,y_train,cv=5,scoring="accuracy").mean()

print("Accuracy = ",x)
