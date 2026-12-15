# # =================================== Discretization ==================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.compose import ColumnTransformer


df = pd.read_csv("csv_files/titanic.csv",usecols=["Age","Fare","Survived"])
df.dropna(inplace=True)
x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0)


# without Discretization

# dtc = DecisionTreeClassifier()
# dtc.fit(x_train,y_train)
# prediction = dtc.predict(x_test)
# print("Accuracy = ",accuracy_score(y_test,prediction))
# print(np.mean(cross_val_score(dtc,x_test,y_test,scoring="accuracy",cv=10)))

# with Discretization

kbins_age = KBinsDiscretizer(n_bins=10,encode="ordinal",strategy="quantile")
kbins_fare = KBinsDiscretizer(n_bins=10,encode="ordinal",strategy="quantile")

trf = ColumnTransformer([
    ("first",kbins_age,["Age"]),
    ("second",kbins_fare,["Fare"])
    ])

x_train_transformed = trf.fit_transform(x_train)
x_test_transformed = trf.transform(x_test)

dtc = DecisionTreeClassifier()

dtc.fit(x_train_transformed,y_train)
prediction = dtc.predict(x_test_transformed)
print("Accuracy = ",accuracy_score(y_test,prediction))
print(np.mean(cross_val_score(dtc,x_test_transformed,y_test,scoring="accuracy",cv=10)))
