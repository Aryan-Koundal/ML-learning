# # =================================== Handling Missing Data Random Sample Imputation ==================================

import pandas as pd
from sklearn.model_selection import train_test_split


df = pd.read_csv("csv_files/titanic.csv",usecols=["Age","Fare","Survived"])

x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0)

x_train["Age_imputed"] = x_train["Age"]
x_test["Age_imputed"] = x_test["Age"]

x_train["Age_imputed"][x_train["Age_imputed"].isnull()] = x_train["Age"].dropna().sample(x_train["Age"].isnull().sum(),replace=True).values
x_test["Age_imputed"][x_test["Age_imputed"].isnull()] = x_test["Age"].dropna().sample(x_test["Age"].isnull().sum(),replace=True).values
print(x_train.head())

# missing = x_train["Age_imputed"].isnull()

# random_values = x_train["Age_imputed"].dropna().sample(
#     missing.sum(),
#     replace=True,
#     random_state=42
# ).values

# x_train.loc[missing, "Age_imputed"] = random_values
