# # =================================== Box - Cox Transform ==================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
df = pd.read_csv("csv_files/concrete_data.csv")

# print(df.head())
x_train,x_test,y_train,y_test = train_test_split(df.drop("Strength",axis=1),df["Strength"],test_size=0.1,random_state=0)

# lr = LinearRegression()
# lr.fit(x_train,y_train)
# y_pridiction = lr.predict(x_test)
# print(r2_score(y_test,y_pridiction))
# print(np.mean(cross_val_score(lr,x_test,y_test,scoring="r2")))

pt = PowerTransformer(method="box-cox")

x_train_transformed = pt.fit_transform(x_train+0.00001)
x_test_transformed = pt.transform(x_test+0.00001)
# print(pd.DataFrame({"cols":x_train.columns,"lambda":pt.lambdas_}))

lr = LinearRegression()
lr.fit(x_train_transformed,y_train)
prediction = lr.predict(x_test_transformed)
print(r2_score(y_test,prediction))
print(np.mean(cross_val_score(lr,x_test_transformed,y_test,scoring="r2")))
