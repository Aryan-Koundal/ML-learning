from sklearn.datasets import load_diabetes
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression,SGDRegressor
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import Pipeline


x = 6 * np.random.rand(200, 1) - 3
y = 0.8 * x**2 + 0.9 * x + 2 + np.random.randn(200, 1)

# y = 0.8x^2 + 0.9x + 2

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1,random_state=0)

# lr = LinearRegression()
# 
# lr.fit(x_train,y_train)

# prediction = lr.predict(x_test)
# print(r2_score(y_test,prediction))

plr = PolynomialFeatures(degree=2)

x_train = plr.fit_transform(x_train)
x_test = plr.transform(x_test)

lr = LinearRegression()

lr.fit(x_train,y_train)

prediction = lr.predict(x_test)
print(r2_score(y_test,prediction))