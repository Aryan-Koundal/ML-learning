from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

x,y = make_regression(n_samples=100,n_features=1,n_informative=1,n_targets=1,noise=20,random_state=13)

# plt.scatter(x,y)
# plt.show()

lr = LinearRegression()
lr.fit(x,y)
print(lr.coef_)
print(lr.intercept_)

y_prdict = ((78.35*x)+0).reshape(4)
# print(y_prdict)
m = 78.35
b=0
loss_slope = -2 * np.sum(y - m*x.ravel() - b)
l = 0.1
step_size = loss_slope*lr
b = b-step_size

plt.scatter(x,y)
plt.plot(x,lr.predict(x),color="red",label="OLS")
plt.plot(x,y_prdict,color="blue",label="b=0")
plt.show()

# for i in range(50):
#     m = 78.35
#     b = i
#     loss_slope = -2 * np.sum(y - m*x.ravel() - b)
#     l = 0.1
#     step_size = loss_slope*lr
#     b = b-step_size

class GDRegressor:
    def __init__(self,learning_rate,epochs):
        self.m = 100
        self.b = -120
        self.lr = learning_rate
        self.epochs = epochs
    def fit(self,x,y):
        for i in range(self.epochs):
            loss_slope_m = -2 * np.sum((y - self.m*x.ravel() - self.b)*x)
            loss_slope_b = -2 * np.sum(y - self.m*x.ravel() - self.b)
            self.b = self.b - (self.lr*loss_slope_b)
            self.b = self.b - (self.lr*loss_slope_m)
        print(self.b,self.m)
    def predict(self,x):
        return self.m *x + self.b
gd = GDRegressor(0.001,50)
print(gd.fit(x,y))