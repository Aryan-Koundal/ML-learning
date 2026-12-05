import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge,LinearRegression
from sklearn.datasets import make_regression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


x,y = make_regression(n_samples=100,n_features=1,n_informative=1,n_targets=1,noise=20,random_state=0)

# plt.scatter(x,y)
# plt.show()

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1,random_state=0)

lr = LinearRegression()
lr.fit(x_train,y_train)
prediction = lr.predict(x_test)
print("r2_score = ",r2_score(y_test,prediction))

rr = Ridge(alpha=0.1)
rr.fit(x_train,y_train)
prediction = rr.predict(x_test)
print("r2_score = ",r2_score(y_test,prediction))

class MyRidge:
    def __init__(self,alpha):
        self.alpha = alpha
        self.m = None
        self.b = None

    def fit(self,x_train,y_train):
        num = 0 
        den = 0
        for i in range(x_train.shape[0]):
            num = num + (y_train[i]-y_train.mean()) * (x_train[i]-x_train.mean())
            den = den + (x_train[i]-x_train.mean()) * (x_train[i]-x_train.mean())

        self.m = num/(den+ self.alpha)
        self.b =y_train.mean() - (self.m*x_train.mean())
    def predict(self,x_test):
        return self.m *x_test + self.b

my_r = MyRidge(alpha=0.1)
my_r.fit(x_train,y_train)
prediction = my_r.predict(x_test)
print("r2_score = ",r2_score(y_test,prediction))
