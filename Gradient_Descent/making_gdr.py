from sklearn.datasets import load_diabetes
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

x,y = load_diabetes(return_X_y=True)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1,random_state=0)

# reg = LinearRegression()
# reg.fit(x_train,y_train)

# print(reg.coef_)
# print(reg.intercept_)

class GDRegressor:
    def __init__(self,learning_rate,epochs):
        self.coef_ = None
        self.intercept_ = None
        self.lr = learning_rate
        self.epochs = epochs
    def fit(self,x_train,y_train):
        self.intercept_ = 0
        self.coef_ = np.ones(x_train.shape[1])
        for i in range(self.epochs):
            y_hat = np.dot(x_train,self.coef_)+self.intercept_
            intercept_der = -2*np.mean(y_train-y_hat)
            self.intercept_ = self.intercept_ - (self.lr * intercept_der)

            coef_der = 2*np.dot((y_train-y_hat),x_train)/x_train.shape[0]
            self.coef_ = self.coef_ - (self.lr * coef_der)
        for i in range(self.epochs):
            y_hat = np.dot(x_train,self.coef_) + self.intercept_

            intercept_der = -2*np.mean(y_train-y_hat)
            coef_der = -2*np.dot((y_train-y_hat),x_train)/x_train.shape[0]

            self.intercept_ -= self.lr * intercept_der
            self.coef_ -= self.lr * coef_der
    def predict(self,x_test):
        return np.dot(x_test,self.coef_)+self.intercept_

gdr = GDRegressor(epochs=1000,learning_rate=0.1)

gdr.fit(x_train,y_train)
prediction = gdr.predict(x_test)

print(r2_score(y_test,prediction))