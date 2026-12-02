from sklearn.datasets import load_diabetes
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import random

x,y = load_diabetes(return_X_y=True)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1,random_state=0)


class GDRegressor:
    def __init__(self,learning_rate,epochs,batch):
        self.coef_ = None
        self.intercept_ = None
        self.lr = learning_rate
        self.epochs = epochs
        self.batch = batch

    def fit(self,x_train,y_train):
        self.intercept_ = 0
        self.coef_ = np.ones(x_train.shape[1])
        for i in range(self.epochs):
            for j in range(int(x_train.shape[0]/self.batch)):
                idx = random.sample(range(x_train.shape[0]),self.batch_size)

                y_hat = np.dot(x_train[idx],self.coef_) + self.intercept_
                intercept_der = -2*(y_train[idx]-y_hat)

                coef_der = -2*np.dot((y_train[idx]-y_hat),x_train[idx])

                self.intercept_ -= self.lr * intercept_der
                self.coef_ -= self.lr * coef_der

    def predict(self,x_test):
        return np.dot(x_test,self.coef_)+self.intercept_


from sklearn.linear_model import SGDRegressor
sgd = SGDRegressor(learning_rate='constant',eta0=0.1)
batch_size = 35

for i in range(100):
    
    idx = random.sample(range(x_train.shape[0]),batch_size)
    sgd.partial_fit(x_train[idx],y_train[idx])

y_pred = sgd.predict(x_test)
print(r2_score(y_test,y_pred))