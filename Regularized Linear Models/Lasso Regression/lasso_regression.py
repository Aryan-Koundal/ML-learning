import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge,LinearRegression,Lasso
from sklearn.datasets import make_regression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


x,y = make_regression(n_samples=100,n_features=5,n_informative=1,n_targets=1,noise=20,random_state=0)

# plt.scatter(x,y)
# plt.show()

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1,random_state=0)


lr = LinearRegression()
lr.fit(x_train,y_train)
prediction = lr.predict(x_test)
print("r2_score = ",r2_score(y_test,prediction))
print(lr.coef_)
print(lr.intercept_)

# alpha = [0,10,20,50,100]
# print("-----------")
# for i in alpha:
#     L = Lasso(alpha=i)
#     L.fit(x_train,y_train)
#     prediction = L.predict(x_test)
#     print("r2_score = ",r2_score(y_test,prediction))
#     print(L.coef_)
#     print(L.intercept_)
#     print("---------------")
#     plt.plot(x_test, prediction, label=f'alpha={i}')

# plt.legend()
# plt.show()

L = Lasso(alpha=10)
L.fit(x_train,y_train)
prediction = L.predict(x_test)
print("r2_score = ",r2_score(y_test,prediction))
print(L.coef_)
print(L.intercept_)