import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge,LinearRegression,Lasso,ElasticNet,LogisticRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification


x, y = make_classification(n_samples=100, n_features=2, n_informative=1,n_redundant=0,
                           n_classes=2, n_clusters_per_class=1, random_state=41,hypercube=False,class_sep=10)

plt.scatter(x[:, 0], x[:, 1], c=y, cmap="bwr")
plt.show()

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1)

class gd:

    def __init__(self,learning_rate,epochs):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight = None

    def fit(self,x_train,y_train):
        x = np.insert(x_train,0,1,axis=1)
        self.weight = np.ones(x.shape[1])

        for i in range(self.epochs):
            y_hat = sigmoid(np.dot(x,self.weight))
            self.weight = self.weight + self.learning_rate*(np.dot((y_train-y_hat),x)/x.shape[0])

    def predict(self,x_test):
        x_test = np.insert(x_test, 0, 1, axis=1)
        y_hat = sigmoid(np.dot(x_test, self.weight))
        return (y_hat >= 0.5).astype(int)
    
    

def sigmoid(z):
    return 1/(1 + np.exp(-z))

from sklearn.metrics import accuracy_score

model = gd(learning_rate=0.1, epochs=1000)

model.fit(x_train, y_train)

prediction = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, prediction))
print("Coefficients:", model.weight[1:])
print("Intercept:", model.weight[0])
