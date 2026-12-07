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

def perceptron(x,y):
    
    x = np.insert(x,0,1,axis=1)
    weights = np.ones(x.shape[1])
    lr = 0.1
    
    for i in range(1000):
        j = np.random.randint(0,100)
        y_hat = sigmoid(np.dot(x[j],weights))
        weights = weights + lr*(y[j]-y_hat)*x[j]
        
    return weights[0],weights[1:]
        
def sigmoid(z):
    return 1/(1+np.exp(-z))
intercept_,coef_ = perceptron(x,y)
print(coef_)
print(intercept_)

m = -(coef_[0]/coef_[1])
b = -(intercept_/coef_[1])


x_input = np.linspace(x[:, 0].min(), x[:, 0].max(), 100)
y_input = m * x_input + b

plt.scatter(x[:, 0], x[:, 1], c=y, cmap="winter")

plt.plot(x_input, y_input, color="red", linewidth=2)

plt.xlim(x[:, 0].min() - 0.5, x[:, 0].max() + 0.5)
plt.ylim(x[:, 1].min() - 0.5, x[:, 1].max() + 0.5)

plt.show()